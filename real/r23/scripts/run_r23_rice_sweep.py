"""
R23 Stage 1: Input/Reuse Audit, Parity Check, and Resumable Per-Subject 10-Interval Sweep
for R12 Rice-256 (Fixed Width Path & CA2 Two-Pass Coordinate Optimization) on UCI 287 Chest (462 blocks).

Strictly writes ONLY inside real/r23/ (relative paths).
Read-only reuse of R02, R08, R12, R15, R18, R22 data & codecs.
Single-threaded local CPU only. Zero downloads, zero installs, zero external requests.

Usage (from repo root <repo_root>):
  python real/r23/scripts/run_r23_rice_sweep.py --phase all
  python real/r23/scripts/run_r23_rice_sweep.py --phase priority   # S in {8, 16, 32}
  python real/r23/scripts/run_r23_rice_sweep.py --phase rest       # S in {64..4096}
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import struct
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numba
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R23_DIR = SCRIPT_DIR.parent
REAL_DIR = R23_DIR.parent
RESULTS_DIR = R23_DIR / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
LOGS_DIR = R23_DIR / "logs"

for d in (RESULTS_DIR, CKPT_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REAL_DIR / "r12" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "scripts"))

import rice_codec as rc
import task3_eval_mitbih as r02
from slc_codecs import _viterbi_lag_path

BLOCK_T = 4096
C_CHEST = 3
DP_C = 6.0
DP_J = 15.0
PART_LEN = 256

ALL_SEGS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
PRIORITY_SEGS = [8, 16, 32]
REST_SEGS = [64, 128, 256, 512, 1024, 2048, 4096]

CAND_BIN = np.array([0, 1], dtype=np.int32)
CAND_EXP = np.concatenate([CAND_BIN, np.arange(20, 68, dtype=np.int32)])  # 50 cands

EXPECTED_CHEST_SHA256 = "4b24cd72a3279997d096f051e0e5fff34a2e6f4b0202baecbb68976237812628"


def assert_bit_exact(orig: np.ndarray, rec: np.ndarray, label: str):
    if rec.dtype != np.int16 or rec.shape != orig.shape or orig.tobytes() != rec.tobytes():
        raise AssertionError(f"Bit-exact decode FAILED for {label}")


def load_chest_r15():
    """Load exact R15 15-subject 462-block UCI 287 chest workload in original order."""
    uci_zip = REAL_DIR / "r08" / "data" / "uci_287_raw.zip"
    items = []
    h = hashlib.sha256()
    gidx = 0
    with zipfile.ZipFile(uci_zip) as z:
        for sid in range(1, 16):
            p, = [n for n in z.namelist() if Path(n).name == f"{sid}.csv"]
            with z.open(p) as f:
                arr = np.loadtxt(f, dtype=np.int16, delimiter=",", usecols=(1, 2, 3)).T
            nb = arr.shape[1] // BLOCK_T
            for j in range(nb):
                x = np.ascontiguousarray(arr[:, BLOCK_T * j : BLOCK_T * (j + 1)], dtype=np.int16)
                assert x.shape == (C_CHEST, BLOCK_T) and x.dtype == np.int16
                h.update(x.tobytes())
                items.append({
                    "subject": sid,
                    "block_global_idx": gidx,
                    "block": j,
                    "start_sample": BLOCK_T * j,
                    "x": x,
                })
                gidx += 1
    assert len(items) == 462
    sha = h.hexdigest()
    assert sha == EXPECTED_CHEST_SHA256, f"Chest SHA mismatch: {sha} != {EXPECTED_CHEST_SHA256}"
    return items, sha


def load_r22_huff():
    """Load R22 per-block shared Huffman costs for all 462 chest blocks x 10 intervals."""
    p = REAL_DIR / "r22" / "results" / "r22_chest_per_block_all10.csv"
    out = {}
    with p.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            assert r["dataset"] == "chest"
            key = (int(r["unit_id"]), int(r["unit_block_idx"]), int(r["seg_len"]))
            out[key] = {
                "block_global_idx": int(r["block_global_idx"]),
                "huff_d1_bytes": int(r["huff_d1_bytes"]),
                "huff_d2_bytes": int(r["huff_d2_bytes"]),
                "huff_bin_pre_total": int(r["bin_pre_total_bytes"]),
                "huff_bin_pre_side": int(r["bin_pre_side_bytes"]),
                "huff_bin_pre_res": int(r["bin_pre_res_bytes"]),
                "huff_bin_side_mode": int(r["bin_side_mode"]),
                "huff_bin_post_total": int(r["bin_post_total_bytes"]),
                "huff_bin_post_side": int(r["bin_post_side_bytes"]),
                "huff_bin_post_res": int(r["bin_post_res_bytes"]),
                "huff_bin_fb": int(r["bin_fb_code"]),
                "huff_bin_n_switches": int(r["bin_n_switches"]),
                "huff_exp_pre_total": int(r["exp_pre_total_bytes"]),
                "huff_exp_pre_side": int(r["exp_pre_side_bytes"]),
                "huff_exp_pre_res": int(r["exp_pre_res_bytes"]),
                "huff_exp_side_mode": int(r["exp_side_mode"]),
                "huff_exp_post_total": int(r["exp_post_total_bytes"]),
                "huff_exp_post_side": int(r["exp_post_side_bytes"]),
                "huff_exp_post_res": int(r["exp_post_res_bytes"]),
                "huff_exp_fb": int(r["exp_fb_code"]),
                "huff_exp_n_switches": int(r["exp_n_switches"]),
                "huff_exp_n_seg_long": int(r["exp_n_seg_long"]),
                "huff_same_path": int(r["same_path_bin_exp"]),
            }
    assert len(out) == 462 * 10
    return out


def load_r12_flac_l8():
    """Load R12 FLAC L8 per-block sizes for all 462 chest blocks."""
    p = REAL_DIR / "r12" / "results" / "flac_per_block.csv"
    out = {}
    with p.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["encoder"] == "sf_max_L8" and r["dataset"] == "chest":
                key = (int(r["subject"]), int(r["block"]))
                tot = int(r["total_bytes"])
                hdr = int(r["header_bytes"])
                frm = int(r["frame_bytes"])
                assert hdr == 86 and tot == hdr + frm
                out[key] = {
                    "flac_86b_bytes": tot,
                    "flac_header_bytes": hdr,
                    "flac_frame_bytes": frm,
                }
    assert len(out) == 462
    return out


def load_r12_rice_reference():
    """Load R12 rice_per_block.csv for chest (intervals 32, 128, 4096) for strict item-by-item alignment."""
    p = REAL_DIR / "r12" / "results" / "rice_per_block.csv"
    out = {}
    with p.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "chest":
                key = (int(r["subject"]), int(r["block"]), int(r["interval"]), r["cand_set"])
                out[key] = r
    assert len(out) == 462 * 3 * 2
    return out


def cross_verify_reused_tables(r22_huff, r12_flac, r12_ref, log):
    """Cross-verify R22 Huff and R12 FLAC L8 against R12, R15, and R18 archived tables."""
    # 1. R22 Huff vs R12 r02 at S in {32, 128, 4096}
    n_huff_r12 = 0
    for (sid, blk, seg, cset), r in r12_ref.items():
        h = r22_huff[(sid, blk, seg)]
        pref = "huff_bin" if cset == "binary" else "huff_exp"
        assert h[f"{pref}_pre_total"] == int(r["r02_pre_fb_bytes"])
        assert h[f"{pref}_pre_side"] == int(r["r02_pre_fb_side_bytes"])
        assert h[f"{pref}_pre_res"] == int(r["r02_pre_fb_res_bytes"])
        assert h[f"{pref}_post_total"] == int(r["r02_post_fb_bytes"])
        assert h[f"{pref}_fb"] == int(r["r02_fell_back"])
        assert h[f"{pref}_post_side"] == int(r["r02_post_fb_side_bytes"])
        assert h[f"{pref}_post_res"] == int(r["r02_post_fb_res_bytes"])
        n_huff_r12 += 1

    # 2. R15 per_block_billing.csv vs R22 Huff (S=32) & R12 FLAC L8
    r15_path = REAL_DIR / "r15" / "results" / "per_block_billing.csv"
    n_r15 = 0
    with r15_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "chest":
                sid, blk = int(r["subject"]), int(r["block"])
                h = r22_huff[(sid, blk, 32)]
                fl = r12_flac[(sid, blk)]
                assert h["huff_bin_post_total"] == int(r["huff_bin_bytes"])
                assert h["huff_exp_post_total"] == int(r["huff_exp_bytes"])
                assert fl["flac_86b_bytes"] == int(r["flac_l8_bytes"])
                n_r15 += 1
    assert n_r15 == 462

    # 3. R18 r18_per_subblock_audit.csv (chest, sub_T=4096) vs R12 FLAC & R22 Huff
    r18_path = REAL_DIR / "r18" / "results" / "r18_per_subblock_audit.csv"
    n_r18 = 0
    with r18_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "chest" and int(r["sub_T"]) == 4096:
                sid, blk = int(r["subject"]), int(r["parent_block"])
                h = r22_huff[(sid, blk, 32)]
                fl = r12_flac[(sid, blk)]
                assert fl["flac_86b_bytes"] == int(r["flac_86b_bytes"])
                assert fl["flac_frame_bytes"] == int(r["flac_frame_bytes"])
                assert h["huff_bin_post_total"] == int(r["huff_bin_orig_bytes"])
                assert h["huff_exp_post_total"] == int(r["huff_exp_orig_bytes"])
                n_r18 += 1
    assert n_r18 == 462

    log(f"[REUSE-CHECK] R22 Huff vs R12 ({n_huff_r12} rows), R15 ({n_r15} blocks), R18 ({n_r18} blocks) & R12 FLAC L8: 100% EXACT MATCH.")
    return {
        "r22_vs_r12_rows_checked": n_huff_r12,
        "r15_blocks_checked": n_r15,
        "r18_t4096_blocks_checked": n_r18,
        "flac_86b_total_bytes": sum(v["flac_86b_bytes"] for v in r12_flac.values()),
        "flac_frame_total_bytes": sum(v["flac_frame_bytes"] for v in r12_flac.values()),
    }


def _pack_and_verify_rice_single(
    x: np.ndarray,
    sh_path: np.ndarray,
    seg_len: int,
    res_d1: bytes,
    res_d2: bytes,
    label: str,
):
    """
    Encode one Rice-256 (separate_warmup=True) shared-path block (pre-fb & post-fb),
    verify exact side/res/total identities, and bit-exact decode BOTH pre-fb and post-fb blobs.
    """
    C, T = x.shape
    K = T // seg_len
    assert len(sh_path) == K

    lag_table = np.broadcast_to(sh_path.reshape(1, K), (C, K)).copy()
    side_bytes = r02.encode_paths_u16_smart(sh_path.reshape(1, K), joint=False)
    d_prim = r02._apply_int_lag_predictor(x, lag_table, seg_len)
    res_prim, rinfo = rc.encode_int_residuals_rice(d_prim, part_log2=8, separate_warmup=True)

    hdr_prim = struct.pack("<4sBBHIHI", r02.MAGIC_INT, r02.INT_M_SHARED_VAR, rc.ENT_RICE_256, C, T, seg_len, len(side_bytes))
    blob_prim = hdr_prim + side_bytes + res_prim

    hdr_d1 = struct.pack("<4sBBHIHI", r02.MAGIC_INT, r02.INT_M_DELTA1, rc.ENT_RICE_256, C, T, seg_len, 0)
    hdr_d2 = struct.pack("<4sBBHIHI", r02.MAGIC_INT, r02.INT_M_DELTA2, rc.ENT_RICE_256, C, T, seg_len, 0)
    blob_d1 = hdr_d1 + res_d1
    blob_d2 = hdr_d2 + res_d2

    # Exact R02/R12 fallback rule: strict `<` in order primary -> d1 -> d2
    best_code = 0xE0
    best_blob = blob_prim
    best_side_len = len(side_bytes)
    best_res_len = len(res_prim)
    fell_back = 0

    if len(blob_d1) < len(best_blob):
        best_code = 0xE1
        best_blob = blob_d1
        best_side_len = 0
        best_res_len = len(res_d1)
        fell_back = 1

    if len(blob_d2) < len(best_blob):
        best_code = 0xE2
        best_blob = blob_d2
        best_side_len = 0
        best_res_len = len(res_d2)
        fell_back = 2

    blob_final = bytes([best_code]) + best_blob

    # Arithmetic & uint16 side_len checks
    assert len(side_bytes) <= 0xFFFF, f"side_len overflow uint16 at {label}: {len(side_bytes)}"
    assert len(blob_prim) == 18 + len(side_bytes) + len(res_prim)
    assert len(blob_final) == 1 + 18 + best_side_len + best_res_len
    if fell_back != 0:
        assert best_side_len == 0

    # Bit-exact decode verification on BOTH pre-fallback and post-fallback bitstreams
    assert_bit_exact(x, rc.decode_int_block_r12(blob_prim), f"{label}:pre")
    assert_bit_exact(x, rc.decode_int_block_r12(blob_final), f"{label}:post")

    return {
        "pre_total": len(blob_prim),
        "pre_side": len(side_bytes),
        "pre_res": len(res_prim),
        "side_mode": int(side_bytes[0]) if len(side_bytes) > 0 else -1,
        "post_total": len(blob_final),
        "post_side": best_side_len,
        "post_res": best_res_len,
        "fb": fell_back,
        "n_seg_lag0": int((sh_path == 0).sum()),
        "n_seg_lag1": int((sh_path == 1).sum()),
        "n_seg_long": int((sh_path > 1).sum()),
        "n_switches": int((sh_path[1:] != sh_path[:-1]).sum()) if K > 1 else 0,
        "k_mean": round(float(rinfo["k_mean"]), 4),
    }, blob_prim, blob_final


def build_ca2_pair_for_seg(x: np.ndarray, seg_len: int, precomp_costs256_sum=None):
    """
    Build exact R12 CA2 paths (sh_bin, sh_exp) for a given seg_len.
    - When seg_len < 256: computes _rice_segment_costs_local ONCE on CAND_EXP and slices [:, :, :2]
      for CAND_BIN, then runs up to 2 passes of partition-k coordinate descent independently for bin & exp.
    - When seg_len >= 256: aggregates exact 256-sample partition costs (mathematically identical to CA1/CA2).
    """
    C, T = x.shape
    K = T // seg_len
    if seg_len >= PART_LEN:
        assert precomp_costs256_sum is not None
        factor = seg_len // PART_LEN
        if factor == 1:
            c_exp = precomp_costs256_sum
        else:
            c_exp = np.ascontiguousarray(precomp_costs256_sum.reshape(K, factor, -1).sum(axis=1))
        c_bin = np.ascontiguousarray(c_exp[:, :2])
        sh_bin = _viterbi_lag_path(c_bin, CAND_BIN, DP_C, DP_J)
        sh_exp = _viterbi_lag_path(c_exp, CAND_EXP, DP_C, DP_J)
        return sh_bin, sh_exp

    # seg_len < 256: compute local Rice min-k cost matrix once on CAND_EXP
    costs0_exp = rc._rice_segment_costs_local(x, CAND_EXP, seg_len, PART_LEN, True)
    costs0_exp_sum = costs0_exp.sum(axis=1)
    costs0_bin_sum = np.ascontiguousarray(costs0_exp_sum[:, :2])

    # Binary CA2 (2 deterministic CD passes)
    sh_bin = _viterbi_lag_path(costs0_bin_sum, CAND_BIN, DP_C, DP_J)
    for _ in range(2):
        lt = np.broadcast_to(sh_bin.reshape(1, K), (C, K)).copy()
        d_cur = r02._apply_int_lag_predictor(x, lt, seg_len)
        ks_cur, _, _, _, _, _ = rc._rice_encode_numba(d_cur, PART_LEN, True)
        ck = rc._rice_segment_costs_given_k(x, CAND_BIN, seg_len, ks_cur, PART_LEN, True)
        new_p = _viterbi_lag_path(ck.sum(axis=1), CAND_BIN, DP_C, DP_J)
        if np.array_equal(new_p, sh_bin):
            break
        sh_bin = new_p

    # Expanded CA2 (2 deterministic CD passes)
    sh_exp = _viterbi_lag_path(costs0_exp_sum, CAND_EXP, DP_C, DP_J)
    for _ in range(2):
        lt = np.broadcast_to(sh_exp.reshape(1, K), (C, K)).copy()
        d_cur = r02._apply_int_lag_predictor(x, lt, seg_len)
        ks_cur, _, _, _, _, _ = rc._rice_encode_numba(d_cur, PART_LEN, True)
        ck = rc._rice_segment_costs_given_k(x, CAND_EXP, seg_len, ks_cur, PART_LEN, True)
        new_p = _viterbi_lag_path(ck.sum(axis=1), CAND_EXP, DP_C, DP_J)
        if np.array_equal(new_p, sh_exp):
            break
        sh_exp = new_p

    return sh_bin, sh_exp


def run_parity_check(items, log):
    """
    Verify 100% exact equivalence of our fast path builders against direct
    `rc.encode_shared_rice_with_fb(..., selector_mode=...)` across ALL 10 intervals
    on 4 diverse chest blocks (including periodic & non-periodic blocks).
    """
    log("--- Running Strict 10-Interval Parity Check (rice_width & rice_ca2 vs Direct R12) ---")
    sample_indices = [0, 120, 260, 410]
    checks = []
    for gidx in sample_indices:
        it = items[gidx]
        x = it["x"]
        d1 = r02._encode_delta1_i16(x)
        d2 = r02._encode_delta2_i16(x)
        res_d1, _ = rc.encode_int_residuals_rice(d1, part_log2=8, separate_warmup=True)
        res_d2, _ = rc.encode_int_residuals_rice(d2, part_log2=8, separate_warmup=True)

        # Width hierarchical base at S=8
        w8_sum = r02._int_segment_costs(x, CAND_EXP, 8).sum(axis=1)
        # CA2 hierarchical base at S=256
        c256_sum = rc._rice_segment_costs_local(x, CAND_EXP, PART_LEN, PART_LEN, True).sum(axis=1)

        for seg_len in ALL_SEGS:
            K = BLOCK_T // seg_len
            # 1. Width parity
            fac = seg_len // 8
            w_exp_sum = w8_sum if fac == 1 else np.ascontiguousarray(w8_sum.reshape(K, fac, -1).sum(axis=1))
            w_bin_sum = np.ascontiguousarray(w_exp_sum[:, :2])
            sh_wb = _viterbi_lag_path(w_bin_sum, CAND_BIN, DP_C, DP_J)
            sh_we = _viterbi_lag_path(w_exp_sum, CAND_EXP, DP_C, DP_J)

            ref_wb = rc.encode_shared_rice_with_fb(x, seg_len=seg_len, lag_min=0, lag_max=1, selector_mode="r02", separate_warmup=True)
            ref_we = rc.encode_shared_rice_with_fb(x, seg_len=seg_len, lag_min=20, lag_max=67, selector_mode="r02", separate_warmup=True)
            assert np.array_equal(sh_wb, ref_wb["sh_path"]), f"Width bin path mismatch gidx={gidx} S={seg_len}"
            assert np.array_equal(sh_we, ref_we["sh_path"]), f"Width exp path mismatch gidx={gidx} S={seg_len}"

            st_wb, bp_wb, bf_wb = _pack_and_verify_rice_single(x, sh_wb, seg_len, res_d1, res_d2, f"par_wb_{gidx}_S{seg_len}")
            st_we, bp_we, bf_we = _pack_and_verify_rice_single(x, sh_we, seg_len, res_d1, res_d2, f"par_we_{gidx}_S{seg_len}")
            assert st_wb["pre_total"] == len(ref_wb["blob_prim"]) and st_wb["post_total"] == len(ref_wb["blob_final"])
            assert st_we["pre_total"] == len(ref_we["blob_prim"]) and st_we["post_total"] == len(ref_we["blob_final"])
            assert st_wb["fb"] == ref_wb["bd_final"]["fell_back"] and st_we["fb"] == ref_we["bd_final"]["fell_back"]
            if seg_len == 32:
                assert bp_wb == ref_wb["blob_prim"] and bf_wb == ref_wb["blob_final"]
                assert bp_we == ref_we["blob_prim"] and bf_we == ref_we["blob_final"]

            # 2. CA2 parity
            sh_cb, sh_ce = build_ca2_pair_for_seg(x, seg_len, precomp_costs256_sum=c256_sum if seg_len >= 256 else None)
            ref_cb = rc.encode_shared_rice_with_fb(x, seg_len=seg_len, lag_min=0, lag_max=1, selector_mode="ca2_partk_cd", separate_warmup=True)
            ref_ce = rc.encode_shared_rice_with_fb(x, seg_len=seg_len, lag_min=20, lag_max=67, selector_mode="ca2_partk_cd", separate_warmup=True)
            assert np.array_equal(sh_cb, ref_cb["sh_path"]), f"CA2 bin path mismatch gidx={gidx} S={seg_len}"
            assert np.array_equal(sh_ce, ref_ce["sh_path"]), f"CA2 exp path mismatch gidx={gidx} S={seg_len}"

            st_cb, bp_cb, bf_cb = _pack_and_verify_rice_single(x, sh_cb, seg_len, res_d1, res_d2, f"par_cb_{gidx}_S{seg_len}")
            st_ce, bp_ce, bf_ce = _pack_and_verify_rice_single(x, sh_ce, seg_len, res_d1, res_d2, f"par_ce_{gidx}_S{seg_len}")
            assert st_cb["pre_total"] == len(ref_cb["blob_prim"]) and st_cb["post_total"] == len(ref_cb["blob_final"])
            assert st_ce["pre_total"] == len(ref_ce["blob_prim"]) and st_ce["post_total"] == len(ref_ce["blob_final"])
            assert st_cb["fb"] == ref_cb["bd_final"]["fell_back"] and st_ce["fb"] == ref_ce["bd_final"]["fell_back"]
            if seg_len == 32:
                assert bp_cb == ref_cb["blob_prim"] and bf_cb == ref_cb["blob_final"]
                assert bp_ce == ref_ce["blob_prim"] and bf_ce == ref_ce["blob_final"]

        checks.append({
            "subject": it["subject"],
            "block": it["block"],
            "block_global_idx": gidx,
            "intervals_checked": len(ALL_SEGS),
            "width_exact_match": True,
            "ca2_exact_match": True,
        })

    log(f"[PARITY] Passed 100% exact parity on {len(checks)} blocks x {len(ALL_SEGS)} intervals x 4 streams = {len(checks)*len(ALL_SEGS)*4} checks.")
    return checks


def evaluate_block_phase(item: dict, seg_lens: list):
    """Evaluate one chest block across `seg_lens` for both `rice_width` and `rice_ca2`, bin & exp."""
    x = item["x"]
    sid = item["subject"]
    blk = item["block"]

    # Precompute Rice d1/d2 residuals once per block
    d1 = r02._encode_delta1_i16(x)
    d2 = r02._encode_delta2_i16(x)
    res_d1, _ = rc.encode_int_residuals_rice(d1, part_log2=8, separate_warmup=True)
    res_d2, _ = rc.encode_int_residuals_rice(d2, part_log2=8, separate_warmup=True)
    rice_d1_bytes = 18 + len(res_d1)
    rice_d2_bytes = 18 + len(res_d2)

    # Hierarchical base for width path
    base_seg = min(seg_lens)
    w_base_sum = r02._int_segment_costs(x, CAND_EXP, base_seg).sum(axis=1)

    # Hierarchical base for CA2 >= 256 if any seg >= 256 in seg_lens
    has_ge256 = any(s >= PART_LEN for s in seg_lens)
    c256_sum = rc._rice_segment_costs_local(x, CAND_EXP, PART_LEN, PART_LEN, True).sum(axis=1) if has_ge256 else None

    rows = []
    n_decodes = 0
    for seg_len in seg_lens:
        K = BLOCK_T // seg_len
        fac = seg_len // base_seg
        w_exp_sum = w_base_sum if fac == 1 else np.ascontiguousarray(w_base_sum.reshape(K, fac, -1).sum(axis=1))
        w_bin_sum = np.ascontiguousarray(w_exp_sum[:, :2])

        # --- 1. Rice Fixed-Width Path ---
        sh_wb = _viterbi_lag_path(w_bin_sum, CAND_BIN, DP_C, DP_J)
        sh_we = _viterbi_lag_path(w_exp_sum, CAND_EXP, DP_C, DP_J)
        w_same = int(np.array_equal(sh_wb, sh_we))
        st_wb, _, _ = _pack_and_verify_rice_single(x, sh_wb, seg_len, res_d1, res_d2, f"s{sid}_b{blk}_S{seg_len}_rw_bin")
        st_we, _, _ = _pack_and_verify_rice_single(x, sh_we, seg_len, res_d1, res_d2, f"s{sid}_b{blk}_S{seg_len}_rw_exp")
        n_decodes += 4

        # --- 2. Rice CA2 Path ---
        sh_cb, sh_ce = build_ca2_pair_for_seg(x, seg_len, precomp_costs256_sum=c256_sum if seg_len >= PART_LEN else None)
        c_same = int(np.array_equal(sh_cb, sh_ce))
        st_cb, _, _ = _pack_and_verify_rice_single(x, sh_cb, seg_len, res_d1, res_d2, f"s{sid}_b{blk}_S{seg_len}_rc_bin")
        st_ce, _, _ = _pack_and_verify_rice_single(x, sh_ce, seg_len, res_d1, res_d2, f"s{sid}_b{blk}_S{seg_len}_rc_exp")
        n_decodes += 4

        rows.append({
            "subject": sid,
            "block_global_idx": item["block_global_idx"],
            "block": blk,
            "start_sample": item["start_sample"],
            "seg_len": seg_len,
            "K": K,
            "rice_d1_bytes": rice_d1_bytes,
            "rice_d2_bytes": rice_d2_bytes,
            # rice_width bin
            "rw_bin_pre_total": st_wb["pre_total"],
            "rw_bin_pre_side": st_wb["pre_side"],
            "rw_bin_pre_res": st_wb["pre_res"],
            "rw_bin_side_mode": st_wb["side_mode"],
            "rw_bin_post_total": st_wb["post_total"],
            "rw_bin_post_side": st_wb["post_side"],
            "rw_bin_post_res": st_wb["post_res"],
            "rw_bin_fb": st_wb["fb"],
            "rw_bin_n_seg_lag0": st_wb["n_seg_lag0"],
            "rw_bin_n_seg_lag1": st_wb["n_seg_lag1"],
            "rw_bin_n_switches": st_wb["n_switches"],
            # rice_width exp
            "rw_exp_pre_total": st_we["pre_total"],
            "rw_exp_pre_side": st_we["pre_side"],
            "rw_exp_pre_res": st_we["pre_res"],
            "rw_exp_side_mode": st_we["side_mode"],
            "rw_exp_post_total": st_we["post_total"],
            "rw_exp_post_side": st_we["post_side"],
            "rw_exp_post_res": st_we["post_res"],
            "rw_exp_fb": st_we["fb"],
            "rw_exp_n_seg_lag0": st_we["n_seg_lag0"],
            "rw_exp_n_seg_lag1": st_we["n_seg_lag1"],
            "rw_exp_n_seg_long": st_we["n_seg_long"],
            "rw_exp_n_switches": st_we["n_switches"],
            "rw_same_path": w_same,
            # rice_ca2 bin
            "rc_bin_pre_total": st_cb["pre_total"],
            "rc_bin_pre_side": st_cb["pre_side"],
            "rc_bin_pre_res": st_cb["pre_res"],
            "rc_bin_side_mode": st_cb["side_mode"],
            "rc_bin_post_total": st_cb["post_total"],
            "rc_bin_post_side": st_cb["post_side"],
            "rc_bin_post_res": st_cb["post_res"],
            "rc_bin_fb": st_cb["fb"],
            "rc_bin_n_seg_lag0": st_cb["n_seg_lag0"],
            "rc_bin_n_seg_lag1": st_cb["n_seg_lag1"],
            "rc_bin_n_switches": st_cb["n_switches"],
            # rice_ca2 exp
            "rc_exp_pre_total": st_ce["pre_total"],
            "rc_exp_pre_side": st_ce["pre_side"],
            "rc_exp_pre_res": st_ce["pre_res"],
            "rc_exp_side_mode": st_ce["side_mode"],
            "rc_exp_post_total": st_ce["post_total"],
            "rc_exp_post_side": st_ce["post_side"],
            "rc_exp_post_res": st_ce["post_res"],
            "rc_exp_fb": st_ce["fb"],
            "rc_exp_n_seg_lag0": st_ce["n_seg_lag0"],
            "rc_exp_n_seg_lag1": st_ce["n_seg_lag1"],
            "rc_exp_n_seg_long": st_ce["n_seg_long"],
            "rc_exp_n_switches": st_ce["n_switches"],
            "rc_same_path": c_same,
            "bit_exact_ok": 1,
        })
    return rows, n_decodes


def run_phase(items_by_subj, phase_name: str, seg_lens: list, log):
    log(f"=== Running Phase `{phase_name}`: intervals={seg_lens} (per-subject atomic checkpoints) ===")
    total_decodes = 0
    total_elapsed = 0.0
    for sid in range(1, 16):
        ckpt_path = CKPT_DIR / f"subj_{sid:02d}_{phase_name}.json"
        subj_items = items_by_subj[sid]
        if ckpt_path.exists():
            data = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if data.get("seg_lens") == seg_lens and len(data.get("rows", [])) == len(subj_items) * len(seg_lens):
                total_decodes += int(data.get("n_decodes", 0))
                log(f"  [SKIP-CKPT] subject={sid:02d} ({len(subj_items)} blocks x {len(seg_lens)} segs) loaded from checkpoint.")
                continue

        t0 = time.perf_counter()
        subj_rows = []
        subj_dec = 0
        for it in subj_items:
            r_blk, nd = evaluate_block_phase(it, seg_lens)
            subj_rows.extend(r_blk)
            subj_dec += nd
        dt = time.perf_counter() - t0
        total_elapsed += dt
        total_decodes += subj_dec

        payload = {
            "subject": sid,
            "phase": phase_name,
            "seg_lens": seg_lens,
            "n_blocks": len(subj_items),
            "n_decodes": subj_dec,
            "elapsed_sec": round(dt, 4),
            "rows": subj_rows,
        }
        tmp_path = ckpt_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp_path, ckpt_path)
        log(f"  [DONE-CKPT] subject={sid:02d} ({len(subj_items)} blocks x {len(seg_lens)} segs): {subj_dec} decodes in {dt:.2f}s.")
    return total_decodes, total_elapsed


def merge_and_verify_all(items, r22_huff, r12_flac, r12_ref, log):
    """Merge all 15 subjects x 10 intervals + R22 Huff + R12 FLAC L8, verify R12 alignment at S=32, 128, 4096."""
    all_rice = {}
    total_decodes = 0
    for phase_name in ("priority", "rest"):
        for sid in range(1, 16):
            ckpt_path = CKPT_DIR / f"subj_{sid:02d}_{phase_name}.json"
            assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
            data = json.loads(ckpt_path.read_text(encoding="utf-8"))
            total_decodes += int(data["n_decodes"])
            for r in data["rows"]:
                key = (int(r["subject"]), int(r["block"]), int(r["seg_len"]))
                assert key not in all_rice
                all_rice[key] = r

    assert len(all_rice) == 462 * 10, f"Expected 4620 rows, got {len(all_rice)}"

    # Strict item-by-item alignment against R12 at S=32 (required) and also S=128, 4096
    align_counts = Counter()
    for seg_chk in (32, 128, 4096):
        for it in items:
            sid, blk = it["subject"], it["block"]
            r = all_rice[(sid, blk, seg_chk)]
            for cset, tag in (("binary", "bin"), ("expanded", "exp")):
                ref = r12_ref[(sid, blk, seg_chk, cset)]
                # Check rice_width (rice_r02path_warm)
                assert r["rice_d1_bytes"] == int(ref["rice_r02path_warm_d1_bytes"])
                assert r["rice_d2_bytes"] == int(ref["rice_r02path_warm_d2_bytes"])
                assert r[f"rw_{tag}_pre_total"] == int(ref["rice_r02path_warm_pre_fb_bytes"])
                assert r[f"rw_{tag}_pre_side"] == int(ref["rice_r02path_warm_pre_fb_side_bytes"])
                assert r[f"rw_{tag}_pre_res"] == int(ref["rice_r02path_warm_pre_fb_res_bytes"])
                assert r[f"rw_{tag}_post_total"] == int(ref["rice_r02path_warm_post_fb_bytes"])
                assert r[f"rw_{tag}_fb"] == int(ref["rice_r02path_warm_fell_back"])
                assert r[f"rw_{tag}_post_side"] == int(ref["rice_r02path_warm_post_fb_side_bytes"])
                assert r[f"rw_{tag}_post_res"] == int(ref["rice_r02path_warm_post_fb_res_bytes"])
                assert r[f"rw_{tag}_n_seg_lag0"] == int(ref["rice_r02path_warm_n_seg_lag0"])
                assert r[f"rw_{tag}_n_seg_lag1"] == int(ref["rice_r02path_warm_n_seg_lag1"])
                assert r[f"rw_{tag}_n_switches"] == int(ref["rice_r02path_warm_n_switches"])
                if tag == "exp":
                    assert r["rw_exp_n_seg_long"] == int(ref["rice_r02path_warm_n_seg_long"])

                # Check rice_ca2 (rice_ca2_partk_cd)
                assert r["rice_d1_bytes"] == int(ref["rice_ca2_partk_cd_d1_bytes"])
                assert r["rice_d2_bytes"] == int(ref["rice_ca2_partk_cd_d2_bytes"])
                assert r[f"rc_{tag}_pre_total"] == int(ref["rice_ca2_partk_cd_pre_fb_bytes"])
                assert r[f"rc_{tag}_pre_side"] == int(ref["rice_ca2_partk_cd_pre_fb_side_bytes"])
                assert r[f"rc_{tag}_pre_res"] == int(ref["rice_ca2_partk_cd_pre_fb_res_bytes"])
                assert r[f"rc_{tag}_post_total"] == int(ref["rice_ca2_partk_cd_post_fb_bytes"])
                assert r[f"rc_{tag}_fb"] == int(ref["rice_ca2_partk_cd_fell_back"])
                assert r[f"rc_{tag}_post_side"] == int(ref["rice_ca2_partk_cd_post_fb_side_bytes"])
                assert r[f"rc_{tag}_post_res"] == int(ref["rice_ca2_partk_cd_post_fb_res_bytes"])
                assert r[f"rc_{tag}_n_seg_lag0"] == int(ref["rice_ca2_partk_cd_n_seg_lag0"])
                assert r[f"rc_{tag}_n_seg_lag1"] == int(ref["rice_ca2_partk_cd_n_seg_lag1"])
                assert r[f"rc_{tag}_n_switches"] == int(ref["rice_ca2_partk_cd_n_switches"])
                if tag == "exp":
                    assert r["rc_exp_n_seg_long"] == int(ref["rice_ca2_partk_cd_n_seg_long"])
                align_counts[seg_chk] += 1

    log(f"[R12-ALIGN] 100% EXACT item-by-item alignment with R12 rice_per_block.csv: S=32 ({align_counts[32]}), S=128 ({align_counts[128]}), S=4096 ({align_counts[4096]}), 0 discrepancies!")

    # Merge into unified per-block CSV in deterministic order (block_global_idx, seg_len)
    merged_rows = []
    max_side_by_seg = {s: 0 for s in ALL_SEGS}
    for it in items:
        sid, blk = it["subject"], it["block"]
        fl = r12_flac[(sid, blk)]
        for seg_len in ALL_SEGS:
            rr = all_rice[(sid, blk, seg_len)]
            hh = r22_huff[(sid, blk, seg_len)]
            assert hh["block_global_idx"] == it["block_global_idx"]
            # Check max side_len across ALL codecs & scopes (both pre & post)
            ms = max(
                hh["huff_bin_pre_side"], hh["huff_exp_pre_side"],
                rr["rw_bin_pre_side"], rr["rw_exp_pre_side"],
                rr["rc_bin_pre_side"], rr["rc_exp_pre_side"],
            )
            if ms > max_side_by_seg[seg_len]:
                max_side_by_seg[seg_len] = ms
            assert ms <= 0xFFFF

            # Verify R22 Huffman & Rice Width share identical path side lengths!
            assert hh["huff_bin_pre_side"] == rr["rw_bin_pre_side"]
            assert hh["huff_exp_pre_side"] == rr["rw_exp_pre_side"]
            assert hh["huff_same_path"] == rr["rw_same_path"]
            assert hh["huff_exp_n_seg_long"] == rr["rw_exp_n_seg_long"]

            row = {
                "dataset": "chest",
                "subject": sid,
                "block_global_idx": it["block_global_idx"],
                "block": blk,
                "start_sample": it["start_sample"],
                "C": C_CHEST,
                "T": BLOCK_T,
                "raw_bytes": C_CHEST * BLOCK_T * 2,
                "seg_len": seg_len,
                "K": BLOCK_T // seg_len,
                # FLAC L8 (reused from R12)
                "flac_86b_bytes": fl["flac_86b_bytes"],
                "flac_header_bytes": fl["flac_header_bytes"],
                "flac_frame_bytes": fl["flac_frame_bytes"],
                # Shared Huffman (reused from R22)
                "huff_d1_bytes": hh["huff_d1_bytes"],
                "huff_d2_bytes": hh["huff_d2_bytes"],
                "huff_bin_pre_total": hh["huff_bin_pre_total"],
                "huff_bin_pre_side": hh["huff_bin_pre_side"],
                "huff_bin_pre_res": hh["huff_bin_pre_res"],
                "huff_bin_post_total": hh["huff_bin_post_total"],
                "huff_bin_post_side": hh["huff_bin_post_side"],
                "huff_bin_post_res": hh["huff_bin_post_res"],
                "huff_bin_fb": hh["huff_bin_fb"],
                "huff_exp_pre_total": hh["huff_exp_pre_total"],
                "huff_exp_pre_side": hh["huff_exp_pre_side"],
                "huff_exp_pre_res": hh["huff_exp_pre_res"],
                "huff_exp_post_total": hh["huff_exp_post_total"],
                "huff_exp_post_side": hh["huff_exp_post_side"],
                "huff_exp_post_res": hh["huff_exp_post_res"],
                "huff_exp_fb": hh["huff_exp_fb"],
                "huff_exp_n_seg_long": hh["huff_exp_n_seg_long"],
                "huff_same_path": hh["huff_same_path"],
                # Rice d1/d2
                "rice_d1_bytes": rr["rice_d1_bytes"],
                "rice_d2_bytes": rr["rice_d2_bytes"],
                # Rice Fixed-Width Path (new real encode)
                "rw_bin_pre_total": rr["rw_bin_pre_total"],
                "rw_bin_pre_side": rr["rw_bin_pre_side"],
                "rw_bin_pre_res": rr["rw_bin_pre_res"],
                "rw_bin_post_total": rr["rw_bin_post_total"],
                "rw_bin_post_side": rr["rw_bin_post_side"],
                "rw_bin_post_res": rr["rw_bin_post_res"],
                "rw_bin_fb": rr["rw_bin_fb"],
                "rw_bin_n_switches": rr["rw_bin_n_switches"],
                "rw_exp_pre_total": rr["rw_exp_pre_total"],
                "rw_exp_pre_side": rr["rw_exp_pre_side"],
                "rw_exp_pre_res": rr["rw_exp_pre_res"],
                "rw_exp_post_total": rr["rw_exp_post_total"],
                "rw_exp_post_side": rr["rw_exp_post_side"],
                "rw_exp_post_res": rr["rw_exp_post_res"],
                "rw_exp_fb": rr["rw_exp_fb"],
                "rw_exp_n_seg_long": rr["rw_exp_n_seg_long"],
                "rw_exp_n_switches": rr["rw_exp_n_switches"],
                "rw_same_path": rr["rw_same_path"],
                # Rice CA2 Two-Pass Coordinate Optimization (new real encode)
                "rc_bin_pre_total": rr["rc_bin_pre_total"],
                "rc_bin_pre_side": rr["rc_bin_pre_side"],
                "rc_bin_pre_res": rr["rc_bin_pre_res"],
                "rc_bin_post_total": rr["rc_bin_post_total"],
                "rc_bin_post_side": rr["rc_bin_post_side"],
                "rc_bin_post_res": rr["rc_bin_post_res"],
                "rc_bin_fb": rr["rc_bin_fb"],
                "rc_bin_n_switches": rr["rc_bin_n_switches"],
                "rc_exp_pre_total": rr["rc_exp_pre_total"],
                "rc_exp_pre_side": rr["rc_exp_pre_side"],
                "rc_exp_pre_res": rr["rc_exp_pre_res"],
                "rc_exp_post_total": rr["rc_exp_post_total"],
                "rc_exp_post_side": rr["rc_exp_post_side"],
                "rc_exp_post_res": rr["rc_exp_post_res"],
                "rc_exp_fb": rr["rc_exp_fb"],
                "rc_exp_n_seg_long": rr["rc_exp_n_seg_long"],
                "rc_exp_n_switches": rr["rc_exp_n_switches"],
                "rc_same_path": rr["rc_same_path"],
                "bit_exact_ok": rr["bit_exact_ok"],
            }
            merged_rows.append(row)

    out_csv = RESULTS_DIR / "r23_chest_per_block_all10.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(merged_rows[0].keys()))
        w.writeheader()
        w.writerows(merged_rows)
    log(f"[WRITE] Merged per-block table ({len(merged_rows)} rows) -> {out_csv}")
    log(f"[AUDIT] Max side_len across all codecs by seg_len (all <= 65535): {max_side_by_seg}")
    return {
        "merged_rows": len(merged_rows),
        "total_rice_bit_exact_decodes": total_decodes,
        "r12_alignment_counts": {str(k): v for k, v in align_counts.items()},
        "max_side_len_by_seg_len": {str(k): v for k, v in max_side_by_seg.items()},
        "max_side_len_overall": max(max_side_by_seg.values()),
        "fits_uint16_side_len_all10": max(max_side_by_seg.values()) <= 0xFFFF,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["priority", "rest", "all"], default="all")
    args = parser.parse_args()

    log_path = LOGS_DIR / "run_r23_sweep.log"
    log_fp = log_path.open("a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_fp.write(line + "\n")
        log_fp.flush()

    t_start = time.perf_counter()
    log(f"=== R23 Stage 1 Start (phase={args.phase}) ===")
    log(f"Env: Python {platform.python_version()}, NumPy {np.__version__}, Numba {numba.__version__}, threads={numba.get_num_threads()}")

    items, sha = load_chest_r15()
    log(f"[DATA] Loaded 462 UCI 287 chest blocks (15 subjects), SHA-256={sha}")

    r22_huff = load_r22_huff()
    r12_flac = load_r12_flac_l8()
    r12_ref = load_r12_rice_reference()
    reuse_audit = cross_verify_reused_tables(r22_huff, r12_flac, r12_ref, log)

    # Warmup JIT + run strict 10-interval parity check
    parity_checks = run_parity_check(items, log)

    items_by_subj = defaultdict(list)
    for it in items:
        items_by_subj[it["subject"]].append(it)

    phase_stats = {}
    if args.phase in ("priority", "all"):
        nd, dt = run_phase(items_by_subj, "priority", PRIORITY_SEGS, log)
        phase_stats["priority"] = {"seg_lens": PRIORITY_SEGS, "n_decodes": nd, "elapsed_sec": round(dt, 4)}
    if args.phase in ("rest", "all"):
        nd, dt = run_phase(items_by_subj, "rest", REST_SEGS, log)
        phase_stats["rest"] = {"seg_lens": REST_SEGS, "n_decodes": nd, "elapsed_sec": round(dt, 4)}

    merge_audit = None
    if args.phase == "all":
        merge_audit = merge_and_verify_all(items, r22_huff, r12_flac, r12_ref, log)

    audit_obj = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "phase": args.phase,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "numba_version": numba.__version__,
        "chest_sha256": sha,
        "n_subjects": 15,
        "n_blocks": 462,
        "all_intervals": ALL_SEGS,
        "reuse_audit": reuse_audit,
        "parity_checks": parity_checks,
        "phase_stats": phase_stats,
        "merge_audit": merge_audit,
        "total_wall_sec": round(time.perf_counter() - t_start, 3),
        "status": "PASS",
    }
    audit_path = RESULTS_DIR / "r23_audit_and_parity.json"
    audit_path.write_text(json.dumps(audit_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"=== R23 Stage 1 COMPLETE in {time.perf_counter() - t_start:.2f}s -> {audit_path} ===")
    log_fp.close()


if __name__ == "__main__":
    main()

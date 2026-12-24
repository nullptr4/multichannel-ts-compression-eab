"""
R22 Stage 1: Side-Info Audit, Parity Check, and Resumable Per-Block 10-Interval Sweep
(Shared Huffman ENT_BITLEN_HUFF, Original Width Objective, Original Fallback & Bitstream).

Strictly writes ONLY inside real/r22/ (relative paths).
Read-only reuse of R02, R15, R21 data & codecs (zero modifications outside real/r22/).
Single-threaded local CPU only.

Usage (from repo root <repo_root>):
  python real/r22/scripts/run_r22_interval_sweep.py --phase all
  python real/r22/scripts/run_r22_interval_sweep.py --phase priority
  python real/r22/scripts/run_r22_interval_sweep.py --phase remaining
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
from collections import Counter
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numba
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R22_DIR = SCRIPT_DIR.parent
REAL_DIR = R22_DIR.parent
RESULTS_DIR = R22_DIR / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
LOGS_DIR = R22_DIR / "logs"

for d in (RESULTS_DIR, CKPT_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REAL_DIR / "r15" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "scripts"))

import r15_codecs as r15
import task3_eval_mitbih as r02
from slc_codecs import _viterbi_lag_path

BLOCK_T = 4096
DP_C = 6.0
DP_J = 15.0

ALL_SEGS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
PRIORITY_SEGS = [8, 16, 32, 64, 128, 4096]
REMAINING_SEGS = [256, 512, 1024, 2048]

CAND_BIN = np.array([0, 1], dtype=np.int32)
CAND_ECG_EXP = np.concatenate([CAND_BIN, np.arange(140, 461, dtype=np.int32)])   # 323 cands
CAND_CHEST_EXP = np.concatenate([CAND_BIN, np.arange(20, 68, dtype=np.int32)])   # 50 cands

EXPECTED_ECG_SHA256 = "af67b88cb8c32660396ec4ae9723b42253362817c6cc08157e7363f5f638ba4f"
EXPECTED_CHEST_SHA256 = "4b24cd72a3279997d096f051e0e5fff34a2e6f4b0202baecbb68976237812628"


def assert_bit_exact(orig: np.ndarray, rec: np.ndarray, label: str):
    if rec.dtype != np.int16 or rec.shape != orig.shape or orig.tobytes() != rec.tobytes():
        raise AssertionError(f"Bit-exact decode FAILED for {label}")


def load_ecg_r21():
    """Load exact R21 41-record 1,312-block ECG workload in original order."""
    npz_path = REAL_DIR / "r21" / "data" / "blocks_int16.npz"
    npz = np.load(npz_path, allow_pickle=False)
    X = np.ascontiguousarray(npz["X"], dtype=np.int16)
    records = [str(r) for r in npz["record"]]
    rec_blk_idxs = [int(i) for i in npz["record_block_idx"]]
    start_samples = [int(i) for i in npz["start_sample"]]

    assert X.shape == (1312, 2, BLOCK_T)
    sha = hashlib.sha256(X.tobytes()).hexdigest()
    assert sha == EXPECTED_ECG_SHA256, f"ECG SHA mismatch: {sha} != {EXPECTED_ECG_SHA256}"

    items = []
    for idx in range(len(records)):
        items.append({
            "dataset": "ECG",
            "unit_id": records[idx],
            "block_global_idx": idx,
            "unit_block_idx": rec_blk_idxs[idx],
            "start_sample": start_samples[idx],
            "x": X[idx],
        })
    return items, sha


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
                assert x.shape == (3, BLOCK_T) and x.dtype == np.int16
                h.update(x.tobytes())
                items.append({
                    "dataset": "chest",
                    "unit_id": str(sid),
                    "block_global_idx": gidx,
                    "unit_block_idx": j,
                    "start_sample": BLOCK_T * j,
                    "x": x,
                })
                gidx += 1
    assert len(items) == 462
    sha = h.hexdigest()
    assert sha == EXPECTED_CHEST_SHA256, f"Chest SHA mismatch: {sha} != {EXPECTED_CHEST_SHA256}"
    return items, sha


def run_sideinfo_and_parity_audit(ecg_items, chest_items, log):
    """
    1. Verify side-info encoding/decoding (`encode_paths_u16_smart` / `decode_paths_u16_smart`)
       and `SLI2` header (`uint16 seg_len`) across ALL 10 intervals on synthetic extreme & real paths.
    2. Run strict parity_check: verify hierarchical aggregation from `seg_len=8` matches direct
       `r02._int_segment_costs(x, cand_exp, S)` with 0 differences across all 10 intervals.
    """
    log("--- Running Side-Information Audit & Hierarchical Cost Parity Check (All 10 Intervals) ---")
    synthetic_audit = {}
    for seg_len in ALL_SEGS:
        K = BLOCK_T // seg_len
        assert BLOCK_T % seg_len == 0 and 1 <= seg_len <= 65535
        cases = {
            "const_0": np.zeros((1, K), dtype=np.int32),
            "const_1": np.ones((1, K), dtype=np.int32),
            "const_460": np.full((1, K), 460, dtype=np.int32),
            "alt_0_1": np.array([[k % 2 for k in range(K)]], dtype=np.int32),
            "alt_0_460": np.array([[460 if (k % 2 == 1) else 0 for k in range(K)]], dtype=np.int32),
            "ramp_140": np.array([[140 + (k % 321) for k in range(K)]], dtype=np.int32),
        }
        case_res = {}
        for cname, path in cases.items():
            sb = r02.encode_paths_u16_smart(path, joint=False)
            dec = r02.decode_paths_u16_smart(sb, 1, K, joint=False)
            assert np.array_equal(path, dec), f"Side-info roundtrip FAILED seg_len={seg_len} case={cname}"
            case_res[cname] = {"bytes": len(sb), "mode": int(sb[0])}
        synthetic_audit[str(seg_len)] = {
            "seg_len": seg_len,
            "K": K,
            "fits_u16_header": True,
            "synthetic_cases": case_res,
        }

    # Parity check: hierarchical int64 aggregation from seg_len=8 vs direct _int_segment_costs(S)
    parity_checks = []
    sample_blocks = [
        ("ECG", ecg_items[0], CAND_ECG_EXP),
        ("ECG", ecg_items[500], CAND_ECG_EXP),
        ("ECG", ecg_items[1210], CAND_ECG_EXP),  # R21 top winning block rec 231 blk 26
        ("chest", chest_items[0], CAND_CHEST_EXP),
        ("chest", chest_items[200], CAND_CHEST_EXP),
        ("chest", chest_items[350], CAND_CHEST_EXP),
    ]
    for ds, item, cand_exp in sample_blocks:
        x = item["x"]
        costs_8 = r02._int_segment_costs(x, cand_exp, 8)
        costs_8_sum = costs_8.sum(axis=1)  # (512, M)
        for seg_len in ALL_SEGS:
            K = BLOCK_T // seg_len
            factor = seg_len // 8
            agg_exp_sum = np.ascontiguousarray(costs_8_sum.reshape(K, factor, -1).sum(axis=1))
            dir_exp_sum = r02._int_segment_costs(x, cand_exp, seg_len).sum(axis=1)
            assert np.array_equal(agg_exp_sum, dir_exp_sum), f"Parity FAILED {ds} blk={item['block_global_idx']} S={seg_len}"

            p_agg = _viterbi_lag_path(agg_exp_sum, cand_exp, DP_C, DP_J)
            p_dir = _viterbi_lag_path(dir_exp_sum, cand_exp, DP_C, DP_J)
            assert np.array_equal(p_agg, p_dir), f"Viterbi parity FAILED {ds} blk={item['block_global_idx']} S={seg_len}"

            p_bin_agg = _viterbi_lag_path(np.ascontiguousarray(agg_exp_sum[:, :2]), CAND_BIN, DP_C, DP_J)
            p_bin_dir = _viterbi_lag_path(np.ascontiguousarray(dir_exp_sum[:, :2]), CAND_BIN, DP_C, DP_J)
            assert np.array_equal(p_bin_agg, p_bin_dir)

            # Also verify full SLI2 encode + decode bit-exact at every seg_len
            C = x.shape[0]
            sb = r02.encode_paths_u16_smart(p_agg.reshape(1, K), joint=False)
            d_exp = r02._apply_int_lag_predictor(x, np.broadcast_to(p_agg.reshape(1, K), (C, K)).copy(), seg_len)
            blob = r15._pack_sli2_huff_block(d_exp, r02.INT_M_SHARED_VAR, seg_len, sb)
            magic, mid, eid, c_hdr, t_hdr, sl_hdr, slen_hdr = struct.unpack("<4sBBHIHI", blob[:18])
            assert magic == r02.MAGIC_INT and mid == r02.INT_M_SHARED_VAR and eid == r02.ENT_BITLEN_HUFF
            assert c_hdr == C and t_hdr == BLOCK_T and sl_hdr == seg_len and slen_hdr == len(sb)
            assert_bit_exact(x, r02.decode_int_block(blob), f"parity:{ds}:{item['block_global_idx']}:S{seg_len}")

        parity_checks.append({
            "dataset": ds,
            "unit_id": item["unit_id"],
            "block_global_idx": item["block_global_idx"],
            "intervals_checked": len(ALL_SEGS),
            "all_exact_match": True,
        })

    audit_obj = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "block_T": BLOCK_T,
        "dp_c": DP_C,
        "dp_j": DP_J,
        "all_intervals": ALL_SEGS,
        "header_format": "<4sBBHIHI (18B, seg_len is uint16)",
        "side_info_function": "r02.encode_paths_u16_smart(paths, joint=False)",
        "special_notes": [
            "All 10 intervals (8..4096) divide 4096 evenly (K = 512..1) and fit in uint16 seg_len.",
            "At seg_len=4096 (K=1), encode_paths_u16_smart bypasses `if K > 1:` and always uses Mode 0 (0x00 + zstd(uint16) = 12 B). Kept strictly unchanged per protocol.",
            "At seg_len=2048 (K=2), Modes 0/1/2/4 are evaluated; Mode 2 (1B mode + 2B init + 2B raw-huff u8 = 5 B when |dt|<=127) wins for binary paths.",
            "At seg_len=8 (K=512), len(h_sym) <= 513 fits comfortably in uint16 (<H) of Mode 4; all 10 intervals pass 100% synthetic & real round-trip decoding.",
        ],
        "synthetic_interval_audit": synthetic_audit,
        "hierarchical_cost_parity_checks": parity_checks,
        "status": "PASS",
    }
    audit_path = RESULTS_DIR / "r22_sideinfo_audit.json"
    audit_path.write_text(json.dumps(audit_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[AUDIT] Side-info audit & 60-point parity check PASSED -> {audit_path}")
    return audit_obj


def evaluate_block_intervals(item: dict, cand_exp: np.ndarray, seg_lens: list):
    """
    Evaluate one block across `seg_lens` for BOTH local 2-order (`bin`) and expanded (`exp`),
    Shared Huffman only, pre-fallback and post-fallback billed separately, 100% bit-exact decoded.
    """
    x = item["x"]
    C, T = x.shape

    # 1. Shared d1 / d2 residuals & fallback blobs (length invariant to seg_len)
    d1 = r02._encode_delta1_i16(x)
    d2 = r02._encode_delta2_i16(x)
    res_d1 = r02.encode_int_residuals(d1, r02.ENT_BITLEN_HUFF)
    res_d2 = r02.encode_int_residuals(d2, r02.ENT_BITLEN_HUFF)
    len_d1 = 18 + len(res_d1)
    len_d2 = 18 + len(res_d2)

    # 2. Exact fine-grid cost scan at min(seg_lens) (or 8 if 8 in seg_lens)
    base_seg = min(seg_lens)
    costs_base = r02._int_segment_costs(x, cand_exp, base_seg)
    costs_base_sum = costs_base.sum(axis=1)  # (T // base_seg, M)

    rows = []
    n_decodes = 0
    for seg_len in seg_lens:
        K = T // seg_len
        factor = seg_len // base_seg
        if factor == 1:
            costs_exp_sum = costs_base_sum
        else:
            costs_exp_sum = np.ascontiguousarray(costs_base_sum.reshape(K, factor, -1).sum(axis=1))
        costs_bin_sum = np.ascontiguousarray(costs_exp_sum[:, :2])

        sh_bin = _viterbi_lag_path(costs_bin_sum, CAND_BIN, DP_C, DP_J)
        sh_exp = _viterbi_lag_path(costs_exp_sum, cand_exp, DP_C, DP_J)

        same_path = bool(np.array_equal(sh_bin, sh_exp))

        # Fallback blobs packed with this seg_len in header (matches R21 Stage 2 exactly)
        hdr_d1 = struct.pack("<4sBBHIHI", r02.MAGIC_INT, r02.INT_M_DELTA1, r02.ENT_BITLEN_HUFF, C, T, seg_len, 0)
        hdr_d2 = struct.pack("<4sBBHIHI", r02.MAGIC_INT, r02.INT_M_DELTA2, r02.ENT_BITLEN_HUFF, C, T, seg_len, 0)
        blob_d1 = hdr_d1 + res_d1
        blob_d2 = hdr_d2 + res_d2

        # Encode binary path + residuals
        side_bin = r02.encode_paths_u16_smart(sh_bin.reshape(1, K), joint=False)
        d_bin = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_bin.reshape(1, K), (C, K)).copy(), seg_len)
        res_bin = r02.encode_int_residuals(d_bin, r02.ENT_BITLEN_HUFF)
        hdr_bin = struct.pack("<4sBBHIHI", r02.MAGIC_INT, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, C, T, seg_len, len(side_bin))
        blob_bin_pre = hdr_bin + side_bin + res_bin
        blob_bin_post = r15._select_with_fb(blob_bin_pre, blob_d1, blob_d2)
        bin_fb = int(blob_bin_post[0] - 0xE0)

        # Bit-exact decode verification (both pre and post)
        assert_bit_exact(x, r02.decode_int_block(blob_bin_pre), f"{item['dataset']}:{item['unit_id']}:{item['unit_block_idx']}:S{seg_len}:bin_pre")
        assert_bit_exact(x, r02.decode_int_block(blob_bin_post), f"{item['dataset']}:{item['unit_id']}:{item['unit_block_idx']}:S{seg_len}:bin_post")
        n_decodes += 2

        if same_path:
            side_exp = side_bin
            res_exp = res_bin
            blob_exp_pre = blob_bin_pre
            blob_exp_post = blob_bin_post
            exp_fb = bin_fb
            # Still verify exp pre/post identically (same bytes)
            assert_bit_exact(x, r02.decode_int_block(blob_exp_pre), f"{item['dataset']}:{item['unit_id']}:{item['unit_block_idx']}:S{seg_len}:exp_pre")
            assert_bit_exact(x, r02.decode_int_block(blob_exp_post), f"{item['dataset']}:{item['unit_id']}:{item['unit_block_idx']}:S{seg_len}:exp_post")
            n_decodes += 2
        else:
            side_exp = r02.encode_paths_u16_smart(sh_exp.reshape(1, K), joint=False)
            d_exp = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_exp.reshape(1, K), (C, K)).copy(), seg_len)
            res_exp = r02.encode_int_residuals(d_exp, r02.ENT_BITLEN_HUFF)
            hdr_exp = struct.pack("<4sBBHIHI", r02.MAGIC_INT, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, C, T, seg_len, len(side_exp))
            blob_exp_pre = hdr_exp + side_exp + res_exp
            blob_exp_post = r15._select_with_fb(blob_exp_pre, blob_d1, blob_d2)
            exp_fb = int(blob_exp_post[0] - 0xE0)

            assert_bit_exact(x, r02.decode_int_block(blob_exp_pre), f"{item['dataset']}:{item['unit_id']}:{item['unit_block_idx']}:S{seg_len}:exp_pre")
            assert_bit_exact(x, r02.decode_int_block(blob_exp_post), f"{item['dataset']}:{item['unit_id']}:{item['unit_block_idx']}:S{seg_len}:exp_post")
            n_decodes += 2

        # Post-fallback component breakdown
        bin_post_side = len(side_bin) if bin_fb == 0 else 0
        bin_post_res = len(res_bin) if bin_fb == 0 else (len(res_d1) if bin_fb == 1 else len(res_d2))
        assert len(blob_bin_post) == 19 + bin_post_side + bin_post_res

        exp_post_side = len(side_exp) if exp_fb == 0 else 0
        exp_post_res = len(res_exp) if exp_fb == 0 else (len(res_d1) if exp_fb == 1 else len(res_d2))
        assert len(blob_exp_post) == 19 + exp_post_side + exp_post_res

        long_lags = sh_exp[sh_exp > 1]
        n_long = int(len(long_lags))
        top_lag = int(Counter(long_lags.tolist()).most_common(1)[0][0]) if n_long > 0 else -1

        rows.append({
            "dataset": item["dataset"],
            "unit_id": item["unit_id"],
            "block_global_idx": item["block_global_idx"],
            "unit_block_idx": item["unit_block_idx"],
            "start_sample": item["start_sample"],
            "C": C,
            "T": T,
            "raw_bytes": int(x.nbytes),
            "seg_len": seg_len,
            "K": K,
            "huff_d1_bytes": len_d1,
            "huff_d2_bytes": len_d2,
            "huff_d1_res_bytes": len(res_d1),
            "huff_d2_res_bytes": len(res_d2),
            "bin_pre_total_bytes": len(blob_bin_pre),
            "bin_pre_header_bytes": 18,
            "bin_pre_side_bytes": len(side_bin),
            "bin_pre_res_bytes": len(res_bin),
            "bin_side_mode": int(side_bin[0]),
            "bin_post_total_bytes": len(blob_bin_post),
            "bin_post_header_sel_bytes": 19,
            "bin_post_side_bytes": bin_post_side,
            "bin_post_res_bytes": bin_post_res,
            "bin_fb_code": bin_fb,
            "bin_n_switches": int((sh_bin[1:] != sh_bin[:-1]).sum()) if K > 1 else 0,
            "bin_n_seg_d2": int((sh_bin == 0).sum()),
            "bin_n_seg_d1": int((sh_bin == 1).sum()),
            "exp_pre_total_bytes": len(blob_exp_pre),
            "exp_pre_header_bytes": 18,
            "exp_pre_side_bytes": len(side_exp),
            "exp_pre_res_bytes": len(res_exp),
            "exp_side_mode": int(side_exp[0]),
            "exp_post_total_bytes": len(blob_exp_post),
            "exp_post_header_sel_bytes": 19,
            "exp_post_side_bytes": exp_post_side,
            "exp_post_res_bytes": exp_post_res,
            "exp_fb_code": exp_fb,
            "exp_n_switches": int((sh_exp[1:] != sh_exp[:-1]).sum()) if K > 1 else 0,
            "exp_n_seg_d2": int((sh_exp == 0).sum()),
            "exp_n_seg_d1": int((sh_exp == 1).sum()),
            "exp_n_seg_long": n_long,
            "exp_top_long_lag": top_lag,
            "same_path_bin_exp": int(same_path),
            "diff_pre_bin_minus_exp": len(blob_bin_pre) - len(blob_exp_pre),
            "diff_post_bin_minus_exp": len(blob_bin_post) - len(blob_exp_post),
            "bit_exact_ok": 1,
        })
    return rows, n_decodes


def run_dataset_phase(dataset_name: str, items: list, cand_exp: np.ndarray, phase_name: str, seg_lens: list, log):
    """Run one phase (priority or remaining) with per-unit atomic JSON checkpoints."""
    units_order = []
    by_unit = {}
    for it in items:
        uid = it["unit_id"]
        if uid not in by_unit:
            units_order.append(uid)
            by_unit[uid] = []
        by_unit[uid].append(it)

    all_rows = []
    total_decodes = 0
    t0 = time.perf_counter()
    for ui, uid in enumerate(units_order, 1):
        ckpt_path = CKPT_DIR / f"{dataset_name.lower()}_{phase_name}_unit_{uid}.json"
        if ckpt_path.exists():
            data = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if data.get("seg_lens") == seg_lens and len(data.get("rows", [])) == len(by_unit[uid]) * len(seg_lens):
                all_rows.extend(data["rows"])
                total_decodes += int(data.get("n_decodes", 0))
                continue

        unit_rows = []
        unit_decodes = 0
        for it in by_unit[uid]:
            r, nd = evaluate_block_intervals(it, cand_exp, seg_lens)
            unit_rows.extend(r)
            unit_decodes += nd

        tmp_path = ckpt_path.with_suffix(".json.tmp")
        payload = {
            "dataset": dataset_name,
            "phase": phase_name,
            "unit_id": uid,
            "seg_lens": seg_lens,
            "n_blocks": len(by_unit[uid]),
            "n_decodes": unit_decodes,
            "rows": unit_rows,
        }
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        tmp_path.replace(ckpt_path)

        all_rows.extend(unit_rows)
        total_decodes += unit_decodes
        if ui % 5 == 0 or ui == len(units_order):
            el = time.perf_counter() - t0
            log(f"  [{dataset_name}][{phase_name}] {ui}/{len(units_order)} units done (unit={uid}, {el:.1f}s, decodes={total_decodes})")

    return all_rows, total_decodes


def verify_against_prior_bills(ecg_rows: list, chest_rows: list, log):
    """Strictly verify seg_len=32 (and ECG seg_len=4096) against R21 and R15 existing bills."""
    # 1. Verify R21 ECG at seg_len=32 and seg_len=4096
    r21_ref = {}
    with (REAL_DIR / "r21" / "results" / "r21_primary_per_block.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r21_ref[int(r["block_global_idx"])] = r

    ecg_32 = [r for r in ecg_rows if r["seg_len"] == 32]
    ecg_4096 = [r for r in ecg_rows if r["seg_len"] == 4096]
    assert len(ecg_32) == 1312, f"Expected 1312 ECG S=32 rows, got {len(ecg_32)}"
    assert len(ecg_4096) == 1312, f"Expected 1312 ECG S=4096 rows, got {len(ecg_4096)}"

    for r in ecg_32:
        ref = r21_ref[r["block_global_idx"]]
        assert r["unit_id"] == ref["record"]
        assert r["bin_pre_total_bytes"] == int(ref["huff_bin_32_pre_bytes"])
        assert r["bin_post_total_bytes"] == int(ref["huff_bin_32_post_bytes"])
        assert r["exp_pre_total_bytes"] == int(ref["huff_exp_32_pre_bytes"])
        assert r["exp_post_total_bytes"] == int(ref["huff_exp_32_post_bytes"])
        assert r["bin_pre_side_bytes"] == int(ref["side_bin_32_bytes"])
        assert r["exp_pre_side_bytes"] == int(ref["side_exp_32_bytes"])
        assert r["bin_fb_code"] == int(ref["fb_huff_bin_32"])
        assert r["exp_fb_code"] == int(ref["fb_huff_exp_32"])
        assert r["exp_n_seg_long"] == int(ref["n_seg_long_r02"])
        assert r["same_path_bin_exp"] == int(ref["same_path_bin_exp_r02"])

    for r in ecg_4096:
        ref = r21_ref[r["block_global_idx"]]
        assert r["bin_pre_total_bytes"] == int(ref["huff_bin_4096_pre_bytes"])
        assert r["bin_post_total_bytes"] == int(ref["huff_bin_4096_post_bytes"])
        assert r["exp_pre_total_bytes"] == int(ref["huff_exp_4096_pre_bytes"])
        assert r["exp_post_total_bytes"] == int(ref["huff_exp_4096_post_bytes"])
        assert r["bin_fb_code"] == int(ref["fb_huff_bin_4096"])
        assert r["exp_fb_code"] == int(ref["fb_huff_exp_4096"])

    log(
        f"[BILL CHECK ECG] 1,312/1,312 blocks EXACT MATCH with R21 at S=32 "
        f"(bin_pre={sum(r['bin_pre_total_bytes'] for r in ecg_32):,}, bin_post={sum(r['bin_post_total_bytes'] for r in ecg_32):,}, "
        f"exp_pre={sum(r['exp_pre_total_bytes'] for r in ecg_32):,}, exp_post={sum(r['exp_post_total_bytes'] for r in ecg_32):,}) "
        f"AND at S=4096 (bin_post={sum(r['bin_post_total_bytes'] for r in ecg_4096):,}, exp_post={sum(r['exp_post_total_bytes'] for r in ecg_4096):,})!"
    )

    # 2. Verify R15 Chest at seg_len=32
    r15_ref = {}
    with (REAL_DIR / "r15" / "results" / "per_block_billing.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "chest":
                r15_ref[(str(int(r["subject"])), int(r["block"]))] = r

    chest_32 = [r for r in chest_rows if r["seg_len"] == 32]
    assert len(chest_32) == 462, f"Expected 462 chest S=32 rows, got {len(chest_32)}"
    for r in chest_32:
        ref = r15_ref[(r["unit_id"], r["unit_block_idx"])]
        assert r["bin_post_total_bytes"] == int(ref["huff_bin_bytes"])
        assert r["exp_post_total_bytes"] == int(ref["huff_exp_bytes"])
        assert r["bin_pre_side_bytes"] == int(ref["side_bin_bytes"])
        assert r["exp_pre_side_bytes"] == int(ref["side_exp_bytes"])
        assert r["bin_fb_code"] == int(ref["huff_bin_fb"])
        assert r["exp_fb_code"] == int(ref["huff_exp_fb"])
        assert r["exp_n_seg_long"] == int(ref["n_seg_long_exp"])
        assert r["same_path_bin_exp"] == int(ref["same_path_bin_exp"])

    log(
        f"[BILL CHECK CHEST] 462/462 blocks EXACT MATCH with R15 at S=32 "
        f"(bin_post={sum(r['bin_post_total_bytes'] for r in chest_32):,}, "
        f"exp_post={sum(r['exp_post_total_bytes'] for r in chest_32):,})!"
    )


def write_per_block_csv(path: Path, rows: list):
    rows_sorted = sorted(rows, key=lambda r: (r["block_global_idx"], r["seg_len"]))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_sorted[0].keys()))
        w.writeheader()
        w.writerows(rows_sorted)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["priority", "remaining", "all"], default="all")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    log_lines = []

    def log(msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log(f"=== R22 Stage 1: 10-Interval Shared Huffman Sensitivity Sweep (phase={args.phase}) ===")
    log(
        f"Env: Python={platform.python_version()}, NumPy={np.__version__}, "
        f"Numba={numba.__version__} (threads={numba.get_num_threads()})"
    )

    ecg_items, ecg_sha = load_ecg_r21()
    chest_items, chest_sha = load_chest_r15()
    log(f"[DATA] ECG: {len(ecg_items)} blocks (41 records), sha256={ecg_sha[:16]}...")
    log(f"[DATA] Chest: {len(chest_items)} blocks (15 subjects), sha256={chest_sha[:16]}...")

    # Warmup & side-info/parity audit
    run_sideinfo_and_parity_audit(ecg_items, chest_items, log)

    phases = []
    if args.phase in ("priority", "all"):
        phases.append(("priority", PRIORITY_SEGS))
    if args.phase in ("remaining", "all"):
        phases.append(("remaining", REMAINING_SEGS))

    ecg_rows = []
    chest_rows = []
    total_decodes = 0

    for pname, slist in phases:
        log(f"\n--- Phase '{pname}': intervals = {slist} ---")
        r_ecg, d_ecg = run_dataset_phase("ECG", ecg_items, CAND_ECG_EXP, pname, slist, log)
        r_ch, d_ch = run_dataset_phase("chest", chest_items, CAND_CHEST_EXP, pname, slist, log)
        ecg_rows.extend(r_ecg)
        chest_rows.extend(r_ch)
        total_decodes += d_ecg + d_ch

    # If priority ran (or all), verify S=32 & ECG S=4096 against prior bills
    if args.phase in ("priority", "all"):
        verify_against_prior_bills(ecg_rows, chest_rows, log)

    # Save per-block CSVs
    if args.phase == "all":
        assert len(ecg_rows) == 1312 * 10
        assert len(chest_rows) == 462 * 10
        ecg_csv = RESULTS_DIR / "r22_ecg_per_block_all10.csv"
        chest_csv = RESULTS_DIR / "r22_chest_per_block_all10.csv"
        write_per_block_csv(ecg_csv, ecg_rows)
        write_per_block_csv(chest_csv, chest_rows)
        log(f"[CSV] Wrote {ecg_csv} ({len(ecg_rows)} rows) and {chest_csv} ({len(chest_rows)} rows)")
    else:
        ecg_csv = RESULTS_DIR / f"r22_ecg_per_block_{args.phase}.csv"
        chest_csv = RESULTS_DIR / f"r22_chest_per_block_{args.phase}.csv"
        write_per_block_csv(ecg_csv, ecg_rows)
        write_per_block_csv(chest_csv, chest_rows)
        log(f"[CSV] Wrote partial phase CSVs: {ecg_csv} ({len(ecg_rows)} rows), {chest_csv} ({len(chest_rows)} rows)")

    log(f"[DONE] R22 Stage 1 finished in {time.perf_counter()-t0_all:.1f}s | total bit-exact decodes={total_decodes:,}")
    (LOGS_DIR / "run_r22_sweep.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

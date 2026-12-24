"""
R26 Stage 1 & 2: Post-Hoc Exhaustive Single-Decision (S=4096) Encoding, Serialization & Bit-Exact Decoding.

Strictly writes ONLY inside real/r26/ (relative paths, offline-package compatible).
Local single-threaded CPU only. Zero downloads, zero installs, zero external requests.

Phases:
  --phase paper558 : Stage 0 codec audit + Priority Paper 558 blocks:
                     - ECG-3 original test records (200, 203, 205; 96 blocks x 323 cands = 31,008)
                     - Chest UCI 287 (15 participants; 462 blocks x 50 cands = 23,100)
                     Verifies 100% block-by-block alignment with audit/factorial.csv (416,783 / 3,802,841).
  --phase ecg41    : Extended 41 held-out MIT-BIH ECG records (1,312 blocks x 323 cands = 423,776).
                     Verifies 100% block-by-block alignment with R22 S=4096 (5,701,940).
  --phase all      : Runs both paper558 and ecg41.

Usage (from repo or offline-package root):
  python -X utf8 real/r26/scripts/run_r26_exhaustive.py --phase paper558
  python -X utf8 real/r26/scripts/run_r26_exhaustive.py --phase ecg41
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numba
numba.set_num_threads(1)
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R26_DIR = SCRIPT_DIR.parent
REAL_DIR = R26_DIR.parent
ROOT_DIR = REAL_DIR.parent
RESULTS_DIR = R26_DIR / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
LOGS_DIR = R26_DIR / "logs"

for d in (RESULTS_DIR, CKPT_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

for p in (
    str(SCRIPT_DIR),
    str(REAL_DIR / "r02" / "scripts"),
    str(REAL_DIR / "scripts"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import task3_eval_mitbih as r02
from task3_download_mitbih import sha256_file, verify_wfdb_record
from slc_codecs import _viterbi_lag_path
import r26_single_codec as rc26

BLOCK_T = 4096
DP_C = 6.0
DP_J = 15.0

EXPECTED_CHEST_SHA256 = "4b24cd72a3279997d096f051e0e5fff34a2e6f4b0202baecbb68976237812628"
EXPECTED_ECG41_SHA256 = "af67b88cb8c32660396ec4ae9723b42253362817c6cc08157e7363f5f638ba4f"
ORIG_ECG3_RECORDS = ["200", "203", "205"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------
# Data Loaders (Strictly Read-Only, Exact Paper/R22/R02 Order)
# ---------------------------------------------------------------------------

def load_ecg3_orig():
    """Load exact 3 original MIT-BIH ECG test records (200, 203, 205), 32 blocks each = 96 blocks."""
    mitdb_dir = REAL_DIR / "r02" / "data" / "mitdb"
    sha_map = {}
    with (mitdb_dir / "SHA256SUMS.txt").open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                sha_map[parts[1]] = parts[0]

    file_checks = {}
    items = []
    h = hashlib.sha256()
    gidx = 0
    for rec in ORIG_ECG3_RECORDS:
        for ext in (".hea", ".dat"):
            fname = f"{rec}{ext}"
            fpath = mitdb_dir / fname
            actual_sha = sha256_file(str(fpath))
            expected_sha = sha_map[fname]
            assert actual_sha == expected_sha, f"Official SHA256 mismatch for {fname}: {actual_sha} != {expected_sha}"
            file_checks[fname] = actual_sha

        _, sig = verify_wfdb_record(str(mitdb_dir / f"{rec}.hea"), str(mitdb_dir / f"{rec}.dat"))
        T_tot = sig.shape[1]
        n_blocks = 32
        stride = (T_tot - BLOCK_T) // (n_blocks - 1)
        assert stride >= BLOCK_T
        for bi in range(n_blocks):
            st = bi * stride
            x = np.ascontiguousarray(sig[:, st : st + BLOCK_T], dtype=np.int16)
            assert x.shape == (2, BLOCK_T) and x.dtype == np.int16
            raw_b = x.tobytes()
            h.update(raw_b)
            items.append({
                "dataset": "ECG3_orig",
                "dataset_kind": "ecg",
                "cand_exp": rc26.CAND_ECG_EXP,
                "lag_min": rc26.ECG_LAG_MIN,
                "lag_max": rc26.ECG_LAG_MAX,
                "unit_id": rec,
                "block_global_idx": gidx,
                "unit_block_idx": bi,
                "start_sample": st,
                "x": x,
                "raw_sha256": sha256_bytes(raw_b),
            })
            gidx += 1
    assert len(items) == 96
    return items, h.hexdigest(), file_checks


def load_chest_uci287():
    """Load exact 15-participant 462-block UCI 287 chest workload."""
    uci_zip = REAL_DIR / "r08" / "data" / "uci_287_raw.zip"
    zip_sha = sha256_file(str(uci_zip))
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
                raw_b = x.tobytes()
                h.update(raw_b)
                items.append({
                    "dataset": "chest",
                    "dataset_kind": "chest",
                    "cand_exp": rc26.CAND_CHEST_EXP,
                    "lag_min": rc26.CHEST_LAG_MIN,
                    "lag_max": rc26.CHEST_LAG_MAX,
                    "unit_id": str(sid),
                    "block_global_idx": gidx,
                    "unit_block_idx": j,
                    "start_sample": BLOCK_T * j,
                    "x": x,
                    "raw_sha256": sha256_bytes(raw_b),
                })
                gidx += 1
    assert len(items) == 462
    sha = h.hexdigest()
    assert sha == EXPECTED_CHEST_SHA256, f"Chest SHA mismatch: {sha} != {EXPECTED_CHEST_SHA256}"
    return items, sha, {"uci_287_raw.zip": zip_sha}


def load_ecg41_holdout():
    """Load exact 41-record 1,312-block held-out MIT-BIH ECG workload."""
    npz_path = REAL_DIR / "r21" / "data" / "blocks_int16.npz"
    npz_sha = sha256_file(str(npz_path))
    npz = np.load(npz_path, allow_pickle=False)
    X = np.ascontiguousarray(npz["X"], dtype=np.int16)
    records = [str(r) for r in npz["record"]]
    rec_blk_idxs = [int(i) for i in npz["record_block_idx"]]
    start_samples = [int(i) for i in npz["start_sample"]]

    assert X.shape == (1312, 2, BLOCK_T)
    sha = hashlib.sha256(X.tobytes()).hexdigest()
    assert sha == EXPECTED_ECG41_SHA256, f"ECG-41 SHA mismatch: {sha} != {EXPECTED_ECG41_SHA256}"

    items = []
    for idx in range(len(records)):
        x = np.ascontiguousarray(X[idx], dtype=np.int16)
        items.append({
            "dataset": "ECG41_holdout",
            "dataset_kind": "ecg",
            "cand_exp": rc26.CAND_ECG_EXP,
            "lag_min": rc26.ECG_LAG_MIN,
            "lag_max": rc26.ECG_LAG_MAX,
            "unit_id": records[idx],
            "block_global_idx": idx,
            "unit_block_idx": rec_blk_idxs[idx],
            "start_sample": start_samples[idx],
            "x": x,
            "raw_sha256": sha256_bytes(x.tobytes()),
        })
    return items, sha, {"blocks_int16.npz": npz_sha}


# ---------------------------------------------------------------------------
# Reference Alignment Loaders (Read-Only)
# ---------------------------------------------------------------------------

def load_factorial_gold():
    """Load audit/factorial.csv (fallback expected/factorial.csv) for S=4096 alignment."""
    for cand_path in (ROOT_DIR / "audit" / "factorial.csv", ROOT_DIR / "expected" / "factorial.csv"):
        if cand_path.exists():
            gold = {}
            with cand_path.open("r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if int(r["interval"]) == 4096:
                        ds = "ECG3_orig" if r["dataset"] == "ECG" else "chest"
                        gold[(ds, str(r["subject"]), int(r["block"]))] = (int(r["binary"]), int(r["expanded"]))
            return gold, str(cand_path.relative_to(ROOT_DIR))
    return {}, None


def load_r22_ecg41_gold():
    """Load real/r22/results/r22_ecg_per_block_all10.csv for S=4096 ECG-41 alignment."""
    p = REAL_DIR / "r22" / "results" / "r22_ecg_per_block_all10.csv"
    if not p.exists():
        return {}, None
    gold = {}
    with p.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["seg_len"]) == 4096:
                gold[(str(r["unit_id"]), int(r["unit_block_idx"]))] = (
                    int(r["bin_post_total_bytes"]),
                    int(r["exp_post_total_bytes"]),
                )
    return gold, str(p.relative_to(ROOT_DIR))


# ---------------------------------------------------------------------------
# Stage 0: Codec, Unavailable-History Semantics & Error-Rejection Audit
# ---------------------------------------------------------------------------

def run_stage0_codec_audit(ecg3_sample: np.ndarray, chest_sample: np.ndarray, log):
    log("--- Stage 0: Codec, Unavailable-History Semantics & Compact Selector Boundary Audit ---")
    audit = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "numba_threads": int(numba.get_num_threads()),
        "single_thread_env": {
            k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
        },
    }

    # 1. Unavailable-history semantics exact check (L=0, L=1, L in {20, 67, 140, 460})
    sem_checks = {}
    for name, x, test_lags in (
        ("chest", chest_sample, [0, 1, 20, 67]),
        ("ecg", ecg3_sample, [0, 1, 140, 460]),
    ):
        C, T = x.shape
        d1_ref = r02._encode_delta1_i16(x)
        d2_ref = r02._encode_delta2_i16(x)
        for L in test_lags:
            d_lag = r02._apply_int_lag_predictor(x, np.full((C, 1), L, dtype=np.int32), T)
            if L == 0:
                assert np.array_equal(d_lag, d2_ref), f"{name} L=0 != delta2"
            elif L == 1:
                assert np.array_equal(d_lag, d1_ref), f"{name} L=1 != delta1"
            else:
                # Explicit manual reference for unavailable history at block start
                d_man = np.empty_like(x)
                for c in range(C):
                    d_man[c, 0] = x[c, 0]
                    for t in range(1, L):
                        d_man[c, t] = np.int16(np.int32(x[c, t]) - np.int32(x[c, t - 1]))
                    for t in range(L, T):
                        d_man[c, t] = np.int16(np.int32(x[c, t]) - np.int32(x[c, t - L]))
                assert np.array_equal(d_lag, d_man), f"{name} L={L} unavailable-history mismatch"
            sem_checks[f"{name}_L{L}"] = "exact_match"
    audit["unavailable_history_semantics"] = sem_checks

    # 2. Byte-for-byte parity of local & original blobs with r02.encode_int_block
    parity_checks = {}
    for name, x in (("chest", chest_sample), ("ecg", ecg3_sample)):
        C, T = x.shape
        res_d1 = rc26.encode_single_lag_residuals(x, 1)
        res_d2 = rc26.encode_single_lag_residuals(x, 0)
        b_d1 = rc26.pack_local_d1_blob(C, T, res_d1)
        b_d2 = rc26.pack_local_d2_blob(C, T, res_d2)
        ref_d1 = bytes([rc26.SEL_LOCAL_D1]) + r02.encode_int_block(x, r02.INT_M_DELTA1, r02.ENT_BITLEN_HUFF)[0]
        ref_d2 = bytes([rc26.SEL_LOCAL_D2]) + r02.encode_int_block(x, r02.INT_M_DELTA2, r02.ENT_BITLEN_HUFF)[0]
        assert b_d1 == ref_d1, f"{name} local d1 blob parity mismatch"
        assert b_d2 == ref_d2, f"{name} local d2 blob parity mismatch"
        assert rc26.verify_bit_exact(x, rc26.decode_int_block_r26(b_d1))
        assert rc26.verify_bit_exact(x, rc26.decode_int_block_r26(b_d2))
        parity_checks[name] = {
            "d1_len": len(b_d1),
            "d2_len": len(b_d2),
            "r02_byte_identical": True,
        }
    audit["r02_local_blob_parity"] = parity_checks

    # 3. Exhaustive compact selector check: all 48 Chest lags + all 321 ECG lags
    chest_lens = set()
    for L in rc26.CAND_CHEST_LONG:
        res_b = rc26.encode_single_lag_residuals(chest_sample, int(L))
        cb = rc26.pack_compact_long_blob("chest", int(L), chest_sample.shape[0], BLOCK_T, res_b)
        assert len(cb) == 19 + len(res_b)
        assert rc26.SEL_CHEST_COMPACT_MIN <= cb[0] <= rc26.SEL_CHEST_COMPACT_MAX
        dec = rc26.decode_int_block_r26(cb)
        assert rc26.verify_bit_exact(chest_sample, dec)
        chest_lens.add(len(cb) - len(res_b))
    assert chest_lens == {19}

    ecg_lens = set()
    ecg_sels = set()
    for L in rc26.CAND_ECG_LONG:
        res_b = rc26.encode_single_lag_residuals(ecg3_sample, int(L))
        cb = rc26.pack_compact_long_blob("ecg", int(L), ecg3_sample.shape[0], BLOCK_T, res_b)
        assert len(cb) == 20 + len(res_b)
        assert cb[0] in (rc26.SEL_ECG_COMPACT_LO, rc26.SEL_ECG_COMPACT_HI)
        dec = rc26.decode_int_block_r26(cb)
        assert rc26.verify_bit_exact(ecg3_sample, dec)
        ecg_lens.add(len(cb) - len(res_b))
        ecg_sels.add(cb[0])
    assert ecg_lens == {20} and ecg_sels == {rc26.SEL_ECG_COMPACT_LO, rc26.SEL_ECG_COMPACT_HI}

    # 4. Negative / invalid-stream rejection tests
    res_ok = rc26.encode_single_lag_residuals(ecg3_sample, 460)
    valid_ecg_hi = rc26.pack_compact_long_blob("ecg", 460, 2, BLOCK_T, res_ok)
    # idx = 321 (0xF1 with side byte 65 -> out of range 0..320)
    bad_idx = bytearray(valid_ecg_hi)
    bad_idx[19] = 65
    rejected_oob = False
    try:
        rc26.decode_int_block_r26(bytes(bad_idx))
    except ValueError:
        rejected_oob = True
    assert rejected_oob, "Out-of-range ECG compact index 321 was NOT rejected!"

    # Unused selector 0x30
    bad_sel = bytearray(valid_ecg_hi)
    bad_sel[0] = 0x30
    rejected_sel = False
    try:
        rc26.decode_int_block_r26(bytes(bad_sel))
    except ValueError:
        rejected_sel = True
    assert rejected_sel, "Unused selector 0x30 was NOT rejected!"

    # Check K=1 side_old byte lengths across all 323 ECG and 50 Chest lags
    side_old_lens_chest = sorted({len(rc26.encode_orig_single_side(int(L))) for L in rc26.CAND_CHEST_EXP})
    side_old_lens_ecg = sorted({len(rc26.encode_orig_single_side(int(L))) for L in rc26.CAND_ECG_EXP})

    audit["compact_selector_checks"] = {
        "chest_48_all_passed": True,
        "chest_framing_bytes": 19,
        "chest_extra_bytes_vs_local": 0,
        "ecg_321_all_passed": True,
        "ecg_framing_bytes": 20,
        "ecg_extra_bytes_vs_local": 1,
        "rejected_oob_ecg_idx_321": rejected_oob,
        "rejected_unused_sel_0x30": rejected_sel,
        "orig_k1_side_old_len_chest": side_old_lens_chest,
        "orig_k1_side_old_len_ecg": side_old_lens_ecg,
    }
    audit["stage0_all_passed"] = True

    out_path = RESULTS_DIR / "r26_codec_audit.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    log(
        f"Stage 0 PASSED: unavailable-history verified, 48 Chest compact (+0B) & 321 ECG compact (+1B) "
        f"all bit-exact, orig K=1 side_old={side_old_lens_ecg}B, OOB & unused selectors rejected."
    )
    return audit


# ---------------------------------------------------------------------------
# Per-Block Exhaustive Single-Decision Evaluator
# ---------------------------------------------------------------------------

PER_BLOCK_FIELDS = [
    "dataset",
    "dataset_kind",
    "unit_id",
    "block_global_idx",
    "unit_block_idx",
    "start_sample",
    "C",
    "T",
    "n_candidates_exp",
    "n_candidates_long",
    "raw_sha256",
    # Local baseline (identical across bin & exp, and across orig & compact)
    "local_d1_res_bytes",
    "local_d2_res_bytes",
    "local_d1_total_bytes",
    "local_d2_total_bytes",
    "local_best_lag",
    "local_best_sel",
    "local_best_res_bytes",
    "local_best_total_bytes",
    # Original width proxy (S=4096)
    "width_best_lag_bin",
    "width_best_cost_bin",
    "width_best_lag_exp",
    "width_best_cost_exp",
    "width_exp_chose_long",
    "width_best_long_lag",
    "width_best_long_cost",
    "width_exp_res_bytes",
    "width_exp_side_old_bytes",
    "width_exp_orig_pre_fb_bytes",
    "width_exp_compact_pre_fb_bytes",
    # Raw exact exhaustive best long lag (over all L >= 2 in candidate table)
    "exact_best_long_lag",
    "exact_best_long_res_bytes",
    "exact_best_long_side_old_bytes",
    "exact_best_long_orig_total_bytes",
    "exact_best_long_compact_total_bytes",
    "exact_best_long_delta_res_vs_local",
    "exact_best_long_delta_orig_vs_local",
    "exact_best_long_delta_compact_vs_local",
    "exact_best_long_width_cost",
    "n_long_cands_beating_local_res",
    "n_long_cands_tying_local_res",
    # Method 1: Original width objective + Original format (with d1/d2 fallback, ties keep local)
    "m1_lag",
    "m1_sel",
    "m1_total_bytes",
    "m1_gain_vs_local",
    "m1_long_won",
    "m1_tied_local",
    "m1_r02_fb_bytes",
    "m1_sha256",
    # Method 2: Exact minimum + Original format (with d1/d2 fallback, ties keep local)
    "m2_lag",
    "m2_sel",
    "m2_total_bytes",
    "m2_gain_vs_local",
    "m2_long_won",
    "m2_tied_local",
    "m2_sha256",
    # Method 3: Original width objective + Compact fixed candidate index (with d1/d2 fallback, ties keep local)
    "m3_lag",
    "m3_sel",
    "m3_total_bytes",
    "m3_gain_vs_local",
    "m3_long_won",
    "m3_tied_local",
    "m3_sha256",
    # Method 4: Exact minimum + Compact fixed candidate index (with d1/d2 fallback, ties keep local)
    "m4_lag",
    "m4_sel",
    "m4_total_bytes",
    "m4_gain_vs_local",
    "m4_long_won",
    "m4_tied_local",
    "m4_sha256",
    # Optimistic upper bound: no charge for long-lag identifier (19 + res(L) vs local_best)
    "opt_zero_id_lag",
    "opt_zero_id_total_bytes",
    "opt_zero_id_gain_vs_local",
    "opt_zero_id_long_won",
    "opt_zero_id_tied_local",
    # Width-selected with 0-byte long-lag ID (diagnostic: separates width heuristic from ECG +1B)
    "width_zero_id_total_bytes",
    "width_zero_id_gain_vs_local",
    "width_zero_id_long_won",
    # Supplemental sensitivity for ECG compact coding variants (+2B uint16; hybrid 252+69)
    "sens_plus2_total_bytes",
    "sens_plus2_gain_vs_local",
    "sens_plus2_long_won",
    "sens_hybrid252_total_bytes",
    "sens_hybrid252_gain_vs_local",
    "sens_hybrid252_long_won",
    # Serialization & bit-exact decode audit counts for this block
    "n_serialized_blobs",
    "n_decoded_blobs",
    "bit_exact_ok",
]


def eval_block_exhaustive(item: dict) -> dict:
    x = item["x"]
    C, T = x.shape
    dataset_kind = item["dataset_kind"]
    cand_exp = item["cand_exp"]
    lag_min = item["lag_min"]
    lag_max = item["lag_max"]
    n_cands = int(len(cand_exp))
    n_long = n_cands - 2

    # 1. Exact original width proxy costs at S=4096 (K=1)
    costs_exp = r02._int_segment_costs(x, cand_exp, T).sum(axis=1)  # shape (1, M)
    costs_bin = costs_exp[:, :2]
    w_lag_bin = int(_viterbi_lag_path(costs_bin, rc26.CAND_BIN, DP_C, DP_J)[0])
    w_lag_exp = int(_viterbi_lag_path(costs_exp, cand_exp, DP_C, DP_J)[0])
    w_cost_bin = int(costs_bin[0, 0 if w_lag_bin == 0 else 1])
    w_idx_exp = int(np.searchsorted(cand_exp, w_lag_exp))
    assert int(cand_exp[w_idx_exp]) == w_lag_exp
    w_cost_exp = int(costs_exp[0, w_idx_exp])

    long_costs = costs_exp[0, 2:]
    w_best_long_rel = int(np.argmin(long_costs))
    w_best_long_lag = int(cand_exp[2 + w_best_long_rel])
    w_best_long_cost = int(long_costs[w_best_long_rel])

    # 2. Exhaustive real Huffman residual + path encoding & bit-exact decode of EVERY candidate
    n_ser = 0
    n_dec = 0

    res_lens = np.empty(n_cands, dtype=np.int32)
    side_old_lens = np.empty(n_cands, dtype=np.int32)
    orig_lens = np.empty(n_cands, dtype=np.int32)
    compact_lens = np.empty(n_cands, dtype=np.int32)

    blob_d1 = None
    blob_d2 = None
    width_orig_blob = None
    width_compact_blob = None

    best_orig_long_len = 1 << 60
    best_orig_long_lag = -1
    best_orig_long_blob = None

    best_compact_long_len = 1 << 60
    best_compact_long_lag = -1
    best_compact_long_blob = None

    best_res_long_len = 1 << 60
    best_res_long_idx = -1

    for idx in range(n_cands):
        L = int(cand_exp[idx])
        res_b = rc26.encode_single_lag_residuals(x, L)
        side_old = rc26.encode_orig_single_side(L)
        orig_blob = rc26.pack_orig_primary_blob(C, T, side_old, res_b, seg_len=T)
        n_ser += 1
        rec_orig = rc26.decode_int_block_r26(orig_blob)
        assert rc26.verify_bit_exact(x, rec_orig), f"Orig candidate decode failed: {item['dataset']} {item['unit_id']} b{item['unit_block_idx']} L={L}"
        n_dec += 1

        rlen = len(res_b)
        slen = len(side_old)
        olen = len(orig_blob)
        res_lens[idx] = rlen
        side_old_lens[idx] = slen
        orig_lens[idx] = olen

        if L == 0:
            blob_d2 = rc26.pack_local_d2_blob(C, T, res_b)
            n_ser += 1
            rec_d2 = rc26.decode_int_block_r26(blob_d2)
            assert rc26.verify_bit_exact(x, rec_d2)
            n_dec += 1
            compact_lens[idx] = len(blob_d2)
        elif L == 1:
            blob_d1 = rc26.pack_local_d1_blob(C, T, res_b)
            n_ser += 1
            rec_d1 = rc26.decode_int_block_r26(blob_d1)
            assert rc26.verify_bit_exact(x, rec_d1)
            n_dec += 1
            compact_lens[idx] = len(blob_d1)
        else:
            cblob = rc26.pack_compact_long_blob(dataset_kind, L, C, T, res_b)
            n_ser += 1
            rec_c = rc26.decode_int_block_r26(cblob)
            assert rc26.verify_bit_exact(x, rec_c), f"Compact candidate decode failed: {item['dataset']} {item['unit_id']} b{item['unit_block_idx']} L={L}"
            n_dec += 1
            clen = len(cblob)
            compact_lens[idx] = clen

            if olen < best_orig_long_len:
                best_orig_long_len = olen
                best_orig_long_lag = L
                best_orig_long_blob = orig_blob
            if clen < best_compact_long_len:
                best_compact_long_len = clen
                best_compact_long_lag = L
                best_compact_long_blob = cblob
            if rlen < best_res_long_len:
                best_res_long_len = rlen
                best_res_long_idx = idx
            if L == w_lag_exp:
                width_compact_blob = cblob

        if L == w_lag_exp:
            width_orig_blob = orig_blob

    assert blob_d1 is not None and blob_d2 is not None
    assert width_orig_blob is not None
    assert best_orig_long_blob is not None and best_compact_long_blob is not None

    # 3. Local fixed best (identical across binary and expanded, and across original and compact)
    local_blob, local_lag, local_sel = rc26.pick_local_best(blob_d1, blob_d2)
    local_total = len(local_blob)
    local_res = local_total - 19
    assert local_res == min(int(res_lens[0]), int(res_lens[1]))

    # 4. Exact best long lag stats
    exact_long_lag = int(cand_exp[best_res_long_idx])
    exact_long_res = int(res_lens[best_res_long_idx])
    exact_long_side_old = int(side_old_lens[best_res_long_idx])
    exact_long_orig_total = int(orig_lens[best_res_long_idx])
    exact_long_compact_total = int(compact_lens[best_res_long_idx])
    exact_long_width_cost = int(costs_exp[0, best_res_long_idx])

    long_res_arr = res_lens[2:]
    n_long_beat_res = int(np.sum(long_res_arr < local_res))
    n_long_tie_res = int(np.sum(long_res_arr == local_res))

    # 5. Four Methods on Expanded Candidate Table (ties keep local)
    # Method 1: Original width objective + Original format
    m1_blob, m1_lag, m1_sel, m1_won, m1_tied = rc26.pick_with_local_fallback(
        width_orig_blob, w_lag_exp, local_blob, local_lag, local_sel
    )
    # Cross-check against direct r02.encode_int_block_fb (exact paper code!)
    ref_bin_blob, _ = r02.encode_int_block_fb(
        x, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, "d1_d2", seg_len=T, lag_min=0, lag_max=1
    )
    ref_exp_blob, _ = r02.encode_int_block_fb(
        x, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, "d1_d2", seg_len=T, lag_min=lag_min, lag_max=lag_max
    )
    assert len(ref_bin_blob) == local_total, f"Local baseline != r02 binary S=4096: {local_total} vs {len(ref_bin_blob)}"
    assert len(ref_exp_blob) == len(m1_blob), f"M1 != r02 expanded S=4096: {len(m1_blob)} vs {len(ref_exp_blob)}"

    # Method 2: Exact minimum + Original format
    m2_blob, m2_lag, m2_sel, m2_won, m2_tied = rc26.pick_with_local_fallback(
        best_orig_long_blob, best_orig_long_lag, local_blob, local_lag, local_sel
    )

    # Method 3: Original width objective + Compact fixed candidate index
    if w_lag_exp >= 2:
        assert width_compact_blob is not None
        m3_blob, m3_lag, m3_sel, m3_won, m3_tied = rc26.pick_with_local_fallback(
            width_compact_blob, w_lag_exp, local_blob, local_lag, local_sel
        )
    else:
        m3_blob, m3_lag, m3_sel, m3_won, m3_tied = local_blob, local_lag, local_sel, 0, 0

    # Method 4: Exact minimum + Compact fixed candidate index
    m4_blob, m4_lag, m4_sel, m4_won, m4_tied = rc26.pick_with_local_fallback(
        best_compact_long_blob, best_compact_long_lag, local_blob, local_lag, local_sel
    )

    # Re-decode all 5 emitted final blobs (local bin + M1 + M2 + M3 + M4) explicitly
    for fblob in (local_blob, m1_blob, m2_blob, m3_blob, m4_blob):
        rec_f = rc26.decode_int_block_r26(fblob)
        assert rc26.verify_bit_exact(x, rec_f)
        n_dec += 1

    # 6. Optimistic upper bound (0 extra bytes for long-lag ID: 19 + res(L) vs local_total, ties keep local)
    opt_cand_total = 19 + exact_long_res
    if opt_cand_total < local_total:
        opt_lag = exact_long_lag
        opt_total = opt_cand_total
        opt_won = 1
        opt_tied = 0
    else:
        opt_lag = local_lag
        opt_total = local_total
        opt_won = 0
        opt_tied = 1 if opt_cand_total == local_total else 0

    # Width-selected with 0-byte long-lag ID (separates width heuristic from +1B on ECG)
    w_res = int(res_lens[w_idx_exp])
    if w_lag_exp >= 2 and (19 + w_res) < local_total:
        w_zero_total = 19 + w_res
        w_zero_won = 1
    else:
        w_zero_total = local_total
        w_zero_won = 0

    # 7. Supplemental sensitivity on ECG compact coding alternatives
    # (a) +2B full uint16 extra bytes (21 + res)
    p2_cand_total = 21 + exact_long_res
    if p2_cand_total < local_total:
        sens_p2_total = p2_cand_total
        sens_p2_won = 1
    else:
        sens_p2_total = local_total
        sens_p2_won = 0

    # (b) Hybrid direct-slot (first 252 long lags at +0B = 19+res, remaining at +1B = 20+res)
    if dataset_kind == "ecg":
        hyb_costs = np.empty(n_long, dtype=np.int32)
        hyb_costs[:252] = 19 + long_res_arr[:252]
        hyb_costs[252:] = 20 + long_res_arr[252:]
        hyb_best = int(hyb_costs.min())
    else:
        hyb_best = 19 + exact_long_res
    if hyb_best < local_total:
        sens_hyb_total = hyb_best
        sens_hyb_won = 1
    else:
        sens_hyb_total = local_total
        sens_hyb_won = 0

    # Consistency check: on Chest, M4 MUST equal OptZeroID (both +0B extra!)
    if dataset_kind == "chest":
        assert len(m4_blob) == opt_total and m4_won == opt_won

    return {
        "dataset": item["dataset"],
        "dataset_kind": dataset_kind,
        "unit_id": item["unit_id"],
        "block_global_idx": item["block_global_idx"],
        "unit_block_idx": item["unit_block_idx"],
        "start_sample": item["start_sample"],
        "C": C,
        "T": T,
        "n_candidates_exp": n_cands,
        "n_candidates_long": n_long,
        "raw_sha256": item["raw_sha256"],
        "local_d1_res_bytes": int(res_lens[1]),
        "local_d2_res_bytes": int(res_lens[0]),
        "local_d1_total_bytes": len(blob_d1),
        "local_d2_total_bytes": len(blob_d2),
        "local_best_lag": local_lag,
        "local_best_sel": local_sel,
        "local_best_res_bytes": local_res,
        "local_best_total_bytes": local_total,
        "width_best_lag_bin": w_lag_bin,
        "width_best_cost_bin": w_cost_bin,
        "width_best_lag_exp": w_lag_exp,
        "width_best_cost_exp": w_cost_exp,
        "width_exp_chose_long": 1 if w_lag_exp >= 2 else 0,
        "width_best_long_lag": w_best_long_lag,
        "width_best_long_cost": w_best_long_cost,
        "width_exp_res_bytes": w_res,
        "width_exp_side_old_bytes": int(side_old_lens[w_idx_exp]),
        "width_exp_orig_pre_fb_bytes": int(orig_lens[w_idx_exp]),
        "width_exp_compact_pre_fb_bytes": int(compact_lens[w_idx_exp]),
        "exact_best_long_lag": exact_long_lag,
        "exact_best_long_res_bytes": exact_long_res,
        "exact_best_long_side_old_bytes": exact_long_side_old,
        "exact_best_long_orig_total_bytes": exact_long_orig_total,
        "exact_best_long_compact_total_bytes": exact_long_compact_total,
        "exact_best_long_delta_res_vs_local": exact_long_res - local_res,
        "exact_best_long_delta_orig_vs_local": exact_long_orig_total - local_total,
        "exact_best_long_delta_compact_vs_local": exact_long_compact_total - local_total,
        "exact_best_long_width_cost": exact_long_width_cost,
        "n_long_cands_beating_local_res": n_long_beat_res,
        "n_long_cands_tying_local_res": n_long_tie_res,
        "m1_lag": m1_lag,
        "m1_sel": m1_sel,
        "m1_total_bytes": len(m1_blob),
        "m1_gain_vs_local": local_total - len(m1_blob),
        "m1_long_won": m1_won,
        "m1_tied_local": m1_tied,
        "m1_r02_fb_bytes": len(ref_exp_blob),
        "m1_sha256": sha256_bytes(m1_blob),
        "m2_lag": m2_lag,
        "m2_sel": m2_sel,
        "m2_total_bytes": len(m2_blob),
        "m2_gain_vs_local": local_total - len(m2_blob),
        "m2_long_won": m2_won,
        "m2_tied_local": m2_tied,
        "m2_sha256": sha256_bytes(m2_blob),
        "m3_lag": m3_lag,
        "m3_sel": m3_sel,
        "m3_total_bytes": len(m3_blob),
        "m3_gain_vs_local": local_total - len(m3_blob),
        "m3_long_won": m3_won,
        "m3_tied_local": m3_tied,
        "m3_sha256": sha256_bytes(m3_blob),
        "m4_lag": m4_lag,
        "m4_sel": m4_sel,
        "m4_total_bytes": len(m4_blob),
        "m4_gain_vs_local": local_total - len(m4_blob),
        "m4_long_won": m4_won,
        "m4_tied_local": m4_tied,
        "m4_sha256": sha256_bytes(m4_blob),
        "opt_zero_id_lag": opt_lag,
        "opt_zero_id_total_bytes": opt_total,
        "opt_zero_id_gain_vs_local": local_total - opt_total,
        "opt_zero_id_long_won": opt_won,
        "opt_zero_id_tied_local": opt_tied,
        "width_zero_id_total_bytes": w_zero_total,
        "width_zero_id_gain_vs_local": local_total - w_zero_total,
        "width_zero_id_long_won": w_zero_won,
        "sens_plus2_total_bytes": sens_p2_total,
        "sens_plus2_gain_vs_local": local_total - sens_p2_total,
        "sens_plus2_long_won": sens_p2_won,
        "sens_hybrid252_total_bytes": sens_hyb_total,
        "sens_hybrid252_gain_vs_local": local_total - sens_hyb_total,
        "sens_hybrid252_long_won": sens_hyb_won,
        "n_serialized_blobs": n_ser,
        "n_decoded_blobs": n_dec,
        "bit_exact_ok": 1,
    }


def run_dataset(dataset_tag: str, items: list, out_csv: Path, gold_map: dict, gold_key_fn, expected_sum: int, log):
    t0 = time.perf_counter()
    by_unit = defaultdict(list)
    unit_order = []
    for it in items:
        uid = it["unit_id"]
        if uid not in by_unit:
            unit_order.append(uid)
        by_unit[uid].append(it)

    all_rows = []
    reused_units = 0
    for u_idx, uid in enumerate(unit_order, 1):
        ckpt_path = CKPT_DIR / f"{dataset_tag}_unit_{uid}.json"
        if ckpt_path.exists():
            with ckpt_path.open("r", encoding="utf-8") as f:
                unit_rows = json.load(f)
            if len(unit_rows) == len(by_unit[uid]):
                all_rows.extend(unit_rows)
                reused_units += 1
                continue

        t_u = time.perf_counter()
        unit_rows = [eval_block_exhaustive(it) for it in by_unit[uid]]
        tmp_path = ckpt_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(unit_rows, f)
        tmp_path.replace(ckpt_path)
        all_rows.extend(unit_rows)

        if u_idx == 1 or u_idx == len(unit_order) or (u_idx % 5 == 0):
            elapsed = time.perf_counter() - t0
            m4_g = sum(r["m4_gain_vs_local"] for r in all_rows)
            m4_w = sum(r["m4_long_won"] for r in all_rows)
            opt_g = sum(r["opt_zero_id_gain_vs_local"] for r in all_rows)
            log(
                f"  [{dataset_tag}] unit {u_idx:2d}/{len(unit_order)} ({uid}, {len(unit_rows)} blks, "
                f"{time.perf_counter()-t_u:.2f}s, cum={elapsed:.1f}s) | cum M4 gain={m4_g}B ({m4_w} wins), Opt0ID={opt_g}B"
            )

    all_rows.sort(key=lambda r: int(r["block_global_idx"]))
    assert len(all_rows) == len(items)

    # Verify alignment with gold reference table
    if gold_map:
        for r in all_rows:
            gk = gold_key_fn(r)
            g_bin, g_exp = gold_map[gk]
            assert int(r["local_best_total_bytes"]) == g_bin, f"Gold bin mismatch {gk}: {r['local_best_total_bytes']} != {g_bin}"
            assert int(r["m1_total_bytes"]) == g_exp, f"Gold exp mismatch {gk}: {r['m1_total_bytes']} != {g_exp}"

    sum_local = sum(int(r["local_best_total_bytes"]) for r in all_rows)
    sum_m1 = sum(int(r["m1_total_bytes"]) for r in all_rows)
    sum_m2 = sum(int(r["m2_total_bytes"]) for r in all_rows)
    sum_m3 = sum(int(r["m3_total_bytes"]) for r in all_rows)
    sum_m4 = sum(int(r["m4_total_bytes"]) for r in all_rows)
    sum_opt = sum(int(r["opt_zero_id_total_bytes"]) for r in all_rows)
    tot_ser = sum(int(r["n_serialized_blobs"]) for r in all_rows)
    tot_dec = sum(int(r["n_decoded_blobs"]) for r in all_rows)

    assert sum_local == expected_sum, f"{dataset_tag} local sum {sum_local} != expected {expected_sum}"
    assert sum_m1 == expected_sum, f"{dataset_tag} M1 sum {sum_m1} != expected {expected_sum}"

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PER_BLOCK_FIELDS)
        w.writeheader()
        w.writerows(all_rows)

    elapsed = time.perf_counter() - t0
    log(
        f"[{dataset_tag}] DONE in {elapsed:.2f}s (reused_units={reused_units}/{len(unit_order)}) | "
        f"blocks={len(all_rows)}, ser={tot_ser:,}, dec={tot_dec:,}, bit_exact=100% | "
        f"local={sum_local:,}B | M1={sum_m1:,} (+{sum_local-sum_m1}B, {sum(r['m1_long_won'] for r in all_rows)}w) | "
        f"M2={sum_m2:,} (+{sum_local-sum_m2}B, {sum(r['m2_long_won'] for r in all_rows)}w) | "
        f"M3={sum_m3:,} (+{sum_local-sum_m3}B, {sum(r['m3_long_won'] for r in all_rows)}w) | "
        f"M4={sum_m4:,} (+{sum_local-sum_m4}B, {sum(r['m4_long_won'] for r in all_rows)}w) | "
        f"Opt0ID={sum_opt:,} (+{sum_local-sum_opt}B, {sum(r['opt_zero_id_long_won'] for r in all_rows)}w)"
    )
    return {
        "dataset": dataset_tag,
        "n_blocks": len(all_rows),
        "n_units": len(unit_order),
        "n_serialized_blobs": tot_ser,
        "n_decoded_blobs": tot_dec,
        "local_bytes": sum_local,
        "m1_bytes": sum_m1,
        "m2_bytes": sum_m2,
        "m3_bytes": sum_m3,
        "m4_bytes": sum_m4,
        "opt_zero_id_bytes": sum_opt,
        "elapsed_sec": round(elapsed, 3),
        "out_csv": str(out_csv.relative_to(ROOT_DIR)),
        "out_csv_sha256": sha256_file(str(out_csv)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["paper558", "ecg41", "all"], default="paper558")
    args = ap.parse_args()

    log_path = LOGS_DIR / f"run_r26_{args.phase}.log"
    log_lines = []

    def log(msg: str):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    t_start = time.perf_counter()
    log(f"=== R26 Exhaustive Single-Decision (S=4096) Runner | phase={args.phase} ===")
    log(f"Python={platform.python_version()} NumPy={np.__version__} Numba={numba.__version__} threads={numba.get_num_threads()}")

    meta_path = RESULTS_DIR / "r26_run_meta.json"
    run_meta = {}
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            run_meta = json.load(f)

    if args.phase in ("paper558", "all"):
        ecg3_items, ecg3_sha, ecg3_files = load_ecg3_orig()
        chest_items, chest_sha, chest_files = load_chest_uci287()
        log(f"Loaded ECG-3 (96 blocks, tensor SHA256={ecg3_sha}) & Chest (462 blocks, tensor SHA256={chest_sha}).")

        run_stage0_codec_audit(ecg3_items[0]["x"], chest_items[0]["x"], log)

        fact_gold, fact_src = load_factorial_gold()
        log(f"Loaded factorial alignment reference: {fact_src} ({len(fact_gold)} S=4096 rows).")

        res_ecg3 = run_dataset(
            "ECG3_orig",
            ecg3_items,
            RESULTS_DIR / "r26_ecg3_per_block.csv",
            fact_gold,
            lambda r: ("ECG3_orig", str(r["unit_id"]), int(r["unit_block_idx"])),
            416783,
            log,
        )
        res_ecg3["tensor_sha256"] = ecg3_sha
        res_ecg3["input_files_sha256"] = ecg3_files

        res_chest = run_dataset(
            "chest",
            chest_items,
            RESULTS_DIR / "r26_chest_per_block.csv",
            fact_gold,
            lambda r: ("chest", str(r["unit_id"]), int(r["unit_block_idx"])),
            3802841,
            log,
        )
        res_chest["tensor_sha256"] = chest_sha
        res_chest["input_files_sha256"] = chest_files

        run_meta["ECG3_orig"] = res_ecg3
        run_meta["chest"] = res_chest

    if args.phase in ("ecg41", "all"):
        ecg41_items, ecg41_sha, ecg41_files = load_ecg41_holdout()
        log(f"Loaded ECG-41 held-out (1,312 blocks, tensor SHA256={ecg41_sha}).")
        r22_gold, r22_src = load_r22_ecg41_gold()
        log(f"Loaded R22 ECG-41 alignment reference: {r22_src} ({len(r22_gold)} S=4096 rows).")

        # Ensure Stage 0 audit exists even if --phase ecg41 called standalone
        if not (RESULTS_DIR / "r26_codec_audit.json").exists():
            chest_items, _, _ = load_chest_uci287()
            run_stage0_codec_audit(ecg41_items[0]["x"], chest_items[0]["x"], log)

        res_ecg41 = run_dataset(
            "ECG41_holdout",
            ecg41_items,
            RESULTS_DIR / "r26_ecg41_per_block.csv",
            r22_gold,
            lambda r: (str(r["unit_id"]), int(r["unit_block_idx"])),
            5701940,
            log,
        )
        res_ecg41["tensor_sha256"] = ecg41_sha
        res_ecg41["input_files_sha256"] = ecg41_files
        run_meta["ECG41_holdout"] = res_ecg41

    run_meta["last_phase"] = args.phase
    run_meta["last_elapsed_sec"] = round(time.perf_counter() - t_start, 3)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2, ensure_ascii=False)

    log(f"=== Phase {args.phase} COMPLETED in {time.perf_counter() - t_start:.2f}s ===")
    with log_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()

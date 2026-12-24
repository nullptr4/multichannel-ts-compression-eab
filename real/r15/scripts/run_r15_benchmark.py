"""
R15 Full Verification, Multi-Round Interleaved Timing Benchmark, Stability Audit & Subject Summary.

Usage (relative path from repo root or anywhere):
  python real/r15/scripts/run_r15_benchmark.py --rounds 5 --seed 20261224

Outputs (strictly inside real/r15/):
  - results/per_block_billing.csv
  - results/per_block_timing_rounds.csv
  - results/per_block_timing_summary.csv
  - results/per_subject_summary.csv
  - results/timing_summary.json
  - logs/errors.log (records any errors/warnings/anomalies; explicit 0-error summary when clean)
"""

import argparse
import csv
import ctypes
import gc
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

# Pin single-threaded numerical execution BEFORE importing numpy/numba
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numba
import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
R15_DIR = SCRIPT_DIR.parent
REAL_DIR = R15_DIR.parent
ROOT_DIR = REAL_DIR.parent
RESULTS_DIR = R15_DIR / "results"
LOGS_DIR = R15_DIR / "logs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import r15_codecs as c15
import rice_codec as rc
import task3_eval_mitbih as r02
from slc_codecs import _viterbi_lag_path


def get_hardware_env_info(sample_flac_bytes: bytes) -> dict:
    cpu_name = platform.processor() or "unknown"
    cpu_mhz = None
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        cpu_name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        cpu_mhz = int(winreg.QueryValueEx(k, "~MHz")[0])
    except Exception:
        pass

    ram_gb = None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        ram_gb = round(m.ullTotalPhys / (1024 ** 3), 2)
    except Exception:
        pass

    # Extract libFLAC vendor string from sample FLAC metadata
    vendor = "unknown"
    try:
        assert sample_flac_bytes[:4] == b"fLaC"
        pos = 4
        while True:
            hdr = sample_flac_bytes[pos]
            is_last = (hdr >> 7) & 1
            btype = hdr & 0x7F
            blen = int.from_bytes(sample_flac_bytes[pos + 1 : pos + 4], "big")
            body = sample_flac_bytes[pos + 4 : pos + 4 + blen]
            if btype == 4 and blen >= 4:
                vlen = int.from_bytes(body[0:4], "little")
                vendor = body[4 : 4 + vlen].decode("utf-8", errors="replace")
            pos += 4 + blen
            if is_last:
                break
    except Exception:
        pass

    return {
        "cpu_model": cpu_name,
        "cpu_nominal_mhz": cpu_mhz,
        "logical_processors": os.cpu_count(),
        "total_ram_gb": ram_gb,
        "os_platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "numba_version": numba.__version__,
        "numba_num_threads": int(numba.get_num_threads()),
        "soundfile_version": sf.__version__,
        "libsndfile_version": sf.__libsndfile_version__,
        "libflac_vendor": vendor,
        "thread_env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "NUMBA_NUM_THREADS": os.environ.get("NUMBA_NUM_THREADS"),
        },
        "implementation_languages": {
            "flac_l8": "Compiled C (libFLAC 1.4.3 inside libsndfile 1.2.2) invoked via Python soundfile/BytesIO wrapper",
            "huff_bin_32_and_huff_exp_32": "Hybrid Numba LLVM-compiled native kernels (_int_segment_costs, _viterbi_lag_path, _apply_int_lag_predictor, _pack_bitlen_payload_u32, _huff_encode_bits/_huff_decode_bits) + Python orchestration (heapq canonical Huffman tree, encode_paths_u16_smart + stdlib C zstd)",
            "rice_bin_32_and_rice_exp_32": "Hybrid Numba LLVM-compiled native kernels (_int_segment_costs, _viterbi_lag_path, _apply_int_lag_predictor, _rice_encode_numba/_rice_decode_numba) + Python orchestration (nibble k-packing, encode_paths_u16_smart + stdlib C zstd)",
            "outer_strategy_wrapper": "Python bytes comparison, 1-byte outer mode tag prepend, and static EXTERNAL_MODE_TABLE dispatch",
        },
    }


def load_reference_r12_and_menu_bound():
    """Load read-only reference tables from audit/menu_bound.csv and real/r12/results/."""
    menu_ref = {}
    with (ROOT_DIR / "audit" / "menu_bound.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["data"] in ("ECG", "chest") and int(r["external_discount"]) == 0:
                menu_ref[r["data"]] = {k: int(v) for k, v in r.items() if k != "data"}

    flac_ref = {}
    with (REAL_DIR / "r12" / "results" / "flac_per_block.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["encoder"] == "sf_max_L8":
                flac_ref[(r["dataset"], int(r["subject"]), int(r["block"]))] = (
                    int(r["total_bytes"]),
                    int(r["header_bytes"]),
                )

    rice_ref = {}
    with (REAL_DIR / "r12" / "results" / "rice_per_block.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["interval"]) == 32:
                k = (r["dataset"], int(r["subject"]), int(r["block"]), r["cand_set"])
                rice_ref[k] = {
                    "huff_post_fb": int(r["r02_post_fb_bytes"]),
                    "rice_post_fb": int(r["rice_r02path_warm_post_fb_bytes"]),
                }

    flac_sum = json.loads((REAL_DIR / "r12" / "results" / "flac_summary.json").read_text(encoding="utf-8"))
    return menu_ref, flac_ref, rice_ref, flac_sum["input_hashes"]


def run_component_breakdown(items: list[dict], rounds: int, seed: int) -> dict:
    """
    Separate non-overlapping component timing pass to break down Strategy A/B encode cost
    into Numba LLVM native kernels vs Python wrappers vs C libFLAC.
    """
    comp_ops = [
        "costs_bin_numba",
        "costs_exp_numba",
        "viterbi_bin_numba",
        "viterbi_exp_numba",
        "side_bin_py_zstd",
        "side_exp_py_zstd",
        "apply_pred_numba",
        "d1_d2_numba",
        "pack_huff_1x",
        "pack_rice_1x",
        "flac_l8_c",
    ]

    # Precompute pure inputs for isolated component micro-benchmarks (outside timing)
    prep = []
    for it in items:
        x = it["x"]
        C, T = x.shape
        K = T // 32
        ce = r02._int_segment_costs(x, it["cand_exp"], 32)
        ce_sum = ce.sum(axis=1)
        cb_sum = np.ascontiguousarray(ce_sum[:, :2])
        p_bin = _viterbi_lag_path(cb_sum, c15.CAND_BIN, c15.DP_C, c15.DP_J)
        p_exp = _viterbi_lag_path(ce_sum, it["cand_exp"], c15.DP_C, c15.DP_J)
        lt_exp = np.broadcast_to(p_exp.reshape(1, K), (C, K)).copy()
        side_exp = r02.encode_paths_u16_smart(p_exp.reshape(1, K), joint=False)
        d_exp = r02._apply_int_lag_predictor(x, lt_exp, 32)
        prep.append({
            "cb_sum": cb_sum,
            "ce_sum": ce_sum,
            "p_bin_2d": p_bin.reshape(1, K),
            "p_exp_2d": p_exp.reshape(1, K),
            "lt_exp": lt_exp,
            "side_exp": side_exp,
            "d_exp": d_exp,
        })

    totals_ns = {ds: {op: [] for op in comp_ops} for ds in ("ECG", "chest")}
    for r in range(rounds):
        gc.collect()
        rng = np.random.default_rng(seed + 10000 + r)
        tasks = [(i, op) for i in range(len(items)) for op in comp_ops]
        order = rng.permutation(len(tasks))
        round_acc = {ds: {op: 0 for op in comp_ops} for ds in ("ECG", "chest")}
        for pos in order:
            idx, op = tasks[int(pos)]
            it = items[idx]
            pr = prep[idx]
            x = it["x"]
            w0 = time.perf_counter_ns()
            if op == "costs_bin_numba":
                _ = r02._int_segment_costs(x, c15.CAND_BIN, 32)
            elif op == "costs_exp_numba":
                _ = r02._int_segment_costs(x, it["cand_exp"], 32)
            elif op == "viterbi_bin_numba":
                _ = _viterbi_lag_path(pr["cb_sum"], c15.CAND_BIN, c15.DP_C, c15.DP_J)
            elif op == "viterbi_exp_numba":
                _ = _viterbi_lag_path(pr["ce_sum"], it["cand_exp"], c15.DP_C, c15.DP_J)
            elif op == "side_bin_py_zstd":
                _ = r02.encode_paths_u16_smart(pr["p_bin_2d"], joint=False)
            elif op == "side_exp_py_zstd":
                _ = r02.encode_paths_u16_smart(pr["p_exp_2d"], joint=False)
            elif op == "apply_pred_numba":
                _ = r02._apply_int_lag_predictor(x, pr["lt_exp"], 32)
            elif op == "d1_d2_numba":
                _ = r02._encode_delta1_i16(x)
                _ = r02._encode_delta2_i16(x)
            elif op == "pack_huff_1x":
                _ = c15._pack_sli2_huff_block(pr["d_exp"], r02.INT_M_SHARED_VAR, 32, pr["side_exp"])
            elif op == "pack_rice_1x":
                _ = c15._pack_sli2_rice_block(pr["d_exp"], r02.INT_M_SHARED_VAR, 32, pr["side_exp"])
            elif op == "flac_l8_c":
                _ = c15.encode_flac_l8_block(x, it["sr"])
            w1 = time.perf_counter_ns()
            round_acc[it["dataset"]][op] += (w1 - w0)
        for ds in ("ECG", "chest"):
            for op in comp_ops:
                totals_ns[ds][op].append(round_acc[ds][op])

    out = {}
    for ds in ("ECG", "chest"):
        n_blk = sum(1 for it in items if it["dataset"] == ds)
        out[ds] = {}
        for op in comp_ops:
            ms_runs = [v / 1e6 for v in totals_ns[ds][op]]
            med_ms = float(np.median(ms_runs))
            out[ds][op] = {
                "rounds_total_ms": [round(v, 3) for v in ms_runs],
                "median_total_ms": round(med_ms, 3),
                "median_per_block_ms": round(med_ms / n_blk, 4),
            }
    return out


def safe_div(num: float, den: float):
    if den == 0:
        return None
    return num / den


def main():
    parser = argparse.ArgumentParser(description="R15 Strategy A/B Verification & Interleaved Timing Benchmark")
    parser.add_argument("--rounds", type=int, default=5, help="Number of randomized interleaved timing rounds (>=3)")
    parser.add_argument("--comp-rounds", type=int, default=3, help="Number of component breakdown timing rounds")
    parser.add_argument("--seed", type=int, default=20261224, help="Fixed PRNG seed for randomized interleaving")
    parser.add_argument("--max-full-budget-sec", type=float, default=180.0, help="Budget threshold before falling back to first 4 blocks/subject for timing")
    args = parser.parse_args()
    assert args.rounds >= 3, "At least 3 interleaved timing rounds are required."

    errors_log = []
    t_start = time.perf_counter()
    print("=== R15 Executable Strategy A/B Verification & Interleaved Timing Benchmark ===", flush=True)
    print(f"Args: rounds={args.rounds}, comp_rounds={args.comp_rounds}, seed={args.seed}, max_full_budget_sec={args.max_full_budget_sec}", flush=True)

    # ------------------------------------------------------------------
    # Stage 1: Load data, verify input hashes, warmup JIT, full 558-block audit
    # ------------------------------------------------------------------
    items = c15.load_r12_workload()
    menu_ref, flac_ref, rice_ref, r12_hashes = load_reference_r12_and_menu_bound()

    input_hashes = {}
    for ds in ("ECG", "chest"):
        h = hashlib.sha256()
        ds_items = [it for it in items if it["dataset"] == ds]
        for it in ds_items:
            h.update(it["x"].tobytes())
        hex_digest = h.hexdigest()
        assert hex_digest == r12_hashes[ds]["sha256"], f"Input SHA-256 mismatch on {ds}!"
        input_hashes[ds] = {
            "n_blocks": len(ds_items),
            "raw_bytes": sum(int(it["x"].nbytes) for it in ds_items),
            "sha256": hex_digest,
        }
        print(f"[DATA] {ds:5s}: {len(ds_items)} blocks, raw={input_hashes[ds]['raw_bytes']:,} B, sha256={hex_digest[:16]}... (matches R12)", flush=True)

    # Warmup all Numba JIT kernels and FLAC encoder/decoder BEFORE any timing
    t_w0 = time.perf_counter()
    first_ecg = next(it for it in items if it["dataset"] == "ECG")
    first_chest = next(it for it in items if it["dataset"] == "chest")
    c15.warmup_all_kernels(first_ecg["x"], first_chest["x"])
    warmup_sec = time.perf_counter() - t_w0
    print(f"[WARMUP] All Numba kernels + soundfile/libFLAC warmed up in {warmup_sec:.2f}s (excluded from timing).", flush=True)

    # Direct byte-for-byte parity check against original unshared R02 & R12 functions
    # Check first block of every subject (3 ECG + 15 chest = 18 blocks)
    parity_checked = 0
    seen_subjs = set()
    for it in items:
        key_s = (it["dataset"], it["subject"])
        if key_s in seen_subjs:
            continue
        seen_subjs.add(key_s)
        x = it["x"]
        lo, hi = it["lag_min"], it["lag_max"]
        aud = c15.encode_block_full_audit(x, it["sr"], it["cand_exp"])
        ref_hb, _ = r02.encode_int_block_fb(x, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, "d1_d2", seg_len=32, lag_min=0, lag_max=1)
        ref_he, _ = r02.encode_int_block_fb(x, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, "d1_d2", seg_len=32, lag_min=lo, lag_max=hi)
        ref_rb = rc.encode_shared_rice_with_fb(x, 32, 0, 1, "r02", True)["blob_final"]
        ref_re = rc.encode_shared_rice_with_fb(x, 32, lo, hi, "r02", True)["blob_final"]
        assert aud["blob_huff_bin"] == ref_hb, f"Parity mismatch huff_bin on {key_s}"
        assert aud["blob_huff_exp"] == ref_he, f"Parity mismatch huff_exp on {key_s}"
        assert aud["blob_rice_bin"] == ref_rb, f"Parity mismatch rice_bin on {key_s}"
        assert aud["blob_rice_exp"] == ref_re, f"Parity mismatch rice_exp on {key_s}"
        parity_checked += 1
    print(f"[PARITY] Direct byte-for-byte parity passed against unshared R02/R12 on {parity_checked}/18 subjects (0 mismatches).", flush=True)

    # Full 558-block billing, bit-exact decoding, and cross-checks
    billing_rows = []
    blobs_a = []
    blobs_b = []
    blobs_flac = []
    total_bitexact_checks = 0
    tie_stats = {ds: {"a_ties": 0, "b_ties": 0, "b_ties_cross_a": 0} for ds in ("ECG", "chest")}

    for idx, it in enumerate(items):
        ds, sid, blk, x, sr, cand_exp = it["dataset"], it["subject"], it["block"], it["x"], it["sr"], it["cand_exp"]
        aud = c15.encode_block_full_audit(x, sr, cand_exp)
        ba = c15.encode_strategy_a(x, sr)
        bb = c15.encode_strategy_b(x, sr, cand_exp)
        bbd = c15.encode_strategy_b_pathdedup(x, sr, cand_exp)
        bf = c15.encode_flac_l8_block(x, sr)

        # Assert exact identity between standalone strategy functions and full audit
        assert ba == aud["blob_a"], f"Strategy A mismatch on {(ds, sid, blk)}"
        assert bb == aud["blob_b"], f"Strategy B mismatch on {(ds, sid, blk)}"
        assert bbd == aud["blob_b"], f"Strategy B pathdedup mismatch on {(ds, sid, blk)}"
        assert bf == aud["blob_flac"], f"FLAC L8 mismatch on {(ds, sid, blk)}"

        # Assert exact byte match against R12 archived CSVs
        exp_flac_len, exp_flac_hdr = flac_ref[(ds, sid, blk)]
        assert len(bf) == exp_flac_len and exp_flac_hdr == 86
        assert len(aud["blob_huff_bin"]) == rice_ref[(ds, sid, blk, "binary")]["huff_post_fb"]
        assert len(aud["blob_rice_bin"]) == rice_ref[(ds, sid, blk, "binary")]["rice_post_fb"]
        assert len(aud["blob_huff_exp"]) == rice_ref[(ds, sid, blk, "expanded")]["huff_post_fb"]
        assert len(aud["blob_rice_exp"]) == rice_ref[(ds, sid, blk, "expanded")]["rice_post_fb"]

        # Bit-exact standalone decoding (reading ONLY selected bytes + EXTERNAL_MODE_TABLE)
        assert c15.verify_bit_exact(x, c15.decode_strategy_block(ba))
        assert c15.verify_bit_exact(x, c15.decode_strategy_block(bb))
        assert c15.verify_bit_exact(x, c15.decode_flac_l8_block(bf))
        # Also verify every individual candidate bitstream is bit-exact decodable
        for mode_id, bkey in [
            (c15.MODE_HUFF_BIN, "blob_huff_bin"),
            (c15.MODE_RICE_BIN, "blob_rice_bin"),
            (c15.MODE_FLAC_L8, "blob_flac"),
            (c15.MODE_HUFF_EXP, "blob_huff_exp"),
            (c15.MODE_RICE_EXP, "blob_rice_exp"),
        ]:
            rec_c = c15.decode_strategy_block(bytes([mode_id]) + aud[bkey])
            assert c15.verify_bit_exact(x, rec_c), f"Bit-exact failed on {bkey} {(ds, sid, blk)}"
        total_bitexact_checks += 8

        if len(aud["a_tied"]) > 1:
            tie_stats[ds]["a_ties"] += 1
        if len(aud["b_tied"]) > 1:
            tie_stats[ds]["b_ties"] += 1
            if any(m in ("huff_exp_32", "rice_exp_32") for m in aud["b_tied"]) and any(
                m in ("huff_bin_32", "rice_bin_32", "flac_l8") for m in aud["b_tied"]
            ):
                tie_stats[ds]["b_ties_cross_a"] += 1

        blobs_a.append(ba)
        blobs_b.append(bb)
        blobs_flac.append(bf)

        billing_rows.append({
            "dataset": ds,
            "subject": sid,
            "block": blk,
            "C": int(x.shape[0]),
            "T": int(x.shape[1]),
            "raw_bytes": int(x.nbytes),
            "huff_bin_bytes": len(aud["blob_huff_bin"]),
            "rice_bin_bytes": len(aud["blob_rice_bin"]),
            "flac_l8_bytes": len(bf),
            "huff_exp_bytes": len(aud["blob_huff_exp"]),
            "rice_exp_bytes": len(aud["blob_rice_exp"]),
            "strategy_a_bytes": len(ba),
            "strategy_a_mode_hex": f"0x{aud['a_mode']:02x}",
            "strategy_a_mode": c15.EXTERNAL_MODE_TABLE[aud["a_mode"]],
            "strategy_a_tied": "|".join(aud["a_tied"]),
            "strategy_b_bytes": len(bb),
            "strategy_b_mode_hex": f"0x{aud['b_mode']:02x}",
            "strategy_b_mode": c15.EXTERNAL_MODE_TABLE[aud["b_mode"]],
            "strategy_b_tied": "|".join(aud["b_tied"]),
            "saved_b_vs_a_bytes": len(ba) - len(bb),
            "saved_a_vs_flac_bytes": len(bf) - len(ba),
            "saved_b_vs_flac_bytes": len(bf) - len(bb),
            "same_path_bin_exp": int(aud["same_path_bin_exp"]),
            "n_seg_long_exp": aud["n_seg_long_exp"],
            "huff_bin_fb": aud["huff_bin_fb"],
            "rice_bin_fb": aud["rice_bin_fb"],
            "huff_exp_fb": aud["huff_exp_fb"],
            "rice_exp_fb": aud["rice_exp_fb"],
            "side_bin_bytes": aud["side_bin_bytes"],
            "side_exp_bytes": aud["side_exp_bytes"],
            "bit_exact_ok": 1,
        })

    # Assert exact consistency with audit/menu_bound.csv (discount=0)
    menu_check = {}
    for ds in ("ECG", "chest"):
        ds_rows = [r for r in billing_rows if r["dataset"] == ds]
        ref = menu_ref[ds]
        a_tot = sum(r["strategy_a_bytes"] for r in ds_rows)
        b_tot = sum(r["strategy_b_bytes"] for r in ds_rows)
        flac_tot = sum(r["flac_l8_bytes"] for r in ds_rows)
        saved_ba = a_tot - b_tot
        wins = sum(1 for r in ds_rows if r["saved_b_vs_a_bytes"] > 0)
        subjs_win = len({r["subject"] for r in ds_rows if r["saved_b_vs_a_bytes"] > 0})
        max_gain = max(r["saved_b_vs_a_bytes"] for r in ds_rows)
        opt_before = sum(
            max(0, min(r["huff_bin_bytes"], r["rice_bin_bytes"]) - min(r["huff_exp_bytes"], r["rice_exp_bytes"]))
            for r in ds_rows
        )
        assert len(ds_rows) == ref["blocks"], f"{ds} block count mismatch"
        assert a_tot == ref["with_external"], f"{ds} Strategy A {a_tot} != menu_bound {ref['with_external']}"
        assert saved_ba == ref["optional_saved"], f"{ds} saved {saved_ba} != menu_bound {ref['optional_saved']}"
        assert wins == ref["wins"], f"{ds} wins {wins} != menu_bound {ref['wins']}"
        assert subjs_win == ref["subjects_winning"], f"{ds} subjects_winning {subjs_win} != menu_bound {ref['subjects_winning']}"
        assert max_gain == ref["largest_block_gain"], f"{ds} largest_block_gain {max_gain} != menu_bound {ref['largest_block_gain']}"
        assert opt_before == ref["optional_before"], f"{ds} optional_before {opt_before} != menu_bound {ref['optional_before']}"
        menu_check[ds] = {
            "blocks": len(ds_rows),
            "raw_bytes": sum(r["raw_bytes"] for r in ds_rows),
            "flac_l8_total_bytes": flac_tot,
            "strategy_a_total_bytes": a_tot,
            "strategy_b_total_bytes": b_tot,
            "saved_b_vs_a_bytes": saved_ba,
            "saved_a_vs_flac_bytes": flac_tot - a_tot,
            "saved_b_vs_flac_bytes": flac_tot - b_tot,
            "b_wins_blocks": wins,
            "b_subjects_winning": subjs_win,
            "b_largest_block_gain_bytes": max_gain,
            "optional_before_bytes": opt_before,
            "same_path_blocks": sum(r["same_path_bin_exp"] for r in ds_rows),
            "a_mode_counts": dict(Counter(r["strategy_a_mode"] for r in ds_rows)),
            "b_mode_counts": dict(Counter(r["strategy_b_mode"] for r in ds_rows)),
            "tie_stats": tie_stats[ds],
            "matches_audit_menu_bound_discount0": True,
        }
        print(
            f"[BILLING] {ds:5s}: FLAC={flac_tot:,} B | A={a_tot:,} B | B={b_tot:,} B | "
            f"B_vs_A={saved_ba:+,} B ({wins} wins, {subjs_win} subjs, max={max_gain} B) | "
            f"matches audit/menu_bound.csv(discount=0)=TRUE",
            flush=True,
        )

    # Save per_block_billing.csv
    billing_csv = RESULTS_DIR / "per_block_billing.csv"
    with billing_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(billing_rows[0].keys()))
        w.writeheader()
        w.writerows(billing_rows)
    print(f"[VERIFY] Passed {total_bitexact_checks:,} standalone bit-exact decode assertions (0 failures). Saved {billing_csv.name}.", flush=True)

    # Hardware & environment snapshot
    hw_env = get_hardware_env_info(blobs_flac[0])

    # ------------------------------------------------------------------
    # Stage 2: Budget Probe -> Select Full (558) vs Subsample (first 4/subj)
    # ------------------------------------------------------------------
    OPS = ["A_enc", "B_enc", "B_dedup_enc", "FLAC_enc", "A_dec", "B_dec", "FLAC_dec"]
    probe_indices = [0, next(i for i, it in enumerate(items) if it["dataset"] == "chest")]
    t_p0 = time.perf_counter()
    for idx in probe_indices:
        it = items[idx]
        _ = c15.encode_strategy_a(it["x"], it["sr"])
        _ = c15.encode_strategy_b(it["x"], it["sr"], it["cand_exp"])
        _ = c15.encode_strategy_b_pathdedup(it["x"], it["sr"], it["cand_exp"])
        _ = c15.encode_flac_l8_block(it["x"], it["sr"])
        _ = c15.decode_strategy_block(blobs_a[idx])
        _ = c15.decode_strategy_block(blobs_b[idx])
        _ = c15.decode_flac_l8_block(blobs_flac[idx])
    probe_per_blk_sec = (time.perf_counter() - t_p0) / len(probe_indices)
    est_full_sec = probe_per_blk_sec * len(items) * args.rounds
    if est_full_sec <= args.max_full_budget_sec:
        timing_scope = "full_all_558_blocks"
        timed_indices = list(range(len(items)))
    else:
        timing_scope = "first_4_blocks_per_subject"
        timed_indices = [i for i, it in enumerate(items) if it["block"] < 4]
    print(
        f"[PROBE] ~{probe_per_blk_sec*1000:.2f} ms/block (all 7 ops); est {args.rounds} full rounds = {est_full_sec:.1f}s "
        f"(budget={args.max_full_budget_sec:.0f}s) -> scope={timing_scope} ({len(timed_indices)} blocks).",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 3: Fixed-Seed Randomized Interleaved Multi-Round Timing
    # ------------------------------------------------------------------
    timing_rows = []
    # per_round_ds_op[r][ds][op] = total wall_ns
    per_round_ds_op_wall = [defaultdict(lambda: defaultdict(int)) for _ in range(args.rounds)]
    per_round_ds_op_cpu = [defaultdict(lambda: defaultdict(int)) for _ in range(args.rounds)]
    # per_block_op_wall[(ds, sid, blk)][op] = list of wall_ns across rounds
    per_block_op_wall = defaultdict(lambda: defaultdict(list))
    per_block_op_cpu = defaultdict(lambda: defaultdict(list))

    # Build expected lengths for lightweight post-timing sanity check (outside timed window)
    exp_lens = {
        "A_enc": [len(b) for b in blobs_a],
        "B_enc": [len(b) for b in blobs_b],
        "B_dedup_enc": [len(b) for b in blobs_b],
        "FLAC_enc": [len(b) for b in blobs_flac],
    }

    t_bench0 = time.perf_counter()
    for r in range(args.rounds):
        gc.collect()
        rng = np.random.default_rng(args.seed + r)
        tasks = [(idx, op) for idx in timed_indices for op in OPS]
        perm = rng.permutation(len(tasks))
        r_t0 = time.perf_counter()
        for pos in perm:
            idx, op = tasks[int(pos)]
            it = items[idx]
            ds, sid, blk = it["dataset"], it["subject"], it["block"]

            if op == "A_enc":
                x, sr = it["x"], it["sr"]
                w0 = time.perf_counter_ns()
                c0 = time.process_time_ns()
                out = c15.encode_strategy_a(x, sr)
                w1 = time.perf_counter_ns()
                c1 = time.process_time_ns()
                assert len(out) == exp_lens["A_enc"][idx]
            elif op == "B_enc":
                x, sr, ce = it["x"], it["sr"], it["cand_exp"]
                w0 = time.perf_counter_ns()
                c0 = time.process_time_ns()
                out = c15.encode_strategy_b(x, sr, ce)
                w1 = time.perf_counter_ns()
                c1 = time.process_time_ns()
                assert len(out) == exp_lens["B_enc"][idx]
            elif op == "B_dedup_enc":
                x, sr, ce = it["x"], it["sr"], it["cand_exp"]
                w0 = time.perf_counter_ns()
                c0 = time.process_time_ns()
                out = c15.encode_strategy_b_pathdedup(x, sr, ce)
                w1 = time.perf_counter_ns()
                c1 = time.process_time_ns()
                assert len(out) == exp_lens["B_dedup_enc"][idx]
            elif op == "FLAC_enc":
                x, sr = it["x"], it["sr"]
                w0 = time.perf_counter_ns()
                c0 = time.process_time_ns()
                out = c15.encode_flac_l8_block(x, sr)
                w1 = time.perf_counter_ns()
                c1 = time.process_time_ns()
                assert len(out) == exp_lens["FLAC_enc"][idx]
            elif op == "A_dec":
                blob = blobs_a[idx]
                w0 = time.perf_counter_ns()
                c0 = time.process_time_ns()
                rec = c15.decode_strategy_block(blob)
                w1 = time.perf_counter_ns()
                c1 = time.process_time_ns()
                assert rec.shape == it["x"].shape
            elif op == "B_dec":
                blob = blobs_b[idx]
                w0 = time.perf_counter_ns()
                c0 = time.process_time_ns()
                rec = c15.decode_strategy_block(blob)
                w1 = time.perf_counter_ns()
                c1 = time.process_time_ns()
                assert rec.shape == it["x"].shape
            elif op == "FLAC_dec":
                blob = blobs_flac[idx]
                w0 = time.perf_counter_ns()
                c0 = time.process_time_ns()
                rec = c15.decode_flac_l8_block(blob)
                w1 = time.perf_counter_ns()
                c1 = time.process_time_ns()
                assert rec.shape == it["x"].shape

            dw = w1 - w0
            dc = c1 - c0
            per_round_ds_op_wall[r][ds][op] += dw
            per_round_ds_op_cpu[r][ds][op] += dc
            per_block_op_wall[(ds, sid, blk)][op].append(dw)
            per_block_op_cpu[(ds, sid, blk)][op].append(dc)
            timing_rows.append({
                "round": r,
                "dataset": ds,
                "subject": sid,
                "block": blk,
                "op": op,
                "wall_ns": dw,
                "cpu_ns": dc,
            })

        print(
            f"  [ROUND {r+1}/{args.rounds}] finished in {time.perf_counter()-r_t0:.2f}s | "
            f"ECG A/B/FLAC enc = {per_round_ds_op_wall[r]['ECG']['A_enc']/1e6:.1f}/"
            f"{per_round_ds_op_wall[r]['ECG']['B_enc']/1e6:.1f}/"
            f"{per_round_ds_op_wall[r]['ECG']['FLAC_enc']/1e6:.1f} ms | "
            f"chest A/B/FLAC enc = {per_round_ds_op_wall[r]['chest']['A_enc']/1e6:.1f}/"
            f"{per_round_ds_op_wall[r]['chest']['B_enc']/1e6:.1f}/"
            f"{per_round_ds_op_wall[r]['chest']['FLAC_enc']/1e6:.1f} ms",
            flush=True,
        )

    bench_elapsed = time.perf_counter() - t_bench0
    print(f"[TIMING] Completed {args.rounds} randomized interleaved rounds in {bench_elapsed:.2f}s.", flush=True)

    # Save per_block_timing_rounds.csv
    rounds_csv = RESULTS_DIR / "per_block_timing_rounds.csv"
    with rounds_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["round", "dataset", "subject", "block", "op", "wall_ns", "cpu_ns"])
        w.writeheader()
        w.writerows(timing_rows)

    # Save per_block_timing_summary.csv
    blk_sum_rows = []
    outlier_blocks = []
    for idx in timed_indices:
        it = items[idx]
        ds, sid, blk = it["dataset"], it["subject"], it["block"]
        key_b = (ds, sid, blk)
        row = {
            "dataset": ds,
            "subject": sid,
            "block": blk,
            "strategy_a_mode": billing_rows[idx]["strategy_a_mode"],
            "strategy_b_mode": billing_rows[idx]["strategy_b_mode"],
            "saved_b_vs_a_bytes": billing_rows[idx]["saved_b_vs_a_bytes"],
            "same_path_bin_exp": billing_rows[idx]["same_path_bin_exp"],
        }
        for op in OPS:
            arr_ms = np.array(per_block_op_wall[key_b][op], dtype=np.float64) / 1e6
            med = float(np.median(arr_ms))
            mn = float(np.min(arr_ms))
            mx = float(np.max(arr_ms))
            mean = float(np.mean(arr_ms))
            std = float(np.std(arr_ms, ddof=1))
            cv = (100.0 * std / mean) if mean > 0 else 0.0
            ratio = (mx / mn) if mn > 0 else float("inf")
            row[f"{op}_med_ms"] = round(med, 4)
            row[f"{op}_mean_ms"] = round(mean, 4)
            row[f"{op}_min_ms"] = round(mn, 4)
            row[f"{op}_max_ms"] = round(mx, 4)
            row[f"{op}_cv_pct"] = round(cv, 2)
            if ratio > 2.0 and mx > 1.0:
                outlier_blocks.append({
                    "dataset": ds,
                    "subject": sid,
                    "block": blk,
                    "op": op,
                    "min_ms": round(mn, 4),
                    "med_ms": round(med, 4),
                    "max_ms": round(mx, 4),
                    "max_over_min": round(ratio, 2),
                    "runs_ms": [round(float(v), 4) for v in arr_ms],
                })
        blk_sum_rows.append(row)

    blk_sum_csv = RESULTS_DIR / "per_block_timing_summary.csv"
    with blk_sum_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(blk_sum_rows[0].keys()))
        w.writeheader()
        w.writerows(blk_sum_rows)

    # ------------------------------------------------------------------
    # Stage 4: Component Breakdown Timing (Separate Pass)
    # ------------------------------------------------------------------
    print(f"[COMPONENTS] Running {args.comp_rounds}-round component breakdown on {len(timed_indices)} blocks...", flush=True)
    timed_items = [items[i] for i in timed_indices]
    comp_breakdown = run_component_breakdown(timed_items, rounds=args.comp_rounds, seed=args.seed)

    # ------------------------------------------------------------------
    # Stage 5: Dataset-Level, Stability, Cost-per-KiB, and Per-Subject Summaries
    # ------------------------------------------------------------------
    dataset_summary = {}
    stability_report = {}

    for ds in ("ECG", "chest"):
        ds_timed_idx = [i for i in timed_indices if items[i]["dataset"] == ds]
        ds_raw_bytes = sum(int(items[i]["x"].nbytes) for i in ds_timed_idx)
        ds_raw_mib = ds_raw_bytes / (1024.0 * 1024.0)
        ds_raw_mb = ds_raw_bytes / 1e6
        n_blk_timed = len(ds_timed_idx)

        op_stats = {}
        stab_ds = {}
        for op in OPS:
            tot_wall_ms = [per_round_ds_op_wall[r][ds][op] / 1e6 for r in range(args.rounds)]
            tot_cpu_ms = [per_round_ds_op_cpu[r][ds][op] / 1e6 for r in range(args.rounds)]
            med_tot_ms = float(np.median(tot_wall_ms))
            mean_tot_ms = float(np.mean(tot_wall_ms))
            std_tot_ms = float(np.std(tot_wall_ms, ddof=1))
            cv_pct = 100.0 * std_tot_ms / mean_tot_ms if mean_tot_ms > 0 else 0.0
            max_min_ratio = max(tot_wall_ms) / min(tot_wall_ms) if min(tot_wall_ms) > 0 else float("inf")

            # Per-block median distribution (using each block's across-round median)
            blk_meds = np.array(
                [np.median(per_block_op_wall[(ds, items[i]["subject"], items[i]["block"])][op]) / 1e6 for i in ds_timed_idx],
                dtype=np.float64,
            )

            op_stats[op] = {
                "n_blocks_timed": n_blk_timed,
                "raw_bytes_timed": ds_raw_bytes,
                "rounds_total_wall_ms": [round(v, 3) for v in tot_wall_ms],
                "rounds_total_cpu_ms": [round(v, 3) for v in tot_cpu_ms],
                "total_wall_ms_median": round(med_tot_ms, 3),
                "total_wall_ms_mean": round(mean_tot_ms, 3),
                "total_wall_ms_std": round(std_tot_ms, 3),
                "total_wall_ms_min": round(float(min(tot_wall_ms)), 3),
                "total_wall_ms_max": round(float(max(tot_wall_ms)), 3),
                "total_cpu_ms_median": round(float(np.median(tot_cpu_ms)), 3),
                "round_cv_pct": round(cv_pct, 3),
                "round_max_over_min": round(max_min_ratio, 4),
                "per_block_ms_mean_of_total": round(med_tot_ms / n_blk_timed, 4),
                "per_block_ms_median": round(float(np.median(blk_meds)), 4),
                "per_block_ms_p25": round(float(np.percentile(blk_meds, 25)), 4),
                "per_block_ms_p75": round(float(np.percentile(blk_meds, 75)), 4),
                "per_block_ms_p95": round(float(np.percentile(blk_meds, 95)), 4),
                "per_block_ms_min": round(float(np.min(blk_meds)), 4),
                "per_block_ms_max": round(float(np.max(blk_meds)), 4),
                "throughput_mib_s_median": round(ds_raw_mib / (med_tot_ms / 1000.0), 3),
                "throughput_mb_s_median": round(ds_raw_mb / (med_tot_ms / 1000.0), 3),
                "blocks_per_sec_median": round(n_blk_timed / (med_tot_ms / 1000.0), 2),
            }
            stab_ds[op] = {
                "round_cv_pct": round(cv_pct, 3),
                "round_max_over_min": round(max_min_ratio, 4),
                "flagged_unstable_gt5pct_cv": bool(cv_pct > 5.0),
                "rounds_total_wall_ms": [round(v, 3) for v in tot_wall_ms],
            }

        # Cost per KiB saved (paired by round + from round medians)
        saved_ba_bytes = sum(billing_rows[i]["saved_b_vs_a_bytes"] for i in ds_timed_idx)
        saved_af_bytes = sum(billing_rows[i]["saved_a_vs_flac_bytes"] for i in ds_timed_idx)
        saved_bf_bytes = sum(billing_rows[i]["saved_b_vs_flac_bytes"] for i in ds_timed_idx)

        def cost_block(enc_hi: str, enc_lo: str, saved_b: int) -> dict:
            diffs_ms = [
                (per_round_ds_op_wall[r][ds][enc_hi] - per_round_ds_op_wall[r][ds][enc_lo]) / 1e6
                for r in range(args.rounds)
            ]
            med_diff_ms = float(np.median(diffs_ms))
            kib = saved_b / 1024.0
            ms_per_kib_runs = [d / kib for d in diffs_ms] if saved_b > 0 else None
            return {
                "saved_bytes": int(saved_b),
                "saved_kib": round(kib, 6),
                "extra_enc_wall_ms_runs": [round(v, 3) for v in diffs_ms],
                "extra_enc_wall_ms_median": round(med_diff_ms, 3),
                "extra_enc_ratio_median": round(op_stats[enc_hi]["total_wall_ms_median"] / op_stats[enc_lo]["total_wall_ms_median"], 4),
                "cost_ms_per_kib_saved_median": round(med_diff_ms / kib, 3) if saved_b > 0 else None,
                "cost_s_per_kib_saved_median": round((med_diff_ms / 1000.0) / kib, 4) if saved_b > 0 else None,
                "cost_ms_per_byte_saved_median": round(med_diff_ms / saved_b, 4) if saved_b > 0 else None,
                "cost_ms_per_kib_runs": [round(v, 3) for v in ms_per_kib_runs] if ms_per_kib_runs else None,
            }

        dataset_summary[ds] = {
            "timing_scope": timing_scope,
            "n_blocks_timed": n_blk_timed,
            "billing_full": menu_check[ds],
            "ops": op_stats,
            "encoding_cost_per_kib_saved": {
                "B_vs_A": cost_block("B_enc", "A_enc", saved_ba_bytes),
                "B_dedup_vs_A": cost_block("B_dedup_enc", "A_enc", saved_ba_bytes),
                "A_vs_FLAC_L8": cost_block("A_enc", "FLAC_enc", saved_af_bytes),
                "B_vs_FLAC_L8": cost_block("B_enc", "FLAC_enc", saved_bf_bytes),
            },
        }
        stability_report[ds] = stab_ds

    # Per-subject verification table
    subj_rows = []
    for ds in ("ECG", "chest"):
        subjs = sorted({items[i]["subject"] for i in range(len(items)) if items[i]["dataset"] == ds})
        for sid in subjs:
            s_all = [i for i in range(len(items)) if items[i]["dataset"] == ds and items[i]["subject"] == sid]
            s_timed = [i for i in timed_indices if items[i]["dataset"] == ds and items[i]["subject"] == sid]

            raw_b = sum(billing_rows[i]["raw_bytes"] for i in s_all)
            flac_b = sum(billing_rows[i]["flac_l8_bytes"] for i in s_all)
            a_b = sum(billing_rows[i]["strategy_a_bytes"] for i in s_all)
            b_b = sum(billing_rows[i]["strategy_b_bytes"] for i in s_all)
            saved_ba = a_b - b_b
            saved_af = flac_b - a_b
            b_wins = sum(1 for i in s_all if billing_rows[i]["saved_b_vs_a_bytes"] > 0)
            same_path_cnt = sum(billing_rows[i]["same_path_bin_exp"] for i in s_all)

            a_modes = Counter(billing_rows[i]["strategy_a_mode"] for i in s_all)
            b_modes = Counter(billing_rows[i]["strategy_b_mode"] for i in s_all)

            # Per-round subject totals across timed blocks
            op_med_ms = {}
            op_cv_pct = {}
            for op in OPS:
                r_tots = []
                for r in range(args.rounds):
                    r_sum = sum(
                        per_block_op_wall[(ds, sid, items[i]["block"])][op][r]
                        for i in s_timed
                    ) / 1e6
                    r_tots.append(r_sum)
                op_med_ms[op] = float(np.median(r_tots))
                mean_r = float(np.mean(r_tots))
                op_cv_pct[op] = (100.0 * float(np.std(r_tots, ddof=1)) / mean_r) if mean_r > 0 else 0.0

            # Paired extra time on timed blocks
            extra_ba_ms = float(np.median([
                sum(
                    per_block_op_wall[(ds, sid, items[i]["block"])]["B_enc"][r]
                    - per_block_op_wall[(ds, sid, items[i]["block"])]["A_enc"][r]
                    for i in s_timed
                ) / 1e6
                for r in range(args.rounds)
            ]))
            extra_bd_a_ms = float(np.median([
                sum(
                    per_block_op_wall[(ds, sid, items[i]["block"])]["B_dedup_enc"][r]
                    - per_block_op_wall[(ds, sid, items[i]["block"])]["A_enc"][r]
                    for i in s_timed
                ) / 1e6
                for r in range(args.rounds)
            ]))
            extra_af_ms = float(np.median([
                sum(
                    per_block_op_wall[(ds, sid, items[i]["block"])]["A_enc"][r]
                    - per_block_op_wall[(ds, sid, items[i]["block"])]["FLAC_enc"][r]
                    for i in s_timed
                ) / 1e6
                for r in range(args.rounds)
            ]))

            saved_ba_timed = sum(billing_rows[i]["saved_b_vs_a_bytes"] for i in s_timed)
            saved_af_timed = sum(billing_rows[i]["saved_a_vs_flac_bytes"] for i in s_timed)

            subj_rows.append({
                "dataset": ds,
                "subject": sid,
                "n_blocks_full": len(s_all),
                "n_blocks_timed": len(s_timed),
                "raw_bytes": raw_b,
                "flac_l8_bytes": flac_b,
                "strategy_a_bytes": a_b,
                "strategy_b_bytes": b_b,
                "saved_b_vs_a_bytes": saved_ba,
                "saved_a_vs_flac_bytes": saved_af,
                "b_wins_blocks": b_wins,
                "same_path_blocks": same_path_cnt,
                "a_win_flac": a_modes.get("flac_l8", 0),
                "a_win_rice_bin": a_modes.get("rice_bin_32", 0),
                "a_win_huff_bin": a_modes.get("huff_bin_32", 0),
                "b_win_rice_exp": b_modes.get("rice_exp_32", 0),
                "b_win_huff_exp": b_modes.get("huff_exp_32", 0),
                "flac_enc_ms_med": round(op_med_ms["FLAC_enc"], 3),
                "a_enc_ms_med": round(op_med_ms["A_enc"], 3),
                "b_enc_ms_med": round(op_med_ms["B_enc"], 3),
                "b_dedup_enc_ms_med": round(op_med_ms["B_dedup_enc"], 3),
                "flac_dec_ms_med": round(op_med_ms["FLAC_dec"], 3),
                "a_dec_ms_med": round(op_med_ms["A_dec"], 3),
                "b_dec_ms_med": round(op_med_ms["B_dec"], 3),
                "a_enc_cv_pct": round(op_cv_pct["A_enc"], 2),
                "b_enc_cv_pct": round(op_cv_pct["B_enc"], 2),
                "extra_enc_b_minus_a_ms": round(extra_ba_ms, 3),
                "extra_enc_bdedup_minus_a_ms": round(extra_bd_a_ms, 3),
                "extra_enc_a_minus_flac_ms": round(extra_af_ms, 3),
                "cost_ms_per_kib_b_vs_a": round(extra_ba_ms / (saved_ba_timed / 1024.0), 2) if saved_ba_timed > 0 else "INF",
                "cost_ms_per_kib_a_vs_flac": round(extra_af_ms / (saved_af_timed / 1024.0), 2) if saved_af_timed > 0 else "INF",
            })

    subj_csv = RESULTS_DIR / "per_subject_summary.csv"
    with subj_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(subj_rows[0].keys()))
        w.writeheader()
        w.writerows(subj_rows)

    # Sort outliers by ratio descending
    outlier_blocks.sort(key=lambda r: r["max_over_min"], reverse=True)

    summary_payload = {
        "experiment": "R15",
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
        "timing_scope": timing_scope,
        "hardware_env": hw_env,
        "input_hashes": input_hashes,
        "warmup_sec_excluded": round(warmup_sec, 3),
        "total_script_sec": round(time.perf_counter() - t_start, 2),
        "verification": {
            "r12_r02_estimation_audit": "Verified 0 code-length estimates: all 5 candidates serialize real bit-exact decodable bitstreams.",
            "direct_unshared_parity_subjects_checked": parity_checked,
            "total_bitexact_decode_assertions": total_bitexact_checks,
            "bitexact_failures": 0,
            "matches_audit_menu_bound_discount0": True,
        },
        "datasets": dataset_summary,
        "stability": {
            "by_dataset_op": stability_report,
            "block_outliers_gt2x_and_gt1ms_count": len(outlier_blocks),
            "top_20_block_outliers": outlier_blocks[:20],
        },
        "component_breakdown": comp_breakdown,
    }

    sum_json = RESULTS_DIR / "timing_summary.json"
    sum_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Write errors.log (explicit clean record if 0 errors, plus stability warnings if any)
    err_lines = [
        f"R15 Run Timestamp: {summary_payload['timestamp_local']}",
        "Fatal errors: 0",
        f"Bit-exact decode failures: 0 / {total_bitexact_checks}",
        f"audit/menu_bound.csv (discount=0) mismatches: 0",
    ]
    unstable_ops = []
    for ds in ("ECG", "chest"):
        for op, st in stability_report[ds].items():
            if st["flagged_unstable_gt5pct_cv"]:
                unstable_ops.append(f"{ds}/{op}: CV={st['round_cv_pct']:.2f}% runs={st['rounds_total_wall_ms']}")
    if unstable_ops:
        err_lines.append("Timing stability warnings (round CV > 5%):")
        err_lines.extend("  - " + s for s in unstable_ops)
    else:
        err_lines.append("Timing stability warnings (round CV > 5%): 0")
    err_lines.append(f"Per-block outlier count (max/min > 2.0 and max > 1.0 ms): {len(outlier_blocks)}")
    (LOGS_DIR / "errors.log").write_text("\n".join(err_lines) + "\n", encoding="utf-8")

    # Print concise final summary
    print("\n=== R15 Concise Summary ===", flush=True)
    for ds in ("ECG", "chest"):
        d = dataset_summary[ds]
        ops = d["ops"]
        c_ba = d["encoding_cost_per_kib_saved"]["B_vs_A"]
        c_bda = d["encoding_cost_per_kib_saved"]["B_dedup_vs_A"]
        c_af = d["encoding_cost_per_kib_saved"]["A_vs_FLAC_L8"]
        print(f"\n[{ds}] ({d['n_blocks_timed']} blocks, raw={d['billing_full']['raw_bytes']:,} B):", flush=True)
        for op in OPS:
            o = ops[op]
            print(
                f"  {op:12s}: tot={o['total_wall_ms_median']:8.2f} ms (CV={o['round_cv_pct']:4.2f}%) | "
                f"blk_med={o['per_block_ms_median']:6.3f} ms | {o['throughput_mib_s_median']:7.2f} MiB/s",
                flush=True,
            )
        print(
            f"  Cost B vs A       : +{c_ba['extra_enc_wall_ms_median']:.2f} ms for {c_ba['saved_bytes']} B ({c_ba['saved_kib']:.4f} KiB) "
            f"=> {c_ba['cost_ms_per_kib_saved_median']:,.1f} ms/KiB ({c_ba['cost_s_per_kib_saved_median']:.2f} s/KiB)",
            flush=True,
        )
        print(
            f"  Cost B_dedup vs A : +{c_bda['extra_enc_wall_ms_median']:.2f} ms for {c_bda['saved_bytes']} B ({c_bda['saved_kib']:.4f} KiB) "
            f"=> {c_bda['cost_ms_per_kib_saved_median']:,.1f} ms/KiB ({c_bda['cost_s_per_kib_saved_median']:.2f} s/KiB)",
            flush=True,
        )
        print(
            f"  Cost A vs FLAC L8 : +{c_af['extra_enc_wall_ms_median']:.2f} ms for {c_af['saved_bytes']} B ({c_af['saved_kib']:.4f} KiB) "
            f"=> {c_af['cost_ms_per_kib_saved_median']:,.1f} ms/KiB ({c_af['cost_s_per_kib_saved_median']:.2f} s/KiB)",
            flush=True,
        )
    print(f"\nDone in {summary_payload['total_script_sec']:.2f}s. All outputs saved under real/r15/.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        (LOGS_DIR / "errors.log").write_text(tb, encoding="utf-8")
        print(tb, file=sys.stderr, flush=True)
        sys.exit(1)

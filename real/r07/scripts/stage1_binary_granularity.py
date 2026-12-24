"""
R07 Stage 1: Compact Binary {0,1} Path Codec & Granularity-vs-Periodicity Disentanglement
on MIT-BIH Dev Set [100, 101, 102] ONLY.

Measures:
  - Fixed 1st/2nd order diff baselines (delta1_only, delta2_only, base_4096_exact_min)
  - Binary {0, 1} shared & per-column selection across S in {8, 16, 32, 64, 128, 4096}
    with dp=0 (greedy, bitmap-aligned) and dp=6.0 (R02 dp_c, RLE-aligned)
  - Path codec ablation: compact binary path (const/bitmap/byte-RLE/gamma-RLE + XOR) vs
    no-XOR vs legacy encode_paths_u16_smart on identical binary paths
  - Original full-lag {0, 1, 140..460} (m2 shared, m3 indep_joint, standalone & fallback)
    with segment-level usage breakdown (% delta2, % delta1, % periodic)
  - 100% bit-exact decode verification on every block of every method
  - Repeated encode & decode timing (R=9 rotated rounds perf_counter_ns + batch process_time_ns)

Strict constraints:
  - Writes ONLY under real/r07/
  - Reads ONLY dev records 100, 101, 102
  - Local CPU only, single-thread BLAS/OMP/Numba
"""

import csv
import gc
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R07_DIR = SCRIPT_DIR.parent
RESULTS_DIR = R07_DIR / "results"
LOGS_DIR = R07_DIR / "logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import r07_codecs as c  # noqa: E402
import task3_eval_mitbih as e  # noqa: E402

GRANULARITIES = [8, 16, 32, 64, 128, 4096]
N_REPEATS = 9


def summarize_ns(arr_ns):
    a = np.asarray(arr_ns, dtype=np.float64) / 1e6  # ms
    q25, q50, q75 = np.percentile(a, [25, 50, 75])
    return {
        "sum_ms": float(np.sum(a)),
        "mean_ms": float(np.mean(a)),
        "median_ms": float(q50),
        "iqr_ms": float(q75 - q25),
        "min_ms": float(np.min(a)),
        "max_ms": float(np.max(a)),
    }


def make_method_registry(orig_lut):
    """Build ordered list of (name, meta_dict, encode_fn) to evaluate & time."""
    methods = []

    # 1. Fixed 1st / 2nd order diff baselines
    def enc_d1(x):
        blob, bd = e.encode_int_block(x, e.INT_M_DELTA1, e.ENT_BITLEN_HUFF)
        return blob, {
            "total_bytes": len(blob),
            "header_bytes": bd["header_bytes"],
            "path_bytes": 0,
            "residual_bytes": bd["residual_bytes"],
            "selector_bytes": 0,
            "frac_d1": 1.0,
            "frac_d2": 0.0,
            "frac_periodic": 0.0,
            "n_switches": 0,
        }

    def enc_d2(x):
        blob, bd = e.encode_int_block(x, e.INT_M_DELTA2, e.ENT_BITLEN_HUFF)
        return blob, {
            "total_bytes": len(blob),
            "header_bytes": bd["header_bytes"],
            "path_bytes": 0,
            "residual_bytes": bd["residual_bytes"],
            "selector_bytes": 0,
            "frac_d1": 0.0,
            "frac_d2": 1.0,
            "frac_periodic": 0.0,
            "n_switches": 0,
        }

    def enc_base_exact_min(x):
        b0, bd0 = e.encode_int_block(x, e.INT_M_DELTA1, e.ENT_BITLEN_HUFF)
        b1, bd1 = e.encode_int_block(x, e.INT_M_DELTA2, e.ENT_BITLEN_HUFF)
        if len(b0) <= len(b1):
            blob = bytes([0]) + b0
            bd = bd0
            is_d1 = 1.0
        else:
            blob = bytes([1]) + b1
            bd = bd1
            is_d1 = 0.0
        return blob, {
            "total_bytes": len(blob),
            "header_bytes": bd["header_bytes"],
            "path_bytes": 0,
            "residual_bytes": bd["residual_bytes"],
            "selector_bytes": 1,
            "frac_d1": is_d1,
            "frac_d2": 1.0 - is_d1,
            "frac_periodic": 0.0,
            "n_switches": 0,
        }

    methods.append(("delta1_only", {"group": "fixed_diff", "seg_len": 4096, "scope": "fixed", "dp": 0.0}, enc_d1))
    methods.append(("delta2_only", {"group": "fixed_diff", "seg_len": 4096, "scope": "fixed", "dp": 0.0}, enc_d2))
    methods.append(("base_4096_exact_min", {"group": "fixed_diff", "seg_len": 4096, "scope": "shared", "dp": 0.0}, enc_base_exact_min))

    # 2. Binary {0, 1} granularity sweep (shared & per-col, dp=0 and dp=6.0)
    for S in GRANULARITIES:
        pen_list = [0.0] if S == 4096 else [0.0, 6.0]
        for per_col in (False, True):
            scope = "percol" if per_col else "shared"
            for pen in pen_list:
                tag = f"bin01_{scope}_s{S}_dp{int(pen)}"

                def _make_bin_fn(seg_len=S, pc=per_col, sw=pen):
                    def _fn(x):
                        blob, bd = c.encode_r07_bin01(x, seg_len, pc, sw, orig_lut, allow_xor_joint=True, use_u16_smart_path=False)
                        bd["selector_bytes"] = 0
                        bd["frac_d2"] = 1.0 - bd["frac_d1"]
                        bd["frac_periodic"] = 0.0
                        return blob, bd
                    return _fn

                methods.append((tag, {"group": f"bin01_{scope}", "seg_len": S, "scope": scope, "dp": pen}, _make_bin_fn()))

    # 3. Original full lag {0, 1, 140..460} at S=32, dp=(6, 15)
    def enc_full_m2(x):
        blob, bd = c.encode_r07_full_lag_lut(x, per_col=False, cost_lut=orig_lut, seg_len=32, lag_min=140, lag_max=460, dp_c=6.0, dp_j=15.0)
        bd["selector_bytes"] = 0
        return blob, bd

    def enc_full_m3(x):
        blob, bd = c.encode_r07_full_lag_lut(x, per_col=True, cost_lut=orig_lut, seg_len=32, lag_min=140, lag_max=460, dp_c=6.0, dp_j=15.0)
        bd["selector_bytes"] = 0
        return blob, bd

    methods.append(("full_lag_m2_shared_s32", {"group": "full_lag", "seg_len": 32, "scope": "shared", "dp": 6.0}, enc_full_m2))
    methods.append(("full_lag_m3_percol_s32", {"group": "full_lag", "seg_len": 32, "scope": "percol", "dp": 6.0}, enc_full_m3))

    return methods


def main():
    t_wall0 = time.perf_counter()
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=== R07 Stage 1: Compact Binary Path Codec & Granularity-vs-Periodicity Disentanglement ===")
    env_info = {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "dev_records_only": c.DEV_RECORDS,
        "n_repeats": N_REPEATS,
    }
    log(f"Environment: {json.dumps(env_info, ensure_ascii=False)}")

    blocks, verified_hashes = c.load_dev_ecg_blocks()
    log(f"Verified SHA-256 for {len(verified_hashes)} dev files (100/101/102 only); loaded {len(blocks)} blocks.")

    t_w0 = time.perf_counter()
    c.run_parity_checks_and_warmup(blocks[0]["x"])
    log(f"Parity checks & Numba JIT warmup PASSED in {time.perf_counter() - t_w0:.2f}s.")

    orig_lut = c.make_orig_cost_lut()
    methods = make_method_registry(orig_lut)
    n_methods = len(methods)
    n_blocks = len(blocks)
    raw_total_bytes = sum(int(b["x"].nbytes) for b in blocks)
    total_vals = sum(int(b["x"].size) for b in blocks)

    # Verify exact parity of full_lag_m2 and full_lag_m3 against task3_eval_mitbih.encode_int_block
    for bi in (0, 32, 64):
        x = blocks[bi]["x"]
        b_ref2, _ = e.encode_int_block(x, e.INT_M_SHARED_VAR, e.ENT_BITLEN_HUFF, seg_len=32, lag_min=140, lag_max=460, dp_c=6.0, dp_j=15.0, include_delta2_in_cand=True)
        b_new2, _ = c.encode_r07_full_lag_lut(x, False, orig_lut)
        assert b_ref2 == b_new2, f"m2 byte parity mismatch on block {bi}!"
        b_ref3, _ = e.encode_int_block(x, e.INT_M_INDEP_JOINT, e.ENT_BITLEN_HUFF, seg_len=32, lag_min=140, lag_max=460, dp_c=6.0, dp_j=15.0, include_delta2_in_cand=True)
        b_new3, _ = c.encode_r07_full_lag_lut(x, True, orig_lut)
        assert b_ref3 == b_new3, f"m3 byte parity mismatch on block {bi}!"
    log("Verified 100% byte-for-byte parity of full_lag m2/m3 vs task3_eval_mitbih.")

    # Step 1: Full encode + bit-exact decode verification & byte/mode accounting
    log(f"\n--- Step 1: Encode & Bit-Exact Decode Audit ({n_methods} methods x {n_blocks} blocks = {n_methods*n_blocks} streams) ---")
    per_method_blobs = {}
    per_method_bds = {}
    decode_checks = 0

    for mname, mmeta, enc_fn in methods:
        blobs = []
        bds = []
        for blk in blocks:
            x = blk["x"]
            blob, bd = enc_fn(x)
            rec = c.decode_any_block(blob)
            assert c.verify_exact(x, rec), f"Bit-exact FAILED: {mname} {blk['subject']}-{blk['block_idx']}"
            decode_checks += 1
            blobs.append(blob)
            bds.append(bd)
        per_method_blobs[mname] = blobs
        per_method_bds[mname] = bds
    log(f"Bit-exact decode audit PASSED: {decode_checks}/{n_methods*n_blocks} streams (0 failures).")

    # Step 2: Path codec ablation on binary {0,1} paths (compact vs no-XOR vs legacy encode_paths_u16_smart)
    log("\n--- Step 2: Path Codec Ablation (Compact Binary vs No-XOR vs Legacy u16_smart) ---")
    path_ablation = []
    for S in GRANULARITIES:
        pen_list = [0.0] if S == 4096 else [0.0, 6.0]
        for per_col in (False, True):
            scope = "percol" if per_col else "shared"
            for pen in pen_list:
                tag = f"bin01_{scope}_s{S}_dp{int(pen)}"
                compact_path_b = sum(bd["path_bytes"] for bd in per_method_bds[tag])
                compact_tot_b = sum(bd["total_bytes"] for bd in per_method_bds[tag])
                # Mode distribution
                m0_cnt = Counter()
                m1_cnt = Counter()
                xor_cnt = 0
                for bd in per_method_bds[tag]:
                    pm = bd.get("path_meta", {})
                    if "mode0" in pm:
                        m0_cnt[pm["mode0"]] += 1
                    if "mode1" in pm:
                        m1_cnt[pm["mode1"]] += 1
                    xor_cnt += int(pm.get("xor_joint", 0))

                # No-XOR (only differs for percol)
                noxor_path_b = compact_path_b
                if per_col:
                    noxor_path_b = 0
                    for blk in blocks:
                        bl, bd = c.encode_r07_bin01(blk["x"], S, True, pen, orig_lut, allow_xor_joint=False, use_u16_smart_path=False)
                        assert c.verify_exact(blk["x"], c.decode_any_block(bl))
                        noxor_path_b += bd["path_bytes"]

                # Legacy u16_smart on exact same binary paths
                legacy_path_b = 0
                legacy_tot_b = 0
                for blk in blocks:
                    bl, bd = c.encode_r07_bin01(blk["x"], S, per_col, pen, orig_lut, allow_xor_joint=False, use_u16_smart_path=True)
                    assert c.verify_exact(blk["x"], c.decode_any_block(bl))
                    legacy_path_b += bd["path_bytes"]
                    legacy_tot_b += bd["total_bytes"]

                rec = {
                    "method": tag,
                    "seg_len": S,
                    "scope": scope,
                    "dp": pen,
                    "compact_path_bytes": compact_path_b,
                    "noxor_path_bytes": noxor_path_b,
                    "legacy_u16_smart_path_bytes": legacy_path_b,
                    "path_saved_vs_legacy_bytes": legacy_path_b - compact_path_b,
                    "xor_saved_bytes": noxor_path_b - compact_path_b,
                    "xor_used_blocks": xor_cnt,
                    "compact_total_bytes": compact_tot_b,
                    "legacy_total_bytes": legacy_tot_b,
                    "mode0_counts": dict(m0_cnt),
                    "mode1_counts": dict(m1_cnt),
                }
                path_ablation.append(rec)
                log(
                    f"  {tag:24s} | path: compact={compact_path_b:5d}B (noXOR={noxor_path_b:5d}B, xor_blks={xor_cnt:2d}) "
                    f"vs legacy_u16={legacy_path_b:5d}B (saved {legacy_path_b - compact_path_b:+5d}B) | modes0={dict(m0_cnt)}"
                )

    # Step 3: Repeated Encode & Decode Timing (R=9 rotated rounds, perf_counter_ns)
    log(f"\n--- Step 3: Repeated Encode & Decode Timing (R={N_REPEATS} rotated rounds) ---")
    enc_ns = {m[0]: np.zeros((N_REPEATS, n_blocks), dtype=np.int64) for m in methods}
    dec_ns = {m[0]: np.zeros((N_REPEATS, n_blocks), dtype=np.int64) for m in methods}

    gc.collect()
    for r in range(N_REPEATS):
        order = methods[r % n_methods:] + methods[:r % n_methods]
        for mname, _, enc_fn in order:
            blobs = per_method_blobs[mname]
            for bi, blk in enumerate(blocks):
                x = blk["x"]
                t0 = time.perf_counter_ns()
                _b, _ = enc_fn(x)
                t1 = time.perf_counter_ns()
                enc_ns[mname][r, bi] = t1 - t0

                t2 = time.perf_counter_ns()
                _y = c.decode_any_block(blobs[bi])
                t3 = time.perf_counter_ns()
                dec_ns[mname][r, bi] = t3 - t2
        log(f"  Completed timing round {r + 1}/{N_REPEATS} (elapsed {time.perf_counter() - t_wall0:.1f}s)")

    # Step 4: Batch continuous process_time_ns cross-check on representative methods
    log("\n--- Step 4: Batch process_time_ns CPU Cross-Check ---")
    batch_targets = [
        ("delta1_only", 30),
        ("delta2_only", 30),
        ("base_4096_exact_min", 15),
        ("bin01_shared_s32_dp0", 25),
        ("bin01_shared_s32_dp6", 25),
        ("bin01_percol_s32_dp0", 25),
        ("bin01_percol_s32_dp6", 25),
        ("bin01_shared_s16_dp6", 25),
        ("bin01_percol_s16_dp6", 25),
        ("bin01_shared_s8_dp6", 20),
        ("bin01_percol_s8_dp6", 20),
        ("bin01_shared_s4096_dp0", 25),
        ("bin01_percol_s4096_dp0", 25),
        ("full_lag_m2_shared_s32", 2),
        ("full_lag_m3_percol_s32", 2),
    ]
    method_map = {m[0]: m[2] for m in methods}
    batch_cpu_audit = {}
    for mname, n_iters in batch_targets:
        enc_fn = method_map[mname]
        blobs = per_method_blobs[mname]
        # Encode batch
        p0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        for _ in range(n_iters):
            for blk in blocks:
                enc_fn(blk["x"])
        c1 = time.process_time_ns()
        p1 = time.perf_counter_ns()
        enc_perf_ms = (p1 - p0) / 1e6 / n_iters
        enc_cpu_ms = (c1 - c0) / 1e6 / n_iters

        # Decode batch
        d_iters = max(n_iters, 20)
        p2 = time.perf_counter_ns()
        c2 = time.process_time_ns()
        for _ in range(d_iters):
            for bl in blobs:
                c.decode_any_block(bl)
        c3 = time.process_time_ns()
        p3 = time.perf_counter_ns()
        dec_perf_ms = (p3 - p2) / 1e6 / d_iters
        dec_cpu_ms = (c3 - c2) / 1e6 / d_iters

        med_enc_ms = float(np.sum(np.median(enc_ns[mname], axis=0)) / 1e6)
        med_dec_ms = float(np.sum(np.median(dec_ns[mname], axis=0)) / 1e6)
        batch_cpu_audit[mname] = {
            "enc_iters": n_iters,
            "enc_batch_perf_ms": enc_perf_ms,
            "enc_batch_cpu_ms": enc_cpu_ms,
            "enc_med_perf_ms": med_enc_ms,
            "enc_cpu_over_med": enc_cpu_ms / med_enc_ms if med_enc_ms > 0 else None,
            "dec_iters": d_iters,
            "dec_batch_perf_ms": dec_perf_ms,
            "dec_batch_cpu_ms": dec_cpu_ms,
            "dec_med_perf_ms": med_dec_ms,
            "dec_cpu_over_med": dec_cpu_ms / med_dec_ms if med_dec_ms > 0 else None,
        }
        log(
            f"  [BatchCPU] {mname:24s} | enc: cpu={enc_cpu_ms:7.2f}ms med={med_enc_ms:7.2f}ms (ratio={enc_cpu_ms/med_enc_ms:.3f}) | "
            f"dec: cpu={dec_cpu_ms:6.2f}ms med={med_dec_ms:6.2f}ms (ratio={dec_cpu_ms/med_dec_ms:.3f})"
        )

    # Step 5: Aggregate Summaries & Decomposition vs base_4096_exact_min
    base_bytes_per_block = np.array([bd["total_bytes"] for bd in per_method_bds["base_4096_exact_min"]], dtype=np.int64)
    base_total_bytes = int(base_bytes_per_block.sum())
    base_enc_ms = float(np.sum(np.median(enc_ns["base_4096_exact_min"], axis=0)) / 1e6)
    base_dec_ms = float(np.sum(np.median(dec_ns["base_4096_exact_min"], axis=0)) / 1e6)

    # Also compute exact R04/R06 fallback aggregates for m2, m3, and best_0123 (+1B selector)
    b_d1 = np.array([bd["total_bytes"] for bd in per_method_bds["delta1_only"]], dtype=np.int64)
    b_d2 = np.array([bd["total_bytes"] for bd in per_method_bds["delta2_only"]], dtype=np.int64)
    b_m2 = np.array([bd["total_bytes"] for bd in per_method_bds["full_lag_m2_shared_s32"]], dtype=np.int64)
    b_m3 = np.array([bd["total_bytes"] for bd in per_method_bds["full_lag_m3_percol_s32"]], dtype=np.int64)
    fb_m2_total = int(np.minimum(np.minimum(b_d1, b_d2), b_m2).sum() + n_blocks)
    fb_m3_total = int(np.minimum(np.minimum(b_d1, b_d2), b_m3).sum() + n_blocks)
    fb_best_0123_total = int(np.minimum(np.minimum(b_d1, b_d2), np.minimum(b_m2, b_m3)).sum() + n_blocks)

    log("\n--- Step 5: Summary Table (96 Dev Blocks: 100/101/102) ---")
    summary_rows = []
    per_block_rows = []

    for mname, mmeta, _ in methods:
        bds = per_method_bds[mname]
        b_arr = np.array([bd["total_bytes"] for bd in bds], dtype=np.int64)
        hdr_b = int(sum(bd["header_bytes"] for bd in bds))
        sel_b = int(sum(bd["selector_bytes"] for bd in bds))
        path_b = int(sum(bd["path_bytes"] for bd in bds))
        res_b = int(sum(bd["residual_bytes"] for bd in bds))
        tot_b = int(b_arr.sum())
        bpv = 8.0 * tot_b / total_vals
        ratio_i16 = raw_total_bytes / tot_b
        gain_vs_base_b = base_total_bytes - tot_b
        gain_vs_base_pct = 100.0 * gain_vs_base_b / base_total_bytes

        # Fallback-guarded check (if we add +1B selector and take min with d1/d2)
        fb_tot_b = int(np.minimum(np.minimum(b_d1, b_d2), b_arr).sum() + n_blocks)
        n_worse_than_base = int(np.sum(b_arr > base_bytes_per_block))
        n_strict_better_base = int(np.sum(b_arr < base_bytes_per_block))

        # Per-subject bytes
        subj_bytes = {}
        subj_gain_pct = {}
        for s in c.DEV_RECORDS:
            idx = [i for i, blk in enumerate(blocks) if blk["subject"] == s]
            sb = int(b_arr[idx].sum())
            sbase = int(base_bytes_per_block[idx].sum())
            subj_bytes[s] = sb
            subj_gain_pct[s] = 100.0 * (sbase - sb) / sbase

        # Timings (per-block median across R=9, summed over 96 blocks)
        enc_med_blk = np.median(enc_ns[mname], axis=0)
        dec_med_blk = np.median(dec_ns[mname], axis=0)
        enc_sum_ms = float(np.sum(enc_med_blk) / 1e6)
        dec_sum_ms = float(np.sum(dec_med_blk) / 1e6)
        enc_mean_sum_ms = float(np.sum(np.mean(enc_ns[mname], axis=0)) / 1e6)
        dec_mean_sum_ms = float(np.sum(np.mean(dec_ns[mname], axis=0)) / 1e6)
        enc_mb_s = (raw_total_bytes / 1e6) / (enc_sum_ms / 1e3)
        dec_mb_s = (raw_total_bytes / 1e6) / (dec_sum_ms / 1e3)

        frac_d1 = float(np.mean([bd["frac_d1"] for bd in bds]))
        frac_d2 = float(np.mean([bd["frac_d2"] for bd in bds]))
        frac_per = float(np.mean([bd["frac_periodic"] for bd in bds]))
        mean_sw = float(np.mean([bd["n_switches"] for bd in bds]))

        row = {
            "method": mname,
            "group": mmeta["group"],
            "seg_len": mmeta["seg_len"],
            "scope": mmeta["scope"],
            "dp": mmeta["dp"],
            "total_bytes": tot_b,
            "header_bytes": hdr_b,
            "selector_bytes": sel_b,
            "path_bytes": path_b,
            "residual_bytes": res_b,
            "bits_per_val": round(bpv, 5),
            "ratio_vs_int16": round(ratio_i16, 4),
            "gain_vs_base_bytes": gain_vs_base_b,
            "gain_vs_base_pct": round(gain_vs_base_pct, 4),
            "fb_guarded_total_bytes": fb_tot_b,
            "fb_guarded_gain_pct": round(100.0 * (base_total_bytes - fb_tot_b) / base_total_bytes, 4),
            "blocks_better_base": n_strict_better_base,
            "blocks_worse_base": n_worse_than_base,
            "subj_100_bytes": subj_bytes["100"],
            "subj_101_bytes": subj_bytes["101"],
            "subj_102_bytes": subj_bytes["102"],
            "subj_100_gain_pct": round(subj_gain_pct["100"], 4),
            "subj_101_gain_pct": round(subj_gain_pct["101"], 4),
            "subj_102_gain_pct": round(subj_gain_pct["102"], 4),
            "enc_med_ms": round(enc_sum_ms, 3),
            "enc_mean_ms": round(enc_mean_sum_ms, 3),
            "enc_vs_base_x": round(enc_sum_ms / base_enc_ms, 3),
            "enc_mb_s": round(enc_mb_s, 2),
            "dec_med_ms": round(dec_sum_ms, 3),
            "dec_mean_ms": round(dec_mean_sum_ms, 3),
            "dec_vs_base_x": round(dec_sum_ms / base_dec_ms, 3),
            "dec_mb_s": round(dec_mb_s, 2),
            "frac_d1": round(frac_d1, 4),
            "frac_d2": round(frac_d2, 4),
            "frac_periodic": round(frac_per, 4),
            "mean_switches_per_block": round(mean_sw, 2),
        }
        summary_rows.append(row)
        log(
            f"  {mname:24s} | {tot_b:7d}B ({bpv:.4f}b/v) | vs_base={gain_vs_base_pct:+6.3f}% ({gain_vs_base_b:+6d}B) | "
            f"hdr={hdr_b:4d} path={path_b:5d} res={res_b:6d} | "
            f"enc={enc_sum_ms:7.2f}ms ({enc_mb_s:5.1f}MB/s) dec={dec_sum_ms:6.2f}ms | "
            f"d1={100*frac_d1:4.1f}% d2={100*frac_d2:4.1f}% per={100*frac_per:4.1f}%"
        )

        # Save per-block rows
        for bi, blk in enumerate(blocks):
            bd = bds[bi]
            per_block_rows.append({
                "method": mname,
                "subject": blk["subject"],
                "block_idx": blk["block_idx"],
                "total_bytes": bd["total_bytes"],
                "header_bytes": bd["header_bytes"],
                "selector_bytes": bd["selector_bytes"],
                "path_bytes": bd["path_bytes"],
                "residual_bytes": bd["residual_bytes"],
                "gain_vs_base_bytes": int(base_bytes_per_block[bi] - bd["total_bytes"]),
                "enc_med_ns": int(enc_med_blk[bi]),
                "dec_med_ns": int(dec_med_blk[bi]),
                "frac_d1": round(bd["frac_d1"], 4),
                "frac_d2": round(bd["frac_d2"], 4),
                "frac_periodic": round(bd["frac_periodic"], 4),
                "n_switches": bd["n_switches"],
            })

    # Write CSVs and JSON
    with (RESULTS_DIR / "stage1_methods_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with (RESULTS_DIR / "stage1_per_block.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_block_rows[0].keys()))
        w.writeheader()
        w.writerows(per_block_rows)

    full_summary = {
        "env": env_info,
        "verified_hashes": verified_hashes,
        "dataset_stats": {
            "n_blocks": n_blocks,
            "total_vals": total_vals,
            "raw_int16_bytes": raw_total_bytes,
            "base_4096_exact_min_bytes": base_total_bytes,
            "r04_r06_ref_fb_m2_bytes": fb_m2_total,
            "r04_r06_ref_fb_m3_bytes": fb_m3_total,
            "r04_r06_ref_fb_best0123_bytes": fb_best_0123_total,
        },
        "decode_checks_passed": decode_checks,
        "path_ablation": path_ablation,
        "batch_cpu_audit": batch_cpu_audit,
        "methods": summary_rows,
        "elapsed_sec": round(time.perf_counter() - t_wall0, 2),
    }
    (RESULTS_DIR / "stage1_summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(f"\nStage 1 complete in {time.perf_counter() - t_wall0:.2f}s. Saved CSV/JSON to {RESULTS_DIR}.")
    (LOGS_DIR / "stage1.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

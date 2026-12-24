"""
R07 Stage 3: Matched-Bitrate CPU / Pareto Analysis, Explicit Disadvantage Audit,
and Low-Cost Fixed Small-Lag / Non-Periodic Local Predictor Controls
on MIT-BIH Dev Set [100, 101, 102] ONLY.

Evaluates:
  1. Non-periodic single-predictor controls (damped_d2_only, delta3_only) and
     low-cost multi-candidate non-periodic controls at S=16 and S=32 (shared & percol):
       - Small fixed lags: {0, 1, 2} and {0, 1, 2, 3, 4}
       - Local linear predictors: {d2, d1, damped_0.5}, {d2, d1, damped_0.5, d3},
         {d2, d1, damped_0.5, mean2, damped_0.75}
     All using strict Dev LORO Huffman cost LUTs, compact small-alphabet path coding,
     100% bit-exact decode verification, and R=9 repeated + batch process_time_ns timing.
  2. Same-run cross-backend controls (min(d1, d2) + zstd-3, zlib-6, lzma-6) for complete
     rate-CPU Pareto context.
  3. Residual-only vs full-billed decomposition separating:
       (a) block->segment granularity effect ({0,1} at S=32 vs S=4096)
       (b) compact path coding effect (binary path vs u16_smart)
       (c) LORO Huffman cost correction effect
       (d) true marginal residual power of periodic lags {140..460} even if path were free
  4. Explicit Disadvantage & Failure-Mode Audit (per-record 100/101/102 breakdown,
     per-block losses vs base and vs full_lag, matched-bitrate CPU ratios, encode/decode
     overhead vs delta1_only and zstd-3, granularity extremes, LORO variance).

Strict constraints:
  - Writes ONLY under real/r07/
  - Reads ONLY dev records 100, 101, 102
  - Local CPU only, single-thread BLAS/OMP/Numba
"""

import csv
import gc
import json
import os
import struct
import sys
import time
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

N_REPEATS = 9


def encode_const_local_pred(x: np.ndarray, pred_id: int):
    """Encode whole 4096-pt block with a single fixed non-periodic local predictor (0 path bytes)."""
    C, T = x.shape
    table = np.full((C, 1), pred_id, dtype=np.int32)
    d = c.apply_local_predictor(x, table, T)
    res_bytes = e.encode_int_residuals(d, e.ENT_BITLEN_HUFF)
    side_bytes = bytes([0, pred_id])  # 2B constant small-path for standalone decode
    header = struct.pack("<4sBBHIHI", c.MAGIC_R07, c.R07_M_LOCAL_PRED_SHARED, e.ENT_BITLEN_HUFF, C, T, T, len(side_bytes))
    blob = header + side_bytes + res_bytes
    return blob, {
        "total_bytes": len(blob),
        "header_bytes": len(header),
        "path_bytes": len(side_bytes),
        "residual_bytes": len(res_bytes),
        "selector_bytes": 0,
    }


def encode_cross_backend_min_d1_d2(x: np.ndarray, ent_id: int):
    b0, bd0 = e.encode_int_block(x, e.INT_M_DELTA1, ent_id)
    b1, bd1 = e.encode_int_block(x, e.INT_M_DELTA2, ent_id)
    if len(b0) <= len(b1):
        blob = bytes([0]) + b0
        bd = bd0
    else:
        blob = bytes([1]) + b1
        bd = bd1
    return blob, {
        "total_bytes": len(blob),
        "header_bytes": bd["header_bytes"],
        "path_bytes": 0,
        "residual_bytes": bd["residual_bytes"],
        "selector_bytes": 1,
    }


def compute_pareto_frontier(rows):
    """Return non-dominated points minimizing (total_bytes, enc_med_ms)."""
    pts = sorted(rows, key=lambda r: (r["total_bytes"], r["enc_med_ms"]))
    frontier = []
    best_enc = float("inf")
    for p in pts:
        if p["enc_med_ms"] < best_enc:
            frontier.append(p)
            best_enc = p["enc_med_ms"]
    return frontier


def main():
    t_wall0 = time.perf_counter()
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=== R07 Stage 3: Matched-Bitrate CPU, Disadvantage Audit & Non-Periodic Local Controls ===")
    blocks, verified_hashes = c.load_dev_ecg_blocks()
    c.run_parity_checks_and_warmup(blocks[0]["x"])
    n_blocks = len(blocks)
    raw_total_bytes = sum(int(b["x"].nbytes) for b in blocks)
    total_vals = sum(int(b["x"].size) for b in blocks)

    orig_lut = c.make_orig_cost_lut()
    loro_pool = c.build_loro_cost_luts(blocks, source="d1_d2_pool")

    # Warm up cross-backend compressors
    for eid in (e.ENT_ZSTD, e.ENT_ZLIB, e.ENT_LZMA):
        bl, _ = encode_cross_backend_min_d1_d2(blocks[0]["x"], eid)
        assert c.verify_exact(blocks[0]["x"], c.decode_any_block(bl))

    # Build unified method list for Stage 3 (anchors + non-periodic local/small-lag + cross-backend)
    methods = []

    # Anchors (re-timed in exact same session for 100% apples-to-apples Pareto comparison)
    def _d1(x, rec):
        bl, bd = e.encode_int_block(x, e.INT_M_DELTA1, e.ENT_BITLEN_HUFF)
        return bl, {"total_bytes": len(bl), "header_bytes": bd["header_bytes"], "path_bytes": 0, "residual_bytes": bd["residual_bytes"], "selector_bytes": 0}

    def _d2(x, rec):
        bl, bd = e.encode_int_block(x, e.INT_M_DELTA2, e.ENT_BITLEN_HUFF)
        return bl, {"total_bytes": len(bl), "header_bytes": bd["header_bytes"], "path_bytes": 0, "residual_bytes": bd["residual_bytes"], "selector_bytes": 0}

    def _base(x, rec):
        return encode_cross_backend_min_d1_d2(x, e.ENT_BITLEN_HUFF)

    methods.append(("delta1_only", "anchor", 4096, "fixed", _d1))
    methods.append(("delta2_only", "anchor", 4096, "fixed", _d2))
    methods.append(("base_4096_exact_min", "anchor", 4096, "shared", _base))

    # Cross-backend anchors (min(d1, d2) + 1B selector)
    methods.append(("cross_min_d1d2_zstd3", "cross_backend", 4096, "shared", lambda x, rec: encode_cross_backend_min_d1_d2(x, e.ENT_ZSTD)))
    methods.append(("cross_min_d1d2_zlib6", "cross_backend", 4096, "shared", lambda x, rec: encode_cross_backend_min_d1_d2(x, e.ENT_ZLIB)))
    methods.append(("cross_min_d1d2_lzma6", "cross_backend", 4096, "shared", lambda x, rec: encode_cross_backend_min_d1_d2(x, e.ENT_LZMA)))

    # Key binary {0,1} points (with LORO Huffman LUT)
    key_bin_specs = [
        ("bin01_shared_s4096_lh", 4096, False, 0.0),
        ("bin01_percol_s4096_lh", 4096, True, 0.0),
        ("bin01_shared_s64_dp6_lh", 64, False, 6.0),
        ("bin01_percol_s64_dp0_lh", 64, True, 0.0),
        ("bin01_shared_s32_dp0_lh", 32, False, 0.0),
        ("bin01_shared_s32_dp6_lh", 32, False, 6.0),
        ("bin01_percol_s32_dp0_lh", 32, True, 0.0),
        ("bin01_percol_s32_dp6_lh", 32, True, 6.0),
        ("bin01_shared_s16_dp0_lh", 16, False, 0.0),
        ("bin01_percol_s16_dp6_lh", 16, True, 6.0),
        ("bin01_shared_s8_dp6_lh", 8, False, 6.0),
        ("bin01_percol_s8_dp6_lh", 8, True, 6.0),
    ]
    for name, S, pc, pen in key_bin_specs:
        methods.append((
            name,
            "bin01_loro_huff",
            S,
            "percol" if pc else "shared",
            lambda x, rec, seg=S, per_col=pc, sw=pen: c.encode_r07_bin01(x, seg, per_col, sw, loro_pool[rec]["cost_lut_huff"]),
        ))

    # Fixed non-periodic single predictors (whole block, no switching)
    methods.append(("fixed_damped_d2_only", "nonperiodic_fixed", 4096, "fixed", lambda x, rec: encode_const_local_pred(x, 2)))
    methods.append(("fixed_delta3_only", "nonperiodic_fixed", 4096, "fixed", lambda x, rec: encode_const_local_pred(x, 3)))

    # Low-cost fixed small-lag controls (no periodic lags!)
    c_012 = np.array([0, 1, 2], dtype=np.int32)
    c_01234 = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    for cname, cvals in (("small_lag_012", c_012), ("small_lag_01234", c_01234)):
        for S in (32, 16):
            for pc in (False, True):
                scope = "percol" if pc else "shared"
                name = f"{cname}_{scope}_s{S}_dp6_lh"
                methods.append((
                    name,
                    "small_lag",
                    S,
                    scope,
                    lambda x, rec, cv=cvals, seg=S, per_col=pc: c.encode_r07_small_candidates(
                        x, cv, False, seg, per_col, 6.0, loro_pool[rec]["cost_lut_huff"]
                    ),
                ))

    # Low-cost non-periodic local linear predictor controls (no periodic lags!)
    lp_3 = np.array([0, 1, 2], dtype=np.int32)          # d2, d1, damped_0.5
    lp_4 = np.array([0, 1, 2, 3], dtype=np.int32)       # d2, d1, damped_0.5, d3
    lp_5 = np.array([0, 1, 2, 4, 5], dtype=np.int32)    # d2, d1, damped_0.5, mean2, damped_0.75
    for cname, cvals in (("local_d1d2damp", lp_3), ("local_d1d2dampd3", lp_4), ("local_5linear", lp_5)):
        for S in (32, 16):
            for pc in (False, True):
                scope = "percol" if pc else "shared"
                name = f"{cname}_{scope}_s{S}_dp6_lh"
                methods.append((
                    name,
                    "local_pred",
                    S,
                    scope,
                    lambda x, rec, cv=cvals, seg=S, per_col=pc: c.encode_r07_small_candidates(
                        x, cv, True, seg, per_col, 6.0, loro_pool[rec]["cost_lut_huff"]
                    ),
                ))

    # Original full lag {0, 1, 140..460} anchors (both orig & LORO Huffman)
    methods.append((
        "full_lag_m2_s32_orig", "full_lag", 32, "shared",
        lambda x, rec: c.encode_r07_full_lag_lut(x, False, orig_lut, seg_len=32, lag_min=140, lag_max=460, dp_c=6.0, dp_j=15.0),
    ))
    methods.append((
        "full_lag_m2_s32_lh", "full_lag", 32, "shared",
        lambda x, rec: c.encode_r07_full_lag_lut(x, False, loro_pool[rec]["cost_lut_huff"], seg_len=32, lag_min=140, lag_max=460, dp_c=6.0, dp_j=15.0),
    ))
    methods.append((
        "full_lag_m3_s32_orig", "full_lag", 32, "percol",
        lambda x, rec: c.encode_r07_full_lag_lut(x, True, orig_lut, seg_len=32, lag_min=140, lag_max=460, dp_c=6.0, dp_j=15.0),
    ))
    methods.append((
        "full_lag_m3_s32_lh", "full_lag", 32, "percol",
        lambda x, rec: c.encode_r07_full_lag_lut(x, True, loro_pool[rec]["cost_lut_huff"], seg_len=32, lag_min=140, lag_max=460, dp_c=6.0, dp_j=15.0),
    ))

    # Step 1: Bit-exact decode audit across all methods x 96 blocks
    n_methods = len(methods)
    log(f"\n--- Step 1: Bit-Exact Decode Audit ({n_methods} methods x {n_blocks} blocks = {n_methods*n_blocks} streams) ---")
    blobs_map = {}
    bds_map = {}
    decode_checks = 0
    for mname, mfam, mseg, mscope, enc_fn in methods:
        blobs = []
        bds = []
        for blk in blocks:
            x = blk["x"]
            rec = blk["subject"]
            bl, bd = enc_fn(x, rec)
            y = c.decode_any_block(bl)
            assert c.verify_exact(x, y), f"Bit-exact FAILED: {mname} {rec}-{blk['block_idx']}"
            decode_checks += 1
            blobs.append(bl)
            bds.append(bd)
        blobs_map[mname] = blobs
        bds_map[mname] = bds
    log(f"Bit-exact decode audit PASSED: {decode_checks}/{n_methods*n_blocks} streams (0 failures).")

    # Step 2: Repeated encode & decode timing (R=9 rotated rounds)
    log(f"\n--- Step 2: Repeated Encode & Decode Timing (R={N_REPEATS} rotated rounds) ---")
    enc_ns = {m[0]: np.zeros((N_REPEATS, n_blocks), dtype=np.int64) for m in methods}
    dec_ns = {m[0]: np.zeros((N_REPEATS, n_blocks), dtype=np.int64) for m in methods}
    gc.collect()
    for r in range(N_REPEATS):
        order = methods[r % n_methods:] + methods[:r % n_methods]
        for mname, _, _, _, enc_fn in order:
            blobs = blobs_map[mname]
            for bi, blk in enumerate(blocks):
                x = blk["x"]
                rec = blk["subject"]
                t0 = time.perf_counter_ns()
                _b, _ = enc_fn(x, rec)
                t1 = time.perf_counter_ns()
                enc_ns[mname][r, bi] = t1 - t0

                t2 = time.perf_counter_ns()
                _y = c.decode_any_block(blobs[bi])
                t3 = time.perf_counter_ns()
                dec_ns[mname][r, bi] = t3 - t2
        log(f"  Completed timing round {r + 1}/{N_REPEATS} (elapsed {time.perf_counter() - t_wall0:.1f}s)")

    # Step 3: Batch process_time_ns cross-check on key non-periodic & anchor methods
    log("\n--- Step 3: Batch process_time_ns CPU Cross-Check ---")
    method_fn_map = {m[0]: m[4] for m in methods}
    batch_targets = [
        ("delta1_only", 30),
        ("base_4096_exact_min", 15),
        ("cross_min_d1d2_zstd3", 30),
        ("bin01_shared_s32_dp6_lh", 25),
        ("bin01_percol_s16_dp6_lh", 25),
        ("small_lag_012_percol_s16_dp6_lh", 20),
        ("small_lag_01234_percol_s16_dp6_lh", 15),
        ("local_d1d2damp_percol_s16_dp6_lh", 20),
        ("local_d1d2dampd3_percol_s16_dp6_lh", 15),
        ("local_5linear_percol_s16_dp6_lh", 15),
        ("full_lag_m2_s32_lh", 2),
    ]
    batch_audit = {}
    for mname, n_it in batch_targets:
        fn = method_fn_map[mname]
        blobs = blobs_map[mname]
        c0 = time.process_time_ns()
        for _ in range(n_it):
            for blk in blocks:
                fn(blk["x"], blk["subject"])
        c1 = time.process_time_ns()
        enc_cpu_ms = (c1 - c0) / 1e6 / n_it

        d_it = max(n_it, 20)
        c2 = time.process_time_ns()
        for _ in range(d_it):
            for bl in blobs:
                c.decode_any_block(bl)
        c3 = time.process_time_ns()
        dec_cpu_ms = (c3 - c2) / 1e6 / d_it
        med_e = float(np.sum(np.median(enc_ns[mname], axis=0)) / 1e6)
        med_d = float(np.sum(np.median(dec_ns[mname], axis=0)) / 1e6)
        batch_audit[mname] = {
            "enc_batch_cpu_ms": round(enc_cpu_ms, 3),
            "enc_med_perf_ms": round(med_e, 3),
            "enc_cpu_over_med": round(enc_cpu_ms / med_e, 3),
            "dec_batch_cpu_ms": round(dec_cpu_ms, 3),
            "dec_med_perf_ms": round(med_d, 3),
            "dec_cpu_over_med": round(dec_cpu_ms / med_d, 3),
        }
        log(f"  [BatchCPU] {mname:34s} | enc cpu={enc_cpu_ms:7.2f}ms med={med_e:7.2f}ms | dec cpu={dec_cpu_ms:6.2f}ms med={med_d:6.2f}ms")

    # Step 4: Compile complete summary table & Pareto frontier
    base_blk = np.array([bd["total_bytes"] for bd in bds_map["base_4096_exact_min"]], dtype=np.int64)
    base_tot = int(base_blk.sum())
    base_enc_ms = float(np.sum(np.median(enc_ns["base_4096_exact_min"], axis=0)) / 1e6)
    m2_lh_blk = np.array([bd["total_bytes"] for bd in bds_map["full_lag_m2_s32_lh"]], dtype=np.int64)
    m3_lh_blk = np.array([bd["total_bytes"] for bd in bds_map["full_lag_m3_s32_lh"]], dtype=np.int64)

    log("\n--- Step 4: Full Rate-CPU Summary Table (Sorted by Total Bytes) ---")
    rows = []
    for mname, mfam, mseg, mscope, _ in methods:
        bds = bds_map[mname]
        b_arr = np.array([bd["total_bytes"] for bd in bds], dtype=np.int64)
        tot_b = int(b_arr.sum())
        hdr_b = int(sum(bd["header_bytes"] for bd in bds))
        sel_b = int(sum(bd.get("selector_bytes", 0) for bd in bds))
        path_b = int(sum(bd["path_bytes"] for bd in bds))
        res_b = int(sum(bd["residual_bytes"] for bd in bds))
        enc_ms = float(np.sum(np.median(enc_ns[mname], axis=0)) / 1e6)
        dec_ms = float(np.sum(np.median(dec_ns[mname], axis=0)) / 1e6)

        subj_b = {}
        subj_gain = {}
        for s in c.DEV_RECORDS:
            idx = [i for i, blk in enumerate(blocks) if blk["subject"] == s]
            sb = int(b_arr[idx].sum())
            sbase = int(base_blk[idx].sum())
            subj_b[s] = sb
            subj_gain[s] = 100.0 * (sbase - sb) / sbase

        row = {
            "method": mname,
            "family": mfam,
            "seg_len": mseg,
            "scope": mscope,
            "total_bytes": tot_b,
            "header_bytes": hdr_b,
            "selector_bytes": sel_b,
            "path_bytes": path_b,
            "residual_bytes": res_b,
            "bits_per_val": round(8.0 * tot_b / total_vals, 5),
            "ratio_vs_int16": round(raw_total_bytes / tot_b, 4),
            "gain_vs_base_bytes": base_tot - tot_b,
            "gain_vs_base_pct": round(100.0 * (base_tot - tot_b) / base_tot, 4),
            "enc_med_ms": round(enc_ms, 3),
            "dec_med_ms": round(dec_ms, 3),
            "enc_mb_s": round((raw_total_bytes / 1e6) / (enc_ms / 1e3), 2),
            "dec_mb_s": round((raw_total_bytes / 1e6) / (dec_ms / 1e3), 2),
            "enc_vs_base_x": round(enc_ms / base_enc_ms, 3),
            "blocks_worse_than_base": int(np.sum(b_arr > base_blk)),
            "worst_loss_vs_base_bytes": int(np.max(b_arr - base_blk)),
            "blocks_worse_than_m2_lh": int(np.sum(b_arr > m2_lh_blk)),
            "blocks_worse_than_m3_lh": int(np.sum(b_arr > m3_lh_blk)),
            "subj_100_bytes": subj_b["100"],
            "subj_101_bytes": subj_b["101"],
            "subj_102_bytes": subj_b["102"],
            "subj_100_gain_pct": round(subj_gain["100"], 4),
            "subj_101_gain_pct": round(subj_gain["101"], 4),
            "subj_102_gain_pct": round(subj_gain["102"], 4),
        }
        rows.append(row)

    for r in sorted(rows, key=lambda z: z["total_bytes"]):
        log(
            f"  {r['method']:34s} | {r['total_bytes']:7d}B ({r['bits_per_val']:.4f}b/v, {r['gain_vs_base_pct']:+6.3f}%) | "
            f"path={r['path_bytes']:4d} res={r['residual_bytes']:6d} | "
            f"enc={r['enc_med_ms']:7.2f}ms ({r['enc_mb_s']:5.1f}MB/s) dec={r['dec_med_ms']:5.2f}ms | "
            f"100/101/102={r['subj_100_gain_pct']:+.2f}/{r['subj_101_gain_pct']:+.2f}/{r['subj_102_gain_pct']:+.2f}% | "
            f"w_base={r['blocks_worse_than_base']:2d} w_m2={r['blocks_worse_than_m2_lh']:2d}"
        )

    # Pareto frontier
    pareto = compute_pareto_frontier(rows)
    log("\n--- Step 5: Rate-EncodeCPU Pareto Frontier ---")
    for r in pareto:
        log(f"  [PARETO] {r['method']:34s} | {r['bits_per_val']:.4f} b/v ({r['total_bytes']:,}B, {r['gain_vs_base_pct']:+.3f}%) | enc={r['enc_med_ms']:.2f}ms ({r['enc_mb_s']:.1f} MB/s) | dec={r['dec_med_ms']:.2f}ms")

    # Step 6: Residual-Only vs Full-Billed Attribution & Explicit Disadvantage Breakdown
    log("\n--- Step 6: Residual-Only vs Full-Billed Attribution & Disadvantage Audit ---")
    row_by_name = {r["method"]: r for r in rows}

    def pair_audit(name_a, name_b):
        """Compare A vs B: positive saved means A is smaller than B."""
        ba = np.array([bd["total_bytes"] for bd in bds_map[name_a]], dtype=np.int64)
        bb = np.array([bd["total_bytes"] for bd in bds_map[name_b]], dtype=np.int64)
        ra = np.array([bd["residual_bytes"] for bd in bds_map[name_a]], dtype=np.int64)
        rb = np.array([bd["residual_bytes"] for bd in bds_map[name_b]], dtype=np.int64)
        pa = np.array([bd["path_bytes"] for bd in bds_map[name_a]], dtype=np.int64)
        pb = np.array([bd["path_bytes"] for bd in bds_map[name_b]], dtype=np.int64)
        diff_tot = bb - ba  # >0 means A wins
        diff_res = rb - ra  # >0 means A has smaller residual
        per_rec = {}
        for s in c.DEV_RECORDS:
            idx = [i for i, blk in enumerate(blocks) if blk["subject"] == s]
            per_rec[s] = {
                "tot_saved_A_over_B": int(diff_tot[idx].sum()),
                "res_saved_A_over_B": int(diff_res[idx].sum()),
                "path_saved_A_over_B": int((pb - pa)[idx].sum()),
                "A_wins_blocks": int(np.sum(diff_tot[idx] > 0)),
                "A_losses_blocks": int(np.sum(diff_tot[idx] < 0)),
            }
        return {
            "A": name_a,
            "B": name_b,
            "tot_saved_A_over_B_bytes": int(diff_tot.sum()),
            "res_saved_A_over_B_bytes": int(diff_res.sum()),
            "path_saved_A_over_B_bytes": int((pb - pa).sum()),
            "A_wins_blocks": int(np.sum(diff_tot > 0)),
            "A_ties_blocks": int(np.sum(diff_tot == 0)),
            "A_losses_blocks": int(np.sum(diff_tot < 0)),
            "A_worst_loss_block_bytes": int(np.max(-diff_tot)),
            "enc_speedup_A_over_B_x": round(row_by_name[name_b]["enc_med_ms"] / row_by_name[name_a]["enc_med_ms"], 2),
            "dec_speedup_A_over_B_x": round(row_by_name[name_b]["dec_med_ms"] / row_by_name[name_a]["dec_med_ms"], 2),
            "per_record": per_rec,
        }

    key_pairs = [
        ("bin01_shared_s32_dp6_lh", "full_lag_m2_s32_lh"),
        ("bin01_percol_s32_dp6_lh", "full_lag_m3_s32_lh"),
        ("bin01_percol_s16_dp6_lh", "full_lag_m2_s32_lh"),
        ("bin01_percol_s16_dp6_lh", "full_lag_m3_s32_lh"),
        ("local_d1d2damp_percol_s16_dp6_lh", "bin01_percol_s16_dp6_lh"),
        ("local_d1d2dampd3_percol_s16_dp6_lh", "bin01_percol_s16_dp6_lh"),
        ("local_5linear_percol_s16_dp6_lh", "bin01_percol_s16_dp6_lh"),
        ("small_lag_012_percol_s16_dp6_lh", "bin01_percol_s16_dp6_lh"),
        ("small_lag_01234_percol_s16_dp6_lh", "bin01_percol_s16_dp6_lh"),
        ("local_d1d2damp_percol_s16_dp6_lh", "full_lag_m3_s32_lh"),
    ]
    pair_audits = []
    for a, b in key_pairs:
        pa = pair_audit(a, b)
        pair_audits.append(pa)
        log(
            f"  [Pair] {a:32s} vs {b:26s} | tot={pa['tot_saved_A_over_B_bytes']:+6d}B "
            f"(res={pa['res_saved_A_over_B_bytes']:+5d}B, path={pa['path_saved_A_over_B_bytes']:+5d}B) | "
            f"W/T/L={pa['A_wins_blocks']}/{pa['A_ties_blocks']}/{pa['A_losses_blocks']} "
            f"worst_loss={pa['A_worst_loss_block_bytes']}B | enc={pa['enc_speedup_A_over_B_x']:.2f}x dec={pa['dec_speedup_A_over_B_x']:.2f}x"
        )

    # Save CSVs & JSON
    with (RESULTS_DIR / "stage3_rate_cpu_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda z: z["total_bytes"]))

    summary = {
        "verified_hashes": verified_hashes,
        "decode_checks_passed": decode_checks,
        "base_4096_exact_min_bytes": base_tot,
        "batch_cpu_audit": batch_audit,
        "methods": sorted(rows, key=lambda z: z["total_bytes"]),
        "pareto_frontier": pareto,
        "pair_audits": pair_audits,
        "elapsed_sec": round(time.perf_counter() - t_wall0, 2),
    }
    (RESULTS_DIR / "stage3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(f"\nStage 3 complete in {time.perf_counter() - t_wall0:.2f}s. Saved CSV/JSON to {RESULTS_DIR}.")
    (LOGS_DIR / "stage3.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

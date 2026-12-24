"""
R07 Stage 2: Audit of `_int_segment_costs` Missing Huffman Symbol Cost
& Strict Leave-One-Record-Out (LORO) Symbol Code-Length Comparison on Dev [100, 101, 102].

Investigates:
  1. Exact per-bitlen symbol distributions & Huffman / Shannon code lengths per record
     and per strict LORO training fold ({101,102}->100, {100,102}->101, {100,101}->102).
  2. Accuracy of cost(delta1) - cost(delta2) at S=4096 vs true byte difference (orig vs
     loro_huff vs loro_shannon vs causal in-block 2-pass LUT).
  3. Full comparison across all {0,1} granularities S in {8,16,32,64,128,4096} (shared &
     per-column, dp=0 and dp=6.0) AND original full lag {0,1,140..460} (m2 shared & m3 percol)
     comparing orig_bitlen vs loro_huff vs loro_shannon (+ sensitivity to histogram source
     and DP switch penalty at S=32).
  4. 100% bit-exact decode verification (including unmodified SLI2 decoder for full lag)
     and repeated encode/decode timing (R=9 rotated rounds + batch process_time_ns).

Strict constraints:
  - Writes ONLY under real/r07/
  - Reads ONLY dev records 100, 101, 102
  - Local CPU only, single-thread BLAS/OMP/Numba
"""

import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np
from scipy.stats import pearsonr, spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
R07_DIR = SCRIPT_DIR.parent
RESULTS_DIR = R07_DIR / "results"
LOGS_DIR = R07_DIR / "logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import r07_codecs as c  # noqa: E402
import slc_codecs as sc  # noqa: E402
import task3_eval_mitbih as e  # noqa: E402

GRANULARITIES = [8, 16, 32, 64, 128, 4096]
N_REPEATS = 9


def build_inblock_causal_shannon_lut(x: np.ndarray) -> np.ndarray:
    """
    Completely causal per-block LUT (zero leakage, uses only current block's d1+d2 histogram).
    Diagnostic check for whether cross-record distribution shift limits LORO.
    """
    d1 = e._encode_delta1_i16(x)
    d2 = e._encode_delta2_i16(x)
    hist = np.zeros(33, dtype=np.int64)
    for d in (d1, d2):
        s = d.reshape(-1).astype(np.int32)
        zz = ((s << 1) ^ (s >> 31)).astype(np.uint32)
        blens, _ = sc._pack_bitlen_payload_u32(zz)
        hist += np.bincount(blens, minlength=33)[:33]
    return c.build_cost_luts_from_hist(hist)["cost_lut_shannon"]


def main():
    t_wall0 = time.perf_counter()
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=== R07 Stage 2: Audit of _int_segment_costs Missing Huffman Symbol Cost & LORO Correction ===")
    blocks, verified_hashes = c.load_dev_ecg_blocks()
    c.run_parity_checks_and_warmup(blocks[0]["x"])
    n_blocks = len(blocks)
    raw_total_bytes = sum(int(b["x"].nbytes) for b in blocks)
    total_vals = sum(int(b["x"].size) for b in blocks)

    # Reference base bytes (exact min of delta1, delta2 + 1B selector)
    b_d1 = np.zeros(n_blocks, dtype=np.int64)
    b_d2 = np.zeros(n_blocks, dtype=np.int64)
    for bi, blk in enumerate(blocks):
        x = blk["x"]
        bl0, _ = e.encode_int_block(x, e.INT_M_DELTA1, e.ENT_BITLEN_HUFF)
        bl1, _ = e.encode_int_block(x, e.INT_M_DELTA2, e.ENT_BITLEN_HUFF)
        b_d1[bi] = len(bl0)
        b_d2[bi] = len(bl1)
    base_bytes_blk = np.minimum(b_d1, b_d2) + 1
    base_total_bytes = int(base_bytes_blk.sum())
    log(f"Reference base_4096_exact_min: {base_total_bytes:,} B ({8.0*base_total_bytes/total_vals:.5f} bits/val)")

    # ------------------------------------------------------------------
    # Step 1: Inspect bitlen distributions & LORO symbol code lengths
    # ------------------------------------------------------------------
    log("\n--- Step 1: Bitlen Symbol Distributions & Strict LORO Code Lengths ---")
    orig_lut = c.make_orig_cost_lut()
    loro_pool = c.build_loro_cost_luts(blocks, source="d1_d2_pool")
    loro_basemin = c.build_loro_cost_luts(blocks, source="base_min")

    # Per-record actual histograms (diagnostic ONLY, NEVER used to encode that record)
    rec_actual = {}
    for rec in c.DEV_RECORDS:
        rblks = [b for b in blocks if b["subject"] == rec]
        h = c.extract_bitlen_histogram(rblks, source="d1_d2_pool")
        rec_actual[rec] = c.build_cost_luts_from_hist(h)
        rec_actual[rec]["hist"] = h

    lut_table_rows = []
    for rec in c.DEV_RECORDS:
        lp = loro_pool[rec]
        ac = rec_actual[rec]
        log(f"\n  [LORO Fold -> held-out {rec}, trained on {lp['train_records']}]")
        log("   b | payload | LORO_p   | LORO_sh | LORO_hf | act_hf | orig_c | sh_tot | hf_tot | diff_hf_vs_orig")
        for b in range(15):
            pay = float(orig_lut[b])
            p_val = float(lp["probs"][b])
            sh_l = float(lp["shannon_sym_len"][b])
            hf_l = float(lp["huff_sym_len"][b])
            act_l = float(ac["huff_sym_len"][b])
            sh_tot = float(lp["cost_lut_shannon"][b])
            hf_tot = float(lp["cost_lut_huff"][b])
            lut_table_rows.append({
                "held_out_record": rec,
                "train_records": "+".join(lp["train_records"]),
                "bitlen_b": b,
                "payload_bits_orig": pay,
                "loro_prob": round(p_val, 6),
                "loro_shannon_sym_bits": round(sh_l, 4),
                "loro_huff_sym_bits": round(hf_l, 1),
                "actual_rec_huff_sym_bits": round(act_l, 1),
                "loro_shannon_total_bits": round(sh_tot, 4),
                "loro_huff_total_bits": round(hf_tot, 1),
                "orig_omitted_huff_bits": round(hf_l, 1),
            })
            log(
                f"  {b:2d} | {pay:7.1f} | {p_val:8.5f} | {sh_l:7.3f} | {hf_l:7.1f} | {act_l:6.1f} | "
                f"{pay:6.1f} | {sh_tot:6.2f} | {hf_tot:6.1f} | +{hf_l:4.1f}b"
            )

    # ------------------------------------------------------------------
    # Step 2: S=4096 Single-Pass Prediction Accuracy vs True (d1 - d2) Bytes
    # ------------------------------------------------------------------
    log("\n--- Step 2: S=4096 Cost-Proxy Accuracy vs True Byte Difference (d1 - d2) ---")
    true_diff_bytes = (b_d1 - b_d2).astype(np.float64)  # >0 means d2 is better, <0 means d1 is better
    proxy_diag = {}
    for cname in ("orig", "loro_huff", "loro_shannon", "loro_basemin_shannon", "inblock_shannon"):
        pred_diff_bytes = np.zeros(n_blocks, dtype=np.float64)
        for bi, blk in enumerate(blocks):
            x = blk["x"]
            rec = blk["subject"]
            if cname == "orig":
                lut = orig_lut
            elif cname == "loro_huff":
                lut = loro_pool[rec]["cost_lut_huff"]
            elif cname == "loro_shannon":
                lut = loro_pool[rec]["cost_lut_shannon"]
            elif cname == "loro_basemin_shannon":
                lut = loro_basemin[rec]["cost_lut_shannon"]
            else:
                lut = build_inblock_causal_shannon_lut(x)
            cs = c.bin01_segment_costs_lut(x, 4096, lut)  # (1, 2, 2): [..., 0]=d2, [..., 1]=d1
            c_d2 = float(cs[0, :, 0].sum())
            c_d1 = float(cs[0, :, 1].sum())
            pred_diff_bytes[bi] = (c_d1 - c_d2) / 8.0

        pr = float(pearsonr(true_diff_bytes, pred_diff_bytes).statistic)
        sr = float(spearmanr(true_diff_bytes, pred_diff_bytes).statistic)
        mae_b = float(np.mean(np.abs(true_diff_bytes - pred_diff_bytes)))
        # Choice accuracy: choose d1 if pred_diff_bytes < 0 else d2 (match viterbi tie break)
        chosen_d1 = pred_diff_bytes < 0.0
        true_d1_better = b_d1 < b_d2
        exact_ties = b_d1 == b_d2
        chosen_bytes = np.where(chosen_d1, b_d1, b_d2) + 1  # +1B path
        regret_bytes = int(np.sum(chosen_bytes - base_bytes_blk))
        acc_pct = 100.0 * float(np.mean((chosen_d1 == true_d1_better) | exact_ties))
        n_wrong = int(np.sum((chosen_d1 != true_d1_better) & (~exact_ties)))
        proxy_diag[cname] = {
            "pearson_r": round(pr, 5),
            "spearman_rho": round(sr, 5),
            "mae_bytes_per_block": round(mae_b, 2),
            "choice_accuracy_pct": round(acc_pct, 2),
            "wrong_blocks": n_wrong,
            "total_regret_bytes_vs_exact_min": regret_bytes,
            "mean_pred_diff_bytes": round(float(np.mean(pred_diff_bytes)), 2),
            "mean_true_diff_bytes": round(float(np.mean(true_diff_bytes)), 2),
        }
        log(
            f"  {cname:22s} | r={pr:.5f} rho={sr:.5f} | MAE={mae_b:6.2f}B/blk | "
            f"acc={acc_pct:6.2f}% (wrong={n_wrong:2d}/96) | regret={regret_bytes:5d}B"
        )

    # ------------------------------------------------------------------
    # Step 3: Full End-to-End Evaluation across Cost LUTs (orig vs loro_huff vs loro_shannon)
    # ------------------------------------------------------------------
    log("\n--- Step 3: Full End-to-End Comparison across Granularities & Full Lag ---")
    cost_modes = ["orig", "loro_huff", "loro_shannon"]
    eval_rows = []
    decode_checks = 0

    def get_lut(cost_mode: str, subject: str) -> np.ndarray:
        if cost_mode == "orig":
            return orig_lut
        elif cost_mode == "loro_huff":
            return loro_pool[subject]["cost_lut_huff"]
        elif cost_mode == "loro_shannon":
            return loro_pool[subject]["cost_lut_shannon"]
        elif cost_mode == "loro_basemin_shannon":
            return loro_basemin[subject]["cost_lut_shannon"]
        else:
            raise ValueError(cost_mode)

    def eval_config(name, family, seg_len, scope, dp_val, cost_mode, enc_block_fn):
        nonlocal decode_checks
        tot_b = hdr_b = path_b = res_b = 0
        subj_b = {s: 0 for s in c.DEV_RECORDS}
        f_d1 = []
        f_d2 = []
        f_per = []
        sws = []
        blobs = []
        worse_cnt = 0
        for bi, blk in enumerate(blocks):
            x = blk["x"]
            rec = blk["subject"]
            blob, bd = enc_block_fn(x, rec)
            y = c.decode_any_block(blob)
            assert c.verify_exact(x, y), f"Bit-exact FAILED: {name} {cost_mode} {rec}-{blk['block_idx']}"
            decode_checks += 1
            blobs.append(blob)
            tb = bd["total_bytes"]
            tot_b += tb
            hdr_b += bd["header_bytes"]
            path_b += bd["path_bytes"]
            res_b += bd["residual_bytes"]
            subj_b[rec] += tb
            if tb > base_bytes_blk[bi]:
                worse_cnt += 1
            f_d1.append(bd.get("frac_d1", 0.0))
            f_d2.append(bd.get("frac_d2", 1.0 - bd.get("frac_d1", 0.0)))
            f_per.append(bd.get("frac_periodic", 0.0))
            sws.append(bd.get("n_switches", 0))

        gain_b = base_total_bytes - tot_b
        gain_pct = 100.0 * gain_b / base_total_bytes
        row = {
            "config": name,
            "family": family,
            "seg_len": seg_len,
            "scope": scope,
            "dp": dp_val,
            "cost_mode": cost_mode,
            "total_bytes": tot_b,
            "header_bytes": hdr_b,
            "path_bytes": path_b,
            "residual_bytes": res_b,
            "bits_per_val": round(8.0 * tot_b / total_vals, 5),
            "gain_vs_base_bytes": gain_b,
            "gain_vs_base_pct": round(gain_pct, 4),
            "blocks_worse_base": worse_cnt,
            "subj_100_bytes": subj_b["100"],
            "subj_101_bytes": subj_b["101"],
            "subj_102_bytes": subj_b["102"],
            "frac_d1": round(float(np.mean(f_d1)), 4),
            "frac_d2": round(float(np.mean(f_d2)), 4),
            "frac_periodic": round(float(np.mean(f_per)), 4),
            "mean_switches": round(float(np.mean(sws)), 2),
        }
        return row, blobs

    # 3A: Binary {0,1} full grid x 3 cost modes
    stored_for_timing = {}
    for S in GRANULARITIES:
        pen_list = [0.0] if S == 4096 else [0.0, 6.0]
        for per_col in (False, True):
            scope = "percol" if per_col else "shared"
            for pen in pen_list:
                cfg_name = f"bin01_{scope}_s{S}_dp{int(pen)}"
                row_by_cm = {}
                for cm in cost_modes:
                    def _enc(x, rec, seg_len=S, pc=per_col, sw=pen, cost_mode=cm):
                        return c.encode_r07_bin01(x, seg_len, pc, sw, get_lut(cost_mode, rec), allow_xor_joint=True)
                    row, blobs = eval_config(cfg_name, f"bin01_{scope}", S, scope, pen, cm, _enc)
                    eval_rows.append(row)
                    row_by_cm[cm] = row
                    if S in (8, 16, 32, 64, 128, 4096) and cm in ("orig", "loro_shannon", "loro_huff"):
                        stored_for_timing[(cfg_name, cm)] = (_enc, blobs)
                d_huff = row_by_cm["orig"]["total_bytes"] - row_by_cm["loro_huff"]["total_bytes"]
                d_shan = row_by_cm["orig"]["total_bytes"] - row_by_cm["loro_shannon"]["total_bytes"]
                log(
                    f"  {cfg_name:24s} | orig={row_by_cm['orig']['total_bytes']:7d}B ({row_by_cm['orig']['gain_vs_base_pct']:+6.3f}%) | "
                    f"loro_huff={row_by_cm['loro_huff']['total_bytes']:7d}B ({d_huff:+5d}B) | "
                    f"loro_shan={row_by_cm['loro_shannon']['total_bytes']:7d}B ({d_shan:+5d}B)"
                )

    # 3B: Original Full Lag {0, 1, 140..460} (m2 shared & m3 percol) x 3 cost modes
    log("\n--- Step 3B: Full Lag {0, 1, 140..460} (S=32, dp=(6,15)) under orig vs LORO Huffman / Shannon ---")
    for per_col, cfg_name in ((False, "full_lag_m2_shared_s32"), (True, "full_lag_m3_percol_s32")):
        scope = "percol" if per_col else "shared"
        row_by_cm = {}
        for cm in cost_modes:
            def _enc_fl(x, rec, pc=per_col, cost_mode=cm):
                return c.encode_r07_full_lag_lut(x, pc, get_lut(cost_mode, rec), seg_len=32, lag_min=140, lag_max=460, dp_c=6.0, dp_j=15.0)
            row, blobs = eval_config(cfg_name, "full_lag", 32, scope, 6.0, cm, _enc_fl)
            # Also explicitly verify with UNMODIFIED task3_eval_mitbih.decode_int_block
            for bi, bl in enumerate(blobs):
                assert c.verify_exact(blocks[bi]["x"], e.decode_int_block(bl))
            eval_rows.append(row)
            row_by_cm[cm] = row
            stored_for_timing[(cfg_name, cm)] = (_enc_fl, blobs)
        d_huff = row_by_cm["orig"]["total_bytes"] - row_by_cm["loro_huff"]["total_bytes"]
        d_shan = row_by_cm["orig"]["total_bytes"] - row_by_cm["loro_shannon"]["total_bytes"]
        log(
            f"  {cfg_name:24s} | orig={row_by_cm['orig']['total_bytes']:7d}B ({row_by_cm['orig']['gain_vs_base_pct']:+6.3f}%, per={100*row_by_cm['orig']['frac_periodic']:.1f}%) | "
            f"loro_huff={row_by_cm['loro_huff']['total_bytes']:7d}B ({d_huff:+5d}B, per={100*row_by_cm['loro_huff']['frac_periodic']:.1f}%) | "
            f"loro_shan={row_by_cm['loro_shannon']['total_bytes']:7d}B ({d_shan:+5d}B, per={100*row_by_cm['loro_shannon']['frac_periodic']:.1f}%)"
        )

    # ------------------------------------------------------------------
    # Step 4: Diagnostics — Sensitivity to (a) histogram source, (b) causal in-block LUT, (c) DP switch penalty at S=32
    # ------------------------------------------------------------------
    log("\n--- Step 4: Diagnostics (Histogram Source, Causal In-Block LUT, DP Penalty Sensitivity at S=32) ---")
    diag_rows = []
    # 4A: Causal in-block LUT & base_min LORO source on S=32 & S=16 shared/percol
    for S in (16, 32):
        for per_col in (False, True):
            scope = "percol" if per_col else "shared"
            for dp_val in (0.0, 6.0):
                cfg = f"bin01_{scope}_s{S}_dp{int(dp_val)}"
                # base_min LORO
                r_bm, _ = eval_config(
                    cfg, "diag_source", S, scope, dp_val, "loro_basemin_shannon",
                    lambda x, rec, seg_len=S, pc=per_col, sw=dp_val: c.encode_r07_bin01(x, seg_len, pc, sw, get_lut("loro_basemin_shannon", rec)),
                )
                # causal in-block 2-pass shannon
                r_ib, _ = eval_config(
                    cfg, "diag_inblock", S, scope, dp_val, "inblock_causal_shannon",
                    lambda x, rec, seg_len=S, pc=per_col, sw=dp_val: c.encode_r07_bin01(x, seg_len, pc, sw, build_inblock_causal_shannon_lut(x)),
                )
                diag_rows.extend([r_bm, r_ib])
                log(
                    f"  [Diag {cfg:21s}] basemin_LORO={r_bm['total_bytes']:7d}B ({r_bm['gain_vs_base_pct']:+6.3f}%) | "
                    f"inblock_causal={r_ib['total_bytes']:7d}B ({r_ib['gain_vs_base_pct']:+6.3f}%)"
                )

    # 4B: DP switch penalty sensitivity at S=32 (shared & percol, orig vs loro_shannon)
    dp_sweep_rows = []
    for per_col in (False, True):
        scope = "percol" if per_col else "shared"
        for cm in ("orig", "loro_shannon"):
            for dp_val in (0.0, 2.0, 4.0, 6.0, 8.0, 12.0):
                r, _ = eval_config(
                    f"bin01_{scope}_s32_dp{int(dp_val)}", "dp_sweep", 32, scope, dp_val, cm,
                    lambda x, rec, pc=per_col, sw=dp_val, cost_mode=cm: c.encode_r07_bin01(x, 32, pc, sw, get_lut(cost_mode, rec)),
                )
                dp_sweep_rows.append(r)
        parts = [f"dp{int(r['dp'])}={r['total_bytes']}({r['path_bytes']}p)" for r in dp_sweep_rows if r["scope"] == scope and r["cost_mode"] == "loro_shannon"]
        log(f"  [DP Sweep S=32 {scope:6s} loro_shannon] " + " | ".join(parts))

    # ------------------------------------------------------------------
    # Step 5: Repeated Timing of Cost Modes (R=9 + batch process_time_ns)
    # ------------------------------------------------------------------
    log(f"\n--- Step 5: Repeated Timing Verification of LORO LUT Overhead (R={N_REPEATS}) ---")
    timing_keys = [
        ("bin01_shared_s32_dp6", "orig"),
        ("bin01_shared_s32_dp6", "loro_huff"),
        ("bin01_shared_s32_dp6", "loro_shannon"),
        ("bin01_percol_s32_dp6", "orig"),
        ("bin01_percol_s32_dp6", "loro_shannon"),
        ("bin01_shared_s16_dp6", "orig"),
        ("bin01_shared_s16_dp6", "loro_shannon"),
        ("bin01_percol_s16_dp6", "orig"),
        ("bin01_percol_s16_dp6", "loro_shannon"),
        ("bin01_shared_s8_dp6", "loro_shannon"),
        ("bin01_percol_s8_dp6", "loro_shannon"),
        ("bin01_shared_s64_dp6", "loro_shannon"),
        ("bin01_percol_s64_dp6", "loro_shannon"),
        ("bin01_shared_s128_dp6", "loro_shannon"),
        ("bin01_percol_s128_dp6", "loro_shannon"),
        ("bin01_shared_s4096_dp0", "loro_shannon"),
        ("bin01_percol_s4096_dp0", "loro_shannon"),
        ("full_lag_m2_shared_s32", "orig"),
        ("full_lag_m2_shared_s32", "loro_shannon"),
        ("full_lag_m3_percol_s32", "orig"),
        ("full_lag_m3_percol_s32", "loro_shannon"),
    ]
    n_tk = len(timing_keys)
    enc_ns = {k: np.zeros((N_REPEATS, n_blocks), dtype=np.int64) for k in timing_keys}
    dec_ns = {k: np.zeros((N_REPEATS, n_blocks), dtype=np.int64) for k in timing_keys}

    gc.collect()
    for r in range(N_REPEATS):
        order = timing_keys[r % n_tk:] + timing_keys[:r % n_tk]
        for k in order:
            enc_fn, blobs = stored_for_timing[k]
            for bi, blk in enumerate(blocks):
                x = blk["x"]
                rec = blk["subject"]
                t0 = time.perf_counter_ns()
                _b, _ = enc_fn(x, rec)
                t1 = time.perf_counter_ns()
                enc_ns[k][r, bi] = t1 - t0

                t2 = time.perf_counter_ns()
                _y = c.decode_any_block(blobs[bi])
                t3 = time.perf_counter_ns()
                dec_ns[k][r, bi] = t3 - t2

    timing_summary = {}
    for k in timing_keys:
        enc_med_ms = float(np.sum(np.median(enc_ns[k], axis=0)) / 1e6)
        dec_med_ms = float(np.sum(np.median(dec_ns[k], axis=0)) / 1e6)
        enc_fn, blobs = stored_for_timing[k]
        # Batch CPU cross-check for key pairs
        batch_enc_cpu_ms = None
        batch_dec_cpu_ms = None
        if k[0] in ("bin01_shared_s32_dp6", "bin01_percol_s32_dp6", "bin01_percol_s16_dp6", "full_lag_m2_shared_s32"):
            n_it = 2 if "full_lag" in k[0] else 25
            c0 = time.process_time_ns()
            for _ in range(n_it):
                for blk in blocks:
                    enc_fn(blk["x"], blk["subject"])
            c1 = time.process_time_ns()
            batch_enc_cpu_ms = (c1 - c0) / 1e6 / n_it

            d_it = 25
            c2 = time.process_time_ns()
            for _ in range(d_it):
                for bl in blobs:
                    c.decode_any_block(bl)
            c3 = time.process_time_ns()
            batch_dec_cpu_ms = (c3 - c2) / 1e6 / d_it

        k_str = f"{k[0]}__{k[1]}"
        timing_summary[k_str] = {
            "config": k[0],
            "cost_mode": k[1],
            "enc_med_ms": round(enc_med_ms, 3),
            "dec_med_ms": round(dec_med_ms, 3),
            "enc_mb_s": round((raw_total_bytes / 1e6) / (enc_med_ms / 1e3), 2),
            "dec_mb_s": round((raw_total_bytes / 1e6) / (dec_med_ms / 1e3), 2),
            "batch_enc_cpu_ms": round(batch_enc_cpu_ms, 3) if batch_enc_cpu_ms is not None else None,
            "batch_dec_cpu_ms": round(batch_dec_cpu_ms, 3) if batch_dec_cpu_ms is not None else None,
        }
        log(
            f"  [Timing] {k_str:38s} | enc={enc_med_ms:7.2f}ms ({timing_summary[k_str]['enc_mb_s']:5.1f}MB/s) | "
            f"dec={dec_med_ms:6.2f}ms ({timing_summary[k_str]['dec_mb_s']:5.1f}MB/s)"
            + (f" | batch_cpu={batch_enc_cpu_ms:.2f}/{batch_dec_cpu_ms:.2f}ms" if batch_enc_cpu_ms is not None else "")
        )

    log(f"\nTotal bit-exact decode assertions passed in Stage 2: {decode_checks} (0 failures).")

    # Save CSVs and JSON
    with (RESULTS_DIR / "stage2_loro_symbol_luts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lut_table_rows[0].keys()))
        w.writeheader()
        w.writerows(lut_table_rows)

    with (RESULTS_DIR / "stage2_cost_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
        w.writeheader()
        w.writerows(eval_rows)

    summary = {
        "verified_hashes": verified_hashes,
        "base_4096_exact_min_bytes": base_total_bytes,
        "decode_checks_passed": decode_checks,
        "proxy_s4096_diagnostics": proxy_diag,
        "cost_comparison": eval_rows,
        "diagnostics_source_and_inblock": diag_rows,
        "dp_sweep_s32": dp_sweep_rows,
        "timings": timing_summary,
        "elapsed_sec": round(time.perf_counter() - t_wall0, 2),
    }
    (RESULTS_DIR / "stage2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(f"Stage 2 complete in {time.perf_counter() - t_wall0:.2f}s. Saved CSV/JSON to {RESULTS_DIR}.")
    (LOGS_DIR / "stage2.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

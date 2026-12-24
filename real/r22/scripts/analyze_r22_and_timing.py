"""
R22 Stage 2: Post-hoc Sensitivity Analysis, LOO Global Interval Selection,
Per-Block 10-Interval Exhaustive Upper Bound, Counterexamples, and Compute-Cost Timing.

Strictly writes ONLY inside real/r22/ (relative paths).
Single-threaded local CPU only. Zero external requests, zero installs.

Usage (from repo root <repo_root>):
  python real/r22/scripts/analyze_r22_and_timing.py
"""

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
from scipy.stats import wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
R22_DIR = SCRIPT_DIR.parent
REAL_DIR = R22_DIR.parent
RESULTS_DIR = R22_DIR / "results"
LOGS_DIR = R22_DIR / "logs"

sys.path.insert(0, str(REAL_DIR / "r15" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "scripts"))

import r15_codecs as r15
import task3_eval_mitbih as r02
from slc_codecs import _viterbi_lag_path

ALL_SEGS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
BLOCK_T = 4096
DP_C = 6.0
DP_J = 15.0
CAND_BIN = np.array([0, 1], dtype=np.int32)
CAND_ECG_EXP = np.concatenate([CAND_BIN, np.arange(140, 461, dtype=np.int32)])
CAND_CHEST_EXP = np.concatenate([CAND_BIN, np.arange(20, 68, dtype=np.int32)])
BOOT_REPS = 20000
BOOT_SEED = 20261224


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            c = f.read(1 << 20)
            if not c:
                break
            h.update(c)
    return h.hexdigest()


def load_per_block_csv(path: Path):
    rows = []
    int_cols = {
        "block_global_idx", "unit_block_idx", "start_sample", "C", "T", "raw_bytes", "seg_len", "K",
        "huff_d1_bytes", "huff_d2_bytes", "huff_d1_res_bytes", "huff_d2_res_bytes",
        "bin_pre_total_bytes", "bin_pre_header_bytes", "bin_pre_side_bytes", "bin_pre_res_bytes", "bin_side_mode",
        "bin_post_total_bytes", "bin_post_header_sel_bytes", "bin_post_side_bytes", "bin_post_res_bytes",
        "bin_fb_code", "bin_n_switches", "bin_n_seg_d2", "bin_n_seg_d1",
        "exp_pre_total_bytes", "exp_pre_header_bytes", "exp_pre_side_bytes", "exp_pre_res_bytes", "exp_side_mode",
        "exp_post_total_bytes", "exp_post_header_sel_bytes", "exp_post_side_bytes", "exp_post_res_bytes",
        "exp_fb_code", "exp_n_switches", "exp_n_seg_d2", "exp_n_seg_d1", "exp_n_seg_long", "exp_top_long_lag",
        "same_path_bin_exp", "diff_pre_bin_minus_exp", "diff_post_bin_minus_exp", "bit_exact_ok",
    }
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for c in int_cols:
                r[c] = int(r[c])
            rows.append(r)
    return rows


def unit_bootstrap_ci(unit_base: np.ndarray, unit_alt: np.ndarray, n_reps: int = BOOT_REPS, seed: int = BOOT_SEED):
    """Clustered bootstrap over units for 100 * (sum(base) - sum(alt)) / sum(base)."""
    n = len(unit_base)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_reps, n))
    b_sum = unit_base[idx].sum(axis=1)
    a_sum = unit_alt[idx].sum(axis=1)
    pct = 100.0 * (b_sum - a_sum) / b_sum
    return {
        "ci_lo_pct": float(np.percentile(pct, 2.5)),
        "ci_med_pct": float(np.percentile(pct, 50.0)),
        "ci_hi_pct": float(np.percentile(pct, 97.5)),
    }


def safe_wilcoxon(diffs: np.ndarray):
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return 1.0
    try:
        return float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        return None


def analyze_fixed_intervals(dataset_name: str, rows: list):
    """Compute fixed-interval curve for all 10 intervals, both post_fb and pre_fb."""
    by_seg = defaultdict(list)
    units = []
    seen_u = set()
    for r in rows:
        by_seg[r["seg_len"]].append(r)
        if r["unit_id"] not in seen_u:
            seen_u.add(r["unit_id"])
            units.append(r["unit_id"])

    n_units = len(units)
    n_blocks = len(by_seg[ALL_SEGS[0]])
    for s in ALL_SEGS:
        assert len(by_seg[s]) == n_blocks, f"Missing rows for {dataset_name} S={s}"

    # Pre-fetch S=4096 bin totals for granularity share computation
    ref_4096 = {
        "post": sum(r["bin_post_total_bytes"] for r in by_seg[4096]),
        "pre": sum(r["bin_pre_total_bytes"] for r in by_seg[4096]),
    }

    summary_rows = []
    for billing in ("post", "pre"):
        tot_col_bin = f"bin_{billing}_total_bytes"
        tot_col_exp = f"exp_{billing}_total_bytes"
        side_col_bin = f"bin_{billing}_side_bytes"
        side_col_exp = f"exp_{billing}_side_bytes"
        res_col_bin = f"bin_{billing}_res_bytes"
        res_col_exp = f"exp_{billing}_res_bytes"
        hdr_col_bin = "bin_post_header_sel_bytes" if billing == "post" else "bin_pre_header_bytes"
        hdr_col_exp = "exp_post_header_sel_bytes" if billing == "post" else "exp_pre_header_bytes"

        for s in ALL_SEGS:
            sr = by_seg[s]
            K = BLOCK_T // s
            raw_b = sum(r["raw_bytes"] for r in sr)
            n_vals = raw_b // 2

            bin_tot = sum(r[tot_col_bin] for r in sr)
            exp_tot = sum(r[tot_col_exp] for r in sr)
            diff_b = bin_tot - exp_tot
            diff_pct = 100.0 * diff_b / bin_tot

            bin_hdr = sum(r[hdr_col_bin] for r in sr)
            bin_side = sum(r[side_col_bin] for r in sr)
            bin_res = sum(r[res_col_bin] for r in sr)
            exp_hdr = sum(r[hdr_col_exp] for r in sr)
            exp_side = sum(r[side_col_exp] for r in sr)
            exp_res = sum(r[res_col_exp] for r in sr)

            assert bin_tot == bin_hdr + bin_side + bin_res
            assert exp_tot == exp_hdr + exp_side + exp_res

            # Block W/T/L
            b_diffs = [r[tot_col_bin] - r[tot_col_exp] for r in sr]
            exp_win_blk = sum(1 for d in b_diffs if d > 0)
            tie_blk = sum(1 for d in b_diffs if d == 0)
            exp_lose_blk = sum(1 for d in b_diffs if d < 0)

            # Unit aggregation
            u_bin = np.array([sum(r[tot_col_bin] for r in sr if r["unit_id"] == u) for u in units], dtype=np.float64)
            u_exp = np.array([sum(r[tot_col_exp] for r in sr if r["unit_id"] == u) for u in units], dtype=np.float64)
            u_diff = u_bin - u_exp
            exp_win_u = int((u_diff > 0).sum())
            tie_u = int((u_diff == 0).sum())
            exp_lose_u = int((u_diff < 0).sum())
            boot = unit_bootstrap_ci(u_bin, u_exp)
            pval = safe_wilcoxon(u_diff)

            # Fallback & periodic path stats
            bin_fb_d1 = sum(1 for r in sr if r["bin_fb_code"] == 1)
            bin_fb_d2 = sum(1 for r in sr if r["bin_fb_code"] == 2)
            exp_fb_d1 = sum(1 for r in sr if r["exp_fb_code"] == 1)
            exp_fb_d2 = sum(1 for r in sr if r["exp_fb_code"] == 2)

            blk_long_pre = sum(1 for r in sr if r["exp_n_seg_long"] > 0)
            blk_long_post = sum(1 for r in sr if r["exp_n_seg_long"] > 0 and r["exp_fb_code"] == 0)
            tot_long_segs = sum(r["exp_n_seg_long"] for r in sr)
            long_seg_pct = 100.0 * tot_long_segs / (n_blocks * K)

            bin_side_modes = dict(sorted(Counter(r["bin_side_mode"] for r in sr).items()))
            exp_side_modes = dict(sorted(Counter(r["exp_side_mode"] for r in sr).items()))

            num_4096 = ref_4096[billing] - bin_tot
            den_4096 = ref_4096[billing] - exp_tot
            gran_share = (100.0 * num_4096 / den_4096) if den_4096 > 0 else None

            summary_rows.append({
                "dataset": dataset_name,
                "billing": billing,
                "seg_len": s,
                "K": K,
                "n_blocks": n_blocks,
                "n_units": n_units,
                "raw_bytes": raw_b,
                "bin_total_bytes": bin_tot,
                "exp_total_bytes": exp_tot,
                "diff_bin_minus_exp_bytes": diff_b,
                "diff_pct_of_bin": round(diff_pct, 6),
                "boot_ci_lo_pct": round(boot["ci_lo_pct"], 6),
                "boot_ci_hi_pct": round(boot["ci_hi_pct"], 6),
                "unit_wilcoxon_p": round(pval, 6) if pval is not None else "",
                "bin_bits_per_val": round(8.0 * bin_tot / n_vals, 5),
                "exp_bits_per_val": round(8.0 * exp_tot / n_vals, 5),
                "bin_header_bytes": bin_hdr,
                "bin_side_bytes": bin_side,
                "bin_res_bytes": bin_res,
                "exp_header_bytes": exp_hdr,
                "exp_side_bytes": exp_side,
                "exp_res_bytes": exp_res,
                "delta_res_saved_bytes": bin_res - exp_res,
                "delta_side_extra_bytes": exp_side - bin_side,
                "bin_fb_blocks": bin_fb_d1 + bin_fb_d2,
                "bin_fb_d1": bin_fb_d1,
                "bin_fb_d2": bin_fb_d2,
                "bin_fb_pct": round(100.0 * (bin_fb_d1 + bin_fb_d2) / n_blocks, 2),
                "exp_fb_blocks": exp_fb_d1 + exp_fb_d2,
                "exp_fb_d1": exp_fb_d1,
                "exp_fb_d2": exp_fb_d2,
                "exp_fb_pct": round(100.0 * (exp_fb_d1 + exp_fb_d2) / n_blocks, 2),
                "exp_win_blocks": exp_win_blk,
                "tie_blocks": tie_blk,
                "exp_lose_blocks": exp_lose_blk,
                "max_block_gain_bytes": max(b_diffs),
                "min_block_gain_bytes": min(b_diffs),
                "exp_win_units": exp_win_u,
                "tie_units": tie_u,
                "exp_lose_units": exp_lose_u,
                "blocks_using_long_lag_pre": blk_long_pre,
                "blocks_using_long_lag_post": blk_long_post,
                "total_long_segs": tot_long_segs,
                "long_seg_pct": round(long_seg_pct, 4),
                "mean_bin_switches": round(float(np.mean([r["bin_n_switches"] for r in sr])), 3),
                "mean_exp_switches": round(float(np.mean([r["exp_n_switches"] for r in sr])), 3),
                "num_4096_to_S_bin": num_4096,
                "den_4096_to_S_exp": den_4096,
                "granularity_share_pct": round(gran_share, 4) if gran_share is not None else "",
                "bin_side_modes": json.dumps(bin_side_modes),
                "exp_side_modes": json.dumps(exp_side_modes),
            })
    return summary_rows


def analyze_loo_global_interval(dataset_name: str, rows: list):
    """
    Budget Control 1: Leave-One-Unit-Out global interval selection.
    Select S* minimizing total bytes on OTHER units ONLY (tie -> coarser S),
    separately for `bin` and `exp`, both over the exact same 10 intervals.
    """
    units = []
    seen = set()
    for r in rows:
        if r["unit_id"] not in seen:
            seen.add(r["unit_id"])
            units.append(r["unit_id"])

    # Pre-aggregate unit bytes by (billing, mode, unit_id, seg_len)
    unit_bytes = defaultdict(int)
    block_rows_by_unit_seg = defaultdict(list)
    for r in rows:
        u = r["unit_id"]
        s = r["seg_len"]
        block_rows_by_unit_seg[(u, s)].append(r)
        unit_bytes[("post", "bin", u, s)] += r["bin_post_total_bytes"]
        unit_bytes[("post", "exp", u, s)] += r["exp_post_total_bytes"]
        unit_bytes[("pre", "bin", u, s)] += r["bin_pre_total_bytes"]
        unit_bytes[("pre", "exp", u, s)] += r["exp_pre_total_bytes"]

    fold_rows = []
    summary_rows = []

    for billing in ("post", "pre"):
        tot_col_bin = f"bin_{billing}_total_bytes"
        tot_col_exp = f"exp_{billing}_total_bytes"

        u_bin_arr = []
        u_exp_arr = []
        sel_bin_counter = Counter()
        sel_exp_counter = Counter()
        blk_win = blk_tie = blk_lose = 0
        max_blk_gain = -10**9
        min_blk_gain = 10**9
        total_bin_32 = 0
        total_exp_32 = 0

        for u in units:
            train_units = [v for v in units if v != u]
            assert u not in train_units and len(train_units) == len(units) - 1

            # Bin training totals over 10 intervals (strictly excluding u)
            train_bin = {s: sum(unit_bytes[(billing, "bin", v, s)] for v in train_units) for s in ALL_SEGS}
            min_t_bin = min(train_bin.values())
            bin_tied_s = [s for s in ALL_SEGS if train_bin[s] == min_t_bin]
            # Tie -> coarser (larger seg_len)
            s_bin_star = max(bin_tied_s)

            # Exp training totals over 10 intervals (strictly excluding u)
            train_exp = {s: sum(unit_bytes[(billing, "exp", v, s)] for v in train_units) for s in ALL_SEGS}
            min_t_exp = min(train_exp.values())
            exp_tied_s = [s for s in ALL_SEGS if train_exp[s] == min_t_exp]
            s_exp_star = max(exp_tied_s)

            # Evaluate held-out unit u
            ho_bin = unit_bytes[(billing, "bin", u, s_bin_star)]
            ho_exp = unit_bytes[(billing, "exp", u, s_exp_star)]
            ho_diff = ho_bin - ho_exp

            # Unit's own oracle single interval (diagnostic regret only, NEVER used in selection)
            u_bin_best_val = min(unit_bytes[(billing, "bin", u, s)] for s in ALL_SEGS)
            u_bin_best_s = max(s for s in ALL_SEGS if unit_bytes[(billing, "bin", u, s)] == u_bin_best_val)
            u_exp_best_val = min(unit_bytes[(billing, "exp", u, s)] for s in ALL_SEGS)
            u_exp_best_s = max(s for s in ALL_SEGS if unit_bytes[(billing, "exp", u, s)] == u_exp_best_val)

            # Block-level comparison on held-out unit u
            b_bin_list = sorted(block_rows_by_unit_seg[(u, s_bin_star)], key=lambda x: x["block_global_idx"])
            b_exp_list = sorted(block_rows_by_unit_seg[(u, s_exp_star)], key=lambda x: x["block_global_idx"])
            assert len(b_bin_list) == len(b_exp_list)
            u_blk_w = u_blk_t = u_blk_l = 0
            for rb, re_ in zip(b_bin_list, b_exp_list):
                assert rb["block_global_idx"] == re_["block_global_idx"]
                d = rb[tot_col_bin] - re_[tot_col_exp]
                if d > 0:
                    u_blk_w += 1
                elif d == 0:
                    u_blk_t += 1
                else:
                    u_blk_l += 1
                if d > max_blk_gain:
                    max_blk_gain = d
                if d < min_blk_gain:
                    min_blk_gain = d
            blk_win += u_blk_w
            blk_tie += u_blk_t
            blk_lose += u_blk_l

            sel_bin_counter[s_bin_star] += 1
            sel_exp_counter[s_exp_star] += 1
            u_bin_arr.append(ho_bin)
            u_exp_arr.append(ho_exp)
            total_bin_32 += unit_bytes[(billing, "bin", u, 32)]
            total_exp_32 += unit_bytes[(billing, "exp", u, 32)]

            fold_rows.append({
                "dataset": dataset_name,
                "billing": billing,
                "heldout_unit": u,
                "n_blocks": len(b_bin_list),
                "train_selected_bin_S": s_bin_star,
                "train_bin_tie_count": len(bin_tied_s),
                "train_selected_exp_S": s_exp_star,
                "train_exp_tie_count": len(exp_tied_s),
                "heldout_bin_bytes": ho_bin,
                "heldout_exp_bytes": ho_exp,
                "heldout_diff_bin_minus_exp": ho_diff,
                "heldout_diff_pct": round(100.0 * ho_diff / ho_bin, 6),
                "heldout_blk_exp_win": u_blk_w,
                "heldout_blk_tie": u_blk_t,
                "heldout_blk_exp_lose": u_blk_l,
                "unit_oracle_bin_S": u_bin_best_s,
                "unit_oracle_bin_regret_bytes": ho_bin - u_bin_best_val,
                "unit_oracle_exp_S": u_exp_best_s,
                "unit_oracle_exp_regret_bytes": ho_exp - u_exp_best_val,
                "unit_bin_span_max_minus_min": max(unit_bytes[(billing, "bin", u, s)] for s in ALL_SEGS) - u_bin_best_val,
                "unit_exp_span_max_minus_min": max(unit_bytes[(billing, "exp", u, s)] for s in ALL_SEGS) - u_exp_best_val,
            })

        u_bin_np = np.array(u_bin_arr, dtype=np.float64)
        u_exp_np = np.array(u_exp_arr, dtype=np.float64)
        u_diff_np = u_bin_np - u_exp_np
        tot_bin = int(u_bin_np.sum())
        tot_exp = int(u_exp_np.sum())
        tot_diff = tot_bin - tot_exp
        boot = unit_bootstrap_ci(u_bin_np, u_exp_np)
        pval = safe_wilcoxon(u_diff_np)

        summary_rows.append({
            "dataset": dataset_name,
            "billing": billing,
            "n_units": len(units),
            "n_blocks": blk_win + blk_tie + blk_lose,
            "loo_bin_total_bytes": tot_bin,
            "loo_exp_total_bytes": tot_exp,
            "loo_diff_bin_minus_exp_bytes": tot_diff,
            "loo_diff_pct_of_bin": round(100.0 * tot_diff / tot_bin, 6),
            "boot_ci_lo_pct": round(boot["ci_lo_pct"], 6),
            "boot_ci_hi_pct": round(boot["ci_hi_pct"], 6),
            "unit_wilcoxon_p": round(pval, 6) if pval is not None else "",
            "exp_win_units": int((u_diff_np > 0).sum()),
            "tie_units": int((u_diff_np == 0).sum()),
            "exp_lose_units": int((u_diff_np < 0).sum()),
            "exp_win_blocks": blk_win,
            "tie_blocks": blk_tie,
            "exp_lose_blocks": blk_lose,
            "max_block_gain_bytes": max_blk_gain,
            "min_block_gain_bytes": min_blk_gain,
            "selected_bin_S_dist": json.dumps(dict(sorted(sel_bin_counter.items()))),
            "selected_exp_S_dist": json.dumps(dict(sorted(sel_exp_counter.items()))),
            "loo_bin_vs_S32_saved_bytes": total_bin_32 - tot_bin,
            "loo_exp_vs_S32_saved_bytes": total_exp_32 - tot_exp,
            "metadata_sli2_extra_bytes": 0,
            "metadata_compact_global_interval_bits": 4,
            "metadata_compact_global_interval_bytes_aligned": 1,
            "metadata_compact_per_unit_bytes_aligned": len(units),
            "metadata_candidate_set_decoder_bytes": 0,
        })

    return fold_rows, summary_rows


def analyze_oracle_per_block_10(dataset_name: str, rows: list):
    """
    Budget Control 2: Per-block exhaustive 10-interval upper bound.
    Compare:
      - bin_10 (local shortest across 10 intervals)
      - union_20 (union shortest across 10 bin + 10 exp = 20 candidates)
      - exp_10 (expanded-only shortest across 10 intervals)
    """
    by_blk = defaultdict(dict)
    blk_meta = {}
    units = []
    seen_u = set()
    for r in rows:
        b = r["block_global_idx"]
        by_blk[b][r["seg_len"]] = r
        if b not in blk_meta:
            blk_meta[b] = (r["unit_id"], r["unit_block_idx"], r["raw_bytes"])
        if r["unit_id"] not in seen_u:
            seen_u.add(r["unit_id"])
            units.append(r["unit_id"])

    blk_ids = sorted(by_blk.keys())
    per_blk_out = []
    summary_out = []

    for billing in ("post", "pre"):
        col_bin = f"bin_{billing}_total_bytes"
        col_exp = f"exp_{billing}_total_bytes"

        u_bin10 = defaultdict(int)
        u_exp10 = defaultdict(int)
        u_union20 = defaultdict(int)

        bin10_s_hist = Counter()
        exp10_s_hist = Counter()
        union_s_hist = Counter()
        union_exp_win_s_hist = Counter()

        union_exp_wins = 0
        union_ties_or_bin = 0
        exp10_win_vs_bin10 = exp10_tie_vs_bin10 = exp10_lose_vs_bin10 = 0
        bin10_tie_blocks = 0
        exp10_tie_blocks = 0
        gains_union = []
        diffs_exp10 = []

        for b in blk_ids:
            u, ubi, raw_b = blk_meta[b]
            m = by_blk[b]
            assert len(m) == 10

            bin_vals = {s: m[s][col_bin] for s in ALL_SEGS}
            exp_vals = {s: m[s][col_exp] for s in ALL_SEGS}

            b_min = min(bin_vals.values())
            b_tied = [s for s in ALL_SEGS if bin_vals[s] == b_min]
            b_best_s = max(b_tied)  # coarser on tie
            if len(b_tied) > 1:
                bin10_tie_blocks += 1

            e_min = min(exp_vals.values())
            e_tied = [s for s in ALL_SEGS if exp_vals[s] == e_min]
            e_best_s = max(e_tied)
            if len(e_tied) > 1:
                exp10_tie_blocks += 1

            if e_min < b_min:
                u_min = e_min
                u_winner = "exp"
                u_best_s = e_best_s
                union_exp_wins += 1
                union_exp_win_s_hist[e_best_s] += 1
            else:
                u_min = b_min
                u_winner = "bin"
                u_best_s = b_best_s
                union_ties_or_bin += 1

            g_union = b_min - u_min
            d_exp10 = b_min - e_min
            gains_union.append(g_union)
            diffs_exp10.append(d_exp10)

            if d_exp10 > 0:
                exp10_win_vs_bin10 += 1
            elif d_exp10 == 0:
                exp10_tie_vs_bin10 += 1
            else:
                exp10_lose_vs_bin10 += 1

            u_bin10[u] += b_min
            u_exp10[u] += e_min
            u_union20[u] += u_min

            bin10_s_hist[b_best_s] += 1
            exp10_s_hist[e_best_s] += 1
            union_s_hist[u_best_s] += 1

            e_row = m[e_best_s]
            per_blk_out.append({
                "dataset": dataset_name,
                "billing": billing,
                "unit_id": u,
                "block_global_idx": b,
                "unit_block_idx": ubi,
                "raw_bytes": raw_b,
                "bin10_bytes": b_min,
                "bin10_best_S": b_best_s,
                "bin10_n_tied_S": len(b_tied),
                "exp10_bytes": e_min,
                "exp10_best_S": e_best_s,
                "exp10_n_tied_S": len(e_tied),
                "union20_bytes": u_min,
                "union20_winner": u_winner,
                "union20_best_S": u_best_s,
                "gain_union_vs_bin10_bytes": g_union,
                "diff_bin10_minus_exp10_bytes": d_exp10,
                "exp10_best_n_seg_long": e_row["exp_n_seg_long"],
                "exp10_best_top_lag": e_row["exp_top_long_lag"],
                "exp10_best_fb": e_row["exp_fb_code"],
            })

        ub_np = np.array([u_bin10[u] for u in units], dtype=np.float64)
        ue_np = np.array([u_exp10[u] for u in units], dtype=np.float64)
        uu_np = np.array([u_union20[u] for u in units], dtype=np.float64)

        tot_b10 = int(ub_np.sum())
        tot_e10 = int(ue_np.sum())
        tot_u20 = int(uu_np.sum())
        gain_u = tot_b10 - tot_u20
        diff_e = tot_b10 - tot_e10

        boot_u = unit_bootstrap_ci(ub_np, uu_np)
        boot_e = unit_bootstrap_ci(ub_np, ue_np)
        p_u = safe_wilcoxon(ub_np - uu_np)
        p_e = safe_wilcoxon(ub_np - ue_np)

        n_blk = len(blk_ids)
        assert exp10_win_vs_bin10 + exp10_tie_vs_bin10 + exp10_lose_vs_bin10 == n_blk
        assert union_exp_wins + union_ties_or_bin == n_blk
        summary_out.append({
            "dataset": dataset_name,
            "billing": billing,
            "n_units": len(units),
            "n_blocks": n_blk,
            "bin10_total_bytes": tot_b10,
            "exp10_total_bytes": tot_e10,
            "union20_total_bytes": tot_u20,
            "union_vs_bin10_saved_bytes": gain_u,
            "union_vs_bin10_saved_pct": round(100.0 * gain_u / tot_b10, 6),
            "union_vs_bin10_boot_lo_pct": round(boot_u["ci_lo_pct"], 6),
            "union_vs_bin10_boot_hi_pct": round(boot_u["ci_hi_pct"], 6),
            "union_vs_bin10_wilcoxon_p": round(p_u, 6) if p_u is not None else "",
            "union_exp_win_blocks": union_exp_wins,
            "union_exp_win_blocks_pct": round(100.0 * union_exp_wins / n_blk, 3),
            "union_exp_win_units": int(((ub_np - uu_np) > 0).sum()),
            "union_max_block_gain_bytes": max(gains_union),
            "exp10_vs_bin10_diff_bytes": diff_e,
            "exp10_vs_bin10_diff_pct": round(100.0 * diff_e / tot_b10, 6),
            "exp10_vs_bin10_boot_lo_pct": round(boot_e["ci_lo_pct"], 6),
            "exp10_vs_bin10_boot_hi_pct": round(boot_e["ci_hi_pct"], 6),
            "exp10_vs_bin10_wilcoxon_p": round(p_e, 6) if p_e is not None else "",
            "exp10_win_blocks": exp10_win_vs_bin10,
            "exp10_tie_blocks": exp10_tie_vs_bin10,
            "exp10_lose_blocks": exp10_lose_vs_bin10,
            "exp10_win_units": int(((ub_np - ue_np) > 0).sum()),
            "exp10_tie_units": int(((ub_np - ue_np) == 0).sum()),
            "exp10_lose_units": int(((ub_np - ue_np) < 0).sum()),
            "bin10_internal_S_tie_blocks": bin10_tie_blocks,
            "exp10_internal_S_tie_blocks": exp10_tie_blocks,
            "bin10_best_S_hist": json.dumps(dict(sorted(bin10_s_hist.items()))),
            "exp10_best_S_hist": json.dumps(dict(sorted(exp10_s_hist.items()))),
            "union20_best_S_hist": json.dumps(dict(sorted(union_s_hist.items()))),
            "union20_exp_win_S_hist": json.dumps(dict(sorted(union_exp_win_s_hist.items()))),
            "sli2_native_extra_selector_bytes": 0,
            "compact_4bit_tag_total_bytes": (n_blk * 4 + 7) // 8,
            "compact_1B_tag_total_bytes": n_blk,
        })

    return per_blk_out, summary_out


def extract_counterexamples(ecg_rows, chest_rows, loo_folds, oracle_blks):
    """Extract explicit counterexamples for both ECG and Chest."""
    out = []

    # 1. ECG top blocks where exp beats bin under oracle 10-interval union (post_fb)
    ecg_o = [r for r in oracle_blks if r["dataset"] == "ECG" and r["billing"] == "post" and r["gain_union_vs_bin10_bytes"] > 0]
    ecg_o.sort(key=lambda r: (-r["gain_union_vs_bin10_bytes"], r["block_global_idx"]))
    for rank, r in enumerate(ecg_o[:15], 1):
        out.append({
            "category": "ECG_oracle10_exp_win_top_blocks",
            "rank": rank,
            "dataset": "ECG",
            "unit_id": r["unit_id"],
            "block_global_idx": r["block_global_idx"],
            "unit_block_idx": r["unit_block_idx"],
            "metric_label": "bin10_minus_union20_post",
            "value_bytes": r["gain_union_vs_bin10_bytes"],
            "detail": (
                f"bin10={r['bin10_bytes']}B(S={r['bin10_best_S']}) vs exp10={r['exp10_bytes']}B(S={r['exp10_best_S']}), "
                f"long_segs={r['exp10_best_n_seg_long']}, top_lag={r['exp10_best_top_lag']}"
            ),
        })

    # 2. ECG records where exp beats bin under LOO (post_fb)
    ecg_loo = [r for r in loo_folds if r["dataset"] == "ECG" and r["billing"] == "post" and r["heldout_diff_bin_minus_exp"] > 0]
    ecg_loo.sort(key=lambda r: (-r["heldout_diff_bin_minus_exp"], r["heldout_unit"]))
    for rank, r in enumerate(ecg_loo, 1):
        out.append({
            "category": "ECG_loo_exp_win_records",
            "rank": rank,
            "dataset": "ECG",
            "unit_id": r["heldout_unit"],
            "block_global_idx": -1,
            "unit_block_idx": -1,
            "metric_label": "loo_bin_minus_exp_post",
            "value_bytes": r["heldout_diff_bin_minus_exp"],
            "detail": (
                f"S_bin*={r['train_selected_bin_S']}({r['heldout_bin_bytes']}B) vs "
                f"S_exp*={r['train_selected_exp_S']}({r['heldout_exp_bytes']}B), "
                f"win_blks={r['heldout_blk_exp_win']}/{r['n_blocks']}"
            ),
        })

    # 3. Chest subjects where exp LOSES to bin under LOO (post_fb)
    ch_loo_lose = [r for r in loo_folds if r["dataset"] == "chest" and r["billing"] == "post" and r["heldout_diff_bin_minus_exp"] <= 0]
    ch_loo_lose.sort(key=lambda r: (r["heldout_diff_bin_minus_exp"], int(r["heldout_unit"])))
    for rank, r in enumerate(ch_loo_lose, 1):
        out.append({
            "category": "Chest_loo_exp_nonwin_subjects",
            "rank": rank,
            "dataset": "chest",
            "unit_id": r["heldout_unit"],
            "block_global_idx": -1,
            "unit_block_idx": -1,
            "metric_label": "loo_bin_minus_exp_post",
            "value_bytes": r["heldout_diff_bin_minus_exp"],
            "detail": (
                f"S_bin*={r['train_selected_bin_S']}({r['heldout_bin_bytes']}B) vs "
                f"S_exp*={r['train_selected_exp_S']}({r['heldout_exp_bytes']}B), "
                f"W/T/L={r['heldout_blk_exp_win']}/{r['heldout_blk_tie']}/{r['heldout_blk_exp_lose']}"
            ),
        })

    # 4. Chest blocks where exp10 LOSES strictly to bin10 (post_fb)
    ch_o_lose = [r for r in oracle_blks if r["dataset"] == "chest" and r["billing"] == "post" and r["diff_bin10_minus_exp10_bytes"] < 0]
    ch_o_lose.sort(key=lambda r: (r["diff_bin10_minus_exp10_bytes"], r["block_global_idx"]))
    for rank, r in enumerate(ch_o_lose[:15], 1):
        out.append({
            "category": "Chest_oracle10_exp10_lose_to_bin10_blocks",
            "rank": rank,
            "dataset": "chest",
            "unit_id": r["unit_id"],
            "block_global_idx": r["block_global_idx"],
            "unit_block_idx": r["unit_block_idx"],
            "metric_label": "bin10_minus_exp10_post",
            "value_bytes": r["diff_bin10_minus_exp10_bytes"],
            "detail": (
                f"bin10={r['bin10_bytes']}B(S={r['bin10_best_S']}) vs exp10={r['exp10_bytes']}B(S={r['exp10_best_S']}), "
                f"long_segs={r['exp10_best_n_seg_long']}"
            ),
        })

    # 5. Chest top blocks where exp wins big under oracle 10-interval union (post_fb)
    ch_o_win = [r for r in oracle_blks if r["dataset"] == "chest" and r["billing"] == "post" and r["gain_union_vs_bin10_bytes"] > 0]
    ch_o_win.sort(key=lambda r: (-r["gain_union_vs_bin10_bytes"], r["block_global_idx"]))
    for rank, r in enumerate(ch_o_win[:10], 1):
        out.append({
            "category": "Chest_oracle10_exp_win_top_blocks",
            "rank": rank,
            "dataset": "chest",
            "unit_id": r["unit_id"],
            "block_global_idx": r["block_global_idx"],
            "unit_block_idx": r["unit_block_idx"],
            "metric_label": "bin10_minus_union20_post",
            "value_bytes": r["gain_union_vs_bin10_bytes"],
            "detail": (
                f"bin10={r['bin10_bytes']}B(S={r['bin10_best_S']}) vs exp10={r['exp10_bytes']}B(S={r['exp10_best_S']}), "
                f"long_segs={r['exp10_best_n_seg_long']}, top_lag={r['exp10_best_top_lag']}"
            ),
        })

    # 6. Chest least-sensitive subjects vs ECG most-sensitive records (span across 10 intervals, bin post_fb)
    ch_loo_all = [r for r in loo_folds if r["dataset"] == "chest" and r["billing"] == "post"]
    ch_loo_all.sort(key=lambda r: r["unit_bin_span_max_minus_min"] / r["heldout_bin_bytes"])
    for rank, r in enumerate(ch_loo_all[:5], 1):
        pct = 100.0 * r["unit_bin_span_max_minus_min"] / r["heldout_bin_bytes"]
        out.append({
            "category": "Chest_least_interval_sensitive_subjects",
            "rank": rank,
            "dataset": "chest",
            "unit_id": r["heldout_unit"],
            "block_global_idx": -1,
            "unit_block_idx": -1,
            "metric_label": "bin_10interval_span_bytes",
            "value_bytes": r["unit_bin_span_max_minus_min"],
            "detail": f"span={r['unit_bin_span_max_minus_min']}B ({pct:.3f}% of LOO bin), oracle_bin_S={r['unit_oracle_bin_S']}, oracle_exp_S={r['unit_oracle_exp_S']}",
        })

    return out


# ---------------------------------------------------------------------------
# Local Single-Thread CPU Compute-Cost Benchmark for Exhaustive 10-Interval Search
# ---------------------------------------------------------------------------

def _enc_single(x: np.ndarray, cand: np.ndarray, seg_len: int) -> bytes:
    C, T = x.shape
    K = T // seg_len
    d1 = r02._encode_delta1_i16(x)
    d2 = r02._encode_delta2_i16(x)
    b_d1 = r15._pack_sli2_huff_block(d1, r02.INT_M_DELTA1, seg_len, b"")
    b_d2 = r15._pack_sli2_huff_block(d2, r02.INT_M_DELTA2, seg_len, b"")
    costs = r02._int_segment_costs(x, cand, seg_len).sum(axis=1)
    sh = _viterbi_lag_path(costs, cand, DP_C, DP_J)
    sb = r02.encode_paths_u16_smart(sh.reshape(1, K), joint=False)
    d_p = r02._apply_int_lag_predictor(x, np.broadcast_to(sh.reshape(1, K), (C, K)).copy(), seg_len)
    b_p = r15._pack_sli2_huff_block(d_p, r02.INT_M_SHARED_VAR, seg_len, sb)
    return r15._select_with_fb(b_p, b_d1, b_d2)


def _enc_exhaustive_10_shared(x: np.ndarray, cand: np.ndarray) -> bytes:
    C, T = x.shape
    d1 = r02._encode_delta1_i16(x)
    d2 = r02._encode_delta2_i16(x)
    res_d1 = r02.encode_int_residuals(d1, r02.ENT_BITLEN_HUFF)
    res_d2 = r02.encode_int_residuals(d2, r02.ENT_BITLEN_HUFF)
    costs_8_sum = r02._int_segment_costs(x, cand, 8).sum(axis=1)
    best_blob = None
    for s in ALL_SEGS:
        K = T // s
        f = s // 8
        cs = costs_8_sum if f == 1 else np.ascontiguousarray(costs_8_sum.reshape(K, f, -1).sum(axis=1))
        sh = _viterbi_lag_path(cs, cand, DP_C, DP_J)
        sb = r02.encode_paths_u16_smart(sh.reshape(1, K), joint=False)
        d_p = r02._apply_int_lag_predictor(x, np.broadcast_to(sh.reshape(1, K), (C, K)).copy(), s)
        b_p = r15._pack_sli2_huff_block(d_p, r02.INT_M_SHARED_VAR, s, sb)
        b_d1 = struct.pack("<4sBBHIHI", r02.MAGIC_INT, r02.INT_M_DELTA1, r02.ENT_BITLEN_HUFF, C, T, s, 0) + res_d1
        b_d2 = struct.pack("<4sBBHIHI", r02.MAGIC_INT, r02.INT_M_DELTA2, r02.ENT_BITLEN_HUFF, C, T, s, 0) + res_d2
        bl = r15._select_with_fb(b_p, b_d1, b_d2)
        if best_blob is None or len(bl) <= len(best_blob):
            best_blob = bl
    return best_blob


def _enc_exhaustive_union_20_shared(x: np.ndarray, cand_exp: np.ndarray) -> bytes:
    C, T = x.shape
    d1 = r02._encode_delta1_i16(x)
    d2 = r02._encode_delta2_i16(x)
    res_d1 = r02.encode_int_residuals(d1, r02.ENT_BITLEN_HUFF)
    res_d2 = r02.encode_int_residuals(d2, r02.ENT_BITLEN_HUFF)
    costs_8_sum = r02._int_segment_costs(x, cand_exp, 8).sum(axis=1)
    best_blob = None
    for s in ALL_SEGS:
        K = T // s
        f = s // 8
        cs_exp = costs_8_sum if f == 1 else np.ascontiguousarray(costs_8_sum.reshape(K, f, -1).sum(axis=1))
        cs_bin = np.ascontiguousarray(cs_exp[:, :2])
        b_d1 = struct.pack("<4sBBHIHI", r02.MAGIC_INT, r02.INT_M_DELTA1, r02.ENT_BITLEN_HUFF, C, T, s, 0) + res_d1
        b_d2 = struct.pack("<4sBBHIHI", r02.MAGIC_INT, r02.INT_M_DELTA2, r02.ENT_BITLEN_HUFF, C, T, s, 0) + res_d2

        sh_b = _viterbi_lag_path(cs_bin, CAND_BIN, DP_C, DP_J)
        sb_b = r02.encode_paths_u16_smart(sh_b.reshape(1, K), joint=False)
        d_b = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_b.reshape(1, K), (C, K)).copy(), s)
        bl_b = r15._select_with_fb(r15._pack_sli2_huff_block(d_b, r02.INT_M_SHARED_VAR, s, sb_b), b_d1, b_d2)
        if best_blob is None or len(bl_b) <= len(best_blob):
            best_blob = bl_b

        sh_e = _viterbi_lag_path(cs_exp, cand_exp, DP_C, DP_J)
        if not np.array_equal(sh_e, sh_b):
            sb_e = r02.encode_paths_u16_smart(sh_e.reshape(1, K), joint=False)
            d_e = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_e.reshape(1, K), (C, K)).copy(), s)
            bl_e = r15._select_with_fb(r15._pack_sli2_huff_block(d_e, r02.INT_M_SHARED_VAR, s, sb_e), b_d1, b_d2)
            if len(bl_e) < len(best_blob):
                best_blob = bl_e
    return best_blob


def _enc_exhaustive_union_20_naive(x: np.ndarray, cand_exp: np.ndarray) -> bytes:
    """Naive 10-interval independent brute-force (no power-of-2 cost sharing across intervals)."""
    best_blob = None
    for s in ALL_SEGS:
        bl_b = _enc_single(x, CAND_BIN, s)
        if best_blob is None or len(bl_b) <= len(best_blob):
            best_blob = bl_b
        bl_e = _enc_single(x, cand_exp, s)
        if len(bl_e) < len(best_blob):
            best_blob = bl_e
    return best_blob


def run_compute_cost_timing(loo_summary_rows: list, oracle_summary_rows: list, log):
    """
    Stratified single-thread local CPU timing benchmark (3 interleaved rounds after warmup):
      - ECG: 41 blocks (block 0 of EVERY one of the 41 records) -> scaled to 1,312 blocks
      - Chest: 45 blocks (3 blocks from EVERY one of the 15 subjects: 0, mid, last) -> scaled to 462 blocks
    """
    log("\n--- Running Single-Thread Local CPU Compute-Cost Timing (Stratified Across 100% Units, 3 Rounds) ---")
    npz = np.load(REAL_DIR / "r21" / "data" / "blocks_int16.npz", allow_pickle=False)
    X_ecg = np.ascontiguousarray(npz["X"], dtype=np.int16)
    recs = [str(r) for r in npz["record"]]
    ecg_sample = []
    seen_r = set()
    for i, r in enumerate(recs):
        if r not in seen_r:
            seen_r.add(r)
            ecg_sample.append(X_ecg[i])
    assert len(ecg_sample) == 41

    uci_zip = REAL_DIR / "r08" / "data" / "uci_287_raw.zip"
    chest_sample = []
    with zipfile.ZipFile(uci_zip) as z:
        for sid in range(1, 16):
            p, = [n for n in z.namelist() if Path(n).name == f"{sid}.csv"]
            with z.open(p) as f:
                arr = np.loadtxt(f, dtype=np.int16, delimiter=",", usecols=(1, 2, 3)).T
            nb = arr.shape[1] // BLOCK_T
            for j in (0, nb // 2, nb - 1):
                chest_sample.append(np.ascontiguousarray(arr[:, BLOCK_T * j : BLOCK_T * (j + 1)], dtype=np.int16))
    assert len(chest_sample) == 45

    # Warmup all code paths
    for x, ce in ((ecg_sample[0], CAND_ECG_EXP), (chest_sample[0], CAND_CHEST_EXP)):
        _enc_single(x, CAND_BIN, 32)
        _enc_single(x, ce, 32)
        _enc_exhaustive_10_shared(x, CAND_BIN)
        _enc_exhaustive_10_shared(x, ce)
        _enc_exhaustive_union_20_shared(x, ce)
        _enc_exhaustive_union_20_naive(x, ce)

    # Identify modal LOO S* for each dataset (post_fb)
    loo_map = {(r["dataset"], r["billing"]): r for r in loo_summary_rows}
    ora_map = {(r["dataset"], r["billing"]): r for r in oracle_summary_rows}

    timing_rows = []
    rng = np.random.default_rng(20261224)

    for ds_name, sample_xs, cand_exp, total_blocks in [
        ("ECG", ecg_sample, CAND_ECG_EXP, 1312),
        ("chest", chest_sample, CAND_CHEST_EXP, 462),
    ]:
        l_row = loo_map[(ds_name, "post")]
        o_row = ora_map[(ds_name, "post")]
        s_bin_modal = int(max(json.loads(l_row["selected_bin_S_dist"]).items(), key=lambda kv: kv[1])[0])
        s_exp_modal = int(max(json.loads(l_row["selected_exp_S_dist"]).items(), key=lambda kv: kv[1])[0])

        ops = [
            ("fixed_bin_32", lambda x: _enc_single(x, CAND_BIN, 32)),
            (f"fixed_bin_loo_S{s_bin_modal}", lambda x, s=s_bin_modal: _enc_single(x, CAND_BIN, s)),
            ("fixed_exp_32", lambda x, c=cand_exp: _enc_single(x, c, 32)),
            (f"fixed_exp_loo_S{s_exp_modal}", lambda x, c=cand_exp, s=s_exp_modal: _enc_single(x, c, s)),
            ("exhaustive_bin_10_shared", lambda x: _enc_exhaustive_10_shared(x, CAND_BIN)),
            ("exhaustive_exp_10_shared", lambda x, c=cand_exp: _enc_exhaustive_10_shared(x, c)),
            ("exhaustive_union_20_shared", lambda x, c=cand_exp: _enc_exhaustive_union_20_shared(x, c)),
            ("exhaustive_union_20_naive", lambda x, c=cand_exp: _enc_exhaustive_union_20_naive(x, c)),
        ]

        n_rounds = 3
        round_totals_ms = {name: [] for name, _ in ops}
        per_block_ms = {name: [] for name, _ in ops}

        for r_idx in range(n_rounds):
            tasks = [(bi, name, fn) for bi in range(len(sample_xs)) for name, fn in ops]
            order = rng.permutation(len(tasks))
            r_sum = defaultdict(float)
            for ti in order:
                bi, name, fn = tasks[ti]
                t0 = time.perf_counter()
                _ = fn(sample_xs[bi])
                dt_ms = (time.perf_counter() - t0) * 1000.0
                r_sum[name] += dt_ms
                per_block_ms[name].append(dt_ms)
            for name, _ in ops:
                round_totals_ms[name].append(r_sum[name])

        base_ms_per_blk = float(np.median(round_totals_ms[f"fixed_bin_loo_S{s_bin_modal}"])) / len(sample_xs)
        b10_ms_per_blk = float(np.median(round_totals_ms["exhaustive_bin_10_shared"])) / len(sample_xs)

        for name, _ in ops:
            med_round_ms = float(np.median(round_totals_ms[name]))
            mean_ms_blk = med_round_ms / len(sample_xs)
            med_ms_blk = float(np.median(per_block_ms[name]))
            est_full_sec = mean_ms_blk * total_blocks / 1000.0
            cv_pct = 100.0 * float(np.std(round_totals_ms[name], ddof=1) / np.mean(round_totals_ms[name]))
            timing_rows.append({
                "dataset": ds_name,
                "mode": name,
                "sample_blocks": len(sample_xs),
                "total_dataset_blocks": total_blocks,
                "n_rounds": n_rounds,
                "mean_ms_per_block": round(mean_ms_blk, 4),
                "median_ms_per_block": round(med_ms_blk, 4),
                "round_cv_pct": round(cv_pct, 2),
                "est_full_dataset_sec": round(est_full_sec, 3),
                "slowdown_vs_fixed_bin_loo": round(mean_ms_blk / base_ms_per_blk, 2),
                "slowdown_vs_exhaustive_bin10": round(mean_ms_blk / b10_ms_per_blk, 2),
            })
            log(
                f"  [TIMING {ds_name:5s}] {name:28s}: {mean_ms_blk:7.3f} ms/blk "
                f"(est full={est_full_sec:6.2f}s, {mean_ms_blk/base_ms_per_blk:5.2f}x vs bin_loo, CV={cv_pct:.2f}%)"
            )

    return timing_rows


def write_csv(path: Path, rows: list):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    t0 = time.perf_counter()
    log_lines = []

    def log(msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== R22 Stage 2: Full Sensitivity Analysis, LOO, Oracle-10 Upper Bound & Compute Cost ===")
    ecg_csv = RESULTS_DIR / "r22_ecg_per_block_all10.csv"
    chest_csv = RESULTS_DIR / "r22_chest_per_block_all10.csv"
    assert ecg_csv.exists() and chest_csv.exists(), "Run Stage 1 (--phase all) first!"

    ecg_rows = load_per_block_csv(ecg_csv)
    chest_rows = load_per_block_csv(chest_csv)
    assert len(ecg_rows) == 1312 * 10
    assert len(chest_rows) == 462 * 10
    log(f"[LOAD] ECG rows={len(ecg_rows):,} (1,312 x 10), Chest rows={len(chest_rows):,} (462 x 10)")

    # 1. Fixed-interval curves
    fixed_ecg = analyze_fixed_intervals("ECG", ecg_rows)
    fixed_chest = analyze_fixed_intervals("chest", chest_rows)
    fixed_all = fixed_ecg + fixed_chest
    write_csv(RESULTS_DIR / "r22_fixed_interval_summary.csv", fixed_all)

    log("\n--- Fixed-Interval Post-Fallback Summary ---")
    for r in fixed_all:
        if r["billing"] == "post":
            log(
                f"  [{r['dataset']:5s}] S={r['seg_len']:4d} (K={r['K']:3d}): "
                f"bin={r['bin_total_bytes']:9,d}B exp={r['exp_total_bytes']:9,d}B "
                f"diff={r['diff_bin_minus_exp_bytes']:+7,d}B ({r['diff_pct_of_bin']:+.4f}%) "
                f"side(b/e)={r['bin_side_bytes']:6,d}/{r['exp_side_bytes']:6,d} "
                f"fb(b/e)={r['bin_fb_pct']:5.1f}%/{r['exp_fb_pct']:5.1f}% "
                f"W/T/L={r['exp_win_blocks']:3d}/{r['tie_blocks']:4d}/{r['exp_lose_blocks']:3d} "
                f"longBlk(post)={r['blocks_using_long_lag_post']:3d}"
            )

    # 2. LOO global interval selection
    loo_f_ecg, loo_s_ecg = analyze_loo_global_interval("ECG", ecg_rows)
    loo_f_ch, loo_s_ch = analyze_loo_global_interval("chest", chest_rows)
    loo_folds = loo_f_ecg + loo_f_ch
    loo_summary = loo_s_ecg + loo_s_ch
    write_csv(RESULTS_DIR / "r22_loo_folds.csv", loo_folds)
    write_csv(RESULTS_DIR / "r22_loo_summary.csv", loo_summary)

    log("\n--- Budget Control 1: LOO Global Interval Selection ---")
    for r in loo_summary:
        log(
            f"  [{r['dataset']:5s}][{r['billing']:4s}] LOO_bin={r['loo_bin_total_bytes']:,d}B ({r['selected_bin_S_dist']}) vs "
            f"LOO_exp={r['loo_exp_total_bytes']:,d}B ({r['selected_exp_S_dist']}) | "
            f"diff={r['loo_diff_bin_minus_exp_bytes']:+,d}B ({r['loo_diff_pct_of_bin']:+.4f}%, "
            f"95%CI=[{r['boot_ci_lo_pct']:+.4f}%, {r['boot_ci_hi_pct']:+.4f}%], p={r['unit_wilcoxon_p']}) | "
            f"units W/T/L={r['exp_win_units']}/{r['tie_units']}/{r['exp_lose_units']} | "
            f"vs S32 saved: bin={r['loo_bin_vs_S32_saved_bytes']:+,d}B, exp={r['loo_exp_vs_S32_saved_bytes']:+,d}B"
        )

    # 3. Per-block exhaustive 10-interval upper bound
    ora_b_ecg, ora_s_ecg = analyze_oracle_per_block_10("ECG", ecg_rows)
    ora_b_ch, ora_s_ch = analyze_oracle_per_block_10("chest", chest_rows)
    ora_blks = ora_b_ecg + ora_b_ch
    ora_summary = ora_s_ecg + ora_s_ch
    write_csv(RESULTS_DIR / "r22_oracle10_per_block.csv", ora_blks)
    write_csv(RESULTS_DIR / "r22_oracle10_summary.csv", ora_summary)

    log("\n--- Budget Control 2: Per-Block Exhaustive 10-Interval Upper Bound ---")
    for r in ora_summary:
        log(
            f"  [{r['dataset']:5s}][{r['billing']:4s}] bin10={r['bin10_total_bytes']:,d}B | "
            f"union20={r['union20_total_bytes']:,d}B (saved={r['union_vs_bin10_saved_bytes']:+,d}B / {r['union_vs_bin10_saved_pct']:+.4f}%, "
            f"95%CI=[{r['union_vs_bin10_boot_lo_pct']:+.4f}%, {r['union_vs_bin10_boot_hi_pct']:+.4f}%], "
            f"exp_win_blks={r['union_exp_win_blocks']}/{r['n_blocks']}, units={r['union_exp_win_units']}/{r['n_units']}) | "
            f"exp10={r['exp10_total_bytes']:,d}B (vs bin10: {r['exp10_vs_bin10_diff_bytes']:+,d}B / {r['exp10_vs_bin10_diff_pct']:+.4f}%)"
        )

    # 4. Counterexamples
    cex = extract_counterexamples(ecg_rows, chest_rows, loo_folds, ora_blks)
    write_csv(RESULTS_DIR / "r22_counterexamples.csv", cex)
    log(f"\n[COUNTEREXAMPLES] Extracted {len(cex)} counterexample rows -> r22_counterexamples.csv")

    # 5. Local CPU compute-cost timing
    timing_rows = run_compute_cost_timing(loo_summary, ora_summary, log)
    write_csv(RESULTS_DIR / "r22_compute_cost_timing.csv", timing_rows)

    # 6. Sensitivity span summary (H1 vs H2 quantitative check)
    sensitivity_metrics = {}
    for ds in ("ECG", "chest"):
        post_ds = [r for r in fixed_all if r["dataset"] == ds and r["billing"] == "post"]
        bin_vals = [r["bin_total_bytes"] for r in post_ds]
        exp_vals = [r["exp_total_bytes"] for r in post_ds]
        diffs_pct = [r["diff_pct_of_bin"] for r in post_ds]
        best_bin_row = min(post_ds, key=lambda r: (r["bin_total_bytes"], -r["seg_len"]))
        best_exp_row = min(post_ds, key=lambda r: (r["exp_total_bytes"], -r["seg_len"]))
        worst_bin_row = max(post_ds, key=lambda r: r["bin_total_bytes"])
        worst_exp_row = max(post_ds, key=lambda r: r["exp_total_bytes"])
        sensitivity_metrics[ds] = {
            "best_fixed_bin_S": best_bin_row["seg_len"],
            "best_fixed_bin_bytes": best_bin_row["bin_total_bytes"],
            "worst_fixed_bin_S": worst_bin_row["seg_len"],
            "worst_fixed_bin_bytes": worst_bin_row["bin_total_bytes"],
            "bin_span_bytes": worst_bin_row["bin_total_bytes"] - best_bin_row["bin_total_bytes"],
            "bin_span_pct_of_best": round(100.0 * (worst_bin_row["bin_total_bytes"] - best_bin_row["bin_total_bytes"]) / best_bin_row["bin_total_bytes"], 4),
            "best_fixed_exp_S": best_exp_row["seg_len"],
            "best_fixed_exp_bytes": best_exp_row["exp_total_bytes"],
            "worst_fixed_exp_S": worst_exp_row["seg_len"],
            "worst_fixed_exp_bytes": worst_exp_row["exp_total_bytes"],
            "exp_span_bytes": worst_exp_row["exp_total_bytes"] - best_exp_row["exp_total_bytes"],
            "exp_span_pct_of_best": round(100.0 * (worst_exp_row["exp_total_bytes"] - best_exp_row["exp_total_bytes"]) / best_exp_row["exp_total_bytes"], 4),
            "gap_pct_min": min(diffs_pct),
            "gap_pct_max": max(diffs_pct),
            "gap_pct_swing": round(max(diffs_pct) - min(diffs_pct), 4),
        }

    # Master JSON summary
    master = {
        "round": "R22",
        "analysis_type": "post_hoc_sensitivity",
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "numba": numba.__version__,
            "numba_threads": numba.get_num_threads(),
            "platform": platform.platform(),
        },
        "sensitivity_metrics": sensitivity_metrics,
        "fixed_interval_summary": fixed_all,
        "loo_summary": loo_summary,
        "oracle10_summary": ora_summary,
        "compute_cost_timing": timing_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (RESULTS_DIR / "r22_summary.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    # Deliverables SHA-256 manifest
    sha_rows = []
    for p in sorted(RESULTS_DIR.glob("*")):
        if p.is_file() and p.name != "deliverables_sha256.csv":
            sha_rows.append({
                "rel_path": f"real/r22/results/{p.name}",
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    write_csv(RESULTS_DIR / "deliverables_sha256.csv", sha_rows)

    log(f"\n[DONE] R22 Stage 2 finished in {time.perf_counter()-t0:.1f}s")
    (LOGS_DIR / "analyze_r22.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

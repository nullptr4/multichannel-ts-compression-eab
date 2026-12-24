"""
R30 Stage 4a: Comprehensive Statistical, Participant-Level, and Lag-Usage Analysis.

Computes:
  1. Participant-level (15 subjects) net replacement & optional savings across:
       - Stage 1 (Huffman-only, pre/post fallback, fair_skip192 & natural)
       - Stage 2 (Strictly isolated Huffman+FLAC two menus, optional & replacement)
       - Stage 3 (Same-path Rice+Huffman+FLAC Strategy A vs B)
  2. Window pairwise comparisons (W1-W2, W1-W3, W2-W3) with:
       - Participant win/tie/loss counts (n=15)
       - Participant-cluster bootstrap 95% CI (20,000 resamples, seed=20261224)
       - Paired two-sided exact Wilcoxon signed-rank p-values & Holm-Bonferroni adjusted p-values
  3. Lag usage, fallback rescue, and multi-cycle/harmonic overlap diagnostics
     (explaining why W2/W3 are NOT signal-free negative controls, without claiming physiological periods).

Usage (from repo root):
  python real/r30/scripts/analyze_r30.py
"""

import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np
from scipy.stats import wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
R30_DIR = SCRIPT_DIR.parent
RESULTS_DIR = R30_DIR / "results"
LOGS_DIR = R30_DIR / "logs"

sys.path.insert(0, str(SCRIPT_DIR))
import r30_codec as r30

BOOT_N = 20000
BOOT_SEED = 20261224


def cluster_bootstrap_ci(subj_vals: np.ndarray, seed: int = BOOT_SEED, n_boot: int = BOOT_N):
    """Participant-cluster bootstrap 95% CI for sum over 15 independent participants."""
    rng = np.random.default_rng(seed)
    n = len(subj_vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    sums = subj_vals[idx].sum(axis=1)
    lo, hi = np.percentile(sums, [2.5, 97.5])
    return float(lo), float(hi)


def paired_wilcoxon_p(diffs: np.ndarray):
    """Exact two-sided paired Wilcoxon signed-rank p-value across 15 subjects (handles all-zero gracefully)."""
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return 1.0
    res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="exact")
    return float(res.pvalue)


def holm_adjust(pvals: list) -> list:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def read_csv_rows(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    t0 = time.perf_counter()
    s1_local = read_csv_rows(RESULTS_DIR / "r30_stage1_local_per_block.csv")
    s1_arm = read_csv_rows(RESULTS_DIR / "r30_stage1_huff_per_block.csv")
    s2_flac = read_csv_rows(RESULTS_DIR / "r30_stage2_flac_standalone.csv")
    s2_menu = read_csv_rows(RESULTS_DIR / "r30_stage2_huff_flac_per_block.csv")
    s3_rice = read_csv_rows(RESULTS_DIR / "r30_stage3_rice_flac_per_block.csv")
    paths_npz = np.load(RESULTS_DIR / "r30_stage1_paths.npz", allow_pickle=False)

    subjects = sorted({int(r["subject"]) for r in s1_local})
    assert subjects == list(range(1, 16))
    win_names = [w[0] for w in r30.WINDOWS]

    # -----------------------------------------------------------------------
    # 1. Stage 1 (Huffman-only) Participant-Level Table
    # -----------------------------------------------------------------------
    part_huff_rows = []
    subj_huff_net = {}   # (regime, window) -> np.array(15)
    subj_huff_opt = {}
    subj_huff_pre = {}

    for regime in r30.REGIMES:
        for wname in win_names:
            by_s = defaultdict(list)
            for r in s1_arm:
                if r["regime"] == regime and r["window"] == wname:
                    by_s[int(r["subject"])].append(r)
            net_arr = []
            opt_arr = []
            pre_arr = []
            for sid in subjects:
                rows_s = by_s[sid]
                n_blk = len(rows_s)
                bin_pre = sum(int(r["bin_pre_total_bytes"]) for r in rows_s)
                exp_pre = sum(int(r["exp_pre_total_bytes"]) for r in rows_s)
                bin_post = sum(int(r["bin_post_total_bytes"]) for r in rows_s)
                exp_post = sum(int(r["exp_post_total_bytes"]) for r in rows_s)
                net_pre = bin_pre - exp_pre
                net_post = bin_post - exp_post
                opt_post = sum(int(r["opt_post_saving"]) for r in rows_s)
                w_blks = sum(1 for r in rows_s if int(r["diff_post_bin_minus_exp"]) > 0)
                l_blks = sum(1 for r in rows_s if int(r["diff_post_bin_minus_exp"]) < 0)
                t_blks = sum(1 for r in rows_s if int(r["diff_post_bin_minus_exp"]) == 0)
                long_pre_blks = sum(int(r["used_long_pre"]) for r in rows_s)
                long_post_blks = sum(int(r["used_long_post"]) for r in rows_s)
                seg_long_post = sum(int(r["n_seg_long_post"]) for r in rows_s)
                net_arr.append(net_post)
                opt_arr.append(opt_post)
                pre_arr.append(net_pre)
                part_huff_rows.append({
                    "regime": regime,
                    "window": wname,
                    "subject": sid,
                    "n_blocks": n_blk,
                    "bin_pre_bytes": bin_pre,
                    "exp_pre_bytes": exp_pre,
                    "net_pre_bytes": net_pre,
                    "bin_post_bytes": bin_post,
                    "exp_post_bytes": exp_post,
                    "net_post_bytes": net_post,
                    "net_post_pct": round(100.0 * net_post / bin_post, 5),
                    "opt_post_bytes": opt_post,
                    "opt_post_pct": round(100.0 * opt_post / bin_post, 5),
                    "win_blocks": w_blks,
                    "loss_blocks": l_blks,
                    "tie_blocks": t_blks,
                    "long_pre_blocks": long_pre_blks,
                    "long_post_blocks": long_post_blks,
                    "seg_long_post": seg_long_post,
                })
            subj_huff_net[(regime, wname)] = np.array(net_arr, dtype=np.int64)
            subj_huff_opt[(regime, wname)] = np.array(opt_arr, dtype=np.int64)
            subj_huff_pre[(regime, wname)] = np.array(pre_arr, dtype=np.int64)

    with (RESULTS_DIR / "r30_participant_huff.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(part_huff_rows[0].keys()))
        w.writeheader()
        w.writerows(part_huff_rows)

    # -----------------------------------------------------------------------
    # 2. Stage 2 (Strictly Isolated Huffman + FLAC) Participant-Level Table
    # -----------------------------------------------------------------------
    part_hf_rows = []
    subj_hf_opt = {}
    subj_hf_rep = {}
    for regime in r30.REGIMES:
        for wname in win_names:
            by_s = defaultdict(list)
            for r in s2_menu:
                if r["regime"] == regime and r["window"] == wname:
                    by_s[int(r["subject"])].append(r)
            opt_arr = []
            rep_arr = []
            for sid in subjects:
                rows_s = by_s[sid]
                loc_tot = sum(int(r["menu_h_local_bytes"]) for r in rows_s)
                opt_tot = sum(int(r["menu_h_opt_bytes"]) for r in rows_s)
                rep_tot = sum(int(r["menu_h_rep_bytes"]) for r in rows_s)
                opt_sav = sum(int(r["opt_saved_with_flac_bytes"]) for r in rows_s)
                rep_net = sum(int(r["rep_net_with_flac_bytes"]) for r in rows_s)
                opt_before = sum(int(r["opt_saved_no_flac_bytes"]) for r in rows_s)
                win_blks = sum(1 for r in rows_s if int(r["opt_saved_with_flac_bytes"]) > 0)
                max_blk = max(int(r["opt_saved_with_flac_bytes"]) for r in rows_s)
                opt_arr.append(opt_sav)
                rep_arr.append(rep_net)
                part_hf_rows.append({
                    "regime": regime,
                    "window": wname,
                    "subject": sid,
                    "n_blocks": len(rows_s),
                    "menu_h_local_bytes": loc_tot,
                    "menu_h_opt_bytes": opt_tot,
                    "menu_h_rep_bytes": rep_tot,
                    "opt_before_flac_bytes": opt_before,
                    "opt_with_flac_bytes": opt_sav,
                    "opt_with_flac_pct": round(100.0 * opt_sav / loc_tot, 5),
                    "rep_net_with_flac_bytes": rep_net,
                    "opt_win_blocks": win_blks,
                    "opt_max_block_bytes": max_blk,
                })
            subj_hf_opt[(regime, wname)] = np.array(opt_arr, dtype=np.int64)
            subj_hf_rep[(regime, wname)] = np.array(rep_arr, dtype=np.int64)

    with (RESULTS_DIR / "r30_participant_huff_flac.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(part_hf_rows[0].keys()))
        w.writeheader()
        w.writerows(part_hf_rows)

    # -----------------------------------------------------------------------
    # 3. Stage 3 (Same-Path Rice + Huffman + FLAC) Participant-Level Table
    # -----------------------------------------------------------------------
    part_rhf_rows = []
    subj_rhf_opt = {}
    subj_rhf_before = {}
    subj_rice_net = {}
    for regime in r30.REGIMES:
        for wname in win_names:
            by_s = defaultdict(list)
            for r in s3_rice:
                if r["regime"] == regime and r["window"] == wname:
                    by_s[int(r["subject"])].append(r)
            opt_arr = []
            bef_arr = []
            rnet_arr = []
            for sid in subjects:
                rows_s = by_s[sid]
                a_tot = sum(int(r["strategy_a_bytes"]) for r in rows_s)
                b_tot = sum(int(r["strategy_b_bytes"]) for r in rows_s)
                opt_bef = sum(int(r["opt_before_flac_bytes"]) for r in rows_s)
                opt_with = sum(int(r["opt_with_flac_bytes"]) for r in rows_s)
                rice_net = sum(int(r["rice_net_post_bytes"]) for r in rows_s)
                win_blks = sum(1 for r in rows_s if int(r["opt_with_flac_bytes"]) > 0)
                max_blk = max(int(r["opt_with_flac_bytes"]) for r in rows_s)
                opt_arr.append(opt_with)
                bef_arr.append(opt_bef)
                rnet_arr.append(rice_net)
                part_rhf_rows.append({
                    "regime": regime,
                    "window": wname,
                    "subject": sid,
                    "n_blocks": len(rows_s),
                    "strategy_a_bytes": a_tot,
                    "strategy_b_bytes": b_tot,
                    "rice_net_post_bytes": rice_net,
                    "opt_before_flac_bytes": opt_bef,
                    "opt_with_flac_bytes": opt_with,
                    "opt_with_flac_pct": round(100.0 * opt_with / a_tot, 5),
                    "opt_win_blocks": win_blks,
                    "opt_max_block_bytes": max_blk,
                })
            subj_rhf_opt[(regime, wname)] = np.array(opt_arr, dtype=np.int64)
            subj_rhf_before[(regime, wname)] = np.array(bef_arr, dtype=np.int64)
            subj_rice_net[(regime, wname)] = np.array(rnet_arr, dtype=np.int64)

    with (RESULTS_DIR / "r30_participant_rice_flac.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(part_rhf_rows[0].keys()))
        w.writeheader()
        w.writerows(part_rhf_rows)

    # -----------------------------------------------------------------------
    # 4. Arm-Level & Pairwise Window Statistical Tests (15 Participants)
    # -----------------------------------------------------------------------
    metric_specs = [
        ("huff_pre_net", subj_huff_pre),
        ("huff_post_net", subj_huff_net),
        ("huff_post_opt", subj_huff_opt),
        ("huff_flac_opt", subj_hf_opt),
        ("huff_flac_rep_net", subj_hf_rep),
        ("rice_only_post_net", subj_rice_net),
        ("rice_huff_before_flac_opt", subj_rhf_before),
        ("rice_huff_flac_opt", subj_rhf_opt),
    ]

    arm_stats = {}
    pairwise_rows = []
    pairs = [("W1_20_67", "W2_68_115"), ("W1_20_67", "W3_116_163"), ("W2_68_115", "W3_116_163")]

    for mname, mdict in metric_specs:
        arm_stats[mname] = {}
        for regime in r30.REGIMES:
            # Individual arm stats vs 0 (local baseline)
            for wname in win_names:
                vals = mdict[(regime, wname)]
                ci_lo, ci_hi = cluster_bootstrap_ci(vals)
                p_vs0 = paired_wilcoxon_p(vals)
                arm_stats[mname][f"{regime}__{wname}"] = {
                    "sum_bytes": int(vals.sum()),
                    "subj_wins": int((vals > 0).sum()),
                    "subj_losses": int((vals < 0).sum()),
                    "subj_ties": int((vals == 0).sum()),
                    "subj_min": int(vals.min()),
                    "subj_median": float(np.median(vals)),
                    "subj_max": int(vals.max()),
                    "boot_ci95_sum": [round(ci_lo, 1), round(ci_hi, 1)],
                    "wilcoxon_p_vs_local": round(p_vs0, 6),
                }

            # Pairwise window comparisons (Holm-Bonferroni across the 3 pairs within metric x regime)
            raw_ps = []
            tmp_rows = []
            for wa, wb in pairs:
                va = mdict[(regime, wa)]
                vb = mdict[(regime, wb)]
                d = va - vb
                ci_lo, ci_hi = cluster_bootstrap_ci(d)
                p_raw = paired_wilcoxon_p(d)
                raw_ps.append(p_raw)
                tmp_rows.append({
                    "metric": mname,
                    "regime": regime,
                    "window_a": wa,
                    "window_b": wb,
                    "sum_a_bytes": int(va.sum()),
                    "sum_b_bytes": int(vb.sum()),
                    "diff_a_minus_b_bytes": int(d.sum()),
                    "ratio_a_over_b": round(float(va.sum()) / float(vb.sum()), 4) if vb.sum() != 0 else None,
                    "subj_a_gt_b": int((d > 0).sum()),
                    "subj_a_lt_b": int((d < 0).sum()),
                    "subj_tie": int((d == 0).sum()),
                    "boot_ci95_lo": round(ci_lo, 1),
                    "boot_ci95_hi": round(ci_hi, 1),
                    "wilcoxon_p_raw": round(p_raw, 6),
                })
            adj_ps = holm_adjust(raw_ps)
            for row, pa in zip(tmp_rows, adj_ps):
                row["wilcoxon_p_holm3"] = round(pa, 6)
                pairwise_rows.append(row)

    with (RESULTS_DIR / "r30_window_pairwise_stats.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pairwise_rows[0].keys()))
        w.writeheader()
        w.writerows(pairwise_rows)

    # -----------------------------------------------------------------------
    # 5. Lag Usage, Multi-Cycle/Harmonic Overlap & Block-Union Diagnostics
    # -----------------------------------------------------------------------
    diag = {}
    for regime in r30.REGIMES:
        # Index per-block rows by (window, gidx)
        by_w = {wname: {} for wname in win_names}
        for r in s1_arm:
            if r["regime"] == regime:
                by_w[r["window"]][int(r["block_global_idx"])] = r

        # Top chosen long lags (post-fallback active segments only!)
        top_lags_post = {}
        for wname in win_names:
            cnt = Counter()
            paths = paths_npz[f"{regime}__{wname}"]
            for gidx in range(462):
                r = by_w[wname][gidx]
                if int(r["exp_fb_code"]) == 0:
                    p = paths[gidx]
                    for L in p[p >= 2]:
                        cnt[int(L)] += 1
            top_lags_post[wname] = {
                "total_active_long_segs_post": int(sum(cnt.values())),
                "distinct_lags_used_post": len(cnt),
                "top10_lags": [[int(k), int(v)] for k, v in cnt.most_common(10)],
            }

        # Block win overlap across windows
        wins_sets = {
            wname: {g for g in range(462) if int(by_w[wname][g]["diff_post_bin_minus_exp"]) > 0}
            for wname in win_names
        }
        w1_set, w2_set, w3_set = wins_sets["W1_20_67"], wins_sets["W2_68_115"], wins_sets["W3_116_163"]

        # Multi-cycle / harmonic ratio check on blocks where BOTH W1 and W2 (or W1 and W3) win post-fallback
        harmonic_checks = {}
        for other_w, mult_targets in [("W2_68_115", [2, 3]), ("W3_116_163", [2, 3, 4, 5])]:
            both_wins = sorted(w1_set & wins_sets[other_w])
            ratios = []
            near_int_mult = 0
            for g in both_wins:
                L1 = float(by_w["W1_20_67"][g]["med_long_lag_pre"])
                L2 = float(by_w[other_w][g]["med_long_lag_pre"])
                if L1 > 0 and L2 > 0:
                    rat = L2 / L1
                    ratios.append(rat)
                    if any(abs(rat - m) <= 0.15 for m in mult_targets):
                        near_int_mult += 1
            harmonic_checks[f"{other_w}_vs_W1"] = {
                "n_blocks_both_win": len(both_wins),
                "n_blocks_other_win_total": len(wins_sets[other_w]),
                "overlap_frac_of_other_wins": round(len(both_wins) / len(wins_sets[other_w]), 4) if wins_sets[other_w] else 0.0,
                "n_blocks_other_only_not_W1": len(wins_sets[other_w] - w1_set),
                "n_near_integer_multiple_pm015": near_int_mult,
                "frac_near_integer_multiple": round(near_int_mult / len(ratios), 4) if ratios else 0.0,
                "median_lag_ratio": round(float(np.median(ratios)), 3) if ratios else None,
            }

        # Best-of-3-windows oracle (diagnostic only)
        bin_post_tot = sum(int(by_w["W1_20_67"][g]["bin_post_total_bytes"]) for g in range(462))
        union3_opt = sum(
            max(0, max(int(by_w[w][g]["diff_post_bin_minus_exp"]) for w in win_names))
            for g in range(462)
        )
        best_win_counts = Counter()
        for g in range(462):
            gains = {w: int(by_w[w][g]["diff_post_bin_minus_exp"]) for w in win_names}
            best_g = max(gains.values())
            if best_g > 0:
                # deterministic order W1 -> W2 -> W3
                for w in win_names:
                    if gains[w] == best_g:
                        best_win_counts[w] += 1
                        break

        diag[regime] = {
            "top_lags_post": top_lags_post,
            "win_block_counts": {w: len(wins_sets[w]) for w in win_names},
            "win_overlap": {
                "W1_and_W2": len(w1_set & w2_set),
                "W1_and_W3": len(w1_set & w3_set),
                "W2_and_W3": len(w2_set & w3_set),
                "all_three": len(w1_set & w2_set & w3_set),
                "any_of_three": len(w1_set | w2_set | w3_set),
                "W2_only_vs_W1": len(w2_set - w1_set),
                "W3_only_vs_W1": len(w3_set - w1_set),
            },
            "harmonic_overlap_checks": harmonic_checks,
            "union_of_3_windows_opt_huff_bytes": union3_opt,
            "union_of_3_windows_opt_huff_pct": round(100.0 * union3_opt / bin_post_tot, 5),
            "best_window_among_winning_blocks": dict(best_win_counts),
        }

    # Check Stage 2 & Stage 3 winning blocks detail
    hf_wins_detail = {}
    for regime in r30.REGIMES:
        hf_wins_detail[regime] = {}
        for wname in win_names:
            sub = [
                r for r in s2_menu
                if r["regime"] == regime and r["window"] == wname and int(r["opt_saved_with_flac_bytes"]) > 0
            ]
            sub.sort(key=lambda r: -int(r["opt_saved_with_flac_bytes"]))
            hf_wins_detail[regime][wname] = [
                {
                    "subject": int(r["subject"]),
                    "block_global_idx": int(r["block_global_idx"]),
                    "subject_block_idx": int(r["subject_block_idx"]),
                    "saved_bytes": int(r["opt_saved_with_flac_bytes"]),
                    "prev_local_mode": r["menu_h_local_mode"],
                }
                for r in sub[:10]
            ]

    rhf_wins_detail = {}
    for regime in r30.REGIMES:
        rhf_wins_detail[regime] = {}
        for wname in win_names:
            sub = [
                r for r in s3_rice
                if r["regime"] == regime and r["window"] == wname and int(r["opt_with_flac_bytes"]) > 0
            ]
            sub.sort(key=lambda r: -int(r["opt_with_flac_bytes"]))
            rhf_wins_detail[regime][wname] = [
                {
                    "subject": int(r["subject"]),
                    "block_global_idx": int(r["block_global_idx"]),
                    "subject_block_idx": int(r["subject_block_idx"]),
                    "saved_bytes": int(r["opt_with_flac_bytes"]),
                    "prev_a_mode": r["strategy_a_mode"],
                    "new_b_mode": r["strategy_b_mode"],
                }
                for r in sub[:10]
            ]

    (RESULTS_DIR / "r30_lag_usage_and_harmonic_diag.json").write_text(
        json.dumps(
            {"lag_and_harmonic_diag": diag, "top_huff_flac_wins": hf_wins_detail, "top_rice_huff_flac_wins": rhf_wins_detail},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    full_summary = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bootstrap_resamples": BOOT_N,
        "bootstrap_seed": BOOT_SEED,
        "arm_stats": arm_stats,
        "pairwise_comparisons": pairwise_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (RESULTS_DIR / "r30_full_summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== R30 Analysis Complete ===")
    for regime in r30.REGIMES:
        print(f"\n--- Regime: {regime} ---")
        for mname in ("huff_pre_net", "huff_post_net", "huff_post_opt", "huff_flac_opt", "rice_huff_flac_opt"):
            line_parts = []
            for wname in win_names:
                st = arm_stats[mname][f"{regime}__{wname}"]
                line_parts.append(
                    f"{wname}={st['sum_bytes']:+d}B (subjs {st['subj_wins']}W/{st['subj_losses']}L/{st['subj_ties']}T, CI95={st['boot_ci95_sum']})"
                )
            print(f"  {mname:20s}: " + " | ".join(line_parts))
        for r in pairwise_rows:
            if r["regime"] == regime and r["metric"] in ("huff_post_net", "huff_post_opt", "huff_flac_opt", "rice_huff_flac_opt"):
                print(
                    f"    PAIR {r['metric']:18s} {r['window_a']} - {r['window_b']}: "
                    f"diff={r['diff_a_minus_b_bytes']:+d}B, subjs={r['subj_a_gt_b']}W/{r['subj_a_lt_b']}L/{r['subj_tie']}T, "
                    f"CI95=[{r['boot_ci95_lo']}, {r['boot_ci95_hi']}], p_raw={r['wilcoxon_p_raw']}, p_holm={r['wilcoxon_p_holm3']}"
                )


if __name__ == "__main__":
    main()

"""
R12 Comprehensive Factorial Interaction, Bootstrap, and Mechanistic Diagnostic Analysis.
Strictly restricted to the tested 96 ECG + 462 Chest blocks in results/rice_per_block.csv and results/flac_summary.json.
"""

import csv
import json
from pathlib import Path

import numpy as np

R12_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = R12_DIR / "results"


def load_rows():
    with open(RESULTS_DIR / "rice_per_block.csv", "r", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))
    rows = []
    for r in raw:
        d = {}
        for k, v in r.items():
            if k in ("dataset", "cand_set"):
                d[k] = v
            elif k.endswith("_k_mean"):
                d[k] = float(v)
            else:
                d[k] = int(v)
        rows.append(d)
    return rows


def subject_interaction_stats(rows, ds: str, col: str):
    """Exact subject-level factorial analysis matching audit/factorial_subjects.py."""
    subjs = sorted({r["subject"] for r in rows if r["dataset"] == ds})
    # Index rows by (sid, interval, cand_set)
    idx = {}
    for r in rows:
        if r["dataset"] != ds:
            continue
        key = (r["subject"], r["interval"], r["cand_set"])
        idx.setdefault(key, []).append(r[col])

    # Totals per subject: [B4096, E4096, B128, E128, B32, E32]
    mat = []
    per_subj = []
    for sid in subjs:
        b4 = sum(idx[(sid, 4096, "binary")])
        e4 = sum(idx[(sid, 4096, "expanded")])
        b128 = sum(idx[(sid, 128, "binary")])
        e128 = sum(idx[(sid, 128, "expanded")])
        b32 = sum(idx[(sid, 32, "binary")])
        e32 = sum(idx[(sid, 32, "expanded")])
        inter_4_32 = (b32 - e32) - (b4 - e4)
        inter_4_128 = (b128 - e128) - (b4 - e4)
        tot_gain = b4 - e32
        mat.append([b4, e4, b128, e128, b32, e32])
        per_subj.append({
            "subject": sid,
            "n_blocks": len(idx[(sid, 32, "binary")]),
            "B4096": b4, "E4096": e4, "diff4096": b4 - e4,
            "B128": b128, "E128": e128, "diff128": b128 - e128,
            "B32": b32, "E32": e32, "diff32": b32 - e32,
            "interaction_4096_to_32": inter_4_32,
            "interaction_4096_to_128": inter_4_128,
            "total_gain_B4096_to_E32": tot_gain,
            "interval_only_B4096_to_B32": b4 - b32,
        })

    t = np.array(mat, dtype=np.int64)
    sums = t.sum(axis=0)
    b4_s, e4_s, b128_s, e128_s, b32_s, e32_s = [int(v) for v in sums]
    delta_32 = (t[:, 4] - t[:, 5]) - (t[:, 0] - t[:, 1])
    delta_128 = (t[:, 2] - t[:, 3]) - (t[:, 0] - t[:, 1])
    tot_gain_vec = t[:, 0] - t[:, 5]

    inter_sum = int(delta_32.sum())
    inter_128_sum = int(delta_128.sum())
    tot_gain_sum = int(tot_gain_vec.sum())

    # Block-level win counts at each interval
    blk_wins = {}
    for iv in [4096, 128, 32]:
        b_map = {(r["subject"], r["block"]): r[col] for r in rows if r["dataset"] == ds and r["interval"] == iv and r["cand_set"] == "binary"}
        e_map = {(r["subject"], r["block"]): r[col] for r in rows if r["dataset"] == ds and r["interval"] == iv and r["cand_set"] == "expanded"}
        w = sum(1 for k in b_map if e_map[k] < b_map[k])
        tie = sum(1 for k in b_map if e_map[k] == b_map[k])
        l = sum(1 for k in b_map if e_map[k] > b_map[k])
        min_sum = sum(min(b_map[k], e_map[k]) for k in b_map)
        blk_wins[str(iv)] = {"expanded_wins": w, "ties": tie, "expanded_losses": l, "oracle_min_bytes": int(min_sum)}

    # Bootstrap CI (exact seed 287, 20,000 resamples matching audit/factorial_subjects.py)
    boot = {}
    if len(subjs) >= 3:
        rng = np.random.default_rng(287)
        samp = t[rng.integers(len(subjs), size=(20000, len(subjs)))].sum(axis=1)
        a, b, c128, d128, c32, d32 = samp.T
        inter_pct = 100.0 * ((c32 - d32) - (a - b)) / a
        gain32_pct = 100.0 * (c32 - d32) / c32
        totgain_pct = 100.0 * (a - d32) / a
        boot = {
            "interaction_pct_of_B4096_ci95": [round(float(x), 6) for x in np.percentile(inter_pct, [2.5, 97.5])],
            "expanded_gain_at_32_pct_of_B32_ci95": [round(float(x), 6) for x in np.percentile(gain32_pct, [2.5, 97.5])],
            "total_gain_B4096_to_E32_pct_ci95": [round(float(x), 6) for x in np.percentile(totgain_pct, [2.5, 97.5])],
        }

    # Leave-one-out range of interaction share (if total gain denominator never hits 0)
    loo_share = None
    if len(subjs) > 1:
        denoms = tot_gain_sum - tot_gain_vec
        if np.all(denoms != 0):
            shares = (inter_sum - delta_32) / denoms
            loo_share = [round(float(np.min(shares)), 6), round(float(np.max(shares)), 6)]

    raw_vals = sum(r["C"] * r["T"] for r in rows if r["dataset"] == ds and r["interval"] == 32 and r["cand_set"] == "binary")

    return {
        "n_subjects": len(subjs),
        "n_blocks": len(subjs) and sum(p["n_blocks"] for p in per_subj),
        "n_vals": int(raw_vals),
        "totals_bytes": {
            "B4096": b4_s, "E4096": e4_s, "diff_4096": b4_s - e4_s,
            "B128": b128_s, "E128": e128_s, "diff_128": b128_s - e128_s,
            "B32": b32_s, "E32": e32_s, "diff_32": b32_s - e32_s,
        },
        "bits_per_val": {
            "B4096": round(8.0 * b4_s / raw_vals, 5),
            "E4096": round(8.0 * e4_s / raw_vals, 5),
            "B128": round(8.0 * b128_s / raw_vals, 5),
            "E128": round(8.0 * e128_s / raw_vals, 5),
            "B32": round(8.0 * b32_s / raw_vals, 5),
            "E32": round(8.0 * e32_s / raw_vals, 5),
        },
        "interaction_4096_to_32_bytes": inter_sum,
        "interaction_4096_to_32_pct_of_B4096": round(100.0 * inter_sum / b4_s, 6),
        "interaction_4096_to_128_bytes": inter_128_sum,
        "interval_only_B4096_to_B32_bytes": b4_s - b32_s,
        "total_gain_B4096_to_E32_bytes": tot_gain_sum,
        "total_gain_pct_of_B4096": round(100.0 * tot_gain_sum / b4_s, 6),
        "interaction_share_of_total_gain": round(inter_sum / tot_gain_sum, 6) if tot_gain_sum != 0 else None,
        "loo_interaction_share_range": loo_share,
        "subject_interaction_wins": int(np.sum(delta_32 > 0)),
        "subject_interaction_ties": int(np.sum(delta_32 == 0)),
        "subject_interaction_losses": int(np.sum(delta_32 < 0)),
        "subject_interaction_bytes": [int(x) for x in delta_32],
        "block_level_wins": blk_wins,
        "bootstrap_seed287_20k": boot,
        "per_subject": per_subj,
    }


def mechanistic_diagnostics(rows, ds: str):
    """Deep mechanism diagnostics comparing R02 bitlen_huff vs Rice-256 strictly on the tested blocks."""
    out = {"fallback_rates": {}, "side_vs_res_decomp": {}, "r02_vs_rice_block_agreement": {}, "k_and_bit_breakdown": {}, "top_divergent_blocks": []}

    # 1. Fallback rates & side/res breakdown across intervals & sets
    for prefix in ["r02", "rice_r02path_warm", "rice_r02path_nowarm", "rice_ca1_local", "rice_ca2_partk_cd"]:
        out["fallback_rates"][prefix] = {}
        out["side_vs_res_decomp"][prefix] = {}
        for iv in [4096, 128, 32]:
            for cs in ["binary", "expanded"]:
                sub = [r for r in rows if r["dataset"] == ds and r["interval"] == iv and r["cand_set"] == cs]
                n = len(sub)
                fb0 = sum(1 for r in sub if r[f"{prefix}_fell_back"] == 0)
                fb1 = sum(1 for r in sub if r[f"{prefix}_fell_back"] == 1)
                fb2 = sum(1 for r in sub if r[f"{prefix}_fell_back"] == 2)
                key = f"{iv}_{cs}"
                out["fallback_rates"][prefix][key] = {
                    "n_blocks": n,
                    "primary_0xE0": fb0, "fb_d1_0xE1": fb1, "fb_d2_0xE2": fb2,
                    "fallback_pct": round(100.0 * (fb1 + fb2) / n, 2),
                }
                out["side_vs_res_decomp"][prefix][key] = {
                    "pre_fb_total": sum(r[f"{prefix}_pre_fb_bytes"] for r in sub),
                    "pre_fb_side": sum(r[f"{prefix}_pre_fb_side_bytes"] for r in sub),
                    "pre_fb_res": sum(r[f"{prefix}_pre_fb_res_bytes"] for r in sub),
                    "post_fb_total": sum(r[f"{prefix}_post_fb_bytes"] for r in sub),
                    "post_fb_side": sum(r[f"{prefix}_post_fb_side_bytes"] for r in sub),
                    "post_fb_res": sum(r[f"{prefix}_post_fb_res_bytes"] for r in sub),
                    "d1_total": sum(r[f"{prefix}_d1_bytes"] for r in sub),
                    "d2_total": sum(r[f"{prefix}_d2_bytes"] for r in sub),
                }
                if prefix != "r02":
                    out["side_vs_res_decomp"][prefix][key].update({
                        "n_seg_lag0_sum": sum(r[f"{prefix}_n_seg_lag0"] for r in sub),
                        "n_seg_lag1_sum": sum(r[f"{prefix}_n_seg_lag1"] for r in sub),
                        "n_seg_long_sum": sum(r[f"{prefix}_n_seg_long"] for r in sub),
                        "n_switches_sum": sum(r[f"{prefix}_n_switches"] for r in sub),
                        "mean_k_pre_fb": round(float(np.mean([r[f"{prefix}_pre_fb_k_mean"] for r in sub])), 4),
                        "pre_fb_unary_bits": sum(r[f"{prefix}_pre_fb_unary_bits"] for r in sub),
                        "pre_fb_rem_bits": sum(r[f"{prefix}_pre_fb_rem_bits"] for r in sub),
                        "pre_fb_k_bytes": sum(r[f"{prefix}_pre_fb_k_bytes"] for r in sub),
                    })

    # 2. Block-level agreement between R02 and Primary Rice-256 at interval=32 & 128 (post-fb and pre-fb)
    for iv in [128, 32]:
        b_rows = {(r["subject"], r["block"]): r for r in rows if r["dataset"] == ds and r["interval"] == iv and r["cand_set"] == "binary"}
        e_rows = {(r["subject"], r["block"]): r for r in rows if r["dataset"] == ds and r["interval"] == iv and r["cand_set"] == "expanded"}
        for stage in ["post_fb", "pre_fb"]:
            r02_win_rice_win = r02_win_rice_not = r02_not_rice_win = both_not = 0
            r02_diffs = []
            rice_diffs = []
            diffs_detail = []
            for k in sorted(b_rows.keys()):
                rb, re = b_rows[k], e_rows[k]
                d_r02 = rb[f"r02_{stage}_bytes"] - re[f"r02_{stage}_bytes"]
                d_rice = rb[f"rice_r02path_warm_{stage}_bytes"] - re[f"rice_r02path_warm_{stage}_bytes"]
                r02_diffs.append(d_r02)
                rice_diffs.append(d_rice)
                w1 = d_r02 > 0
                w2 = d_rice > 0
                if w1 and w2: r02_win_rice_win += 1
                elif w1 and not w2: r02_win_rice_not += 1
                elif not w1 and w2: r02_not_rice_win += 1
                else: both_not += 1
                diffs_detail.append({
                    "subject": k[0], "block": k[1],
                    "r02_B_minus_E": d_r02, "rice_B_minus_E": d_rice,
                    "gap_rice_minus_r02": d_rice - d_r02,
                    "r02_fb_B": rb["r02_fell_back"], "r02_fb_E": re["r02_fell_back"],
                    "rice_fb_B": rb["rice_r02path_warm_fell_back"], "rice_fb_E": re["rice_r02path_warm_fell_back"],
                    "n_seg_long": re["rice_r02path_warm_n_seg_long"],
                    "side_B": rb["rice_r02path_warm_pre_fb_side_bytes"],
                    "side_E": re["rice_r02path_warm_pre_fb_side_bytes"],
                    "res_B_minus_E_r02_pre": rb["r02_pre_fb_res_bytes"] - re["r02_pre_fb_res_bytes"],
                    "res_B_minus_E_rice_pre": rb["rice_r02path_warm_pre_fb_res_bytes"] - re["rice_r02path_warm_pre_fb_res_bytes"],
                })
            corr = float(np.corrcoef(r02_diffs, rice_diffs)[0, 1]) if (np.std(r02_diffs) > 0 and np.std(rice_diffs) > 0) else None
            out["r02_vs_rice_block_agreement"][f"{iv}_{stage}"] = {
                "both_E_wins": r02_win_rice_win,
                "r02_only_E_wins": r02_win_rice_not,
                "rice_only_E_wins": r02_not_rice_win,
                "neither_E_wins": both_not,
                "pearson_corr_B_minus_E": round(corr, 4) if corr is not None else None,
                "sum_r02_B_minus_E": int(sum(r02_diffs)),
                "sum_rice_B_minus_E": int(sum(rice_diffs)),
                "top5_rice_gain_over_r02": sorted(diffs_detail, key=lambda d: d["gap_rice_minus_r02"], reverse=True)[:5],
                "top5_r02_gain_over_rice": sorted(diffs_detail, key=lambda d: d["gap_rice_minus_r02"])[:5],
            }

    # 3. Direct block-level comparison: Rice vs R02 bitlen_huff on d1, d2, and best shared S32
    sub32e = [r for r in rows if r["dataset"] == ds and r["interval"] == 32 and r["cand_set"] == "expanded"]
    sub32b = [r for r in rows if r["dataset"] == ds and r["interval"] == 32 and r["cand_set"] == "binary"]
    out["backend_level_comparison"] = {
        "d1_r02_bytes": sum(r["r02_d1_bytes"] for r in sub32b),
        "d1_rice_warm_bytes": sum(r["rice_r02path_warm_d1_bytes"] for r in sub32b),
        "d1_rice_nowarm_bytes": sum(r["rice_r02path_nowarm_d1_bytes"] for r in sub32b),
        "d2_r02_bytes": sum(r["r02_d2_bytes"] for r in sub32b),
        "d2_rice_warm_bytes": sum(r["rice_r02path_warm_d2_bytes"] for r in sub32b),
        "d2_rice_nowarm_bytes": sum(r["rice_r02path_nowarm_d2_bytes"] for r in sub32b),
        "S32_bin_r02_post_fb": sum(r["r02_post_fb_bytes"] for r in sub32b),
        "S32_bin_rice_warm_post_fb": sum(r["rice_r02path_warm_post_fb_bytes"] for r in sub32b),
        "S32_exp_r02_post_fb": sum(r["r02_post_fb_bytes"] for r in sub32e),
        "S32_exp_rice_warm_post_fb": sum(r["rice_r02path_warm_post_fb_bytes"] for r in sub32e),
        "S32_exp_rice_ca1_post_fb": sum(r["rice_ca1_local_post_fb_bytes"] for r in sub32e),
        "S32_exp_rice_ca2_post_fb": sum(r["rice_ca2_partk_cd_post_fb_bytes"] for r in sub32e),
    }
    return out


def main():
    rows = load_rows()
    flac_sum = json.loads((RESULTS_DIR / "flac_summary.json").read_text(encoding="utf-8"))

    analysis = {"factorial_interactions": {}, "mechanistic_diagnostics": {}, "flac_vs_r02_vs_rice": {}}

    METHODS = [
        ("r02", "R02 bitlen_huff"),
        ("rice_r02path_warm", "Rice-256 (fixed R02 path, warmup)"),
        ("rice_r02path_nowarm", "Rice-256 (fixed R02 path, no_warmup)"),
        ("rice_ca1_local", "Rice-256 (CA1 local min-k)"),
        ("rice_ca2_partk_cd", "Rice-256 (CA2 partition-k CD)"),
    ]

    for ds in ["ECG", "chest"]:
        analysis["factorial_interactions"][ds] = {}
        print(f"\n================ {ds} ================")
        for prefix, label in METHODS:
            analysis["factorial_interactions"][ds][prefix] = {}
            for stage in ["post_fb", "pre_fb"]:
                col = f"{prefix}_{stage}_bytes"
                st = subject_interaction_stats(rows, ds, col)
                analysis["factorial_interactions"][ds][prefix][stage] = st
                ci = st["bootstrap_seed287_20k"].get("interaction_pct_of_B4096_ci95")
                print(
                    f"  {prefix:18s} {stage:7s} | B4={st['totals_bytes']['B4096']:9,d} E4={st['totals_bytes']['E4096']:9,d} | "
                    f"B128={st['totals_bytes']['B128']:9,d} E128={st['totals_bytes']['E128']:9,d} | "
                    f"B32={st['totals_bytes']['B32']:9,d} E32={st['totals_bytes']['E32']:9,d} | "
                    f"inter={st['interaction_4096_to_32_bytes']:+7,d}B ({st['interaction_4096_to_32_pct_of_B4096']:+.4f}%) "
                    f"W/T/L={st['subject_interaction_wins']}/{st['subject_interaction_ties']}/{st['subject_interaction_losses']} "
                    f"share={st['interaction_share_of_total_gain']} LOO={st['loo_interaction_share_range']} CI95={ci}"
                )
        analysis["mechanistic_diagnostics"][ds] = mechanistic_diagnostics(rows, ds)

        # Master comparison: FLAC vs R02 vs Rice-256
        n_vals = analysis["factorial_interactions"][ds]["r02"]["post_fb"]["n_vals"]
        sf = flac_sum["soundfile"][ds]
        comp = {
            "FLAC_L5_per_subject": sf["per_subject_stream"]["sf_default_L5"]["total_bytes"],
            "FLAC_L8_per_subject": sf["per_subject_stream"]["sf_max_L8"]["total_bytes"],
            "FLAC_L5_per_column": sf["per_column_stream"]["sf_default_L5"]["total_bytes"],
            "FLAC_L8_per_column": sf["per_column_stream"]["sf_max_L8"]["total_bytes"],
            "FLAC_L5_per_4096_block": sf["per_4096_block_stream"]["sf_default_L5"]["total_bytes"],
            "FLAC_L8_per_4096_block": sf["per_4096_block_stream"]["sf_max_L8"]["total_bytes"],
            "FLAC_L5_per_4096_col_mono": sf["per_4096_col_mono"]["sf_default_L5"]["total_bytes"],
            "R02_huff_S32_binary": analysis["factorial_interactions"][ds]["r02"]["post_fb"]["totals_bytes"]["B32"],
            "R02_huff_S32_expanded": analysis["factorial_interactions"][ds]["r02"]["post_fb"]["totals_bytes"]["E32"],
            "Rice_r02path_S32_binary": analysis["factorial_interactions"][ds]["rice_r02path_warm"]["post_fb"]["totals_bytes"]["B32"],
            "Rice_r02path_S32_expanded": analysis["factorial_interactions"][ds]["rice_r02path_warm"]["post_fb"]["totals_bytes"]["E32"],
            "Rice_ca1_S32_binary": analysis["factorial_interactions"][ds]["rice_ca1_local"]["post_fb"]["totals_bytes"]["B32"],
            "Rice_ca1_S32_expanded": analysis["factorial_interactions"][ds]["rice_ca1_local"]["post_fb"]["totals_bytes"]["E32"],
            "Rice_ca2_S32_binary": analysis["factorial_interactions"][ds]["rice_ca2_partk_cd"]["post_fb"]["totals_bytes"]["B32"],
            "Rice_ca2_S32_expanded": analysis["factorial_interactions"][ds]["rice_ca2_partk_cd"]["post_fb"]["totals_bytes"]["E32"],
        }
        analysis["flac_vs_r02_vs_rice"][ds] = {
            k: {"bytes": int(v), "bits_per_val": round(8.0 * v / n_vals, 5)} for k, v in comp.items()
        }

    (RESULTS_DIR / "rice_interaction_analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print("\nSaved results/rice_interaction_analysis.json")


if __name__ == "__main__":
    main()

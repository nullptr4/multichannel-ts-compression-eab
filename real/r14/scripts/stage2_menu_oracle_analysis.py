"""
R14 Stage 2: Cross-Encoder Menu Post-Hoc Oracle Ladder, Exact Tie/Win/Selector Accounting,
Per-Subject / Seasonal Breakdown, and Leave-One-Baseline-Out Sensitivity Analysis.

STRICT TERMINOLOGY:
  Every per-block min(...) across encoders is an EX-POST ORACLE UPPER BOUND (post-hoc oracle),
  NEVER a deployable online selection policy.
"""

import csv
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

R14_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = R14_DIR / "results"
MASTER_CSV = RESULTS_DIR / "per_block_master.csv"

BASELINE_CODECS = [
    ("raw_zstd3", "raw_zstd3_bytes"),
    ("d1_zstd3", "d1_zstd3_bytes"),
    ("flac_l8", "flac_l8_bytes"),
    ("sprintz_delta_16b", "sprintz_delta_16b_bytes"),
    ("sprintz_xff_16b", "sprintz_xff_16b_bytes"),
]

LOCAL_CODECS_BY_TRACK = {
    "combined_huff_rice": [("huff_bin_32", "huff_bin_32_bytes"), ("rice_bin_32", "rice_bin_32_bytes")],
    "r02_huffman": [("huff_bin_32", "huff_bin_32_bytes")],
    "r12_rice256": [("rice_bin_32", "rice_bin_32_bytes")],
}

LONGLAG_CODECS_BY_TRACK = {
    "combined_huff_rice": [("huff_exp_32", "huff_exp_32_bytes"), ("rice_exp_32", "rice_exp_32_bytes")],
    "r02_huffman": [("huff_exp_32", "huff_exp_32_bytes")],
    "r12_rice256": [("rice_exp_32", "rice_exp_32_bytes")],
}

INTERNAL_FB_CODECS = {"huff_bin_32", "huff_exp_32", "rice_bin_32", "rice_exp_32"}


def load_master():
    rows = []
    with open(MASTER_CSV, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {}
            for k, v in r.items():
                if k in ("dataset", "subject", "season"):
                    row[k] = v
                else:
                    row[k] = int(v)
            rows.append(row)
    assert len(rows) == 1020
    return rows


def eval_pool_exact(rows: list[dict], pool: list[tuple[str, str]], add_menu_tag: int = 1):
    """
    Evaluate post-hoc per-block min over `pool`, adding `add_menu_tag` B/block.
    Returns exact per-block array, solo wins, tied wins, tie block count, and internal fallback selector count.
    """
    n = len(rows)
    if not pool:
        return None
    names = [p[0] for p in pool]
    cols = [p[1] for p in pool]

    best_vals = np.empty(n, dtype=np.int64)
    solo_wins = Counter({nm: 0 for nm in names})
    tied_wins = Counter({nm: 0 for nm in names})
    n_blocks_with_tie = 0
    n_blocks_tie_cross_family = 0
    # Internal fallback selector bytes among winning blocks (report min/max if tie includes both fb and non-fb)
    int_fb_min = 0
    int_fb_max = 0
    winners_per_block = []

    for i, r in enumerate(rows):
        vals = [r[c] for c in cols]
        m = min(vals)
        best_vals[i] = m + add_menu_tag
        win_names = [names[j] for j, v in enumerate(vals) if v == m]
        winners_per_block.append(win_names)
        if len(win_names) == 1:
            solo_wins[win_names[0]] += 1
        else:
            n_blocks_with_tie += 1
            for wn in win_names:
                tied_wins[wn] += 1
            # Check if tie spans distinct codec families
            fams = {wn.split("_")[0] for wn in win_names}
            if len(fams) > 1:
                n_blocks_tie_cross_family += 1
        fb_flags = [1 if wn in INTERNAL_FB_CODECS else 0 for wn in win_names]
        int_fb_min += min(fb_flags)
        int_fb_max += max(fb_flags)

    return {
        "codecs": names,
        "menu_tag_bytes": n * add_menu_tag,
        "total_bytes": int(best_vals.sum()),
        "payload_bytes": int(best_vals.sum()) - n * add_menu_tag,
        "per_block_bytes": best_vals,
        "solo_wins": dict(solo_wins),
        "tied_wins": dict(tied_wins),
        "n_blocks_with_tie": n_blocks_with_tie,
        "n_blocks_tie_cross_family": n_blocks_tie_cross_family,
        "internal_fb_selector_bytes_min": int_fb_min,
        "internal_fb_selector_bytes_max": int_fb_max,
        "winners_per_block": winners_per_block,
    }


def step_comparison(prev_arr: np.ndarray, curr_arr: np.ndarray, new_pool_arr: np.ndarray, total_raw: int):
    """Compare Tier k (curr) vs Tier k-1 (prev), plus tie/win stats of newly added codecs."""
    gains = prev_arr - curr_arr
    assert np.all(gains >= 0)
    # Strict win of new group: new_pool_arr < prev_arr
    n_strict_win = int(np.sum(new_pool_arr < prev_arr))
    n_strict_tie = int(np.sum(new_pool_arr == prev_arr))
    n_strict_loss = int(np.sum(new_pool_arr > prev_arr))
    pos = gains[gains > 0]
    prev_tot = int(prev_arr.sum())
    curr_tot = int(curr_arr.sum())
    tot_gain = prev_tot - curr_tot
    return {
        "prev_total_bytes": prev_tot,
        "curr_total_bytes": curr_tot,
        "gain_bytes": tot_gain,
        "gain_pct_of_prev": round(100.0 * tot_gain / prev_tot, 6) if prev_tot > 0 else 0.0,
        "gain_pct_of_raw": round(100.0 * tot_gain / total_raw, 6),
        "n_new_strict_win": n_strict_win,
        "n_new_strict_tie": n_strict_tie,
        "n_new_strict_loss": n_strict_loss,
        "pos_gain_median": round(float(np.median(pos)), 2) if len(pos) else 0.0,
        "pos_gain_iqr": [
            round(float(np.percentile(pos, 25)), 2),
            round(float(np.percentile(pos, 75)), 2),
        ] if len(pos) else [0.0, 0.0],
        "pos_gain_max": int(np.max(pos)) if len(pos) else 0,
    }


def subject_bootstrap_ci(subj_prev: list[int], subj_curr: list[int], n_boot: int = 20000, seed: int = 20261224):
    """Paired subject-level cluster bootstrap CI for relative % saving = 100 * sum(prev - curr) / sum(prev)."""
    a = np.array(subj_prev, dtype=np.float64)
    b = np.array(subj_curr, dtype=np.float64)
    d = a - b
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_pct = 100.0 * d[idx].sum(axis=1) / a[idx].sum(axis=1)
    lo, hi = np.percentile(boot_pct, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def evaluate_ladder(rows: list[dict], base_pool: list[tuple[str, str]], track: str, add_menu_tag: int = 1):
    """Evaluate 3-tier ladder: Tier0=B, Tier1=B+LocalBin, Tier2=B+LocalBin+LongLag, plus direct B+LongLag."""
    total_raw = sum(r["raw_bytes"] for r in rows)
    total_vals = total_raw // 2
    local_pool = LOCAL_CODECS_BY_TRACK[track]
    long_pool = LONGLAG_CODECS_BY_TRACK[track]

    t0 = eval_pool_exact(rows, base_pool, add_menu_tag=add_menu_tag)
    t1 = eval_pool_exact(rows, base_pool + local_pool, add_menu_tag=add_menu_tag)
    t2 = eval_pool_exact(rows, base_pool + local_pool + long_pool, add_menu_tag=add_menu_tag)
    t_direct = eval_pool_exact(rows, base_pool + long_pool, add_menu_tag=add_menu_tag)
    only_local = eval_pool_exact(rows, local_pool, add_menu_tag=add_menu_tag)
    only_long = eval_pool_exact(rows, long_pool, add_menu_tag=add_menu_tag)

    # Also compute standalone local vs long-lag dominance shadow analysis:
    # How many blocks where long-lag < local in isolation are shadowed (already beaten or tied) by B?
    n_iso_long_beats_local = int(np.sum(only_long["per_block_bytes"] < only_local["per_block_bytes"]))
    iso_long_gain_bytes = int(np.sum(np.maximum(0, only_local["per_block_bytes"] - only_long["per_block_bytes"])))
    iso_long_net_bytes = int(only_local["total_bytes"] - only_long["total_bytes"])
    # Among blocks where long_lag < local in isolation, how many still strictly beat Tier 1?
    iso_mask = only_long["per_block_bytes"] < only_local["per_block_bytes"]
    shadowed_by_B = int(np.sum(iso_mask & (only_long["per_block_bytes"] >= t0["per_block_bytes"])))
    surviving_past_B = int(np.sum(iso_mask & (only_long["per_block_bytes"] < t0["per_block_bytes"])))

    step01 = step_comparison(t0["per_block_bytes"], t1["per_block_bytes"], only_local["per_block_bytes"], total_raw)
    step12 = step_comparison(t1["per_block_bytes"], t2["per_block_bytes"], only_long["per_block_bytes"], total_raw)
    step02 = step_comparison(t0["per_block_bytes"], t2["per_block_bytes"],
                             np.minimum(only_local["per_block_bytes"], only_long["per_block_bytes"]), total_raw)
    step0_direct = step_comparison(t0["per_block_bytes"], t_direct["per_block_bytes"], only_long["per_block_bytes"], total_raw)

    def slim(res):
        return {k: v for k, v in res.items() if k not in ("per_block_bytes", "winners_per_block")}

    return {
        "n_blocks": len(rows),
        "total_raw_bytes": total_raw,
        "total_vals": total_vals,
        "tier0_B": {**slim(t0), "bpv": round(8.0 * t0["total_bytes"] / total_vals, 6)},
        "tier1_B_plus_local": {**slim(t1), "bpv": round(8.0 * t1["total_bytes"] / total_vals, 6)},
        "tier2_B_plus_local_plus_longlag": {**slim(t2), "bpv": round(8.0 * t2["total_bytes"] / total_vals, 6)},
        "direct_B_plus_longlag": {**slim(t_direct), "bpv": round(8.0 * t_direct["total_bytes"] / total_vals, 6)},
        "marginal_local_over_B": step01,
        "marginal_longlag_over_B_local": step12,
        "total_search_over_B": step02,
        "direct_longlag_over_B": step0_direct,
        "shadowing_diagnostics": {
            "n_blocks_long_beats_local_isolated": n_iso_long_beats_local,
            "isolated_long_net_saving_bytes": iso_long_net_bytes,
            "isolated_long_oracle_gain_bytes": iso_long_gain_bytes,
            "n_isolated_wins_shadowed_by_B": shadowed_by_B,
            "n_isolated_wins_surviving_past_B": surviving_past_B,
        },
        "_arrays": {
            "t0": t0["per_block_bytes"],
            "t1": t1["per_block_bytes"],
            "t2": t2["per_block_bytes"],
            "only_local": only_local["per_block_bytes"],
            "only_long": only_long["per_block_bytes"],
        },
    }


def main():
    t0 = time.perf_counter()
    rows = load_master()
    by_ds = {
        "ECG": [r for r in rows if r["dataset"] == "ECG"],
        "UCI287": [r for r in rows if r["dataset"] == "UCI287"],
        "UCI235": [r for r in rows if r["dataset"] == "UCI235"],
    }

    summary = {
        "meta": {
            "note": "ALL per-block min(...) menus are EX-POST ORACLE UPPER BOUNDS, NEVER deployable policies.",
            "menu_tag_bytes_per_block": 1,
            "datasets": {k: len(v) for k, v in by_ds.items()},
        },
        "single_codecs": {},
        "main_ladders": {},
        "per_subject_and_season": {},
        "sensitivity": {},
        "extra_diagnostics": {},
    }

    # ------------------------------------------------------------------
    # 1. Single-codec standalone totals (0B menu tag)
    # ------------------------------------------------------------------
    single_cols = [
        ("raw_zstd3", "raw_zstd3_bytes"),
        ("d1_zstd3", "d1_zstd3_bytes"),
        ("flac_l8", "flac_l8_bytes"),
        ("sprintz_delta_16b", "sprintz_delta_16b_bytes"),
        ("sprintz_xff_16b", "sprintz_xff_16b_bytes"),
        ("sprintz_delta_norle_16b", "sprintz_delta_norle_16b_bytes"),
        ("huff_bin_32", "huff_bin_32_bytes"),
        ("huff_exp_32", "huff_exp_32_bytes"),
        ("rice_bin_32", "rice_bin_32_bytes"),
        ("rice_exp_32", "rice_exp_32_bytes"),
    ]
    for ds_key, sub in by_ds.items():
        tot_raw = sum(r["raw_bytes"] for r in sub)
        tot_vals = tot_raw // 2
        ds_single = {}
        for nm, col in single_cols:
            tot = sum(r[col] for r in sub)
            ds_single[nm] = {
                "total_bytes_0B_menu": tot,
                "bpv": round(8.0 * tot / tot_vals, 6),
                "ratio_vs_int16": round(tot_raw / tot, 6),
            }
        # Identify best single baseline in B
        b_names = [x[0] for x in BASELINE_CODECS]
        best_b = min(b_names, key=lambda nm: ds_single[nm]["total_bytes_0B_menu"])
        ds_single["_best_single_baseline"] = {
            "name": best_b,
            "total_bytes_0B_menu": ds_single[best_b]["total_bytes_0B_menu"],
        }
        summary["single_codecs"][ds_key] = ds_single

    # ------------------------------------------------------------------
    # 2. Main 3-tier Oracle Ladders across all 3 datasets x 3 tracks
    # ------------------------------------------------------------------
    for ds_key, sub in by_ds.items():
        summary["main_ladders"][ds_key] = {}
        for track in ("combined_huff_rice", "r02_huffman", "r12_rice256"):
            res = evaluate_ladder(sub, BASELINE_CODECS, track, add_menu_tag=1)
            # Save top winning long-lag blocks for inspection
            gains12 = res["_arrays"]["t1"] - res["_arrays"]["t2"]
            top_idx = np.argsort(-gains12)[:5]
            top_blocks = []
            for idx in top_idx:
                if gains12[idx] > 0:
                    rr = sub[int(idx)]
                    top_blocks.append({
                        "subject": rr["subject"],
                        "block_idx": rr["block_idx"],
                        "season": rr["season"],
                        "tier0_B": int(res["_arrays"]["t0"][idx]),
                        "tier1_B_local": int(res["_arrays"]["t1"][idx]),
                        "tier2_B_local_long": int(res["_arrays"]["t2"][idx]),
                        "longlag_gain_bytes": int(gains12[idx]),
                        "flac_l8": rr["flac_l8_bytes"],
                        "raw_zstd3": rr["raw_zstd3_bytes"],
                        "huff_bin_32": rr["huff_bin_32_bytes"],
                        "huff_exp_32": rr["huff_exp_32_bytes"],
                        "rice_bin_32": rr["rice_bin_32_bytes"],
                        "rice_exp_32": rr["rice_exp_32_bytes"],
                    })
            res_clean = {k: v for k, v in res.items() if k != "_arrays"}
            res_clean["top_longlag_gain_blocks"] = top_blocks
            # Also compare against best single baseline (0B menu tag)
            best_sb_bytes = summary["single_codecs"][ds_key]["_best_single_baseline"]["total_bytes_0B_menu"]
            for tkey in ("tier0_B", "tier1_B_plus_local", "tier2_B_plus_local_plus_longlag"):
                diff = best_sb_bytes - res_clean[tkey]["total_bytes"]
                res_clean[tkey]["saving_vs_best_single_baseline_bytes"] = diff
                res_clean[tkey]["saving_vs_best_single_baseline_pct"] = round(100.0 * diff / best_sb_bytes, 6)
            summary["main_ladders"][ds_key][track] = res_clean

    # ------------------------------------------------------------------
    # 3. Per-Subject (ECG 3 records, UCI287 15 subjects) & Per-Season (UCI235) Breakdown
    # ------------------------------------------------------------------
    for ds_key, group_field in [("ECG", "subject"), ("UCI287", "subject"), ("UCI235", "season")]:
        sub = by_ds[ds_key]
        groups = sorted({r[group_field] for r in sub}, key=lambda x: (int(x) if x.isdigit() else 0, x))
        ds_grp = {}
        for track in ("combined_huff_rice", "r02_huffman", "r12_rice256"):
            g_rows = []
            t0_list, t1_list, t2_list = [], [], []
            for g in groups:
                gsub = [r for r in sub if r[group_field] == g]
                gres = evaluate_ladder(gsub, BASELINE_CODECS, track, add_menu_tag=1)
                t0_b = gres["tier0_B"]["total_bytes"]
                t1_b = gres["tier1_B_plus_local"]["total_bytes"]
                t2_b = gres["tier2_B_plus_local_plus_longlag"]["total_bytes"]
                t0_list.append(t0_b)
                t1_list.append(t1_b)
                t2_list.append(t2_b)
                g_rows.append({
                    group_field: g,
                    "n_blocks": len(gsub),
                    "tier0_B_bytes": t0_b,
                    "tier1_bytes": t1_b,
                    "tier2_bytes": t2_b,
                    "local_gain_bytes": t0_b - t1_b,
                    "local_gain_pct": round(100.0 * (t0_b - t1_b) / t0_b, 6),
                    "local_win_blocks": gres["marginal_local_over_B"]["n_new_strict_win"],
                    "longlag_gain_bytes": t1_b - t2_b,
                    "longlag_gain_pct": round(100.0 * (t1_b - t2_b) / t1_b, 6),
                    "longlag_win_blocks": gres["marginal_longlag_over_B_local"]["n_new_strict_win"],
                })
            entry = {
                "group_field": group_field,
                "n_groups": len(groups),
                "groups": g_rows,
                "n_groups_local_gain_gt0": sum(1 for x in g_rows if x["local_gain_bytes"] > 0),
                "n_groups_longlag_gain_gt0": sum(1 for x in g_rows if x["longlag_gain_bytes"] > 0),
                "min_longlag_gain_pct": min(x["longlag_gain_pct"] for x in g_rows),
                "median_longlag_gain_pct": round(float(np.median([x["longlag_gain_pct"] for x in g_rows])), 6),
                "max_longlag_gain_pct": max(x["longlag_gain_pct"] for x in g_rows),
            }
            if ds_key == "UCI287":
                # Subject-level paired bootstrap CI (15 independent subjects)
                entry["subject_bootstrap_local_pct_95ci"] = subject_bootstrap_ci(t0_list, t1_list)
                entry["subject_bootstrap_longlag_pct_95ci"] = subject_bootstrap_ci(t1_list, t2_list)
            elif ds_key == "UCI235":
                entry["ci_note"] = "Single household (n=1); descriptive seasonal breakdown only, NO block-level CI/p-value."
            else:
                entry["ci_note"] = "3 ECG evaluation records; report exact per-record values without bootstrap CI."
            ds_grp[track] = entry
        summary["per_subject_and_season"][ds_key] = ds_grp

    # ------------------------------------------------------------------
    # 4. Leave-One-Baseline-Out (LOBO) & Structural Sensitivity Analysis
    # ------------------------------------------------------------------
    pool_specs = [
        ("Full_B", BASELINE_CODECS),
        ("Drop_raw_zstd3", [p for p in BASELINE_CODECS if p[0] != "raw_zstd3"]),
        ("Drop_d1_zstd3", [p for p in BASELINE_CODECS if p[0] != "d1_zstd3"]),
        ("Drop_all_zstd", [p for p in BASELINE_CODECS if p[0] not in ("raw_zstd3", "d1_zstd3")]),
        ("Drop_flac_l8", [p for p in BASELINE_CODECS if p[0] != "flac_l8"]),
        ("Drop_sprintz_all", [p for p in BASELINE_CODECS if not p[0].startswith("sprintz_")]),
        ("Drop_sprintz_delta", [p for p in BASELINE_CODECS if p[0] != "sprintz_delta_16b"]),
        ("Drop_sprintz_xff", [p for p in BASELINE_CODECS if p[0] != "sprintz_xff_16b"]),
        ("Only_zstd_family", [p for p in BASELINE_CODECS if p[0] in ("raw_zstd3", "d1_zstd3")]),
        ("Only_sprintz_family", [p for p in BASELINE_CODECS if p[0].startswith("sprintz_")]),
        ("Only_flac_l8", [p for p in BASELINE_CODECS if p[0] == "flac_l8"]),
        ("Add_sprintz_norle", BASELINE_CODECS + [("sprintz_delta_norle_16b", "sprintz_delta_norle_16b_bytes")]),
        ("Zstd_no_SLI2_hdr", [
            ("raw_zstd3_nohdr", "raw_zstd3_nohdr_bytes"),
            ("d1_zstd3_nohdr", "d1_zstd3_nohdr_bytes"),
            ("flac_l8", "flac_l8_bytes"),
            ("sprintz_delta_16b", "sprintz_delta_16b_bytes"),
            ("sprintz_xff_16b", "sprintz_xff_16b_bytes"),
        ]),
        ("Zstd_rowmajor_nohdr_added", [
            ("raw_zstd3_nohdr", "raw_zstd3_nohdr_bytes"),
            ("raw_zstd3_rowmajor_nohdr", "raw_zstd3_rowmajor_nohdr_bytes"),
            ("d1_zstd3_nohdr", "d1_zstd3_nohdr_bytes"),
            ("flac_l8", "flac_l8_bytes"),
            ("sprintz_delta_16b", "sprintz_delta_16b_bytes"),
            ("sprintz_xff_16b", "sprintz_xff_16b_bytes"),
        ]),
    ]

    sens_csv_rows = []
    for ds_key, sub in by_ds.items():
        summary["sensitivity"][ds_key] = {}
        for track in ("combined_huff_rice", "r02_huffman", "r12_rice256"):
            tlist = []
            for sname, spool in pool_specs:
                res = evaluate_ladder(sub, spool, track, add_menu_tag=1)
                rec = {
                    "dataset": ds_key,
                    "track": track,
                    "scenario": sname,
                    "tier0_B_bytes": res["tier0_B"]["total_bytes"],
                    "tier1_bytes": res["tier1_B_plus_local"]["total_bytes"],
                    "tier2_bytes": res["tier2_B_plus_local_plus_longlag"]["total_bytes"],
                    "local_gain_bytes": res["marginal_local_over_B"]["gain_bytes"],
                    "local_gain_pct_of_B": res["marginal_local_over_B"]["gain_pct_of_prev"],
                    "local_win_blocks": res["marginal_local_over_B"]["n_new_strict_win"],
                    "longlag_gain_bytes": res["marginal_longlag_over_B_local"]["gain_bytes"],
                    "longlag_gain_pct_of_T1": res["marginal_longlag_over_B_local"]["gain_pct_of_prev"],
                    "longlag_win_blocks": res["marginal_longlag_over_B_local"]["n_new_strict_win"],
                    "longlag_tie_blocks": res["marginal_longlag_over_B_local"]["n_new_strict_tie"],
                    "direct_longlag_gain_bytes": res["direct_longlag_over_B"]["gain_bytes"],
                }
                tlist.append(rec)
                sens_csv_rows.append(rec)
            # Also append No_baseline_pool (isolated local -> local+longlag, +1B menu tag)
            local_pool = LOCAL_CODECS_BY_TRACK[track]
            long_pool = LONGLAG_CODECS_BY_TRACK[track]
            t1_iso = eval_pool_exact(sub, local_pool, add_menu_tag=1)
            t2_iso = eval_pool_exact(sub, local_pool + long_pool, add_menu_tag=1)
            only_long = eval_pool_exact(sub, long_pool, add_menu_tag=1)
            g_iso = t1_iso["total_bytes"] - t2_iso["total_bytes"]
            rec_iso = {
                "dataset": ds_key,
                "track": track,
                "scenario": "Empty_B_isolated",
                "tier0_B_bytes": 0,
                "tier1_bytes": t1_iso["total_bytes"],
                "tier2_bytes": t2_iso["total_bytes"],
                "local_gain_bytes": 0,
                "local_gain_pct_of_B": 0.0,
                "local_win_blocks": len(sub),
                "longlag_gain_bytes": g_iso,
                "longlag_gain_pct_of_T1": round(100.0 * g_iso / t1_iso["total_bytes"], 6),
                "longlag_win_blocks": int(np.sum(only_long["per_block_bytes"] < t1_iso["per_block_bytes"])),
                "longlag_tie_blocks": int(np.sum(only_long["per_block_bytes"] == t1_iso["per_block_bytes"])),
                "direct_longlag_gain_bytes": g_iso,
            }
            tlist.append(rec_iso)
            sens_csv_rows.append(rec_iso)
            summary["sensitivity"][ds_key][track] = tlist

    # ------------------------------------------------------------------
    # 5. Extra Diagnostic: What if a single flat 1B menu absorbed the 1B internal
    #    fallback selector inside R02 Huffman & R12 Rice streams?
    # ------------------------------------------------------------------
    flat_rows = []
    for r in rows:
        nr = dict(r)
        for col in ("huff_bin_32_bytes", "huff_exp_32_bytes", "rice_bin_32_bytes", "rice_exp_32_bytes"):
            nr[col] = r[col] - 1  # absorb redundant 1B internal fallback selector into outer 1B menu tag
        flat_rows.append(nr)
    flat_by_ds = {
        "ECG": [r for r in flat_rows if r["dataset"] == "ECG"],
        "UCI287": [r for r in flat_rows if r["dataset"] == "UCI287"],
        "UCI235": [r for r in flat_rows if r["dataset"] == "UCI235"],
    }
    summary["extra_diagnostics"]["flat_menu_no_double_selector"] = {}
    for ds_key, sub in flat_by_ds.items():
        summary["extra_diagnostics"]["flat_menu_no_double_selector"][ds_key] = {}
        for track in ("combined_huff_rice", "r02_huffman", "r12_rice256"):
            res = evaluate_ladder(sub, BASELINE_CODECS, track, add_menu_tag=1)
            summary["extra_diagnostics"]["flat_menu_no_double_selector"][ds_key][track] = {
                "tier0_B_bytes": res["tier0_B"]["total_bytes"],
                "tier1_bytes": res["tier1_B_plus_local"]["total_bytes"],
                "tier2_bytes": res["tier2_B_plus_local_plus_longlag"]["total_bytes"],
                "local_gain_bytes": res["marginal_local_over_B"]["gain_bytes"],
                "local_gain_pct_of_B": res["marginal_local_over_B"]["gain_pct_of_prev"],
                "longlag_gain_bytes": res["marginal_longlag_over_B_local"]["gain_bytes"],
                "longlag_gain_pct_of_T1": res["marginal_longlag_over_B_local"]["gain_pct_of_prev"],
                "longlag_win_blocks": res["marginal_longlag_over_B_local"]["n_new_strict_win"],
            }

    # Save outputs
    out_json = RESULTS_DIR / "menu_oracle_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    sens_csv = RESULTS_DIR / "sensitivity_summary.csv"
    with open(sens_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sens_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(sens_csv_rows)

    # Save per-subject / per-season CSV for combined track
    subj_csv = RESULTS_DIR / "per_subject_season_summary.csv"
    subj_csv_rows = []
    for ds_key in ("ECG", "UCI287", "UCI235"):
        for track in ("combined_huff_rice", "r02_huffman", "r12_rice256"):
            entry = summary["per_subject_and_season"][ds_key][track]
            gf = entry["group_field"]
            for gr in entry["groups"]:
                subj_csv_rows.append({
                    "dataset": ds_key,
                    "track": track,
                    "group_type": gf,
                    "group_id": gr[gf],
                    **{k: v for k, v in gr.items() if k != gf},
                })
    with open(subj_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(subj_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(subj_csv_rows)

    print(f"[DONE] Wrote {out_json}, {sens_csv}, {subj_csv} in {time.perf_counter()-t0:.2f}s.\n", flush=True)

    # Print crisp terminal tables
    for ds_key in ("ECG", "UCI287", "UCI235"):
        print(f"==================== {ds_key} (N={len(by_ds[ds_key])}) ====================")
        bsb = summary["single_codecs"][ds_key]["_best_single_baseline"]
        print(f"Best single baseline (0B menu): {bsb['name']} = {bsb['total_bytes_0B_menu']} B")
        for track in ("combined_huff_rice", "r02_huffman", "r12_rice256"):
            ml = summary["main_ladders"][ds_key][track]
            t0_b = ml["tier0_B"]
            t1_b = ml["tier1_B_plus_local"]
            t2_b = ml["tier2_B_plus_local_plus_longlag"]
            m01 = ml["marginal_local_over_B"]
            m12 = ml["marginal_longlag_over_B_local"]
            sd = ml["shadowing_diagnostics"]
            print(f"  [{track}]")
            print(f"    Tier0 (B + 1B)               : {t0_b['total_bytes']:10d} B ({t0_b['bpv']:.4f} b/v) | vs best single: {t0_b['saving_vs_best_single_baseline_bytes']:+d} B ({t0_b['saving_vs_best_single_baseline_pct']:+.4f}%) | wins={t0_b['solo_wins']} ties={t0_b['n_blocks_with_tie']}")
            print(f"    Tier1 (B + LocalBin + 1B)    : {t1_b['total_bytes']:10d} B ({t1_b['bpv']:.4f} b/v) | +LocalBin gain: {m01['gain_bytes']:+d} B ({m01['gain_pct_of_prev']:.4f}%), win={m01['n_new_strict_win']}, tie={m01['n_new_strict_tie']}, loss={m01['n_new_strict_loss']}")
            print(f"    Tier2 (+ LongLag + 1B)       : {t2_b['total_bytes']:10d} B ({t2_b['bpv']:.4f} b/v) | +LongLag  gain: {m12['gain_bytes']:+d} B ({m12['gain_pct_of_prev']:.4f}%), win={m12['n_new_strict_win']}, tie={m12['n_new_strict_tie']}, loss={m12['n_new_strict_loss']} | max_blk_gain={m12['pos_gain_max']} B")
            print(f"    Shadowing                    : iso long<local={sd['n_blocks_long_beats_local_isolated']} blks (net {sd['isolated_long_net_saving_bytes']:+d} B), shadowed_by_B={sd['n_isolated_wins_shadowed_by_B']}, surviving={sd['n_isolated_wins_surviving_past_B']}")
            print(f"    Selectors                    : menu_tag={t2_b['menu_tag_bytes']} B, internal_fb_in_Tier2=[{t2_b['internal_fb_selector_bytes_min']}, {t2_b['internal_fb_selector_bytes_max']}] B")
        print()


if __name__ == "__main__":
    main()

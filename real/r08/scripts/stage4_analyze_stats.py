"""Stage 4: Subject-level 20,000-resample bootstrap (seed=287), primary/secondary metrics, family-restricted comparisons, and full audit summary."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np

R08_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = R08_DIR / "results"
DATA_DIR = R08_DIR / "data"

N_BOOT = 20000
BOOT_SEED = 287
SCHEMES = ["S_binary", "J_binary", "S_long", "J_long"]


def subject_bootstrap_ratio_pct(denom_by_subj: np.ndarray, num_saving_by_subj: np.ndarray, seed: int = BOOT_SEED, n_boot: int = N_BOOT):
    """
    Subject-level ratio bootstrap:
      resample K=15 subjects with replacement, compute 100 * sum(saving) / sum(denom).
    """
    n_subj = len(denom_by_subj)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_subj, size=(n_boot, n_subj))
    boot_num = num_saving_by_subj[idx].sum(axis=1)
    boot_den = denom_by_subj[idx].sum(axis=1)
    boot_pct = 100.0 * boot_num / boot_den
    ci_lo, ci_hi = np.percentile(boot_pct, [2.5, 97.5])

    # Cross-check with legacy RandomState(seed) for sensitivity note only
    rs = np.random.RandomState(seed)
    idx_rs = rs.randint(0, n_subj, size=(n_boot, n_subj))
    boot_pct_rs = 100.0 * num_saving_by_subj[idx_rs].sum(axis=1) / denom_by_subj[idx_rs].sum(axis=1)
    ci_lo_rs, ci_hi_rs = np.percentile(boot_pct_rs, [2.5, 97.5])

    overall_pct = 100.0 * float(num_saving_by_subj.sum()) / float(denom_by_subj.sum())
    per_subj_pct = 100.0 * num_saving_by_subj / denom_by_subj
    return {
        "overall_saving_bytes": int(num_saving_by_subj.sum()),
        "overall_denom_bytes": int(denom_by_subj.sum()),
        "overall_saving_pct": round(overall_pct, 6),
        "boot_mean_pct": round(float(np.mean(boot_pct)), 6),
        "boot_median_pct": round(float(np.median(boot_pct)), 6),
        "ci95_lo_pct": round(float(ci_lo), 6),
        "ci95_hi_pct": round(float(ci_hi), 6),
        "ci95_randomstate_crosscheck": [round(float(ci_lo_rs), 6), round(float(ci_hi_rs), 6)],
        "subj_mean_pct": round(float(np.mean(per_subj_pct)), 6),
        "subj_median_pct": round(float(np.median(per_subj_pct)), 6),
        "subj_min_pct": round(float(np.min(per_subj_pct)), 6),
        "subj_max_pct": round(float(np.max(per_subj_pct)), 6),
        "subj_wins": int(np.sum(num_saving_by_subj > 0)),
        "subj_ties": int(np.sum(num_saving_by_subj == 0)),
        "subj_losses": int(np.sum(num_saving_by_subj < 0)),
    }


def main():
    rows = list(csv.DictReader(open(RESULTS_DIR / "per_block_metrics.csv", "r", encoding="utf-8")))
    n_blocks = len(rows)
    assert n_blocks == 462
    total_vals = sum(int(r["n_vals"]) for r in rows)
    total_raw_bytes = sum(int(r["raw_bytes"]) for r in rows)

    subjects = sorted(set(int(r["subject"]) for r in rows))
    assert subjects == list(range(1, 16))

    # Aggregate by subject
    by_subj = {}
    for sid in subjects:
        srows = [r for r in rows if int(r["subject"]) == sid]
        entry = {
            "subject": sid,
            "n_blocks": len(srows),
            "raw_bytes": sum(int(r["raw_bytes"]) for r in srows),
            "n_vals": sum(int(r["n_vals"]) for r in srows),
            "d1_bytes": sum(int(r["d1_bytes"]) for r in srows),
            "d2_bytes": sum(int(r["d2_bytes"]) for r in srows),
            "base_bytes": sum(int(r["base_bytes"]) for r in srows),
            "pooled_binary_bytes": sum(int(r["pooled_binary_bytes"]) for r in srows),
            "pooled_union_bytes": sum(int(r["pooled_union_bytes"]) for r in srows),
            "primary_saving_bytes": sum(int(r["primary_saving_bytes"]) for r in srows),
            "S_union_bytes": sum(int(r["S_union_bytes"]) for r in srows),
            "S_union_saving_bytes": sum(int(r["S_union_saving_bytes"]) for r in srows),
            "J_union_bytes": sum(int(r["J_union_bytes"]) for r in srows),
            "J_union_saving_bytes": sum(int(r["J_union_saving_bytes"]) for r in srows),
        }
        for s in SCHEMES:
            entry[f"{s}_bytes"] = sum(int(r[f"{s}_total_bytes"]) for r in srows)
            entry[f"{s}_side_bytes"] = sum(int(r[f"{s}_side_bytes"]) for r in srows)
            entry[f"{s}_nonfb_blocks"] = sum(1 for r in srows if int(r[f"{s}_sel_code"]) == 0xE0)
            entry[f"{s}_blocks_gt1"] = sum(1 for r in srows if int(r[f"{s}_n_seg_long"]) > 0)
            entry[f"{s}_segs_gt1"] = sum(int(r[f"{s}_n_seg_long"]) for r in srows)
        entry["primary_saving_pct"] = round(100.0 * entry["primary_saving_bytes"] / entry["pooled_binary_bytes"], 6)
        entry["B_to_pooled_bin_pct"] = round(100.0 * (entry["base_bytes"] - entry["pooled_binary_bytes"]) / entry["base_bytes"], 6)
        by_subj[sid] = entry

    def arr(key):
        return np.array([by_subj[s][key] for s in subjects], dtype=np.float64)

    # 1. Primary comparison: Pooled_binary vs Pooled_union
    prim_stats = subject_bootstrap_ratio_pct(arr("pooled_binary_bytes"), arr("primary_saving_bytes"))
    if prim_stats["ci95_hi_pct"] < 1.0:
        verdict = "支持预测 (SUPPORTS_PREDICTION: 95% CI upper bound < 1.0%)"
    elif prim_stats["ci95_lo_pct"] > 1.0:
        verdict = "证伪 (FALSIFIES_PREDICTION: 95% CI lower bound > 1.0%)"
    else:
        verdict = "不确定 (INCONCLUSIVE: 95% CI straddles 1.0%)"
    prim_stats["verdict"] = verdict
    prim_stats["blocks_strictly_improved"] = sum(1 for r in rows if int(r["primary_saving_bytes"]) > 0)
    prim_stats["pooled_binary_winner_counts"] = dict(Counter(r["pooled_binary_winner"] for r in rows))
    prim_stats["pooled_union_winner_counts"] = dict(Counter(r["pooled_union_winner"] for r in rows))
    prim_stats["blocks_where_long_beat_binary_by_winner"] = dict(Counter(
        r["pooled_union_winner"] for r in rows if int(r["primary_saving_bytes"]) > 0
    ))

    # 2. Secondary: Baseline B -> Local Binary
    b_vs_local = {
        "B_vs_S_binary": subject_bootstrap_ratio_pct(arr("base_bytes"), arr("base_bytes") - arr("S_binary_bytes")),
        "B_vs_J_binary": subject_bootstrap_ratio_pct(arr("base_bytes"), arr("base_bytes") - arr("J_binary_bytes")),
        "B_vs_Pooled_binary": subject_bootstrap_ratio_pct(arr("base_bytes"), arr("base_bytes") - arr("pooled_binary_bytes")),
        "B_vs_Pooled_union": subject_bootstrap_ratio_pct(arr("base_bytes"), arr("base_bytes") - arr("pooled_union_bytes")),
    }
    b_vs_local["B_vs_S_binary"]["blocks_strictly_improved"] = sum(1 for r in rows if int(r["S_binary_total_bytes"]) < int(r["base_bytes"]))
    b_vs_local["B_vs_J_binary"]["blocks_strictly_improved"] = sum(1 for r in rows if int(r["J_binary_total_bytes"]) < int(r["base_bytes"]))
    b_vs_local["B_vs_Pooled_binary"]["blocks_strictly_improved"] = sum(1 for r in rows if int(r["pooled_binary_bytes"]) < int(r["base_bytes"]))

    # 3. Separate Shared (S) and Per-column Joint (J) comparisons (strictly restricted to each candidate family)
    family_comparisons = {
        "shared_direct_S_binary_vs_S_long": subject_bootstrap_ratio_pct(arr("S_binary_bytes"), arr("S_binary_bytes") - arr("S_long_bytes")),
        "shared_union_S_binary_vs_min_S_bin_S_long": subject_bootstrap_ratio_pct(arr("S_binary_bytes"), arr("S_union_saving_bytes")),
        "joint_direct_J_binary_vs_J_long": subject_bootstrap_ratio_pct(arr("J_binary_bytes"), arr("J_binary_bytes") - arr("J_long_bytes")),
        "joint_union_J_binary_vs_min_J_bin_J_long": subject_bootstrap_ratio_pct(arr("J_binary_bytes"), arr("J_union_saving_bytes")),
    }
    family_comparisons["shared_direct_S_binary_vs_S_long"]["block_W_T_L"] = [
        sum(1 for r in rows if int(r["S_long_total_bytes"]) < int(r["S_binary_total_bytes"])),
        sum(1 for r in rows if int(r["S_long_total_bytes"]) == int(r["S_binary_total_bytes"])),
        sum(1 for r in rows if int(r["S_long_total_bytes"]) > int(r["S_binary_total_bytes"])),
    ]
    family_comparisons["shared_union_S_binary_vs_min_S_bin_S_long"]["blocks_strictly_improved"] = sum(
        1 for r in rows if int(r["S_union_saving_bytes"]) > 0
    )
    family_comparisons["joint_direct_J_binary_vs_J_long"]["block_W_T_L"] = [
        sum(1 for r in rows if int(r["J_long_total_bytes"]) < int(r["J_binary_total_bytes"])),
        sum(1 for r in rows if int(r["J_long_total_bytes"]) == int(r["J_binary_total_bytes"])),
        sum(1 for r in rows if int(r["J_long_total_bytes"]) > int(r["J_binary_total_bytes"])),
    ]
    family_comparisons["joint_union_J_binary_vs_min_J_bin_J_long"]["blocks_strictly_improved"] = sum(
        1 for r in rows if int(r["J_union_saving_bytes"]) > 0
    )

    # 4. Scheme-level full byte breakdown & long-lag usage statistics
    scheme_details = {}
    d1_tot = sum(int(r["d1_bytes"]) for r in rows)
    d2_tot = sum(int(r["d2_bytes"]) for r in rows)
    base_tot = sum(int(r["base_bytes"]) for r in rows)
    scheme_details["d1"] = {
        "total_bytes": d1_tot,
        "bits_per_val": round(8.0 * d1_tot / total_vals, 5),
        "ratio_vs_int16": round(total_raw_bytes / d1_tot, 4),
    }
    scheme_details["d2"] = {
        "total_bytes": d2_tot,
        "bits_per_val": round(8.0 * d2_tot / total_vals, 5),
        "ratio_vs_int16": round(total_raw_bytes / d2_tot, 4),
    }
    scheme_details["B"] = {
        "total_bytes": base_tot,
        "selector_bytes": n_blocks,
        "bits_per_val": round(8.0 * base_tot / total_vals, 5),
        "ratio_vs_int16": round(total_raw_bytes / base_tot, 4),
        "winner_counts": dict(Counter(r["base_winner"] for r in rows)),
    }

    for s in SCHEMES:
        tot = sum(int(r[f"{s}_total_bytes"]) for r in rows)
        sel = sum(int(r[f"{s}_selector_bytes"]) for r in rows)
        hdr = sum(int(r[f"{s}_header_bytes"]) for r in rows)
        side = sum(int(r[f"{s}_side_bytes"]) for r in rows)
        res = sum(int(r[f"{s}_residual_bytes"]) for r in rows)
        assert tot == sel + hdr + side + res
        nonfb_rows = [r for r in rows if int(r[f"{s}_sel_code"]) == 0xE0]
        fb_d1 = sum(1 for r in rows if int(r[f"{s}_sel_code"]) == 0xE1)
        fb_d2 = sum(1 for r in rows if int(r[f"{s}_sel_code"]) == 0xE2)
        blocks_gt1 = sum(1 for r in rows if int(r[f"{s}_n_seg_long"]) > 0)
        segs_tot = sum(int(r[f"{s}_n_seg_total"]) for r in rows)
        segs_nonfb_tot = sum(int(r[f"{s}_n_seg_total"]) for r in nonfb_rows)
        segs_lag0 = sum(int(r[f"{s}_n_seg_lag0"]) for r in rows)
        segs_lag1 = sum(int(r[f"{s}_n_seg_lag1"]) for r in rows)
        segs_long = sum(int(r[f"{s}_n_seg_long"]) for r in rows)
        assert segs_lag0 + segs_lag1 + segs_long == segs_nonfb_tot
        if "binary" in s:
            assert blocks_gt1 == 0 and segs_long == 0

        path_modes = Counter(int(r[f"{s}_path_mode"]) for r in nonfb_rows)
        scheme_details[s] = {
            "total_bytes": tot,
            "selector_bytes": sel,
            "header_bytes": hdr,
            "side_bytes": side,
            "residual_bytes": res,
            "bits_per_val": round(8.0 * tot / total_vals, 5),
            "ratio_vs_int16": round(total_raw_bytes / tot, 4),
            "mean_side_bytes_all_blocks": round(side / n_blocks, 3),
            "mean_side_bytes_nonfb_blocks": round(side / len(nonfb_rows), 3) if nonfb_rows else 0.0,
            "nonfb_blocks": len(nonfb_rows),
            "nonfb_block_pct": round(100.0 * len(nonfb_rows) / n_blocks, 3),
            "fb_d1_blocks": fb_d1,
            "fb_d2_blocks": fb_d2,
            "blocks_using_lag_gt1": blocks_gt1,
            "blocks_using_lag_gt1_pct_all": round(100.0 * blocks_gt1 / n_blocks, 3),
            "blocks_using_lag_gt1_pct_nonfb": round(100.0 * blocks_gt1 / len(nonfb_rows), 3) if nonfb_rows else 0.0,
            "segs_total_all_blocks": segs_tot,
            "segs_total_nonfb_blocks": segs_nonfb_tot,
            "segs_lag0_delta2": segs_lag0,
            "segs_lag1_delta1": segs_lag1,
            "segs_long_gt1": segs_long,
            "segs_long_pct_all": round(100.0 * segs_long / segs_tot, 4),
            "segs_long_pct_nonfb": round(100.0 * segs_long / segs_nonfb_tot, 4) if segs_nonfb_tot else 0.0,
            "path_mode_counts_nonfb": {str(k): int(v) for k, v in sorted(path_modes.items())},
        }

    pbin_tot = sum(int(r["pooled_binary_bytes"]) for r in rows)
    puni_tot = sum(int(r["pooled_union_bytes"]) for r in rows)
    scheme_details["Pooled_binary"] = {
        "total_bytes": pbin_tot,
        "bits_per_val": round(8.0 * pbin_tot / total_vals, 5),
        "ratio_vs_int16": round(total_raw_bytes / pbin_tot, 4),
    }
    scheme_details["Pooled_union"] = {
        "total_bytes": puni_tot,
        "bits_per_val": round(8.0 * puni_tot / total_vals, 5),
        "ratio_vs_int16": round(total_raw_bytes / puni_tot, 4),
    }

    # 5. Descriptive breakdown by block majority activity label (diagnostic only, never used for selection)
    label_names = {
        0: "Unlabeled/Transition (0)",
        1: "Working at Computer (1)",
        2: "Standing Up/Walking/Stairs (2)",
        3: "Standing (3)",
        4: "Walking (4)",
        5: "Going Up/Down Stairs (5)",
        6: "Walking & Talking (6)",
        7: "Talking while Standing (7)",
    }
    by_label = {}
    for lab in sorted(set(int(r["majority_label"]) for r in rows)):
        lrows = [r for r in rows if int(r["majority_label"]) == lab]
        lb = sum(int(r["base_bytes"]) for r in lrows)
        lpb = sum(int(r["pooled_binary_bytes"]) for r in lrows)
        lpu = sum(int(r["pooled_union_bytes"]) for r in lrows)
        by_label[str(lab)] = {
            "label_name": label_names.get(lab, str(lab)),
            "n_blocks": len(lrows),
            "base_bytes": lb,
            "pooled_binary_bytes": lpb,
            "pooled_union_bytes": lpu,
            "B_to_pooled_bin_pct": round(100.0 * (lb - lpb) / lb, 4),
            "primary_saving_bytes": lpb - lpu,
            "primary_saving_pct": round(100.0 * (lpb - lpu) / lpb, 4),
            "S_long_blocks_gt1": sum(1 for r in lrows if int(r["S_long_n_seg_long"]) > 0),
            "J_long_blocks_gt1": sum(1 for r in lrows if int(r["J_long_n_seg_long"]) > 0),
        }

    # Load CPU bench if available
    cpu_path = RESULTS_DIR / "cpu_bench.json"
    cpu_data = json.loads(cpu_path.read_text(encoding="utf-8")) if cpu_path.exists() else None

    summary = {
        "plan": "R08",
        "dataset": "UCI ML Repository ID 287 (Single Chest-Mounted Accelerometer, 52 Hz, 3-axis native int16)",
        "n_subjects": len(subjects),
        "n_blocks": n_blocks,
        "total_vals": total_vals,
        "total_raw_int16_bytes": total_raw_bytes,
        "bootstrap_config": {"n_resamples": N_BOOT, "seed": BOOT_SEED, "unit": "subject (15 participants)"},
        "primary_result": prim_stats,
        "baseline_B_to_local_binary": b_vs_local,
        "family_restricted_comparisons": family_comparisons,
        "scheme_details": scheme_details,
        "per_subject_summary": [by_subj[s] for s in subjects],
        "descriptive_by_majority_label": by_label,
        "cpu_bench": cpu_data,
    }
    out_path = RESULTS_DIR / "summary_metrics.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save per-subject CSV for easy inspection
    scsv = RESULTS_DIR / "per_subject_summary.csv"
    scols = list(by_subj[1].keys())
    with open(scsv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=scols)
        w.writeheader()
        for s in subjects:
            w.writerow(by_subj[s])

    print("=== R08 PRIMARY RESULT ===", flush=True)
    print(f"  Pooled_binary = {prim_stats['overall_denom_bytes']:,} B | Pooled_union = {puni_tot:,} B", flush=True)
    print(f"  Saving        = {prim_stats['overall_saving_bytes']:,} B ({prim_stats['overall_saving_pct']:.4f}%)", flush=True)
    print(f"  95% Boot CI   = [{prim_stats['ci95_lo_pct']:.4f}%, {prim_stats['ci95_hi_pct']:.4f}%] (20,000 subject resamples, seed=287)", flush=True)
    print(f"  Verdict       = {prim_stats['verdict']}", flush=True)
    print("\n=== SECONDARY: B -> LOCAL BINARY ===", flush=True)
    for k in ("B_vs_S_binary", "B_vs_J_binary", "B_vs_Pooled_binary"):
        v = b_vs_local[k]
        print(f"  {k:20s}: {v['overall_saving_pct']:+.4f}% ({v['overall_saving_bytes']:+d} B) | 95% CI [{v['ci95_lo_pct']:+.4f}%, {v['ci95_hi_pct']:+.4f}%] | W/T/L={v['subj_wins']}/{v['subj_ties']}/{v['subj_losses']}", flush=True)
    print("\n=== FAMILY-RESTRICTED COMPARISONS ===", flush=True)
    for k, v in family_comparisons.items():
        print(f"  {k:44s}: {v['overall_saving_pct']:+.4f}% ({v['overall_saving_bytes']:+d} B) | 95% CI [{v['ci95_lo_pct']:+.4f}%, {v['ci95_hi_pct']:+.4f}%] | subj W/T/L={v['subj_wins']}/{v['subj_ties']}/{v['subj_losses']}", flush=True)
    print("\n=== LONG-LAG USAGE & SIDE BYTES ===", flush=True)
    for s in SCHEMES:
        d = scheme_details[s]
        print(
            f"  {s:10s}: tot={d['total_bytes']:7d} B ({d['bits_per_val']:.4f} b/v) | side={d['side_bytes']:5d} B | "
            f"nonfb={d['nonfb_blocks']:3d}/{n_blocks} ({d['nonfb_block_pct']:5.1f}%) | "
            f"blks_gt1={d['blocks_using_lag_gt1']:3d} ({d['blocks_using_lag_gt1_pct_all']:5.1f}%) | "
            f"segs_gt1={d['segs_long_gt1']:5d}/{d['segs_total_all_blocks']} ({d['segs_long_pct_all']:.2f}%)",
            flush=True,
        )
    print("\n=== DESCRIPTIVE BY MAJORITY ACTIVITY LABEL ===", flush=True)
    for k, d in by_label.items():
        print(f"  {d['label_name']:32s} | blks={d['n_blocks']:3d} | B->bin={d['B_to_pooled_bin_pct']:+.4f}% | bin->union={d['primary_saving_pct']:+.4f}% ({d['primary_saving_bytes']:4d} B)", flush=True)


if __name__ == "__main__":
    main()

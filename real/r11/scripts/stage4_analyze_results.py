"""
R11 Stage 4: Comprehensive quantitative analysis of spatial layout effects across
A_shared_joint, B_shared_split vs B_shared_col, C_indep_binary vs C_indep_col,
and D1D2_col_indep vs D1D2_col_col.

Produces:
  - results/crossover_pages.csv (A vs B_orig, A vs B_col, A vs C_col, A vs D1D2_col_col
    crossover q* across requested_bytes and simulated 512/4096/16384/65536 B pages,
    for cold/warm full scans and cold/warm single-block reads)
  - results/v1_vs_v2_deltas.csv (paired block-interleaved vs columnar deltas for B, C, D1D2_col)
  - results/analysis_summary.json (structured summary backing REPORT.md)
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

R11_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = R11_DIR / "results"

PAGE_SIZES = (512, 4096, 16384, 65536)
METRICS = [
    ("requested_bytes", "bytes"),
    ("byte_runs", "byte_runs"),
    ("p512", "p512"),
    ("p4096", "p4096"),
    ("p16384", "p16384"),
    ("p65536", "p65536"),
    ("pruns512", "pruns512"),
    ("pruns4096", "pruns4096"),
    ("pruns16384", "pruns16384"),
    ("pruns65536", "pruns65536"),
]


def load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compute_q_star(a_full: float, a_1c: float, x_full: float, x_1c: float) -> tuple[float | None, str]:
    """
    Solve (1 - q) * x_full + q * x_1c == (1 - q) * a_full + q * a_1c.
    Here A has a_full == a_1c (reads all 3 cols even for 1-col query).
    Returns (q_star_pct, note).
    """
    diff_full = x_full - a_full      # penalty on 3-col full query (>=0 if X larger)
    save_1c = a_1c - x_1c            # savings on 1-col query (>0 if X cheaper)
    if diff_full <= 0 and save_1c > 0:
        return 0.0, "X_dominates_all_q"
    if diff_full > 0 and save_1c <= 0:
        return None, "A_dominates_all_q"
    if diff_full <= 0 and save_1c <= 0:
        if diff_full == 0 and save_1c == 0:
            return None, "identical"
        return None, "X_better_full_A_better_1c"
    denom = diff_full + save_1c
    if denom == 0:
        return None, "degenerate"
    q = diff_full / denom
    return round(100.0 * q, 4), "crossover_in_0_1"


def main() -> None:
    trace_sum = load_csv(RESULTS_DIR / "trace_summary.csv")
    mode_brk = load_csv(RESULTS_DIR / "trace_block_mode_breakdown.csv")
    bench_sum = load_csv(RESULTS_DIR / "bench_summary.csv")
    hash_sum = json.loads((RESULTS_DIR / "slice_hash_summary.json").read_text(encoding="utf-8"))
    ver_sum = json.loads((RESULTS_DIR / "verification_summary.json").read_text(encoding="utf-8"))

    ts_map = {(r["layout"], r["access_mode"], r["projection"]): r for r in trace_sum}
    mb_map = {(r["layout"], r["access_mode"], r["block_group"], r["projection"]): r for r in mode_brk}
    bs_map = {(r["layout"], r["workload"], r["projection"]): r for r in bench_sum}

    # 1. Crossover q* table (A vs each split layout, v1 and v2)
    crossover_rows = []
    targets = [
        "B_shared_split",
        "B_shared_col",
        "C_indep_binary",
        "C_indep_col",
        "D1D2_col_indep",
        "D1D2_col_col",
    ]
    eval_modes = [
        ("cold_full", "sum_"),
        ("warm_full", "sum_"),
        ("cold_all_blocks_sum", "mean_per_op_"),
        ("warm_all_blocks_sum", "mean_per_op_"),
        ("cold_mid_block", "sum_"),
        ("warm_mid_block", "sum_"),
    ]
    for am, prefix in eval_modes:
        for tlayout in targets:
            for mkey, mlabel in (
                ("requested_bytes", "bytes"),
                ("p512", "p512"),
                ("p4096", "p4096"),
                ("p16384", "p16384"),
                ("p65536", "p65536"),
            ):
                col = prefix + mkey
                a_f = float(ts_map[("A_shared_joint", am, "*")][col])
                a_1 = float(ts_map[("A_shared_joint", am, "1col_avg")][col])
                x_f = float(ts_map[(tlayout, am, "*")][col])
                x_1 = float(ts_map[(tlayout, am, "1col_avg")][col])
                q_pct, note = compute_q_star(a_f, a_1, x_f, x_1)
                red_vs_self = 100.0 * (1.0 - x_1 / x_f) if x_f > 0 else 0.0
                red_vs_a = 100.0 * (1.0 - x_1 / a_1) if a_1 > 0 else 0.0
                full_overhead = 100.0 * (x_f - a_f) / a_f if a_f > 0 else 0.0
                crossover_rows.append({
                    "access_mode": am,
                    "metric": mlabel,
                    "target_layout": tlayout,
                    "A_full": round(a_f, 4),
                    "X_full": round(x_f, 4),
                    "X_1col_avg": round(x_1, 4),
                    "full_overhead_vs_A_pct": round(full_overhead, 4),
                    "single_col_savings_vs_self_pct": round(red_vs_self, 4),
                    "single_col_savings_vs_A_pct": round(red_vs_a, 4),
                    "q_star_pct": "" if q_pct is None else q_pct,
                    "regime": note,
                })

    with open(RESULTS_DIR / "crossover_pages.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(crossover_rows[0].keys()))
        w.writeheader()
        w.writerows(crossover_rows)

    # 2. Paired v1 vs v2 deltas across B, C, D1D2_col
    pairs = [
        ("B", "B_shared_split", "B_shared_col"),
        ("C", "C_indep_binary", "C_indep_col"),
        ("D1D2_col", "D1D2_col_indep", "D1D2_col_col"),
    ]
    delta_rows = []
    for fam, v1, v2 in pairs:
        for am, prefix in (
            ("cold_full", "sum_"),
            ("warm_full", "sum_"),
            ("cold_all_blocks_sum", "mean_per_op_"),
            ("warm_all_blocks_sum", "mean_per_op_"),
        ):
            for proj in ("*", "1col_avg", "x", "y", "z"):
                r1 = ts_map[(v1, am, proj)]
                r2 = ts_map[(v2, am, proj)]
                row = {"family": fam, "v1": v1, "v2": v2, "access_mode": am, "projection": proj}
                for mkey, mlabel in METRICS:
                    val1 = float(r1[prefix + mkey])
                    val2 = float(r2[prefix + mkey])
                    diff = val2 - val1
                    pct = (100.0 * diff / val1) if val1 > 0 else 0.0
                    row[f"v1_{mlabel}"] = round(val1, 4)
                    row[f"v2_{mlabel}"] = round(val2, 4)
                    row[f"diff_{mlabel}"] = round(diff, 4)
                    row[f"pct_{mlabel}"] = round(pct, 2)
                delta_rows.append(row)

    with open(RESULTS_DIR / "v1_vs_v2_deltas.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(delta_rows[0].keys()))
        w.writeheader()
        w.writerows(delta_rows)

    # 3. Timing comparison summary (wall & cpu medians, single-col avg)
    timing_summary = {}
    all_layouts = [
        "A_shared_joint", "B_shared_split", "B_shared_col",
        "C_indep_binary", "C_indep_col", "D1D2_col_indep", "D1D2_col_col",
    ]
    for lname in all_layouts:
        def _g(wl, p, field):
            return float(bs_map[(lname, wl, p)][field])

        def _g1c(wl, field):
            return round(sum(_g(wl, c, field) for c in ("x", "y", "z")) / 3.0, 4)

        timing_summary[lname] = {
            "open_only_op_wall_us": _g("open_only", "meta", "median_op_wall_us"),
            "open_only_op_cpu_us": _g("open_only", "meta", "median_op_cpu_us"),
            "cold_full_wall_ms": _g("cold_full_all", "*", "median_pass_wall_ms"),
            "cold_full_cpu_ms": _g("cold_full_all", "*", "median_pass_cpu_ms"),
            "cold_1col_wall_ms": _g1c("cold_single_col", "median_pass_wall_ms"),
            "cold_1col_cpu_ms": _g1c("cold_single_col", "median_pass_cpu_ms"),
            "warm_full_wall_ms": _g("warm_full_all", "*", "median_pass_wall_ms"),
            "warm_full_cpu_ms": _g("warm_full_all", "*", "median_pass_cpu_ms"),
            "warm_1col_wall_ms": _g1c("warm_single_col", "median_pass_wall_ms"),
            "warm_1col_cpu_ms": _g1c("warm_single_col", "median_pass_cpu_ms"),
            "cold_blk3_op_wall_us": _g("cold_all_blocks_indiv_all", "*", "median_op_wall_us"),
            "cold_blk3_op_cpu_us": _g("cold_all_blocks_indiv_all", "*", "median_op_cpu_us"),
            "cold_blk1_op_wall_us": _g1c("cold_all_blocks_indiv_col", "median_op_wall_us"),
            "cold_blk1_op_cpu_us": _g1c("cold_all_blocks_indiv_col", "median_op_cpu_us"),
            "warm_blk3_op_wall_us": _g("warm_all_blocks_indiv_all", "*", "median_op_wall_us"),
            "warm_blk3_op_cpu_us": _g("warm_all_blocks_indiv_all", "*", "median_op_cpu_us"),
            "warm_blk1_op_wall_us": _g1c("warm_all_blocks_indiv_col", "median_op_wall_us"),
            "warm_blk1_op_cpu_us": _g1c("warm_all_blocks_indiv_col", "median_op_cpu_us"),
            "cold_mid3_op_wall_us": _g("cold_mid_block_all", "*", "median_op_wall_us"),
            "cold_mid1_op_wall_us": _g1c("cold_mid_block_col", "median_op_wall_us"),
            "warm_mid3_op_wall_us": _g("warm_mid_block_all", "*", "median_op_wall_us"),
            "warm_mid1_op_wall_us": _g1c("warm_mid_block_col", "median_op_wall_us"),
        }

    # Key highlights for console and JSON
    def _pick(layout, am, proj, prefix="sum_"):
        r = ts_map[(layout, am, proj)]
        return {k: float(r[prefix + k]) for k in (
            "requested_bytes", "read_calls", "seek_calls", "byte_runs",
            "p512", "pruns512", "p4096", "pruns4096", "p16384", "pruns16384", "p65536", "pruns65536",
        )}

    summary = {
        "slice_hash_verification": {
            "total_slices": hash_sum["total_slices_verified"],
            "mismatches": hash_sum["total_mismatches"],
        },
        "codex_crosscheck": ver_sum["codex_crosscheck"],
        "total_bitexact_assertions": ver_sum["total_bitexact_assertions"],
        "cold_full_15file": {l: {"*": _pick(l, "cold_full", "*"), "1col_avg": _pick(l, "cold_full", "1col_avg"),
                                 "x": _pick(l, "cold_full", "x"), "y": _pick(l, "cold_full", "y"), "z": _pick(l, "cold_full", "z")}
                             for l in all_layouts},
        "warm_full_15file": {l: {"*": _pick(l, "warm_full", "*"), "1col_avg": _pick(l, "warm_full", "1col_avg"),
                                 "x": _pick(l, "warm_full", "x"), "y": _pick(l, "warm_full", "y"), "z": _pick(l, "warm_full", "z")}
                             for l in all_layouts},
        "cold_block_462_mean": {l: {"*": _pick(l, "cold_all_blocks_sum", "*", "mean_per_op_"),
                                    "1col_avg": _pick(l, "cold_all_blocks_sum", "1col_avg", "mean_per_op_")}
                                for l in all_layouts},
        "warm_block_462_mean": {l: {"*": _pick(l, "warm_all_blocks_sum", "*", "mean_per_op_"),
                                    "1col_avg": _pick(l, "warm_all_blocks_sum", "1col_avg", "mean_per_op_")}
                                for l in all_layouts},
        "open_only_15file": {l: _pick(l, "open_only", "meta") for l in all_layouts},
        "timing_summary": timing_summary,
    }
    (RESULTS_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print key tables for verification
    print("=== CROSSOVER q* (%) FOR COLD_FULL & WARM_FULL (A vs X) ===")
    for am in ("cold_full", "warm_full"):
        print(f"\n--- {am} ---")
        for tl in targets:
            sub = [r for r in crossover_rows if r["access_mode"] == am and r["target_layout"] == tl]
            parts = [f"{r['metric']}={r['q_star_pct']}%({r['single_col_savings_vs_self_pct']:.1f}%)" for r in sub]
            print(f"  {tl:16s} | " + " | ".join(parts))

    print("\n=== COLD & WARM SINGLE-BLOCK MEAN PER BLOCK (ALL 462 BLOCKS) ===")
    for am in ("cold_all_blocks_sum", "warm_all_blocks_sum"):
        print(f"\n--- {am} ---")
        for l in all_layouts:
            b3 = _pick(l, am, "*", "mean_per_op_")
            b1 = _pick(l, am, "1col_avg", "mean_per_op_")
            print(
                f"  {l:16s} | 3col: runs={b3['byte_runs']:4.2f} p512={b3['p512']:5.2f} p4k={b3['p4096']:4.2f}({b3['pruns4096']:4.2f}r) "
                f"p16k={b3['p16384']:4.2f}({b3['pruns16384']:4.2f}r) p64k={b3['p65536']:4.2f}({b3['pruns65536']:4.2f}r) | "
                f"1col: runs={b1['byte_runs']:4.2f} p512={b1['p512']:5.2f} p4k={b1['p4096']:4.2f}({b1['pruns4096']:4.2f}r) "
                f"p16k={b1['p16384']:4.2f}({b1['pruns16384']:4.2f}r) p64k={b1['p65536']:4.2f}({b1['pruns65536']:4.2f}r)"
            )

    print("\n=== BLOCK-MODE STRATIFICATION FOR B_shared_split vs B_shared_col (0xE0 96 blks vs d1/d2 366 blks) ===")
    for am in ("cold_block", "warm_block"):
        print(f"\n--- {am} ---")
        for l in ("B_shared_split", "B_shared_col"):
            for grp in ("mode_0xE0_96", "mode_d1d2_366"):
                r3 = mb_map[(l, am, grp, "*")]
                r1 = mb_map[(l, am, grp, "1col_avg")]
                print(
                    f"  {l:15s} {grp:14s} | 3col: runs={float(r3['mean_byte_runs']):4.2f} p4k={float(r3['mean_p4096']):4.2f} "
                    f"p16k={float(r3['mean_p16384']):4.2f} p64k={float(r3['mean_p65536']):4.2f} | "
                    f"1col: runs={float(r1['mean_byte_runs']):4.2f} p4k={float(r1['mean_p4096']):4.2f} "
                    f"p16k={float(r1['mean_p16384']):4.2f} p64k={float(r1['mean_p65536']):4.2f}"
                )

    print("\n=== FULL-SCAN PER-COLUMN (x / y / z) COMPARISON FOR B_shared_split vs B_shared_col ===")
    for am in ("cold_full", "warm_full"):
        print(f"\n--- {am} ---")
        for l in ("B_shared_split", "B_shared_col", "C_indep_col", "D1D2_col_col"):
            for c in ("x", "y", "z"):
                rc = _pick(l, am, c)
                print(
                    f"  {l:15s} col={c} | req={rc['requested_bytes']:9.0f} calls={rc['read_calls']:3.0f} runs={rc['byte_runs']:3.0f} "
                    f"p512={rc['p512']:5.0f}({rc['pruns512']:3.0f}r) p4k={rc['p4096']:4.0f}({rc['pruns4096']:3.0f}r) "
                    f"p16k={rc['p16384']:3.0f}({rc['pruns16384']:2.0f}r) p64k={rc['p65536']:2.0f}({rc['pruns65536']:2.0f}r)"
                )


if __name__ == "__main__":
    main()

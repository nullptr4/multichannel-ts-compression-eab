"""
R10 Stage 4: Comprehensive analysis of:
  1. A vs B actual file size difference and exact byte-level attribution (file + per-block).
  2. Exact A vs B crossover probability q* under bytes (cold/warm, full/single-block) and
     timing (CPU/wall), plus per-subject q* distribution and 20,000-resample Bootstrap 95% CI
     (SEED=287).
  3. Complete comparison of all 6 layouts across q in [0, 1] and all metrics, explicitly
     highlighting where C_indep_binary or simple controls (D1_col_indep, D1D2_blk_split,
     D1D2_col_indep) outperform B_shared_split or A_shared_joint.
  4. Strict three-way distinction against R09 & Codex `audit/parquet_reads.csv` (read-only;
     NO Parquet re-runs): file size vs (column chunks + remaining metadata) vs actual
     requested/unique bytes.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

R10_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R10_DIR.parent
ROOT_DIR = REAL_DIR.parent
R09_RESULTS = REAL_DIR / "r09" / "results"
AUDIT_PARQUET_CSV = ROOT_DIR / "audit" / "parquet_reads.csv"
RESULTS_DIR = R10_DIR / "results"
SCRIPTS_DIR = R10_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import r10_container as r10

SEED = 287
N_BOOT = 20000


def calc_crossover_q(a_all: float, a_1c: float, b_all: float, b_1c: float) -> dict[str, float | str]:
    """
    Solve (1 - q) * a_all + q * a_1c = (1 - q) * b_all + q * b_1c for q.
    Returns q_star and dominance regime.
    """
    diff_all = b_all - a_all   # >0 means A is better on full scan (*)
    diff_1c = a_1c - b_1c      # >0 means B is better on single-col (1c)
    denom = diff_all + diff_1c
    if diff_all <= 0 and diff_1c > 0:
        return {
            "a_all": a_all, "a_1c": a_1c, "b_all": b_all, "b_1c": b_1c,
            "b_minus_a_all": diff_all, "a_minus_b_1c": diff_1c,
            "q_star": 0.0, "q_star_pct": 0.0, "regime": "B_strictly_dominates_all_q",
        }
    if diff_all >= 0 and diff_1c <= 0:
        return {
            "a_all": a_all, "a_1c": a_1c, "b_all": b_all, "b_1c": b_1c,
            "b_minus_a_all": diff_all, "a_minus_b_1c": diff_1c,
            "q_star": 1.0, "q_star_pct": 100.0, "regime": "A_strictly_dominates_all_q",
        }
    if abs(denom) < 1e-12:
        q = float("nan")
    else:
        q = diff_all / denom
    return {
        "a_all": a_all, "a_1c": a_1c, "b_all": b_all, "b_1c": b_1c,
        "b_minus_a_all": diff_all, "a_minus_b_1c": diff_1c,
        "q_star": round(float(q), 6),
        "q_star_pct": round(100.0 * float(q), 4),
        "regime": "crossover_in_0_1",
    }


def load_csv_dicts(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    sum_bytes = {r["layout"]: r for r in load_csv_dicts(RESULTS_DIR / "summary_bytes.csv")}
    per_subj_bytes = load_csv_dicts(RESULTS_DIR / "per_subject_bytes.csv")
    per_blk_bytes = load_csv_dicts(RESULTS_DIR / "per_block_bytes.csv")
    trace_sum = load_csv_dicts(RESULTS_DIR / "trace_summary.csv")
    trace_subj = load_csv_dicts(RESULTS_DIR / "trace_per_subject.csv")
    bench_sum = load_csv_dicts(RESULTS_DIR / "bench_summary.csv")

    t_idx = {(r["layout"], r["access_mode"], r["projection"]): r for r in trace_sum}
    b_idx = {(r["layout"], r["workload"], r["projection"]): r for r in bench_sum}

    # ------------------------------------------------------------------
    # 1. Exact A vs B File Size Attribution (Global + Per-Block)
    # ------------------------------------------------------------------
    A = sum_bytes["A_shared_joint"]
    B = sum_bytes["B_shared_split"]
    comp_keys = [
        "file_size_bytes",
        "global_desc_bytes",
        "dir_bytes",
        "dir_offset_len_bytes",
        "dir_mode_flag_bytes",
        "path_bytes",
        "total_res_bytes",
        "huff_len_field_bytes",
        "huff_table_bytes",
        "huff_bitstream_bytes",
        "payload_bytes",
    ]
    ab_diff = {}
    for k in comp_keys:
        va = int(A[k])
        vb = int(B[k])
        ab_diff[k] = {
            "A": va,
            "B": vb,
            "B_minus_A": vb - va,
            "pct_of_A": round(100.0 * (vb - va) / va, 4) if va > 0 else 0.0,
        }

    # Per-block (B - A) distribution including directory entry
    blk_a = {(int(r["subject"]), int(r["block_idx"])): r for r in per_blk_bytes if r["layout"] == "A_shared_joint"}
    blk_b = {(int(r["subject"]), int(r["block_idx"])): r for r in per_blk_bytes if r["layout"] == "B_shared_split"}
    blk_diffs_with_dir = []
    blk_diffs_data_only = []
    blk_hbit_diffs = []
    blk_htbl_diffs = []
    for k in sorted(blk_a.keys()):
        ra, rb = blk_a[k], blk_b[k]
        da = int(ra["block_data_bytes"])
        db = int(rb["block_data_bytes"])
        ta = da + int(ra["dir_entry_bytes"])
        tb = db + int(rb["dir_entry_bytes"])
        blk_diffs_data_only.append(db - da)
        blk_diffs_with_dir.append(tb - ta)
        blk_hbit_diffs.append(int(rb["huff_bitstream_bytes"]) - int(ra["huff_bitstream_bytes"]))
        blk_htbl_diffs.append(int(rb["huff_table_bytes"]) - int(ra["huff_table_bytes"]))

    arr_wd = np.array(blk_diffs_with_dir, dtype=np.int64)
    arr_do = np.array(blk_diffs_data_only, dtype=np.int64)
    block_level_ab = {
        "n_blocks": len(arr_wd),
        "with_dir_sum_B_minus_A": int(arr_wd.sum()),
        "with_dir_mean": round(float(arr_wd.mean()), 2),
        "with_dir_median": round(float(np.median(arr_wd)), 2),
        "with_dir_min": int(arr_wd.min()),
        "with_dir_max": int(arr_wd.max()),
        "blocks_where_B_smaller_with_dir": int((arr_wd < 0).sum()),
        "blocks_where_B_equal_with_dir": int((arr_wd == 0).sum()),
        "blocks_where_B_larger_with_dir": int((arr_wd > 0).sum()),
        "data_only_sum_B_minus_A": int(arr_do.sum()),
        "data_only_median": round(float(np.median(arr_do)), 2),
        "blocks_where_B_smaller_data_only": int((arr_do < 0).sum()),
        "huff_bitstream_sum_B_minus_A": int(sum(blk_hbit_diffs)),
        "huff_table_sum_B_minus_A": int(sum(blk_htbl_diffs)),
        "u16_dir_sensitivity_B_minus_A": int(ab_diff["file_size_bytes"]["B_minus_A"]) - 4 * 462,
    }

    # ------------------------------------------------------------------
    # 2. A vs B Crossover Point q* Across All Byte & Timing Regimes
    # ------------------------------------------------------------------
    def _t_val(layout: str, am: str, proj: str, col: str = "total_logical_bytes") -> float:
        return float(t_idx[(layout, am, proj)][col])

    def _t_1c_avg(layout: str, am: str, col: str = "total_logical_bytes") -> float:
        return float(np.mean([_t_val(layout, am, p, col) for p in ("x", "y", "z")]))

    def _b_val(layout: str, wl: str, proj: str, col: str) -> float:
        return float(b_idx[(layout, wl, proj)][col])

    def _b_1c_avg(layout: str, wl: str, col: str) -> float:
        return float(np.mean([_b_val(layout, wl, p, col) for p in ("x", "y", "z")]))

    crossovers = {
        "cold_full_logical_bytes": calc_crossover_q(
            _t_val("A_shared_joint", "cold_full", "*"),
            _t_1c_avg("A_shared_joint", "cold_full"),
            _t_val("B_shared_split", "cold_full", "*"),
            _t_1c_avg("B_shared_split", "cold_full"),
        ),
        "cold_full_unique_bytes": calc_crossover_q(
            _t_val("A_shared_joint", "cold_full", "*", "total_unique_bytes"),
            _t_1c_avg("A_shared_joint", "cold_full", "total_unique_bytes"),
            _t_val("B_shared_split", "cold_full", "*", "total_unique_bytes"),
            _t_1c_avg("B_shared_split", "cold_full", "total_unique_bytes"),
        ),
        "warm_full_logical_bytes": calc_crossover_q(
            _t_val("A_shared_joint", "warm_full", "*"),
            _t_1c_avg("A_shared_joint", "warm_full"),
            _t_val("B_shared_split", "warm_full", "*"),
            _t_1c_avg("B_shared_split", "warm_full"),
        ),
        "cold_mid_block_logical_bytes": calc_crossover_q(
            _t_val("A_shared_joint", "cold_mid_block", "*"),
            _t_1c_avg("A_shared_joint", "cold_mid_block"),
            _t_val("B_shared_split", "cold_mid_block", "*"),
            _t_1c_avg("B_shared_split", "cold_mid_block"),
        ),
        "warm_mid_block_logical_bytes": calc_crossover_q(
            _t_val("A_shared_joint", "warm_mid_block", "*"),
            _t_1c_avg("A_shared_joint", "warm_mid_block"),
            _t_val("B_shared_split", "warm_mid_block", "*"),
            _t_1c_avg("B_shared_split", "warm_mid_block"),
        ),
        "warm_all_462_blocks_mean_bytes": calc_crossover_q(
            _t_val("A_shared_joint", "warm_all_blocks_indiv_sum", "*", "mean_logical_bytes_per_op"),
            _t_1c_avg("A_shared_joint", "warm_all_blocks_indiv_sum", "mean_logical_bytes_per_op"),
            _t_val("B_shared_split", "warm_all_blocks_indiv_sum", "*", "mean_logical_bytes_per_op"),
            _t_1c_avg("B_shared_split", "warm_all_blocks_indiv_sum", "mean_logical_bytes_per_op"),
        ),
        "cold_full_wall_ms": calc_crossover_q(
            _b_val("A_shared_joint", "cold_full_all", "*", "median_pass_wall_ms"),
            _b_1c_avg("A_shared_joint", "cold_single_col", "median_pass_wall_ms"),
            _b_val("B_shared_split", "cold_full_all", "*", "median_pass_wall_ms"),
            _b_1c_avg("B_shared_split", "cold_single_col", "median_pass_wall_ms"),
        ),
        "cold_full_cpu_ms": calc_crossover_q(
            _b_val("A_shared_joint", "cold_full_all", "*", "median_pass_cpu_ms"),
            _b_1c_avg("A_shared_joint", "cold_single_col", "median_pass_cpu_ms"),
            _b_val("B_shared_split", "cold_full_all", "*", "median_pass_cpu_ms"),
            _b_1c_avg("B_shared_split", "cold_single_col", "median_pass_cpu_ms"),
        ),
        "warm_full_wall_ms": calc_crossover_q(
            _b_val("A_shared_joint", "warm_full_all", "*", "median_pass_wall_ms"),
            _b_1c_avg("A_shared_joint", "warm_single_col", "median_pass_wall_ms"),
            _b_val("B_shared_split", "warm_full_all", "*", "median_pass_wall_ms"),
            _b_1c_avg("B_shared_split", "warm_single_col", "median_pass_wall_ms"),
        ),
        "warm_full_cpu_ms": calc_crossover_q(
            _b_val("A_shared_joint", "warm_full_all", "*", "median_pass_cpu_ms"),
            _b_1c_avg("A_shared_joint", "warm_single_col", "median_pass_cpu_ms"),
            _b_val("B_shared_split", "warm_full_all", "*", "median_pass_cpu_ms"),
            _b_1c_avg("B_shared_split", "warm_single_col", "median_pass_cpu_ms"),
        ),
        "cold_mid_block_wall_us": calc_crossover_q(
            _b_val("A_shared_joint", "cold_mid_block_all", "*", "median_op_wall_us"),
            _b_1c_avg("A_shared_joint", "cold_mid_block_col", "median_op_wall_us"),
            _b_val("B_shared_split", "cold_mid_block_all", "*", "median_op_wall_us"),
            _b_1c_avg("B_shared_split", "cold_mid_block_col", "median_op_wall_us"),
        ),
        "warm_all_blocks_indiv_wall_us": calc_crossover_q(
            _b_val("A_shared_joint", "warm_all_blocks_indiv_all", "*", "median_op_wall_us"),
            _b_1c_avg("A_shared_joint", "warm_all_blocks_indiv_col", "median_op_wall_us"),
            _b_val("B_shared_split", "warm_all_blocks_indiv_all", "*", "median_op_wall_us"),
            _b_1c_avg("B_shared_split", "warm_all_blocks_indiv_col", "median_op_wall_us"),
        ),
    }

    # Per-subject q* & subject-level bootstrap (SEED=287, N_BOOT=20,000)
    ts_idx = {(r["layout"], int(r["subject"]), r["access_mode"], r["projection"]): int(r["logical_requested_bytes"]) for r in trace_subj}
    per_subj_q_rows = []
    a_cold_all_s, a_cold_1c_s, b_cold_all_s, b_cold_1c_s = [], [], [], []
    a_warm_all_s, a_warm_1c_s, b_warm_all_s, b_warm_1c_s = [], [], [], []
    for sid in range(1, 16):
        aca = ts_idx[("A_shared_joint", sid, "cold_full", "*")]
        ac1 = float(np.mean([ts_idx[("A_shared_joint", sid, "cold_full", p)] for p in ("x", "y", "z")]))
        bca = ts_idx[("B_shared_split", sid, "cold_full", "*")]
        bc1 = float(np.mean([ts_idx[("B_shared_split", sid, "cold_full", p)] for p in ("x", "y", "z")]))

        awa = ts_idx[("A_shared_joint", sid, "warm_full", "*")]
        aw1 = float(np.mean([ts_idx[("A_shared_joint", sid, "warm_full", p)] for p in ("x", "y", "z")]))
        bwa = ts_idx[("B_shared_split", sid, "warm_full", "*")]
        bw1 = float(np.mean([ts_idx[("B_shared_split", sid, "warm_full", p)] for p in ("x", "y", "z")]))

        qc = calc_crossover_q(aca, ac1, bca, bc1)
        qw = calc_crossover_q(awa, aw1, bwa, bw1)
        a_cold_all_s.append(aca); a_cold_1c_s.append(ac1); b_cold_all_s.append(bca); b_cold_1c_s.append(bc1)
        a_warm_all_s.append(awa); a_warm_1c_s.append(aw1); b_warm_all_s.append(bwa); b_warm_1c_s.append(bw1)

        per_subj_q_rows.append({
            "subject": sid,
            "A_file_bytes": aca,
            "B_file_bytes": bca,
            "B_minus_A_file_bytes": bca - aca,
            "B_minus_A_file_pct": round(100.0 * (bca - aca) / aca, 4),
            "B_cold_1c_avg_bytes": round(bc1, 2),
            "cold_q_star_pct": qc["q_star_pct"],
            "warm_q_star_pct": qw["q_star_pct"],
        })

    with open(RESULTS_DIR / "per_subject_crossover.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_subj_q_rows[0].keys()))
        w.writeheader()
        w.writerows(per_subj_q_rows)

    rng = np.random.default_rng(SEED)
    idx_boot = rng.integers(0, 15, size=(N_BOOT, 15))
    aca_arr, ac1_arr = np.array(a_cold_all_s), np.array(a_cold_1c_s)
    bca_arr, bc1_arr = np.array(b_cold_all_s), np.array(b_cold_1c_s)
    awa_arr, aw1_arr = np.array(a_warm_all_s), np.array(a_warm_1c_s)
    bwa_arr, bw1_arr = np.array(b_warm_all_s), np.array(b_warm_1c_s)

    boot_diff_all_c = (bca_arr - aca_arr)[idx_boot].sum(axis=1)
    boot_diff_1c_c = (ac1_arr - bc1_arr)[idx_boot].sum(axis=1)
    boot_q_cold = 100.0 * boot_diff_all_c / (boot_diff_all_c + boot_diff_1c_c)

    boot_diff_all_w = (bwa_arr - awa_arr)[idx_boot].sum(axis=1)
    boot_diff_1c_w = (aw1_arr - bw1_arr)[idx_boot].sum(axis=1)
    boot_q_warm = 100.0 * boot_diff_all_w / (boot_diff_all_w + boot_diff_1c_w)

    boot_ba_pct = 100.0 * (bca_arr - aca_arr)[idx_boot].sum(axis=1) / aca_arr[idx_boot].sum(axis=1)

    bootstrap_stats = {
        "seed": SEED,
        "n_boot": N_BOOT,
        "B_minus_A_file_pct": {
            "point": round(100.0 * (int(B["file_size_bytes"]) - int(A["file_size_bytes"])) / int(A["file_size_bytes"]), 4),
            "ci95_lo": round(float(np.percentile(boot_ba_pct, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(boot_ba_pct, 97.5)), 4),
            "subj_min": min(r["B_minus_A_file_pct"] for r in per_subj_q_rows),
            "subj_max": max(r["B_minus_A_file_pct"] for r in per_subj_q_rows),
        },
        "cold_full_q_star_pct": {
            "point": crossovers["cold_full_logical_bytes"]["q_star_pct"],
            "ci95_lo": round(float(np.percentile(boot_q_cold, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(boot_q_cold, 97.5)), 4),
            "subj_min": min(r["cold_q_star_pct"] for r in per_subj_q_rows),
            "subj_max": max(r["cold_q_star_pct"] for r in per_subj_q_rows),
        },
        "warm_full_q_star_pct": {
            "point": crossovers["warm_full_logical_bytes"]["q_star_pct"],
            "ci95_lo": round(float(np.percentile(boot_q_warm, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(boot_q_warm, 97.5)), 4),
            "subj_min": min(r["warm_q_star_pct"] for r in per_subj_q_rows),
            "subj_max": max(r["warm_q_star_pct"] for r in per_subj_q_rows),
        },
    }

    # ------------------------------------------------------------------
    # 3. Workload Expected Read Bytes Across q in [0, 1] for ALL 6 Layouts
    # ------------------------------------------------------------------
    q_grid = [0.0, 0.005, 0.0091, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0]
    q_curve_rows = []
    for am in ("cold_full", "warm_full"):
        for q in q_grid:
            row = {"access_mode": am, "q": q}
            vals = {}
            for lname in r10.ALL_LAYOUT_NAMES:
                r_all = _t_val(lname, am, "*")
                r_1c = _t_1c_avg(lname, am)
                ev = (1.0 - q) * r_all + q * r_1c
                row[lname] = round(ev, 1)
                vals[lname] = ev
            best_layout = min(vals.items(), key=lambda kv: kv[1])[0]
            best_split = min((kv for kv in vals.items() if kv[0] != "A_shared_joint"), key=lambda kv: kv[1])[0]
            row["best_overall"] = best_layout
            row["best_split_layout"] = best_split
            q_curve_rows.append(row)

    with open(RESULTS_DIR / "q_expected_bytes_curve.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(q_curve_rows[0].keys()))
        w.writeheader()
        w.writerows(q_curve_rows)

    # ------------------------------------------------------------------
    # 4. Strict Three-Way Distinction with R09 & Codex `audit/parquet_reads.csv`
    #    (READ-ONLY; ZERO Parquet re-runs!)
    # ------------------------------------------------------------------
    r09_sum = {r["config"]: r for r in load_csv_dicts(R09_RESULTS / "uci287_summary_bytes.csv")}
    pq_dbp = r09_sum["dbp_zstd3"]
    pq_def = r09_sum["default_parquet"]
    audit_rows = load_csv_dicts(AUDIT_PARQUET_CSV)

    def _audit_agg(proj: str) -> dict[str, int]:
        sub = [r for r in audit_rows if r["projection"] == proj]
        assert len(sub) == 15
        return {
            "file": sum(int(r["file"]) for r in sub),
            "chunk_bytes": sum(int(r["chunk_bytes"]) for r in sub),
            "open_bytes": sum(int(r["open_bytes"]) for r in sub),
            "read_after_open": sum(int(r["read_after_open"]) for r in sub),
            "requested": sum(int(r["requested"]) for r in sub),
            "unique": sum(int(r["unique"]) for r in sub),
        }

    pq_aud = {p: _audit_agg(p) for p in ("x", "y", "z", "*")}
    # Cross-check exact consistency between R09 and Codex audit/parquet_reads.csv
    assert pq_aud["*"]["file"] == int(pq_dbp["total_file_bytes"]) == 4680708
    assert pq_aud["*"]["chunk_bytes"] == int(pq_dbp["col_sum_compressed_bytes"]) == 4550711
    assert pq_aud["x"]["chunk_bytes"] == int(pq_dbp["x_compressed_bytes"]) == 1505652
    assert pq_aud["y"]["chunk_bytes"] == int(pq_dbp["y_compressed_bytes"]) == 1522381
    assert pq_aud["z"]["chunk_bytes"] == int(pq_dbp["z_compressed_bytes"]) == 1522678

    pq_1c_chunk_avg = float(np.mean([pq_aud[p]["chunk_bytes"] for p in ("x", "y", "z")]))
    pq_rem_meta = int(pq_dbp["remaining_metadata_bytes"])
    pq_1c_req_avg = float(np.mean([pq_aud[p]["requested"] for p in ("x", "y", "z")]))
    pq_1c_uniq_avg = float(np.mean([pq_aud[p]["unique"] for p in ("x", "y", "z")]))

    three_way_rows = [
        {
            "system": "Parquet dbp_zstd3 (R09 + audit/parquet_reads.py; standard DB format)",
            "file_size_bytes": pq_aud["*"]["file"],
            "all_cols_chunk_plus_meta_bytes": pq_aud["*"]["chunk_bytes"] + pq_rem_meta,
            "single_col_avg_chunk_plus_meta_bytes": round(pq_1c_chunk_avg + pq_rem_meta, 1),
            "cold_open_bytes": pq_aud["*"]["open_bytes"],
            "cold_all_logical_requested_bytes": pq_aud["*"]["requested"],
            "cold_all_unique_covered_bytes": pq_aud["*"]["unique"],
            "cold_1c_avg_logical_requested_bytes": round(pq_1c_req_avg, 1),
            "cold_1c_avg_unique_covered_bytes": round(pq_1c_uniq_avg, 1),
            "warm_all_logical_requested_bytes": pq_aud["*"]["read_after_open"],
            "warm_1c_avg_logical_requested_bytes": round(pq_1c_chunk_avg, 1),
        },
        {
            "system": "Parquet default_parquet (R09; standard DB format, no PyArrow trace)",
            "file_size_bytes": int(pq_def["total_file_bytes"]),
            "all_cols_chunk_plus_meta_bytes": int(pq_def["col_sum_compressed_bytes"]) + int(pq_def["remaining_metadata_bytes"]),
            "single_col_avg_chunk_plus_meta_bytes": round(int(pq_def["col_sum_compressed_bytes"]) / 3.0 + int(pq_def["remaining_metadata_bytes"]), 1),
            "cold_open_bytes": -1,
            "cold_all_logical_requested_bytes": -1,
            "cold_all_unique_covered_bytes": -1,
            "cold_1c_avg_logical_requested_bytes": -1,
            "cold_1c_avg_unique_covered_bytes": -1,
            "warm_all_logical_requested_bytes": int(pq_def["col_sum_compressed_bytes"]),
            "warm_1c_avg_logical_requested_bytes": round(int(pq_def["col_sum_compressed_bytes"]) / 3.0, 1),
        },
    ]

    for lname in r10.ALL_LAYOUT_NAMES:
        fsize = int(sum_bytes[lname]["file_size_bytes"])
        open_b = int(_t_val(lname, "open_only", "meta"))
        cold_all_l = int(_t_val(lname, "cold_full", "*"))
        cold_all_u = int(_t_val(lname, "cold_full", "*", "total_unique_bytes"))
        cold_1c_l = round(_t_1c_avg(lname, "cold_full"), 1)
        cold_1c_u = round(_t_1c_avg(lname, "cold_full", "total_unique_bytes"), 1)
        warm_all_l = int(_t_val(lname, "warm_full", "*"))
        warm_1c_l = round(_t_1c_avg(lname, "warm_full"), 1)
        three_way_rows.append({
            "system": f"R10P {lname} (research prototype, NOT standard DB format)",
            "file_size_bytes": fsize,
            "all_cols_chunk_plus_meta_bytes": warm_all_l + open_b,
            "single_col_avg_chunk_plus_meta_bytes": round(warm_1c_l + open_b, 1),
            "cold_open_bytes": open_b,
            "cold_all_logical_requested_bytes": cold_all_l,
            "cold_all_unique_covered_bytes": cold_all_u,
            "cold_1c_avg_logical_requested_bytes": cold_1c_l,
            "cold_1c_avg_unique_covered_bytes": cold_1c_u,
            "warm_all_logical_requested_bytes": warm_all_l,
            "warm_1c_avg_logical_requested_bytes": warm_1c_l,
        })

    with open(RESULTS_DIR / "three_way_r09_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(three_way_rows[0].keys()))
        w.writeheader()
        w.writerows(three_way_rows)

    # ------------------------------------------------------------------
    # 5. Master Summary JSON
    # ------------------------------------------------------------------
    # Honest ranking across key dimensions
    rankings = {
        "smallest_file_size": sorted(
            [(l, int(sum_bytes[l]["file_size_bytes"])) for l in r10.ALL_LAYOUT_NAMES], key=lambda x: x[1]
        ),
        "smallest_cold_1c_avg_bytes": sorted(
            [(l, round(_t_1c_avg(l, "cold_full"), 1)) for l in r10.ALL_LAYOUT_NAMES], key=lambda x: x[1]
        ),
        "smallest_warm_1c_avg_bytes": sorted(
            [(l, round(_t_1c_avg(l, "warm_full"), 1)) for l in r10.ALL_LAYOUT_NAMES], key=lambda x: x[1]
        ),
        "smallest_cold_mid_block_1c_avg_bytes": sorted(
            [(l, round(_t_1c_avg(l, "cold_mid_block"), 1)) for l in r10.ALL_LAYOUT_NAMES], key=lambda x: x[1]
        ),
        "smallest_warm_mid_block_1c_avg_bytes": sorted(
            [(l, round(_t_1c_avg(l, "warm_mid_block"), 1)) for l in r10.ALL_LAYOUT_NAMES], key=lambda x: x[1]
        ),
        "fastest_encode_cpu_ms": sorted(
            [(l, _b_val(l, "encode_all", "*", "median_pass_cpu_ms")) for l in r10.ALL_LAYOUT_NAMES], key=lambda x: x[1]
        ),
        "fastest_warm_full_wall_ms": sorted(
            [(l, _b_val(l, "warm_full_all", "*", "median_pass_wall_ms")) for l in r10.ALL_LAYOUT_NAMES], key=lambda x: x[1]
        ),
        "fastest_warm_1c_avg_wall_ms": sorted(
            [(l, round(_b_1c_avg(l, "warm_single_col", "median_pass_wall_ms"), 4)) for l in r10.ALL_LAYOUT_NAMES], key=lambda x: x[1]
        ),
        "fastest_warm_1c_avg_cpu_ms": sorted(
            [(l, round(_b_1c_avg(l, "warm_single_col", "median_pass_cpu_ms"), 4)) for l in r10.ALL_LAYOUT_NAMES], key=lambda x: x[1]
        ),
    }

    master = {
        "ab_file_diff_attribution": ab_diff,
        "ab_block_level_stats": block_level_ab,
        "ab_crossovers": crossovers,
        "bootstrap_95ci": bootstrap_stats,
        "rankings": rankings,
        "parquet_dbp_zstd3_reference": {
            "file_size_bytes": pq_aud["*"]["file"],
            "col_chunks_sum_bytes": pq_aud["*"]["chunk_bytes"],
            "remaining_metadata_bytes": pq_rem_meta,
            "single_col_chunk_plus_rem_meta_avg": round(pq_1c_chunk_avg + pq_rem_meta, 1),
            "pyarrow_open_bytes_15files": pq_aud["*"]["open_bytes"],
            "pyarrow_cold_all_logical_requested": pq_aud["*"]["requested"],
            "pyarrow_cold_all_unique_covered": pq_aud["*"]["unique"],
            "pyarrow_cold_1c_avg_logical_requested": round(pq_1c_req_avg, 1),
            "pyarrow_cold_1c_avg_unique_covered": round(pq_1c_uniq_avg, 1),
            "pyarrow_warm_1c_avg_logical_requested": round(pq_1c_chunk_avg, 1),
        },
    }
    (RESULTS_DIR / "analysis_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    print("=== STAGE 4 ANALYSIS SUMMARY ===", flush=True)
    print(f"A vs B file size: A={ab_diff['file_size_bytes']['A']:,d} B, B={ab_diff['file_size_bytes']['B']:,d} B, "
          f"B-A={ab_diff['file_size_bytes']['B_minus_A']:+,d} B ({ab_diff['file_size_bytes']['pct_of_A']:+.4f}%)", flush=True)
    print(f"  Attribution: dir={ab_diff['dir_bytes']['B_minus_A']:+,d} | hlen={ab_diff['huff_len_field_bytes']['B_minus_A']:+,d} | "
          f"htbl={ab_diff['huff_table_bytes']['B_minus_A']:+,d} | hbit={ab_diff['huff_bitstream_bytes']['B_minus_A']:+,d} | "
          f"pay={ab_diff['payload_bytes']['B_minus_A']:+,d}", flush=True)
    print("\nA vs B Crossovers q*:", flush=True)
    for name, c in crossovers.items():
        print(f"  {name:32s}: q* = {c['q_star_pct']:7.4f}% ({c['regime']}) | B-A(*)={c['b_minus_a_all']:+.2f}, A-B(1c)={c['a_minus_b_1c']:+.2f}", flush=True)
    print("\nBootstrap 95% CI (SEED=287, 20,000 subject resamples):", flush=True)
    for k, v in bootstrap_stats.items():
        if isinstance(v, dict):
            print(f"  {k:24s}: point={v['point']:.4f}%, 95% CI=[{v['ci95_lo']:.4f}%, {v['ci95_hi']:.4f}%], subj=[{v['subj_min']:.4f}%, {v['subj_max']:.4f}%]", flush=True)
    print("\nTop-3 Rankings by Dimension:", flush=True)
    for dim, lst in rankings.items():
        top3 = ", ".join(f"{l}={v}" for l, v in lst[:3])
        print(f"  {dim:38s}: {top3}", flush=True)


if __name__ == "__main__":
    main()

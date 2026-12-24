"""
R26 Stage 3: Statistical Attribution Analysis, Per-Participant Summaries & Artifact Checksums.

Strictly reads/writes ONLY inside real/r26/ (relative paths, offline-package compatible).
Single-threaded local CPU only.

Usage (from repo or offline-package root):
  python -X utf8 real/r26/scripts/analyze_r26.py
"""

import csv
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R26_DIR = SCRIPT_DIR.parent
REAL_DIR = R26_DIR.parent
ROOT_DIR = REAL_DIR.parent
RESULTS_DIR = R26_DIR / "results"
LOGS_DIR = R26_DIR / "logs"

BOOT_REPS = 20000
BOOT_SEED = 20261224


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv_rows(path: Path) -> list:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def unit_bootstrap_ci_pct(unit_local: np.ndarray, unit_gain: np.ndarray, reps: int = BOOT_REPS, seed: int = BOOT_SEED):
    """Cluster bootstrap over units (participants/records) for saving percentage 100 * sum(gain) / sum(local)."""
    n = len(unit_local)
    if n == 0 or np.all(unit_gain == 0):
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n))
    g_sum = unit_gain[idx].sum(axis=1)
    l_sum = unit_local[idx].sum(axis=1)
    pct = 100.0 * g_sum / l_sum
    lo, hi = np.quantile(pct, [0.025, 0.975])
    return float(lo), float(hi)


def summarize_dataset(ds_name: str, rows: list):
    n_blocks = len(rows)
    by_unit = defaultdict(list)
    unit_order = []
    for r in rows:
        uid = r["unit_id"]
        if uid not in by_unit:
            unit_order.append(uid)
        by_unit[uid].append(r)

    n_units = len(unit_order)
    tot_local = sum(int(r["local_best_total_bytes"]) for r in rows)
    tot_ser = sum(int(r["n_serialized_blobs"]) for r in rows)
    tot_dec = sum(int(r["n_decoded_blobs"]) for r in rows)
    assert all(int(r["bit_exact_ok"]) == 1 for r in rows)

    methods = [
        ("M1_orig_width_orig_fmt", "m1_total_bytes", "m1_gain_vs_local", "m1_long_won", "m1_tied_local"),
        ("M2_exact_min_orig_fmt", "m2_total_bytes", "m2_gain_vs_local", "m2_long_won", "m2_tied_local"),
        ("M3_orig_width_compact", "m3_total_bytes", "m3_gain_vs_local", "m3_long_won", "m3_tied_local"),
        ("M4_exact_min_compact", "m4_total_bytes", "m4_gain_vs_local", "m4_long_won", "m4_tied_local"),
        ("Opt_zero_long_id", "opt_zero_id_total_bytes", "opt_zero_id_gain_vs_local", "opt_zero_id_long_won", "opt_zero_id_tied_local"),
        ("Diag_width_zero_long_id", "width_zero_id_total_bytes", "width_zero_id_gain_vs_local", "width_zero_id_long_won", None),
        ("Sens_ecg_plus2B", "sens_plus2_total_bytes", "sens_plus2_gain_vs_local", "sens_plus2_long_won", None),
        ("Sens_ecg_hybrid252", "sens_hybrid252_total_bytes", "sens_hybrid252_gain_vs_local", "sens_hybrid252_long_won", None),
    ]

    unit_local_arr = np.array([sum(int(r["local_best_total_bytes"]) for r in by_unit[u]) for u in unit_order], dtype=np.float64)

    method_rows = []
    method_dict = {}
    for m_idx, (mname, col_tot, col_gain, col_won, col_tied) in enumerate(methods):
        tot_b = sum(int(r[col_tot]) for r in rows)
        gain_b = sum(int(r[col_gain]) for r in rows)
        assert tot_local - tot_b == gain_b
        win_blks = sum(int(r[col_won]) for r in rows)
        tied_blks = sum(int(r[col_tied]) for r in rows) if col_tied else 0

        u_gains = np.array([sum(int(r[col_gain]) for r in by_unit[u]) for u in unit_order], dtype=np.float64)
        win_units = int(np.sum(u_gains > 0))
        ci_lo, ci_hi = unit_bootstrap_ci_pct(unit_local_arr, u_gains, BOOT_REPS, BOOT_SEED + m_idx)
        gain_pct = 100.0 * gain_b / tot_local

        rec = {
            "dataset": ds_name,
            "method": mname,
            "n_blocks": n_blocks,
            "n_units": n_units,
            "local_bytes": tot_local,
            "method_bytes": tot_b,
            "gain_bytes": gain_b,
            "gain_pct": round(gain_pct, 6),
            "ci95_lo_pct": round(ci_lo, 6),
            "ci95_hi_pct": round(ci_hi, 6),
            "win_blocks": win_blks,
            "win_units": win_units,
            "tied_local_blocks": tied_blks,
            "n_serialized_blobs": tot_ser,
            "n_decoded_blobs": tot_dec,
        }
        method_rows.append(rec)
        method_dict[mname] = rec

    # Signed delta distribution of exact best long lag vs local (negative = long lag smaller!)
    d_res = np.array([int(r["exact_best_long_delta_res_vs_local"]) for r in rows], dtype=np.int64)
    d_orig = np.array([int(r["exact_best_long_delta_orig_vs_local"]) for r in rows], dtype=np.int64)
    d_comp = np.array([int(r["exact_best_long_delta_compact_vs_local"]) for r in rows], dtype=np.int64)

    def dist_stats(arr: np.ndarray) -> dict:
        qs = np.quantile(arr, [0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0])
        return {
            "min": int(qs[0]),
            "p05": round(float(qs[1]), 2),
            "p10": round(float(qs[2]), 2),
            "p25": round(float(qs[3]), 2),
            "median": round(float(qs[4]), 2),
            "p75": round(float(qs[5]), 2),
            "p90": round(float(qs[6]), 2),
            "p95": round(float(qs[7]), 2),
            "max": int(qs[8]),
            "mean": round(float(arr.mean()), 2),
            "n_lt_0": int(np.sum(arr < 0)),
            "n_eq_0": int(np.sum(arr == 0)),
            "n_gt_0": int(np.sum(arr > 0)),
        }

    # Width heuristic diagnostics
    w_chose_long = sum(int(r["width_exp_chose_long"]) for r in rows)
    w_chose_d2 = sum(1 for r in rows if int(r["width_best_lag_exp"]) == 0)
    w_chose_d1 = sum(1 for r in rows if int(r["width_best_lag_exp"]) == 1)
    local_is_d2 = sum(1 for r in rows if int(r["local_best_lag"]) == 0)
    local_is_d1 = sum(1 for r in rows if int(r["local_best_lag"]) == 1)
    width_matches_exact_long = sum(
        1 for r in rows
        if int(r["width_best_long_lag"]) == int(r["exact_best_long_lag"])
    )
    width_chose_long_when_opt_won = sum(
        1 for r in rows
        if int(r["opt_zero_id_long_won"]) == 1 and int(r["width_exp_chose_long"]) == 1
    )
    width_missed_opt_win = sum(
        1 for r in rows
        if int(r["opt_zero_id_long_won"]) == 1 and int(r["width_exp_chose_long"]) == 0
    )
    width_chose_long_wrong_lag_on_opt_win = sum(
        1 for r in rows
        if int(r["opt_zero_id_long_won"]) == 1
        and int(r["width_exp_chose_long"]) == 1
        and int(r["width_best_lag_exp"]) != int(r["exact_best_long_lag"])
    )

    # Attribution decomposition (all gains relative to local baseline)
    g1 = method_dict["M1_orig_width_orig_fmt"]["gain_bytes"]
    g2 = method_dict["M2_exact_min_orig_fmt"]["gain_bytes"]
    g3 = method_dict["M3_orig_width_compact"]["gain_bytes"]
    g4 = method_dict["M4_exact_min_compact"]["gain_bytes"]
    g_opt = method_dict["Opt_zero_long_id"]["gain_bytes"]
    g_w0 = method_dict["Diag_width_zero_long_id"]["gain_bytes"]

    diagnostics = {
        "dataset": ds_name,
        "n_blocks": n_blocks,
        "n_units": n_units,
        "local_bytes": tot_local,
        "local_best_is_d2_blocks": local_is_d2,
        "local_best_is_d1_blocks": local_is_d1,
        "width_exp_chose_d2_blocks": w_chose_d2,
        "width_exp_chose_d1_blocks": w_chose_d1,
        "width_exp_chose_long_blocks": w_chose_long,
        "width_best_long_eq_exact_best_long_blocks": width_matches_exact_long,
        "width_chose_long_on_opt_win_blocks": width_chose_long_when_opt_won,
        "width_missed_opt_win_blocks": width_missed_opt_win,
        "width_chose_long_diff_lag_on_opt_win_blocks": width_chose_long_wrong_lag_on_opt_win,
        "delta_res_vs_local_dist": dist_stats(d_res),
        "delta_orig_vs_local_dist": dist_stats(d_orig),
        "delta_compact_vs_local_dist": dist_stats(d_comp),
        "attribution_bytes": {
            "M1_gain": g1,
            "M2_minus_M1_exact_under_orig_fmt": g2 - g1,
            "M3_minus_M1_compact_under_orig_width": g3 - g1,
            "M4_minus_M2_compact_under_exact": g4 - g2,
            "M4_minus_M3_exact_under_compact": g4 - g3,
            "M4_total_gain": g4,
            "Opt0ID_minus_M4_extra_id_byte": g_opt - g4,
            "Opt0ID_total_gain_signal_ceiling": g_opt,
            "Width0ID_total_gain": g_w0,
        },
        "n_serialized_blobs": tot_ser,
        "n_decoded_blobs": tot_dec,
    }

    # Per-unit breakdown
    unit_rows = []
    for uid in unit_order:
        urows = by_unit[uid]
        uloc = sum(int(r["local_best_total_bytes"]) for r in urows)
        ud_res = np.array([int(r["exact_best_long_delta_res_vs_local"]) for r in urows], dtype=np.int64)
        unit_rows.append({
            "dataset": ds_name,
            "unit_id": uid,
            "n_blocks": len(urows),
            "local_bytes": uloc,
            "m1_bytes": sum(int(r["m1_total_bytes"]) for r in urows),
            "m1_gain": sum(int(r["m1_gain_vs_local"]) for r in urows),
            "m1_wins": sum(int(r["m1_long_won"]) for r in urows),
            "m2_bytes": sum(int(r["m2_total_bytes"]) for r in urows),
            "m2_gain": sum(int(r["m2_gain_vs_local"]) for r in urows),
            "m2_wins": sum(int(r["m2_long_won"]) for r in urows),
            "m3_bytes": sum(int(r["m3_total_bytes"]) for r in urows),
            "m3_gain": sum(int(r["m3_gain_vs_local"]) for r in urows),
            "m3_wins": sum(int(r["m3_long_won"]) for r in urows),
            "m4_bytes": sum(int(r["m4_total_bytes"]) for r in urows),
            "m4_gain": sum(int(r["m4_gain_vs_local"]) for r in urows),
            "m4_wins": sum(int(r["m4_long_won"]) for r in urows),
            "opt_zero_id_bytes": sum(int(r["opt_zero_id_total_bytes"]) for r in urows),
            "opt_zero_id_gain": sum(int(r["opt_zero_id_gain_vs_local"]) for r in urows),
            "opt_zero_id_wins": sum(int(r["opt_zero_id_long_won"]) for r in urows),
            "width_chose_long_blocks": sum(int(r["width_exp_chose_long"]) for r in urows),
            "min_delta_res_vs_local": int(ud_res.min()),
            "median_delta_res_vs_local": round(float(np.median(ud_res)), 2),
            "max_delta_res_vs_local": int(ud_res.max()),
            "n_serialized_blobs": sum(int(r["n_serialized_blobs"]) for r in urows),
            "n_decoded_blobs": sum(int(r["n_decoded_blobs"]) for r in urows),
        })

    # Winning / interesting blocks detail
    win_rows = []
    for r in rows:
        if (
            int(r["opt_zero_id_long_won"]) == 1
            or int(r["width_exp_chose_long"]) == 1
            or int(r["m1_long_won"]) == 1
            or int(r["m2_long_won"]) == 1
            or int(r["m3_long_won"]) == 1
            or int(r["m4_long_won"]) == 1
        ):
            win_rows.append({
                "dataset": ds_name,
                "unit_id": r["unit_id"],
                "unit_block_idx": int(r["unit_block_idx"]),
                "local_best_lag": int(r["local_best_lag"]),
                "local_best_total_bytes": int(r["local_best_total_bytes"]),
                "width_best_lag_exp": int(r["width_best_lag_exp"]),
                "width_exp_chose_long": int(r["width_exp_chose_long"]),
                "width_best_long_lag": int(r["width_best_long_lag"]),
                "exact_best_long_lag": int(r["exact_best_long_lag"]),
                "exact_best_long_res_bytes": int(r["exact_best_long_res_bytes"]),
                "exact_best_long_delta_res_vs_local": int(r["exact_best_long_delta_res_vs_local"]),
                "exact_best_long_delta_orig_vs_local": int(r["exact_best_long_delta_orig_vs_local"]),
                "exact_best_long_delta_compact_vs_local": int(r["exact_best_long_delta_compact_vs_local"]),
                "n_long_cands_beating_local_res": int(r["n_long_cands_beating_local_res"]),
                "m1_gain": int(r["m1_gain_vs_local"]),
                "m2_gain": int(r["m2_gain_vs_local"]),
                "m3_gain": int(r["m3_gain_vs_local"]),
                "m4_gain": int(r["m4_gain_vs_local"]),
                "opt_zero_id_gain": int(r["opt_zero_id_gain_vs_local"]),
            })

    return method_rows, unit_rows, win_rows, diagnostics


def main():
    t0 = time.perf_counter()
    log_lines = []

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== R26 Analysis & Attribution Summary ===")
    datasets = []
    for ds_name, fname in (
        ("ECG3_orig", "r26_ecg3_per_block.csv"),
        ("chest", "r26_chest_per_block.csv"),
        ("ECG41_holdout", "r26_ecg41_per_block.csv"),
    ):
        p = RESULTS_DIR / fname
        if p.exists():
            rows = load_csv_rows(p)
            datasets.append((ds_name, rows))
            log(f"Loaded {ds_name}: {len(rows)} blocks from {p.relative_to(ROOT_DIR)}")

    all_method_rows = []
    all_unit_rows = []
    all_win_rows = []
    all_diag = {}

    for ds_name, rows in datasets:
        mrows, urows, wrows, diag = summarize_dataset(ds_name, rows)
        all_method_rows.extend(mrows)
        all_unit_rows.extend(urows)
        all_win_rows.extend(wrows)
        all_diag[ds_name] = diag

        d_attr = diag["attribution_bytes"]
        log(
            f"  [{ds_name}] blocks={diag['n_blocks']}, local={diag['local_bytes']:,}B | "
            f"width_chose_long={diag['width_exp_chose_long_blocks']} | "
            f"M1=+{d_attr['M1_gain']}B, M2=+{d_attr['M1_gain']+d_attr['M2_minus_M1_exact_under_orig_fmt']}B, "
            f"M3=+{d_attr['M1_gain']+d_attr['M3_minus_M1_compact_under_orig_width']}B, "
            f"M4=+{d_attr['M4_total_gain']}B, Opt0ID=+{d_attr['Opt0ID_total_gain_signal_ceiling']}B | "
            f"delta_res median={diag['delta_res_vs_local_dist']['median']}B (min={diag['delta_res_vs_local_dist']['min']}B, "
            f"n<0={diag['delta_res_vs_local_dist']['n_lt_0']})"
        )

    # Combined 558 paper blocks summary
    paper_rows = []
    for ds_name, rows in datasets:
        if ds_name in ("ECG3_orig", "chest"):
            paper_rows.extend(rows)
    if len(paper_rows) == 558:
        # Namespace unit_id so ECG3 and Chest unit IDs don't collide in combined summary
        comb_rows = [dict(r, unit_id=f"{r['dataset']}:{r['unit_id']}") for r in paper_rows]
        mrows, _, _, diag = summarize_dataset("paper558_combined", comb_rows)
        all_method_rows.extend(mrows)
        all_diag["paper558_combined"] = diag
        log(
            f"  [paper558_combined] blocks=558, local={diag['local_bytes']:,}B | "
            f"M1=+{diag['attribution_bytes']['M1_gain']}B, M2=+{diag['attribution_bytes']['M1_gain']+diag['attribution_bytes']['M2_minus_M1_exact_under_orig_fmt']}B, "
            f"M3=+{diag['attribution_bytes']['M1_gain']+diag['attribution_bytes']['M3_minus_M1_compact_under_orig_width']}B, "
            f"M4=+{diag['attribution_bytes']['M4_total_gain']}B, Opt0ID=+{diag['attribution_bytes']['Opt0ID_total_gain_signal_ceiling']}B"
        )

    # Write CSV outputs (always write header even when 0 winning blocks)
    def write_csv(path: Path, rows: list, fieldnames: list = None):
        cols = fieldnames if fieldnames is not None else (list(rows[0].keys()) if rows else [])
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    win_fields = [
        "dataset", "unit_id", "unit_block_idx", "local_best_lag", "local_best_total_bytes",
        "width_best_lag_exp", "width_exp_chose_long", "width_best_long_lag",
        "exact_best_long_lag", "exact_best_long_res_bytes",
        "exact_best_long_delta_res_vs_local", "exact_best_long_delta_orig_vs_local",
        "exact_best_long_delta_compact_vs_local", "n_long_cands_beating_local_res",
        "m1_gain", "m2_gain", "m3_gain", "m4_gain", "opt_zero_id_gain",
    ]

    # Top-10 closest blocks per dataset (by smallest exact_best_long_delta_res_vs_local)
    closest_rows = []
    for ds_name, rows in datasets:
        sr = sorted(rows, key=lambda r: (int(r["exact_best_long_delta_res_vs_local"]), int(r["block_global_idx"])))
        for rank, r in enumerate(sr[:10], 1):
            closest_rows.append({
                "dataset": ds_name,
                "rank": rank,
                "unit_id": r["unit_id"],
                "unit_block_idx": int(r["unit_block_idx"]),
                "block_global_idx": int(r["block_global_idx"]),
                "local_best_lag": int(r["local_best_lag"]),
                "local_best_res_bytes": int(r["local_best_res_bytes"]),
                "local_best_total_bytes": int(r["local_best_total_bytes"]),
                "width_best_lag_exp": int(r["width_best_lag_exp"]),
                "width_best_long_lag": int(r["width_best_long_lag"]),
                "exact_best_long_lag": int(r["exact_best_long_lag"]),
                "exact_best_long_res_bytes": int(r["exact_best_long_res_bytes"]),
                "exact_best_long_delta_res_vs_local": int(r["exact_best_long_delta_res_vs_local"]),
                "exact_best_long_delta_orig_vs_local": int(r["exact_best_long_delta_orig_vs_local"]),
                "exact_best_long_delta_compact_vs_local": int(r["exact_best_long_delta_compact_vs_local"]),
            })

    write_csv(RESULTS_DIR / "r26_method_summary.csv", all_method_rows)
    write_csv(RESULTS_DIR / "r26_per_unit_summary.csv", all_unit_rows)
    write_csv(RESULTS_DIR / "r26_winning_blocks.csv", all_win_rows, fieldnames=win_fields)
    write_csv(RESULTS_DIR / "r26_closest_blocks.csv", closest_rows)

    run_meta = {}
    if (RESULTS_DIR / "r26_run_meta.json").exists():
        with (RESULTS_DIR / "r26_run_meta.json").open("r", encoding="utf-8") as f:
            run_meta = json.load(f)

    codec_audit = {}
    if (RESULTS_DIR / "r26_codec_audit.json").exists():
        with (RESULTS_DIR / "r26_codec_audit.json").open("r", encoding="utf-8") as f:
            codec_audit = json.load(f)

    summary = {
        "experiment": "R26_post_hoc_exhaustive_single_decision_S4096",
        "post_hoc_declaration": True,
        "bootstrap_reps": BOOT_REPS,
        "bootstrap_seed": BOOT_SEED,
        "run_meta": run_meta,
        "codec_audit": codec_audit,
        "method_summary": all_method_rows,
        "diagnostics": all_diag,
        "offline_rerun_commands": [
            "python -X utf8 real/r26/scripts/run_r26_exhaustive.py --phase paper558",
            "python -X utf8 real/r26/scripts/run_r26_exhaustive.py --phase ecg41",
            "python -X utf8 real/r26/scripts/analyze_r26.py",
            "python -X utf8 real/r26/scripts/verify_r26.py",
        ],
    }
    with (RESULTS_DIR / "r26_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Write commands.log
    cmds = [
        "python -X utf8 real/r26/scripts/run_r26_exhaustive.py --phase paper558",
        "python -X utf8 real/r26/scripts/run_r26_exhaustive.py --phase ecg41",
        "python -X utf8 real/r26/scripts/analyze_r26.py",
        "python -X utf8 real/r26/scripts/verify_r26.py",
    ]
    (RESULTS_DIR / "commands.log").write_text("\n".join(cmds) + "\n", encoding="utf-8")

    log(f"=== Analysis DONE in {time.perf_counter()-t0:.2f}s ===")
    (LOGS_DIR / "analyze_r26.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

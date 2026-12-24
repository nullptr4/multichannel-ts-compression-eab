"""
R20 Stage 4: Statistical Analysis (Subject-Level Cluster Bootstrap, Stratified Summaries, Controls & Encapsulation).

Strictly writes ONLY inside real/r20/ (resolved via relative paths).
Purely storage-byte analysis: stratified ONLY by source prefix (Ga / Ju / Si), ZERO medical/diagnostic grouping.

Usage (from repo root <repo_root>):
  python real/r20/scripts/stage4_analyze_and_report.py
"""

import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R20_DIR = SCRIPT_DIR.parent
DATA_DIR = R20_DIR / "data"
RESULTS_DIR = R20_DIR / "results"

SOURCES = ("Ga", "Ju", "Si")
SCOPES = ("ALL", "Ga", "Ju", "Si")
BOOT_REPS = 20000
BOOT_SEED = 20261224


def load_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def subject_cluster_bootstrap_pct(
    subj_a: np.ndarray,
    subj_b: np.ndarray,
    subj_n_units: np.ndarray,
    const_hdr_bytes: int = 0,
    seed: int = BOOT_SEED,
):
    """
    Subject-level cluster bootstrap (resample subjects with replacement, B=20,000).
    In each replicate, full-file overhead uses exact `const_hdr_bytes + 8 * (sum(n_units_draw) + 1)`.
    """
    n = len(subj_a)
    assert n == len(subj_b) == len(subj_n_units) and n > 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(BOOT_REPS, n))
    a_draw = subj_a[idx].sum(axis=1)
    b_draw = subj_b[idx].sum(axis=1)
    u_draw = subj_n_units[idx].sum(axis=1)
    ovh_draw = const_hdr_bytes + 8.0 * (u_draw + 1.0)

    pct_payload = 100.0 * (a_draw - b_draw) / a_draw
    ci_pay = np.percentile(pct_payload, [2.5, 97.5]).tolist()

    sum_a = float(subj_a.sum())
    sum_b = float(subj_b.sum())
    orig_ovh = const_hdr_bytes + 8 * (int(subj_n_units.sum()) + 1)
    pt_pay = 100.0 * (sum_a - sum_b) / sum_a

    pt_full = 100.0 * (sum_a - sum_b) / (orig_ovh + sum_a)
    pct_full = 100.0 * (a_draw - b_draw) / (ovh_draw + a_draw)
    ci_full = np.percentile(pct_full, [2.5, 97.5]).tolist()

    return {
        "n_subjects": int(n),
        "payload_a_bytes": int(subj_a.sum()),
        "payload_b_bytes": int(subj_b.sum()),
        "gain_bytes": int(subj_a.sum() - subj_b.sum()),
        "payload_gain_pct": float(pt_pay),
        "payload_ci95_lo": float(ci_pay[0]),
        "payload_ci95_hi": float(ci_pay[1]),
        "full_file_a_bytes": int(orig_ovh + subj_a.sum()),
        "full_file_b_bytes": int(orig_ovh + subj_b.sum()),
        "full_file_gain_pct": float(pt_full),
        "full_file_ci95_lo": float(ci_full[0]),
        "full_file_ci95_hi": float(ci_full[1]),
    }


def container_const_hdr_bytes(cell: str) -> int:
    if cell == "F0_S0":
        return 64
    elif cell == "F1_S0":
        return 80 + 42
    elif cell == "F0_S1":
        return 96 + 12
    elif cell == "F1_S1":
        return 96 + 42 + 12
    elif cell == "FLAC_F0":
        return 64
    elif cell == "FLAC_F1":
        return 80 + 42
    else:
        raise ValueError(cell)


def container_overhead_bytes(cell: str, n_units: int) -> int:
    """Exact container file-level metadata + uint64 offset directory bytes matching R16/R17/R18."""
    return container_const_hdr_bytes(cell) + 8 * (n_units + 1)


def eval_encapsulation_cell(rows: list, cell: str, use_ca2: bool = False):
    """
    Evaluate exact per-unit A, B, standalone FLAC, gain, winning units, FLAC share in A
    for a given encapsulation cell in {F0_S0, F1_S0, F0_S1, F1_S1}.
    Every unit's candidate sizes come from 100% real-encoded, bit-exact-verified streams.
    """
    flac_shared = cell.startswith("F1")
    sli2_compact = cell.endswith("S1")
    sli2_delta = -17 if sli2_compact else 0

    tot_a = 0
    tot_b = 0
    tot_flac_standalone = 0
    wins = 0
    flac_in_a = 0
    flac_in_b = 0
    by_subj_a = defaultdict(int)
    by_subj_b = defaultdict(int)
    by_subj_u = defaultdict(int)
    by_subj_wins = defaultdict(int)

    rb_col = "rice_bin_32_ca2_post_bytes" if use_ca2 else "rice_bin_32_post_bytes"
    re_col = "rice_exp_32_ca2_post_bytes" if use_ca2 else "rice_exp_32_post_bytes"

    for r in rows:
        hb = int(r["huff_bin_32_post_bytes"]) + sli2_delta
        rb = int(r[rb_col]) + sli2_delta
        he = int(r["huff_exp_32_post_bytes"]) + sli2_delta
        re_ = int(r[re_col]) + sli2_delta
        fl = int(r["flac_frame_bytes"]) if flac_shared else int(r["flac_86_bytes"])

        # Strict `<` tie-breaking order matching R15/R18: flac -> rice_bin -> huff_bin -> rice_exp -> huff_exp
        a_inner = fl
        a_win = "flac"
        if rb < a_inner:
            a_inner = rb
            a_win = "rice_bin"
        if hb < a_inner:
            a_inner = hb
            a_win = "huff_bin"

        b_inner = a_inner
        b_win = a_win
        if re_ < b_inner:
            b_inner = re_
            b_win = "rice_exp"
        if he < b_inner:
            b_inner = he
            b_win = "huff_exp"

        a_u = 1 + a_inner
        b_u = 1 + b_inner
        tot_a += a_u
        tot_b += b_u
        tot_flac_standalone += fl
        if b_u < a_u:
            wins += 1
            by_subj_wins[r["subject_id"]] += 1
        if a_win == "flac":
            flac_in_a += 1
        if b_win == "flac":
            flac_in_b += 1
        by_subj_a[r["subject_id"]] += a_u
        by_subj_b[r["subject_id"]] += b_u
        by_subj_u[r["subject_id"]] += 1

    n_units = len(rows)
    ovh = container_overhead_bytes(cell, n_units)
    flac_ovh = container_overhead_bytes("FLAC_F1" if flac_shared else "FLAC_F0", n_units)

    subjs = sorted(by_subj_a.keys())
    arr_a = np.array([by_subj_a[s] for s in subjs], dtype=np.float64)
    arr_b = np.array([by_subj_b[s] for s in subjs], dtype=np.float64)
    arr_u = np.array([by_subj_u[s] for s in subjs], dtype=np.int64)
    boot = subject_cluster_bootstrap_pct(
        arr_a, arr_b, arr_u, const_hdr_bytes=container_const_hdr_bytes(cell), seed=BOOT_SEED
    )

    file_a = ovh + tot_a
    file_b = ovh + tot_b
    file_flac = flac_ovh + tot_flac_standalone

    return {
        "cell": cell,
        "n_units": n_units,
        "n_subjects": len(subjs),
        "container_overhead_bytes": ovh,
        "payload_a_bytes": tot_a,
        "payload_b_bytes": tot_b,
        "file_a_bytes": file_a,
        "file_b_bytes": file_b,
        "file_flac_standalone_bytes": file_flac,
        "gain_bytes": tot_a - tot_b,
        "gain_pct_payload": 100.0 * (tot_a - tot_b) / tot_a,
        "gain_pct_file": 100.0 * (file_a - file_b) / file_a,
        "boot_file_ci95_lo": boot["full_file_ci95_lo"],
        "boot_file_ci95_hi": boot["full_file_ci95_hi"],
        "boot_payload_ci95_lo": boot["payload_ci95_lo"],
        "boot_payload_ci95_hi": boot["payload_ci95_hi"],
        "winning_units": wins,
        "winning_units_pct": 100.0 * wins / n_units,
        "winning_subjects": sum(1 for s in subjs if by_subj_wins[s] > 0),
        "flac_share_in_a_pct": 100.0 * flac_in_a / n_units,
        "flac_share_in_b_pct": 100.0 * flac_in_b / n_units,
        "a_net_over_flac_file_bytes": file_flac - file_a,
        "b_net_over_flac_file_bytes": file_flac - file_b,
        "a_net_over_flac_file_pct": 100.0 * (file_flac - file_a) / file_flac,
        "b_net_over_flac_file_pct": 100.0 * (file_flac - file_b) / file_flac,
    }


def main():
    print("=== R20 Stage 4: Statistical Analysis & Summary Generation ===", flush=True)
    t4096_rows = load_csv(RESULTS_DIR / "r20_t4096_per_block.csv")
    t4096_manifest = {r["filename"]: r for r in load_csv(RESULTS_DIR / "r20_t4096_files_manifest.csv")}

    t512_csv = RESULTS_DIR / "r20_t512_per_subblock.csv"
    has_t512 = t512_csv.exists()
    t512_rows = load_csv(t512_csv) if has_t512 else []
    t512_manifest = {r["filename"]: r for r in load_csv(RESULTS_DIR / "r20_t512_files_manifest.csv")} if (RESULTS_DIR / "r20_t512_files_manifest.csv").exists() else {}

    def filter_scope(rows, scope):
        return rows if scope == "ALL" else [r for r in rows if r["source"] == scope]

    # ------------------------------------------------------------------
    # 1. Primary (R18 F1_S1, width-proxy) & CA2 Rice Replacement Summary
    # ------------------------------------------------------------------
    primary_rows = []
    for variant, use_ca2 in (("width_proxy_r15", False), ("rice_ca2_both_sides", True)):
        for scope in SCOPES:
            sub = filter_scope(t4096_rows, scope)
            res = eval_encapsulation_cell(sub, "F1_S1", use_ca2=use_ca2)
            # Cross-check against real-written .r18c files where written
            real_written = False
            if variant == "width_proxy_r15":
                fa_name = f"gait_{'all' if scope=='ALL' else scope}_T4096_f1_s1_strategy_a.r18c"
                fb_name = f"gait_{'all' if scope=='ALL' else scope}_T4096_f1_s1_strategy_b.r18c"
                ff_name = f"gait_{'all' if scope=='ALL' else scope}_T4096_f1_flac_l8.r17c"
                assert int(t4096_manifest[fa_name]["file_bytes"]) == res["file_a_bytes"]
                assert int(t4096_manifest[fb_name]["file_bytes"]) == res["file_b_bytes"]
                assert int(t4096_manifest[ff_name]["file_bytes"]) == res["file_flac_standalone_bytes"]
                real_written = True
            elif variant == "rice_ca2_both_sides" and scope == "ALL":
                assert int(t4096_manifest["gait_all_T4096_f1_s1_ca2_strategy_a.r18c"]["file_bytes"]) == res["file_a_bytes"]
                assert int(t4096_manifest["gait_all_T4096_f1_s1_ca2_strategy_b.r18c"]["file_bytes"]) == res["file_b_bytes"]
                real_written = True

            # Also compute pure Rice comparison (pre_fb, post_fb, optional) & dual-residual (no FLAC)
            rb_pre = sum(int(r["rice_bin_32_ca2_pre_bytes" if use_ca2 else "rice_bin_32_pre_bytes"]) for r in sub)
            re_pre = sum(int(r["rice_exp_32_ca2_pre_bytes" if use_ca2 else "rice_exp_32_pre_bytes"]) for r in sub)
            rb_post = sum(int(r["rice_bin_32_ca2_post_bytes" if use_ca2 else "rice_bin_32_post_bytes"]) for r in sub)
            re_post = sum(int(r["rice_exp_32_ca2_post_bytes" if use_ca2 else "rice_exp_32_post_bytes"]) for r in sub)
            r_opt = sum(max(0, int(r["rice_bin_32_ca2_post_bytes" if use_ca2 else "rice_bin_32_post_bytes"]) - int(r["rice_exp_32_ca2_post_bytes" if use_ca2 else "rice_exp_32_post_bytes"])) for r in sub)

            dual_a = sum(min(int(r["huff_bin_32_post_bytes"]), int(r["rice_bin_32_ca2_post_bytes" if use_ca2 else "rice_bin_32_post_bytes"])) for r in sub)
            dual_b = sum(min(
                int(r["huff_bin_32_post_bytes"]),
                int(r["rice_bin_32_ca2_post_bytes" if use_ca2 else "rice_bin_32_post_bytes"]),
                int(r["huff_exp_32_post_bytes"]),
                int(r["rice_exp_32_ca2_post_bytes" if use_ca2 else "rice_exp_32_post_bytes"]),
            ) for r in sub)

            primary_rows.append({
                "variant": variant,
                "scope": scope,
                "accounting_mode": "real_written_r18c_verified" if real_written else "real_encoded_exact_header_accounting",
                **res,
                "rice_pre_fb_delta_bytes": rb_pre - re_pre,
                "rice_post_fb_delta_bytes": rb_post - re_post,
                "rice_optional_gain_bytes": r_opt,
                "dual_no_flac_a_bytes": dual_a,
                "dual_no_flac_b_bytes": dual_b,
                "dual_no_flac_gain_bytes": dual_a - dual_b,
                "dual_no_flac_gain_pct": 100.0 * (dual_a - dual_b) / dual_a,
            })

    write_csv(RESULTS_DIR / "r20_primary_and_ca2_summary.csv", primary_rows)

    # ------------------------------------------------------------------
    # 2. Per-subject summary & Counterexamples (NO clinical labels!)
    # ------------------------------------------------------------------
    subj_groups = defaultdict(list)
    for r in t4096_rows:
        subj_groups[(r["source"], r["subject_id"])].append(r)

    per_subject_rows = []
    for (src, subj), srows in sorted(subj_groups.items()):
        a_f1 = sum(int(r["f1_s1_a_bytes"]) for r in srows)
        b_f1 = sum(int(r["f1_s1_b_bytes"]) for r in srows)
        g_f1 = a_f1 - b_f1
        ca2_a = sum(int(r["f1_s1_ca2_a_bytes"]) for r in srows)
        ca2_b = sum(int(r["f1_s1_ca2_b_bytes"]) for r in srows)
        g_ca2 = ca2_a - ca2_b
        h_bin32_post = sum(int(r["huff_bin_32_post_bytes"]) for r in srows)
        h_exp32_post = sum(int(r["huff_exp_32_post_bytes"]) for r in srows)
        h_bin32_pre = sum(int(r["huff_bin_32_pre_bytes"]) for r in srows)
        h_exp32_pre = sum(int(r["huff_exp_32_pre_bytes"]) for r in srows)
        flac_f = sum(int(r["flac_frame_bytes"]) for r in srows)
        z_best_ct = sum(min(int(r["raw_zstd3_ct_bytes"]), int(r["d1_zstd3_ct_bytes"])) for r in srows)
        per_subject_rows.append({
            "source": src,
            "subject_id": subj,
            "n_blocks": len(srows),
            "f1_s1_a_payload_bytes": a_f1,
            "f1_s1_b_payload_bytes": b_f1,
            "f1_s1_gain_bytes": g_f1,
            "f1_s1_gain_pct": 100.0 * g_f1 / a_f1,
            "f1_s1_win_blocks": sum(1 for r in srows if int(r["f1_s1_gain_bytes"]) > 0),
            "f1_s1_ca2_a_payload_bytes": ca2_a,
            "f1_s1_ca2_b_payload_bytes": ca2_b,
            "f1_s1_ca2_gain_bytes": g_ca2,
            "f1_s1_ca2_gain_pct": 100.0 * g_ca2 / ca2_a,
            "f1_s1_ca2_win_blocks": sum(1 for r in srows if int(r["f1_s1_ca2_gain_bytes"]) > 0),
            "huff_32_pre_delta_bytes": h_bin32_pre - h_exp32_pre,
            "huff_32_post_delta_bytes": h_bin32_post - h_exp32_post,
            "flac_frame_total_bytes": flac_f,
            "zstd3_ct_min_total_bytes": z_best_ct,
            "mean_long_seg_pct_r02": 100.0 * np.mean([int(r["n_seg_long_r02"]) / 128.0 for r in srows]),
        })
    write_csv(RESULTS_DIR / "r20_per_subject_summary.csv", per_subject_rows)

    # ------------------------------------------------------------------
    # 3. Secondary 1: Shared Huffman Granularity, Fallback & Equal-Cost Controls
    # ------------------------------------------------------------------
    huff_rows = []
    for scope in SCOPES:
        sub = filter_scope(t4096_rows, scope)
        n = len(sub)
        d1d2_min = sum(int(r["huff_d1_d2_min_1b_bytes"]) for r in sub)
        b4096_pre = sum(int(r["huff_bin_4096_pre_bytes"]) for r in sub)
        e4096_pre = sum(int(r["huff_exp_4096_pre_bytes"]) for r in sub)
        b4096_post = sum(int(r["huff_bin_4096_post_bytes"]) for r in sub)
        e4096_post = sum(int(r["huff_exp_4096_post_bytes"]) for r in sub)
        b32_pre = sum(int(r["huff_bin_32_pre_bytes"]) for r in sub)
        e32_pre = sum(int(r["huff_exp_32_pre_bytes"]) for r in sub)
        b32_post = sum(int(r["huff_bin_32_post_bytes"]) for r in sub)
        e32_post = sum(int(r["huff_exp_32_post_bytes"]) for r in sub)

        opt32_post = sum(min(int(r["huff_bin_32_post_bytes"]), int(r["huff_exp_32_post_bytes"])) for r in sub)
        eq_gait_pre = sum(int(r["eq_gait_38_129_pre_bytes"]) for r in sub)
        eq_gait_post = sum(int(r["eq_gait_38_129_post_bytes"]) for r in sub)
        eq_mid_pre = sum(int(r["eq_mid_130_221_pre_bytes"]) for r in sub)
        eq_mid_post = sum(int(r["eq_mid_130_221_post_bytes"]) for r in sub)
        eq_far_pre = sum(int(r["eq_far_256_347_pre_bytes"]) for r in sub)
        eq_far_post = sum(int(r["eq_far_256_347_post_bytes"]) for r in sub)

        fb_bin32_cnt = sum(1 for r in sub if int(r["fb_huff_bin_32"]) != 0)
        fb_exp32_cnt = sum(1 for r in sub if int(r["fb_huff_exp_32"]) != 0)
        exp32_wins_post = sum(1 for r in sub if int(r["huff_exp_32_post_bytes"]) < int(r["huff_bin_32_post_bytes"]))
        exp32_loses_post = sum(1 for r in sub if int(r["huff_exp_32_post_bytes"]) > int(r["huff_bin_32_post_bytes"]))
        exp32_wins_pre = sum(1 for r in sub if int(r["huff_exp_32_pre_bytes"]) < int(r["huff_bin_32_pre_bytes"]))
        exp32_loses_pre = sum(1 for r in sub if int(r["huff_exp_32_pre_bytes"]) > int(r["huff_bin_32_pre_bytes"]))

        huff_rows.append({
            "scope": scope,
            "n_blocks": n,
            "huff_d1_d2_min_1b_bytes": d1d2_min,
            "bin_4096_pre_bytes": b4096_pre,
            "exp_4096_pre_bytes": e4096_pre,
            "delta_4096_pre_bytes": b4096_pre - e4096_pre,
            "bin_4096_post_bytes": b4096_post,
            "exp_4096_post_bytes": e4096_post,
            "delta_4096_post_bytes": b4096_post - e4096_post,
            "bin_32_pre_bytes": b32_pre,
            "exp_32_pre_bytes": e32_pre,
            "delta_32_pre_bytes": b32_pre - e32_pre,
            "delta_32_pre_pct": 100.0 * (b32_pre - e32_pre) / b32_pre,
            "bin_32_post_bytes": b32_post,
            "exp_32_post_bytes": e32_post,
            "delta_32_post_bytes": b32_post - e32_post,
            "delta_32_post_pct": 100.0 * (b32_post - e32_post) / b32_post,
            "did_pre_bytes": (b32_pre - e32_pre) - (b4096_pre - e4096_pre),
            "did_post_bytes": (b32_post - e32_post) - (b4096_post - e4096_post),
            "unmatched_d1d2_vs_exp32_post_bytes": d1d2_min - e32_post,
            "unmatched_d1d2_vs_exp32_post_pct": 100.0 * (d1d2_min - e32_post) / d1d2_min,
            "unmatched_bin4096_vs_exp32_post_bytes": b4096_post - e32_post,
            "unmatched_bin4096_vs_exp32_post_pct": 100.0 * (b4096_post - e32_post) / b4096_post,
            "granularity_only_bin4096_vs_bin32_post_bytes": b4096_post - b32_post,
            "granularity_only_d1d2_vs_bin32_post_bytes": d1d2_min - b32_post,
            "optional_32_post_gain_bytes": b32_post - opt32_post,
            "optional_32_post_gain_pct": 100.0 * (b32_post - opt32_post) / b32_post,
            "fb_bin32_blocks": fb_bin32_cnt,
            "fb_exp32_blocks": fb_exp32_cnt,
            "exp32_wins_pre_blocks": exp32_wins_pre,
            "exp32_loses_pre_blocks": exp32_loses_pre,
            "exp32_wins_post_blocks": exp32_wins_post,
            "exp32_loses_post_blocks": exp32_loses_post,
            # Equal-width matched-history (t>=384, W=92) controls vs bin_32
            "eq_gait_38_129_pre_delta_vs_bin32": b32_pre - eq_gait_pre,
            "eq_gait_38_129_post_delta_vs_bin32": b32_post - eq_gait_post,
            "eq_mid_130_221_pre_delta_vs_bin32": b32_pre - eq_mid_pre,
            "eq_mid_130_221_post_delta_vs_bin32": b32_post - eq_mid_post,
            "eq_far_256_347_pre_delta_vs_bin32": b32_pre - eq_far_pre,
            "eq_far_256_347_post_delta_vs_bin32": b32_post - eq_far_post,
        })
    write_csv(RESULTS_DIR / "r20_huffman_controls_summary.csv", huff_rows)

    # ------------------------------------------------------------------
    # 4. Secondary 3: Zstd-3 Shadowing Analysis
    # ------------------------------------------------------------------
    zstd_rows = []
    for variant, a_col, b_col in (
        ("width_proxy_f1_s1", "f1_s1_a_bytes", "f1_s1_b_bytes"),
        ("rice_ca2_f1_s1", "f1_s1_ca2_a_bytes", "f1_s1_ca2_b_bytes"),
    ):
        for scope in SCOPES:
            sub = filter_scope(t4096_rows, scope)
            n = len(sub)
            base_a = sum(int(r[a_col]) for r in sub)
            base_b = sum(int(r[b_col]) for r in sub)
            base_gain = base_a - base_b

            raw_ct_tot = sum(int(r["raw_zstd3_ct_bytes"]) for r in sub)
            d1_ct_tot = sum(int(r["d1_zstd3_ct_bytes"]) for r in sub)
            raw_tc_tot = sum(int(r["raw_zstd3_tc_bytes"]) for r in sub)
            d1_tc_tot = sum(int(r["d1_zstd3_tc_bytes"]) for r in sub)

            # Menu addition with 1B outer selector (symmetric with R18 F1_S1)
            rem_ct_1b = 0
            a_plus_ct_1b = 0
            z_beats_a_ct = 0
            z_beats_b_ct = 0
            rem_ct_19b = 0
            rem_all4_1b = 0
            a_plus_all4_1b = 0
            for r in sub:
                a_i = int(r[a_col])
                b_i = int(r[b_col])
                z_ct = 1 + min(int(r["raw_zstd3_ct_bytes"]), int(r["d1_zstd3_ct_bytes"]))
                z_ct_19 = 19 + min(int(r["raw_zstd3_ct_bytes"]), int(r["d1_zstd3_ct_bytes"]))
                z_all4 = 1 + min(
                    int(r["raw_zstd3_ct_bytes"]), int(r["d1_zstd3_ct_bytes"]),
                    int(r["raw_zstd3_tc_bytes"]), int(r["d1_zstd3_tc_bytes"]),
                )
                a_z = min(a_i, z_ct)
                b_z = min(b_i, z_ct)
                a_plus_ct_1b += a_z
                rem_ct_1b += (a_z - b_z)
                if z_ct < a_i:
                    z_beats_a_ct += 1
                if z_ct < b_i:
                    z_beats_b_ct += 1
                rem_ct_19b += (min(a_i, z_ct_19) - min(b_i, z_ct_19))
                a_plus_all4_1b += min(a_i, z_all4)
                rem_all4_1b += (min(a_i, z_all4) - min(b_i, z_all4))

            shadowed_ct_1b = base_gain - rem_ct_1b
            shadowed_ct_pct = (100.0 * shadowed_ct_1b / base_gain) if base_gain > 0 else 0.0
            shadowed_all4_1b = base_gain - rem_all4_1b
            shadowed_all4_pct = (100.0 * shadowed_all4_1b / base_gain) if base_gain > 0 else 0.0

            zstd_rows.append({
                "variant": variant,
                "scope": scope,
                "n_blocks": n,
                "base_a_payload_bytes": base_a,
                "base_b_payload_bytes": base_b,
                "base_gain_bytes": base_gain,
                "raw_zstd3_ct_total_bytes": raw_ct_tot,
                "d1_zstd3_ct_total_bytes": d1_ct_tot,
                "raw_zstd3_tc_total_bytes": raw_tc_tot,
                "d1_zstd3_tc_total_bytes": d1_tc_tot,
                "zstd3_ct_beats_a_blocks": z_beats_a_ct,
                "zstd3_ct_beats_b_blocks": z_beats_b_ct,
                "a_plus_zstd3_ct_1b_payload_bytes": a_plus_ct_1b,
                "rem_gain_after_zstd3_ct_1b_bytes": rem_ct_1b,
                "rem_gain_after_zstd3_ct_1b_pct": 100.0 * rem_ct_1b / a_plus_ct_1b,
                "shadowed_by_zstd3_ct_1b_bytes": shadowed_ct_1b,
                "shadowed_by_zstd3_ct_1b_pct_of_gain": shadowed_ct_pct,
                "rem_gain_after_zstd3_ct_19b_bytes": rem_ct_19b,
                "rem_gain_after_zstd3_all4_1b_bytes": rem_all4_1b,
                "shadowed_by_zstd3_all4_1b_bytes": shadowed_all4_1b,
                "shadowed_by_zstd3_all4_1b_pct_of_gain": shadowed_all4_pct,
            })
    write_csv(RESULTS_DIR / "r20_zstd3_shadowing_summary.csv", zstd_rows)

    # ------------------------------------------------------------------
    # 5. Secondary 4: 2x2 Encapsulation Sensitivity (T=4096 vs T=512)
    # ------------------------------------------------------------------
    enc_rows = []
    datasets_T = [(4096, t4096_rows)]
    if has_t512:
        datasets_T.append((512, t512_rows))

    for sub_T, rows_T in datasets_T:
        for scope in SCOPES:
            sub = filter_scope(rows_T, scope)
            for cell in ("F0_S0", "F1_S0", "F0_S1", "F1_S1"):
                res = eval_encapsulation_cell(sub, cell, use_ca2=False)
                # Verify real-written files where present
                is_real_file = False
                if cell == "F1_S1" and sub_T == 4096:
                    fa_name = f"gait_{'all' if scope=='ALL' else scope}_T4096_f1_s1_strategy_a.r18c"
                    fb_name = f"gait_{'all' if scope=='ALL' else scope}_T4096_f1_s1_strategy_b.r18c"
                    assert int(t4096_manifest[fa_name]["file_bytes"]) == res["file_a_bytes"]
                    assert int(t4096_manifest[fb_name]["file_bytes"]) == res["file_b_bytes"]
                    is_real_file = True
                elif cell == "F1_S1" and sub_T == 512 and scope == "ALL" and t512_manifest:
                    assert int(t512_manifest["gait_all_T512_f1_s1_strategy_a.r18c"]["file_bytes"]) == res["file_a_bytes"]
                    assert int(t512_manifest["gait_all_T512_f1_s1_strategy_b.r18c"]["file_bytes"]) == res["file_b_bytes"]
                    assert int(t512_manifest["gait_all_T512_f1_flac_l8.r17c"]["file_bytes"]) == res["file_flac_standalone_bytes"]
                    is_real_file = True

                enc_rows.append({
                    "sub_T": sub_T,
                    "scope": scope,
                    "accounting_mode": "real_written_r18c_verified" if is_real_file else "real_encoded_exact_header_accounting",
                    **res,
                })
    write_csv(RESULTS_DIR / "r20_encapsulation_2x2_summary.csv", enc_rows)

    # ------------------------------------------------------------------
    # 6. Counterexamples & Overall Summary JSON
    # ------------------------------------------------------------------
    subj_sorted_f1 = sorted(per_subject_rows, key=lambda r: (-r["f1_s1_gain_pct"], -r["f1_s1_gain_bytes"], r["subject_id"]))
    subj_ge_1pct_f1 = [r for r in subj_sorted_f1 if r["f1_s1_gain_pct"] >= 1.0]
    subj_sorted_ca2 = sorted(per_subject_rows, key=lambda r: (-r["f1_s1_ca2_gain_pct"], -r["f1_s1_ca2_gain_bytes"], r["subject_id"]))
    subj_ge_1pct_ca2 = [r for r in subj_sorted_ca2 if r["f1_s1_ca2_gain_pct"] >= 1.0]

    blk_sorted_f1 = sorted(t4096_rows, key=lambda r: (-int(r["f1_s1_gain_bytes"]), int(r["block_global_idx"])))
    top10_blocks_f1 = [
        {
            "block_global_idx": int(r["block_global_idx"]),
            "source": r["source"],
            "subject_id": r["subject_id"],
            "subject_block_idx": int(r["subject_block_idx"]),
            "f1_s1_a_bytes": int(r["f1_s1_a_bytes"]),
            "f1_s1_b_bytes": int(r["f1_s1_b_bytes"]),
            "f1_s1_gain_bytes": int(r["f1_s1_gain_bytes"]),
            "f1_s1_gain_pct": 100.0 * int(r["f1_s1_gain_bytes"]) / int(r["f1_s1_a_bytes"]),
            "f1_s1_a_winner": r["f1_s1_a_winner"],
            "f1_s1_b_winner": r["f1_s1_b_winner"],
            "n_seg_long_r02": int(r["n_seg_long_r02"]),
            "top_long_lag_r02": int(r["top_long_lag_r02"]),
        }
        for r in blk_sorted_f1[:15]
    ]

    # Top long lags across all T=4096 blocks
    lag_counter = Counter(int(r["top_long_lag_r02"]) for r in t4096_rows if int(r["top_long_lag_r02"]) > 1)
    a_win_dist = Counter(r["f1_s1_a_winner"] for r in t4096_rows)
    b_win_dist = Counter(r["f1_s1_b_winner"] for r in t4096_rows)
    ca2_a_win_dist = Counter(r["f1_s1_ca2_a_winner"] for r in t4096_rows)
    ca2_b_win_dist = Counter(r["f1_s1_ca2_b_winner"] for r in t4096_rows)

    summary = {
        "round": "R20",
        "bootstrap_reps": BOOT_REPS,
        "bootstrap_seed": BOOT_SEED,
        "primary_and_ca2": primary_rows,
        "huffman_controls": huff_rows,
        "zstd3_shadowing": zstd_rows,
        "encapsulation_2x2": enc_rows,
        "winner_distributions_t4096_f1_s1": {
            "width_proxy_a": dict(a_win_dist),
            "width_proxy_b": dict(b_win_dist),
            "ca2_a": dict(ca2_a_win_dist),
            "ca2_b": dict(ca2_b_win_dist),
        },
        "top_long_lags_by_block_mode": lag_counter.most_common(15),
        "counterexamples": {
            "subjects_ge_1pct_width_proxy_f1_s1": subj_ge_1pct_f1,
            "subjects_ge_1pct_ca2_f1_s1": subj_ge_1pct_ca2,
            "top10_subjects_width_proxy_f1_s1": subj_sorted_f1[:10],
            "top10_subjects_ca2_f1_s1": subj_sorted_ca2[:10],
            "top15_blocks_width_proxy_f1_s1": top10_blocks_f1,
        },
    }
    (RESULTS_DIR / "r20_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print clean digest
    p_all = next(r for r in primary_rows if r["variant"] == "width_proxy_r15" and r["scope"] == "ALL")
    c_all = next(r for r in primary_rows if r["variant"] == "rice_ca2_both_sides" and r["scope"] == "ALL")
    print(f"[PRIMARY ALL F1_S1] A={p_all['file_a_bytes']:,} B, B={p_all['file_b_bytes']:,} B, Gain={p_all['gain_bytes']:,} B "
          f"({p_all['gain_pct_file']:.4f}%, 95% CI [{p_all['boot_file_ci95_lo']:.4f}%, {p_all['boot_file_ci95_hi']:.4f}%]), "
          f"wins={p_all['winning_units']}/{p_all['n_units']} blocks ({p_all['winning_subjects']}/{p_all['n_subjects']} subj)", flush=True)
    print(f"[CA2 ALL F1_S1]     A={c_all['file_a_bytes']:,} B, B={c_all['file_b_bytes']:,} B, Gain={c_all['gain_bytes']:,} B "
          f"({c_all['gain_pct_file']:.4f}%, 95% CI [{c_all['boot_file_ci95_lo']:.4f}%, {c_all['boot_file_ci95_hi']:.4f}%]), "
          f"wins={c_all['winning_units']}/{c_all['n_units']} blocks ({c_all['winning_subjects']}/{c_all['n_subjects']} subj)", flush=True)
    print(f"[COUNTEREXAMPLES] Subjects >= 1.0%: width_proxy={len(subj_ge_1pct_f1)}, CA2={len(subj_ge_1pct_ca2)}", flush=True)
    print("[DONE] Wrote all summary CSVs and results/r20_summary.json", flush=True)


if __name__ == "__main__":
    main()

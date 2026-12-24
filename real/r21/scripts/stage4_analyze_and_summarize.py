"""
R21 Stage 4: Record-Clustered 20,000-Bootstrap Analysis, Per-Record & Outlier Diagnostics,
Huffman Interval-Refinement (>90%) Decomposition, CA2 Menu Comparison, and SHA-256 Inventory.

Strictly writes ONLY inside real/r21/ (relative paths).
Purely storage-byte & codec analysis; ZERO medical/clinical analysis.

Usage (from repo root <repo_root>):
  python real/r21/scripts/stage4_analyze_and_summarize.py
"""

import csv
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R21_DIR = SCRIPT_DIR.parent
DATA_DIR = R21_DIR / "data"
FILES_DIR = R21_DIR / "files"
RESULTS_DIR = R21_DIR / "results"
LOGS_DIR = R21_DIR / "logs"

BOOT_REPS = 20000
BOOT_SEED = 20261224
EXCLUDED_ALL = {"100", "101", "102", "200", "202", "203", "205"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            c = f.read(1 << 20)
            if not c:
                break
            h.update(c)
    return h.hexdigest()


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
    return container_const_hdr_bytes(cell) + 8 * (n_units + 1)


def record_cluster_bootstrap_pct(
    rec_a: np.ndarray,
    rec_b: np.ndarray,
    rec_n_units: np.ndarray,
    const_hdr_bytes: int,
    seed: int = BOOT_SEED,
    reps: int = BOOT_REPS,
):
    """
    Record-clustered bootstrap (resample records with replacement, B=20,000).
    Reports BOTH two-sided 95% CI [p2.5, p97.5] AND one-sided 95% upper bound p95.0.
    """
    n = len(rec_a)
    assert n == len(rec_b) == len(rec_n_units) and n > 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n))

    a_draw = rec_a[idx].sum(axis=1)
    b_draw = rec_b[idx].sum(axis=1)
    u_draw = rec_n_units[idx].sum(axis=1)
    ovh_draw = const_hdr_bytes + 8.0 * (u_draw + 1.0)

    pct_pay = 100.0 * (a_draw - b_draw) / a_draw
    pay_p25, pay_p50, pay_p95, pay_p975 = np.percentile(pct_pay, [2.5, 50.0, 95.0, 97.5]).tolist()

    pct_full = 100.0 * (a_draw - b_draw) / (ovh_draw + a_draw)
    full_p25, full_p50, full_p95, full_p975 = np.percentile(pct_full, [2.5, 50.0, 95.0, 97.5]).tolist()

    sum_a = float(rec_a.sum())
    sum_b = float(rec_b.sum())
    orig_ovh = const_hdr_bytes + 8 * (int(rec_n_units.sum()) + 1)
    pt_pay = 100.0 * (sum_a - sum_b) / sum_a
    pt_full = 100.0 * (sum_a - sum_b) / (orig_ovh + sum_a)

    return {
        "n_records": int(n),
        "bootstrap_reps": int(reps),
        "bootstrap_seed": int(seed),
        "payload_a_bytes": int(rec_a.sum()),
        "payload_b_bytes": int(rec_b.sum()),
        "gain_bytes": int(rec_a.sum() - rec_b.sum()),
        "payload_gain_pct": float(pt_pay),
        "payload_ci95_lo_p2_5": float(pay_p25),
        "payload_median_p50": float(pay_p50),
        "payload_upper95_onesided_p95": float(pay_p95),
        "payload_ci95_hi_p97_5": float(pay_p975),
        "full_file_a_bytes": int(orig_ovh + rec_a.sum()),
        "full_file_b_bytes": int(orig_ovh + rec_b.sum()),
        "full_file_gain_pct": float(pt_full),
        "full_file_ci95_lo_p2_5": float(full_p25),
        "full_file_median_p50": float(full_p50),
        "full_file_upper95_onesided_p95": float(full_p95),
        "full_file_ci95_hi_p97_5": float(full_p975),
        "prob_boot_full_lt_1pct": float(np.mean(pct_full < 1.0)),
    }


def eval_encapsulation_cell(rows: list, cell: str, ca2_map=None):
    """Exact per-block A, B, standalone FLAC, and record-clustered bootstrap for a 2x2 cell."""
    flac_shared = cell.startswith("F1")
    sli2_compact = cell.endswith("S1")
    sli2_delta = -17 if sli2_compact else 0

    tot_a = 0
    tot_b = 0
    tot_flac_standalone = 0
    tot_raw = 0
    wins = 0
    flac_in_a = 0
    flac_in_b = 0
    a_win_dist = Counter()
    b_win_dist = Counter()
    by_rec_a = defaultdict(int)
    by_rec_b = defaultdict(int)
    by_rec_u = defaultdict(int)
    by_rec_wins = defaultdict(int)

    for r in rows:
        gidx = int(r["block_global_idx"])
        rec = r["record"]
        hb = int(r["huff_bin_32_post_bytes"]) + sli2_delta
        he = int(r["huff_exp_32_post_bytes"]) + sli2_delta
        if ca2_map is not None:
            cr = ca2_map[gidx]
            rb = int(cr["rice_bin_32_ca2_post_bytes"]) + sli2_delta
            re_ = int(cr["rice_exp_32_ca2_post_bytes"]) + sli2_delta
            rb_lbl, re_lbl = "rice_bin_32_ca2", "rice_exp_32_ca2"
        else:
            rb = int(r["rice_bin_32_post_bytes"]) + sli2_delta
            re_ = int(r["rice_exp_32_post_bytes"]) + sli2_delta
            rb_lbl, re_lbl = "rice_bin_32", "rice_exp_32"

        fl = int(r["flac_frame_bytes"]) if flac_shared else int(r["flac_86_bytes"])

        a_inner, a_win = fl, "flac_l8"
        if rb < a_inner:
            a_inner, a_win = rb, rb_lbl
        if hb < a_inner:
            a_inner, a_win = hb, "huff_bin_32"

        b_inner, b_win = a_inner, a_win
        if re_ < b_inner:
            b_inner, b_win = re_, re_lbl
        if he < b_inner:
            b_inner, b_win = he, "huff_exp_32"

        a_u = 1 + a_inner
        b_u = 1 + b_inner
        tot_a += a_u
        tot_b += b_u
        tot_flac_standalone += fl
        tot_raw += int(r["raw_bytes"])
        a_win_dist[a_win] += 1
        b_win_dist[b_win] += 1
        if b_u < a_u:
            wins += 1
            by_rec_wins[rec] += 1
        if a_win == "flac_l8":
            flac_in_a += 1
        if b_win == "flac_l8":
            flac_in_b += 1
        by_rec_a[rec] += a_u
        by_rec_b[rec] += b_u
        by_rec_u[rec] += 1

    n_units = len(rows)
    ovh = container_overhead_bytes(cell, n_units)
    flac_ovh_r17 = container_overhead_bytes("FLAC_F1" if flac_shared else "FLAC_F0", n_units)
    flac_file_r18 = ovh + tot_flac_standalone + n_units

    recs = sorted(by_rec_a.keys())
    arr_a = np.array([by_rec_a[s] for s in recs], dtype=np.float64)
    arr_b = np.array([by_rec_b[s] for s in recs], dtype=np.float64)
    arr_u = np.array([by_rec_u[s] for s in recs], dtype=np.int64)
    boot = record_cluster_bootstrap_pct(
        arr_a, arr_b, arr_u, const_hdr_bytes=container_const_hdr_bytes(cell), seed=BOOT_SEED, reps=BOOT_REPS
    )

    file_a = ovh + tot_a
    file_b = ovh + tot_b
    file_flac_standalone = flac_ovh_r17 + tot_flac_standalone

    return {
        "cell": cell,
        "n_blocks": n_units,
        "n_records": len(recs),
        "raw_bytes": tot_raw,
        "container_overhead_bytes": ovh,
        "payload_a_bytes": tot_a,
        "payload_b_bytes": tot_b,
        "file_a_bytes": file_a,
        "file_b_bytes": file_b,
        "file_flac_r17_standalone_bytes": file_flac_standalone,
        "file_flac_r18_1b_tag_bytes": flac_file_r18,
        "gain_bytes": tot_a - tot_b,
        "gain_pct_payload": 100.0 * (tot_a - tot_b) / tot_a,
        "gain_pct_file": 100.0 * (file_a - file_b) / file_a,
        "gain_pct_raw": 100.0 * (tot_a - tot_b) / tot_raw,
        "boot_file_ci95_lo": boot["full_file_ci95_lo_p2_5"],
        "boot_file_median": boot["full_file_median_p50"],
        "boot_file_upper95_onesided": boot["full_file_upper95_onesided_p95"],
        "boot_file_ci95_hi": boot["full_file_ci95_hi_p97_5"],
        "boot_payload_ci95_lo": boot["payload_ci95_lo_p2_5"],
        "boot_payload_upper95_onesided": boot["payload_upper95_onesided_p95"],
        "boot_payload_ci95_hi": boot["payload_ci95_hi_p97_5"],
        "prob_boot_full_lt_1pct": boot["prob_boot_full_lt_1pct"],
        "winning_blocks": wins,
        "winning_blocks_pct": 100.0 * wins / n_units,
        "winning_records": sum(1 for s in recs if by_rec_wins[s] > 0),
        "flac_share_in_a_pct": 100.0 * flac_in_a / n_units,
        "flac_share_in_b_pct": 100.0 * flac_in_b / n_units,
        "a_net_over_r17_flac_bytes": file_flac_standalone - file_a,
        "b_net_over_r17_flac_bytes": file_flac_standalone - file_b,
        "a_net_over_r17_flac_pct": 100.0 * (file_flac_standalone - file_a) / file_flac_standalone,
        "b_net_over_r17_flac_pct": 100.0 * (file_flac_standalone - file_b) / file_flac_standalone,
        "a_winner_dist": dict(a_win_dist),
        "b_winner_dist": dict(b_win_dist),
    }


def analyze_huffman_granularity(rows: list):
    """
    Secondary Test 1: Shared Huffman with fallback:
      4096 whole-block 2-order vs 32-row 2-order vs 32-row expanded replacement.
    Numerator = Bytes(bin_4096_post) - Bytes(bin_32_post)
    Denominator = Bytes(bin_4096_post) - Bytes(exp_32_post)
    Share = 100 * Num / Den (%) ONLY when Den > 0; Den <= 0 is NOT counted.
    """
    b4096_post = sum(int(r["huff_bin_4096_post_bytes"]) for r in rows)
    b32_post = sum(int(r["huff_bin_32_post_bytes"]) for r in rows)
    e32_post = sum(int(r["huff_exp_32_post_bytes"]) for r in rows)
    e4096_post = sum(int(r["huff_exp_4096_post_bytes"]) for r in rows)
    d1d2_min_1b = sum(int(r["huff_d1_d2_min_1b_bytes"]) for r in rows)

    b4096_pre = sum(int(r["huff_bin_4096_pre_bytes"]) for r in rows)
    b32_pre = sum(int(r["huff_bin_32_pre_bytes"]) for r in rows)
    e32_pre = sum(int(r["huff_exp_32_pre_bytes"]) for r in rows)
    e4096_pre = sum(int(r["huff_exp_4096_pre_bytes"]) for r in rows)

    num_agg = b4096_post - b32_post
    den_agg = b4096_post - e32_post
    rem_exp_agg = b32_post - e32_post
    share_agg = (100.0 * num_agg / den_agg) if den_agg > 0 else None

    # Exact block-level check of bin_4096_post vs d1d2_min_1b
    bin4096_eq_d1d2 = sum(1 for r in rows if int(r["huff_bin_4096_post_bytes"]) == int(r["huff_d1_d2_min_1b_bytes"]))

    # Per-record decomposition
    by_rec = defaultdict(list)
    for r in rows:
        by_rec[r["record"]].append(r)

    recs = sorted(by_rec.keys())
    per_rec_huff = []
    rec_nums = []
    rec_dens = []

    for rec in recs:
        sr = by_rec[rec]
        rb4096 = sum(int(r["huff_bin_4096_post_bytes"]) for r in sr)
        rb32 = sum(int(r["huff_bin_32_post_bytes"]) for r in sr)
        re32 = sum(int(r["huff_exp_32_post_bytes"]) for r in sr)
        re4096 = sum(int(r["huff_exp_4096_post_bytes"]) for r in sr)
        rnum = rb4096 - rb32
        rden = rb4096 - re32
        rrem = rb32 - re32
        rshare = (100.0 * rnum / rden) if rden > 0 else None
        rec_nums.append(rnum)
        rec_dens.append(rden)
        per_rec_huff.append({
            "record": rec,
            "n_blocks": len(sr),
            "huff_bin_4096_post_bytes": rb4096,
            "huff_bin_32_post_bytes": rb32,
            "huff_exp_32_post_bytes": re32,
            "huff_exp_4096_post_bytes": re4096,
            "num_granularity_4096_to_32_bytes": rnum,
            "den_total_4096_to_exp32_bytes": rden,
            "rem_exp_at_32_bytes": rrem,
            "den_positive": int(rden > 0),
            "granularity_share_pct": round(rshare, 4) if rshare is not None else "",
            "gt_90pct_flag": (1 if (rshare is not None and rshare > 90.0) else (0 if rshare is not None else "")),
            "fb_bin32_blocks": sum(1 for r in sr if int(r["fb_huff_bin_32"]) != 0),
            "fb_exp32_blocks": sum(1 for r in sr if int(r["fb_huff_exp_32"]) != 0),
            "exp32_beats_bin32_blocks": sum(1 for r in sr if int(r["huff_exp_32_post_bytes"]) < int(r["huff_bin_32_post_bytes"])),
            "exp32_loses_bin32_blocks": sum(1 for r in sr if int(r["huff_exp_32_post_bytes"]) > int(r["huff_bin_32_post_bytes"])),
        })

    # Record-clustered bootstrap for aggregate granularity share (exclude draws with den <= 0)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(recs), size=(BOOT_REPS, len(recs)))
    arr_num = np.array(rec_nums, dtype=np.float64)
    arr_den = np.array(rec_dens, dtype=np.float64)
    num_draw = arr_num[idx].sum(axis=1)
    den_draw = arr_den[idx].sum(axis=1)
    valid_draws = den_draw > 0
    n_valid_draws = int(valid_draws.sum())
    if n_valid_draws > 0:
        sh_draw = 100.0 * num_draw[valid_draws] / den_draw[valid_draws]
        sh_lo, sh_med, sh_hi = np.percentile(sh_draw, [2.5, 50.0, 97.5]).tolist()
        prob_gt90 = float(np.mean(sh_draw > 90.0))
    else:
        sh_lo = sh_med = sh_hi = prob_gt90 = None

    valid_rec_shares = [float(r["granularity_share_pct"]) for r in per_rec_huff if r["den_positive"] == 1]
    nonpos_recs = [r["record"] for r in per_rec_huff if r["den_positive"] == 0]

    summary = {
        "n_blocks": len(rows),
        "n_records": len(recs),
        "huff_d1_d2_min_1b_bytes": d1d2_min_1b,
        "bin_4096_eq_d1d2_blocks": f"{bin4096_eq_d1d2}/{len(rows)}",
        "huff_bin_4096_post_bytes": b4096_post,
        "huff_bin_32_post_bytes": b32_post,
        "huff_exp_32_post_bytes": e32_post,
        "huff_exp_4096_post_bytes": e4096_post,
        "num_granularity_4096_to_32_bytes": num_agg,
        "den_total_4096_to_exp32_bytes": den_agg,
        "rem_exp_at_32_bytes": rem_exp_agg,
        "num_pct_of_bin4096": 100.0 * num_agg / b4096_post,
        "den_pct_of_bin4096": 100.0 * den_agg / b4096_post,
        "rem_exp_pct_of_bin32": 100.0 * rem_exp_agg / b32_post,
        "granularity_share_pct": share_agg,
        "explains_gt_90pct": bool(share_agg is not None and share_agg > 90.0),
        "boot_valid_draws": n_valid_draws,
        "boot_share_ci95_lo": sh_lo,
        "boot_share_median": sh_med,
        "boot_share_ci95_hi": sh_hi,
        "boot_prob_gt_90pct": prob_gt90,
        "per_record_valid_den_pos_count": len(valid_rec_shares),
        "per_record_excluded_den_nonpos_count": len(nonpos_recs),
        "per_record_excluded_records": nonpos_recs,
        "per_record_gt_90pct_count": sum(1 for v in valid_rec_shares if v > 90.0),
        "per_record_ge_100pct_count": sum(1 for v in valid_rec_shares if v >= 100.0),
        "per_record_share_median": float(np.median(valid_rec_shares)) if valid_rec_shares else None,
        "per_record_share_min": float(np.min(valid_rec_shares)) if valid_rec_shares else None,
        "per_record_share_max": float(np.max(valid_rec_shares)) if valid_rec_shares else None,
        "pre_fb_diagnostics": {
            "huff_bin_4096_pre_bytes": b4096_pre,
            "huff_bin_32_pre_bytes": b32_pre,
            "huff_exp_32_pre_bytes": e32_pre,
            "huff_exp_4096_pre_bytes": e4096_pre,
            "num_pre_bytes": b4096_pre - b32_pre,
            "den_pre_bytes": b4096_pre - e32_pre,
            "rem_exp_32_pre_bytes": b32_pre - e32_pre,
            "share_pre_pct": (100.0 * (b4096_pre - b32_pre) / (b4096_pre - e32_pre)) if (b4096_pre - e32_pre) > 0 else None,
            "did_pre_bytes": (b32_pre - e32_pre) - (b4096_pre - e4096_pre),
            "did_post_bytes": (b32_post - e32_post) - (b4096_post - e4096_post),
        },
        "block_level_post_fb": {
            "fb_bin32_blocks": sum(1 for r in rows if int(r["fb_huff_bin_32"]) != 0),
            "fb_exp32_blocks": sum(1 for r in rows if int(r["fb_huff_exp_32"]) != 0),
            "exp32_beats_bin32_blocks": sum(1 for r in rows if int(r["huff_exp_32_post_bytes"]) < int(r["huff_bin_32_post_bytes"])),
            "exp32_ties_bin32_blocks": sum(1 for r in rows if int(r["huff_exp_32_post_bytes"]) == int(r["huff_bin_32_post_bytes"])),
            "exp32_loses_bin32_blocks": sum(1 for r in rows if int(r["huff_exp_32_post_bytes"]) > int(r["huff_bin_32_post_bytes"])),
        },
    }
    return summary, per_rec_huff


def main():
    print("=== R21 Stage 4: Statistical Analysis, Outliers & SHA-256 Inventory ===", flush=True)

    audit = json.loads((DATA_DIR / "data_audit.json").read_text(encoding="utf-8"))
    prim_rows = load_csv(RESULTS_DIR / "r21_primary_per_block.csv")
    prim_manifest = {r["filename"]: r for r in load_csv(RESULTS_DIR / "r21_primary_files_manifest.csv")}

    recs_present = sorted({r["record"] for r in prim_rows})
    assert len(set(recs_present) & EXCLUDED_ALL) == 0, "Excluded record present in primary CSV!"
    n_recs = len(recs_present)
    prefix = f"mit{n_recs}_T4096"

    ca2_csv = RESULTS_DIR / "r21_ca2_per_block.csv"
    ca2_manifest_csv = RESULTS_DIR / "r21_ca2_files_manifest.csv"
    has_ca2 = ca2_csv.exists()
    ca2_rows = load_csv(ca2_csv) if has_ca2 else []
    ca2_map = {int(r["block_global_idx"]): r for r in ca2_rows} if has_ca2 else None
    ca2_manifest = {r["filename"]: r for r in load_csv(ca2_manifest_csv)} if ca2_manifest_csv.exists() else {}

    # 1. Primary (R15 Width-Proxy, R18 F1_S1) & 2x2 Encapsulation Cells
    enc_summary_rows = []
    for cell in ("F0_S0", "F1_S0", "F0_S1", "F1_S1"):
        res = eval_encapsulation_cell(prim_rows, cell, ca2_map=None)
        is_real = False
        if cell == "F1_S1":
            assert int(prim_manifest[f"{prefix}_f1_s1_strategy_a.r18c"]["file_bytes"]) == res["file_a_bytes"]
            assert int(prim_manifest[f"{prefix}_f1_s1_strategy_b.r18c"]["file_bytes"]) == res["file_b_bytes"]
            assert int(prim_manifest[f"{prefix}_f1_s1_flac_l8.r18c"]["file_bytes"]) == res["file_flac_r18_1b_tag_bytes"]
            assert int(prim_manifest[f"{prefix}_f1_flac_l8.r17c"]["file_bytes"]) == res["file_flac_r17_standalone_bytes"]
            is_real = True
        enc_summary_rows.append({
            "variant": "width_proxy_r15",
            "accounting_mode": "real_written_r18c_r17c_verified" if is_real else "real_encoded_exact_header_accounting",
            **{k: v for k, v in res.items() if not isinstance(v, dict)},
        })

    # CA2 F1_S1 & F0_S0 if complete
    ca2_f1_s1 = None
    if has_ca2:
        for cell in ("F0_S0", "F1_S1"):
            res = eval_encapsulation_cell(prim_rows, cell, ca2_map=ca2_map)
            is_real = False
            if cell == "F1_S1":
                ca2_f1_s1 = res
                if f"{prefix}_f1_s1_ca2_strategy_a.r18c" in ca2_manifest:
                    assert int(ca2_manifest[f"{prefix}_f1_s1_ca2_strategy_a.r18c"]["file_bytes"]) == res["file_a_bytes"]
                    assert int(ca2_manifest[f"{prefix}_f1_s1_ca2_strategy_b.r18c"]["file_bytes"]) == res["file_b_bytes"]
                    is_real = True
            enc_summary_rows.append({
                "variant": "rice_ca2_both_sides",
                "accounting_mode": "real_written_r18c_verified" if is_real else "real_encoded_exact_header_accounting",
                **{k: v for k, v in res.items() if not isinstance(v, dict)},
            })

    write_csv(RESULTS_DIR / "r21_primary_and_ca2_summary.csv", enc_summary_rows)

    prim_f1_s1 = eval_encapsulation_cell(prim_rows, "F1_S1", ca2_map=None)

    # 2. Secondary Test 1: Shared Huffman Granularity (>90%)
    huff_summary, per_rec_huff = analyze_huffman_granularity(prim_rows)
    huff_by_rec = {r["record"]: r for r in per_rec_huff}
    write_csv(RESULTS_DIR / "r21_huffman_per_record.csv", per_rec_huff)

    # 3. Per-Record Complete Table (ALL 41 records) & Outlier Analysis
    by_rec = defaultdict(list)
    for r in prim_rows:
        by_rec[r["record"]].append(r)

    per_rec_rows = []
    for rec in recs_present:
        srows = by_rec[rec]
        a_pay = sum(int(r["f1_s1_a_bytes"]) for r in srows)
        b_pay = sum(int(r["f1_s1_b_bytes"]) for r in srows)
        g_pay = a_pay - b_pay
        g_pct = 100.0 * g_pay / a_pay
        # Single-record standalone file overhead (for per-record file reference)
        ovh_rec = container_overhead_bytes("F1_S1", len(srows))
        g_file_pct = 100.0 * g_pay / (ovh_rec + a_pay)
        win_blks = sum(1 for r in srows if int(r["f1_s1_gain_bytes"]) > 0)
        flac_a = sum(1 for r in srows if r["f1_s1_a_winner"] == "flac_l8")
        flac_b = sum(1 for r in srows if r["f1_s1_b_winner"] == "flac_l8")
        h_r = huff_by_rec[rec]
        flac_f = sum(int(r["flac_frame_bytes"]) for r in srows)
        mean_long_pct = 100.0 * float(np.mean([int(r["n_seg_long_r02"]) / 128.0 for r in srows]))
        max_blk_gain = max(int(r["f1_s1_gain_bytes"]) for r in srows)

        row = {
            "record": rec,
            "n_blocks": len(srows),
            "f1_s1_a_payload_bytes": a_pay,
            "f1_s1_b_payload_bytes": b_pay,
            "f1_s1_gain_bytes": g_pay,
            "f1_s1_gain_pct_payload": round(g_pct, 5),
            "f1_s1_gain_pct_rec_file": round(g_file_pct, 5),
            "f1_s1_win_blocks": win_blks,
            "f1_s1_max_block_gain_bytes": max_blk_gain,
            "f1_s1_flac_a_blocks": flac_a,
            "f1_s1_flac_b_blocks": flac_b,
            "flac_frame_total_bytes": flac_f,
            "mean_long_seg_pct_r02": round(mean_long_pct, 2),
            "huff_bin_4096_post_bytes": h_r["huff_bin_4096_post_bytes"],
            "huff_bin_32_post_bytes": h_r["huff_bin_32_post_bytes"],
            "huff_exp_32_post_bytes": h_r["huff_exp_32_post_bytes"],
            "huff_num_4096_to_32_bytes": h_r["num_granularity_4096_to_32_bytes"],
            "huff_den_4096_to_exp32_bytes": h_r["den_total_4096_to_exp32_bytes"],
            "huff_granularity_share_pct": h_r["granularity_share_pct"],
        }

        if has_ca2:
            crows = [ca2_map[int(r["block_global_idx"])] for r in srows]
            ca2_a = sum(int(c["f1_s1_ca2_a_bytes"]) for c in crows)
            ca2_b = sum(int(c["f1_s1_ca2_b_bytes"]) for c in crows)
            ca2_g = ca2_a - ca2_b
            ca2_wins = sum(1 for c in crows if int(c["f1_s1_ca2_gain_bytes"]) > 0)
            row.update({
                "f1_s1_ca2_a_payload_bytes": ca2_a,
                "f1_s1_ca2_b_payload_bytes": ca2_b,
                "f1_s1_ca2_gain_bytes": ca2_g,
                "f1_s1_ca2_gain_pct_payload": round(100.0 * ca2_g / ca2_a, 5),
                "f1_s1_ca2_gain_pct_rec_file": round(100.0 * ca2_g / (ovh_rec + ca2_a), 5),
                "f1_s1_ca2_win_blocks": ca2_wins,
                "mean_long_seg_pct_ca2": round(100.0 * float(np.mean([int(c["n_seg_long_ca2"]) / 128.0 for c in crows])), 2),
            })

        per_rec_rows.append(row)

    # Outlier calculations (primary width-proxy F1_S1 gain_pct_payload)
    pct_arr = np.array([r["f1_s1_gain_pct_payload"] for r in per_rec_rows], dtype=np.float64)
    q1, med, q3 = np.percentile(pct_arr, [25.0, 50.0, 75.0]).tolist()
    iqr = q3 - q1
    tukey_15 = q3 + 1.5 * iqr
    tukey_30 = q3 + 3.0 * iqr
    for r in per_rec_rows:
        v = r["f1_s1_gain_pct_payload"]
        r["is_ge_1pct"] = int(v >= 1.0)
        r["is_tukey_1_5x_outlier"] = int(v > tukey_15 and v > 0.0)
        r["is_tukey_3_0x_extreme"] = int(v > tukey_30 and v > 0.0)

    write_csv(RESULTS_DIR / "r21_per_record_summary.csv", per_rec_rows)

    # Concentration & top records/blocks
    rec_sorted = sorted(per_rec_rows, key=lambda r: (-r["f1_s1_gain_pct_payload"], -r["f1_s1_gain_bytes"], r["record"]))
    rec_sorted_by_bytes = sorted(per_rec_rows, key=lambda r: (-r["f1_s1_gain_bytes"], r["record"]))
    tot_gain = prim_f1_s1["gain_bytes"]
    if tot_gain > 0:
        top1_rec_share = 100.0 * rec_sorted_by_bytes[0]["f1_s1_gain_bytes"] / tot_gain
        top3_rec_share = 100.0 * sum(r["f1_s1_gain_bytes"] for r in rec_sorted_by_bytes[:3]) / tot_gain
        top5_rec_share = 100.0 * sum(r["f1_s1_gain_bytes"] for r in rec_sorted_by_bytes[:5]) / tot_gain
        rec_hhi = float(sum((r["f1_s1_gain_bytes"] / tot_gain) ** 2 for r in per_rec_rows if r["f1_s1_gain_bytes"] > 0))
    else:
        top1_rec_share = top3_rec_share = top5_rec_share = rec_hhi = 0.0

    blk_sorted = sorted(prim_rows, key=lambda r: (-int(r["f1_s1_gain_bytes"]), int(r["block_global_idx"])))
    if tot_gain > 0:
        top1_blk_share = 100.0 * int(blk_sorted[0]["f1_s1_gain_bytes"]) / tot_gain
        top5_blk_share = 100.0 * sum(int(r["f1_s1_gain_bytes"]) for r in blk_sorted[:5]) / tot_gain
        top10_blk_share = 100.0 * sum(int(r["f1_s1_gain_bytes"]) for r in blk_sorted[:10]) / tot_gain
    else:
        top1_blk_share = top5_blk_share = top10_blk_share = 0.0

    top15_blocks = [
        {
            "block_global_idx": int(r["block_global_idx"]),
            "record": r["record"],
            "record_block_idx": int(r["record_block_idx"]),
            "start_sample": int(r["start_sample"]),
            "f1_s1_a_bytes": int(r["f1_s1_a_bytes"]),
            "f1_s1_b_bytes": int(r["f1_s1_b_bytes"]),
            "f1_s1_gain_bytes": int(r["f1_s1_gain_bytes"]),
            "f1_s1_gain_pct": round(100.0 * int(r["f1_s1_gain_bytes"]) / int(r["f1_s1_a_bytes"]), 4),
            "f1_s1_a_winner": r["f1_s1_a_winner"],
            "f1_s1_b_winner": r["f1_s1_b_winner"],
            "n_seg_long_r02": int(r["n_seg_long_r02"]),
            "top_long_lag_r02": int(r["top_long_lag_r02"]),
        }
        for r in blk_sorted[:15]
    ]

    # Pure Rice comparison (width-proxy vs CA2)
    pure_rice = {
        "width_proxy": {
            "rice_bin_32_pre_bytes": sum(int(r["rice_bin_32_pre_bytes"]) for r in prim_rows),
            "rice_exp_32_pre_bytes": sum(int(r["rice_exp_32_pre_bytes"]) for r in prim_rows),
            "rice_bin_32_post_bytes": sum(int(r["rice_bin_32_post_bytes"]) for r in prim_rows),
            "rice_exp_32_post_bytes": sum(int(r["rice_exp_32_post_bytes"]) for r in prim_rows),
            "rice_optional_gain_bytes": sum(
                max(0, int(r["rice_bin_32_post_bytes"]) - int(r["rice_exp_32_post_bytes"])) for r in prim_rows
            ),
        }
    }
    if has_ca2:
        pure_rice["ca2"] = {
            "rice_bin_32_ca2_pre_bytes": sum(int(r["rice_bin_32_ca2_pre_bytes"]) for r in ca2_rows),
            "rice_exp_32_ca2_pre_bytes": sum(int(r["rice_exp_32_ca2_pre_bytes"]) for r in ca2_rows),
            "rice_bin_32_ca2_post_bytes": sum(int(r["rice_bin_32_ca2_post_bytes"]) for r in ca2_rows),
            "rice_exp_32_ca2_post_bytes": sum(int(r["rice_exp_32_ca2_post_bytes"]) for r in ca2_rows),
            "rice_ca2_optional_gain_bytes": sum(
                max(0, int(r["rice_bin_32_ca2_post_bytes"]) - int(r["rice_exp_32_ca2_post_bytes"])) for r in ca2_rows
            ),
        }

    # Primary hypothesis verdict
    primary_supported_twosided = bool(
        prim_f1_s1["gain_pct_file"] < 1.0 and prim_f1_s1["boot_file_ci95_hi"] < 1.0
    )
    primary_supported_onesided = bool(
        prim_f1_s1["gain_pct_file"] < 1.0 and prim_f1_s1["boot_file_upper95_onesided"] < 1.0
    )

    ca2_verdict = None
    ca2_outliers = None
    if has_ca2 and ca2_f1_s1 is not None:
        ca2_verdict = {
            "point_lt_1pct": bool(ca2_f1_s1["gain_pct_file"] < 1.0),
            "boot_twosided_p97_5_lt_1pct": bool(ca2_f1_s1["boot_file_ci95_hi"] < 1.0),
            "boot_onesided_p95_lt_1pct": bool(ca2_f1_s1["boot_file_upper95_onesided"] < 1.0),
        }
        ca2_rec_sorted = sorted(
            per_rec_rows,
            key=lambda r: (-r["f1_s1_ca2_gain_pct_payload"], -r["f1_s1_ca2_gain_bytes"], r["record"]),
        )
        ca2_outliers = {
            "records_ge_1pct": [r for r in ca2_rec_sorted if r["f1_s1_ca2_gain_pct_payload"] >= 1.0],
            "top10_records": ca2_rec_sorted[:10],
        }

    summary = {
        "round": "R21",
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_records": n_recs,
        "n_blocks": len(prim_rows),
        "records_included": recs_present,
        "excluded_overlap_verified_zero": True,
        "data_audit_status": audit["summary"]["status"],
        "bootstrap_reps": BOOT_REPS,
        "bootstrap_seed": BOOT_SEED,
        "primary_hypothesis": {
            "criterion": "R15 width objective, R18 F1_S1 full-file A vs B saving < 1.0% AND 20,000 record-cluster bootstrap 95% upper bound < 1.0%",
            "f1_s1_metrics": prim_f1_s1,
            "supported_strict_twosided_p97_5": primary_supported_twosided,
            "supported_onesided_p95": primary_supported_onesided,
        },
        "outliers_primary_f1_s1": {
            "per_record_gain_pct_quantiles": {
                "min": float(pct_arr.min()),
                "q1": q1,
                "median": med,
                "q3": q3,
                "max": float(pct_arr.max()),
                "iqr": iqr,
                "tukey_1_5x_fence": tukey_15,
                "tukey_3_0x_fence": tukey_30,
            },
            "records_ge_1pct_count": sum(1 for r in per_rec_rows if r["is_ge_1pct"] == 1),
            "records_ge_1pct": [r for r in rec_sorted if r["is_ge_1pct"] == 1],
            "tukey_1_5x_outliers_count": sum(1 for r in per_rec_rows if r["is_tukey_1_5x_outlier"] == 1),
            "tukey_1_5x_outliers": [r for r in rec_sorted if r["is_tukey_1_5x_outlier"] == 1],
            "tukey_3_0x_extremes": [r for r in rec_sorted if r["is_tukey_3_0x_extreme"] == 1],
            "concentration": {
                "top1_record_share_pct": top1_rec_share,
                "top3_records_share_pct": top3_rec_share,
                "top5_records_share_pct": top5_rec_share,
                "record_hhi": rec_hhi,
                "top1_block_share_pct": top1_blk_share,
                "top5_blocks_share_pct": top5_blk_share,
                "top10_blocks_share_pct": top10_blk_share,
            },
            "top10_records": rec_sorted[:10],
            "top15_blocks": top15_blocks,
        },
        "secondary1_huffman_granularity": huff_summary,
        "secondary2_ca2_rice_replacement": {
            "completed": bool(has_ca2),
            "f1_s1_metrics": ca2_f1_s1,
            "verdict": ca2_verdict,
            "outliers": ca2_outliers,
        },
        "pure_rice_comparison": pure_rice,
        "encapsulation_2x2_table": enc_summary_rows,
    }

    summary_path = RESULTS_DIR / "r21_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Deliverables SHA-256 inventory (scripts, data, files, results, START.md)
    inv_rows = []
    for p in sorted(R21_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(R21_DIR).as_posix()
        if rel.startswith("results/ca2_checkpoints/") or "__pycache__" in rel or rel == "results/deliverables_sha256.csv":
            continue
        inv_rows.append({
            "rel_path": f"real/r21/{rel}",
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })
    write_csv(RESULTS_DIR / "deliverables_sha256.csv", inv_rows)

    # Print concise digest
    print(
        f"[PRIMARY F1_S1 FULL FILE] A={prim_f1_s1['file_a_bytes']:,} B, B={prim_f1_s1['file_b_bytes']:,} B, "
        f"Gain={prim_f1_s1['gain_bytes']:,} B ({prim_f1_s1['gain_pct_file']:.4f}%) | "
        f"20k boot 95% CI=[{prim_f1_s1['boot_file_ci95_lo']:.4f}%, {prim_f1_s1['boot_file_ci95_hi']:.4f}%], "
        f"one-sided p95={prim_f1_s1['boot_file_upper95_onesided']:.4f}% | "
        f"SUPPORTED(p97.5<1%)={primary_supported_twosided}",
        flush=True,
    )
    print(
        f"[SECONDARY 1 HUFFMAN] bin_4096={huff_summary['huff_bin_4096_post_bytes']:,}, "
        f"bin_32={huff_summary['huff_bin_32_post_bytes']:,}, exp_32={huff_summary['huff_exp_32_post_bytes']:,} | "
        f"Num={huff_summary['num_granularity_4096_to_32_bytes']:,}, Den={huff_summary['den_total_4096_to_exp32_bytes']:,}, "
        f"Share={huff_summary['granularity_share_pct']}% (valid recs={huff_summary['per_record_valid_den_pos_count']}/{n_recs}, "
        f"excluded Den<=0={huff_summary['per_record_excluded_den_nonpos_count']})",
        flush=True,
    )
    if has_ca2 and ca2_f1_s1 is not None:
        print(
            f"[SECONDARY 2 CA2 F1_S1] A={ca2_f1_s1['file_a_bytes']:,} B, B={ca2_f1_s1['file_b_bytes']:,} B, "
            f"Gain={ca2_f1_s1['gain_bytes']:,} B ({ca2_f1_s1['gain_pct_file']:.4f}%) | "
            f"20k boot 95% CI=[{ca2_f1_s1['boot_file_ci95_lo']:.4f}%, {ca2_f1_s1['boot_file_ci95_hi']:.4f}%], "
            f"one-sided p95={ca2_f1_s1['boot_file_upper95_onesided']:.4f}%",
            flush=True,
        )
    print(f"[DONE] Wrote {summary_path} and deliverables_sha256.csv ({len(inv_rows)} files)", flush=True)


if __name__ == "__main__":
    main()

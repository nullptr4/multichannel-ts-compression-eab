"""
R25 Stage 2: Full Statistical Analysis, 10-Interval LOO (Coarse Tie-Break),
Oracle-10 & Zero-Path Bound Verification, ECG-3 (21B) Sensitivity, and SHA-256 Manifest.

Strictly writes ONLY inside real/r25/ (relative paths, offline-package compatible).
Single-threaded local CPU only.

Usage (from repo or offline-package root):
  python -X utf8 real/r25/scripts/analyze_r25.py
"""

import csv
import hashlib
import json
import os
import platform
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
R25_DIR = SCRIPT_DIR.parent
REAL_DIR = R25_DIR.parent
ROOT_DIR = REAL_DIR.parent
RESULTS_DIR = R25_DIR / "results"
LOGS_DIR = R25_DIR / "logs"

ALL_SEGS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
BLOCK_T = 4096
BOOT_REPS = 20000
BOOT_SEED = 20261224

INT_COLS = {
    "block_global_idx", "unit_block_idx", "start_sample", "C", "T", "raw_bytes", "seg_len", "K",
    "huff_d1_bytes", "huff_d2_bytes", "same_path_bin_exp",
    "bin_n_long", "bin_old_side_bytes", "bin_old_side_mode", "bin_pack_cand_bytes", "bin_pack_cand_mode",
    "bin_new_pre_side_bytes", "bin_new_side_mode", "bin_used_packed", "bin_res_bytes",
    "bin_old_pre_total_bytes", "bin_old_post_total_bytes", "bin_old_post_side_bytes", "bin_old_fb_code",
    "bin_new_pre_total_bytes", "bin_new_post_total_bytes", "bin_new_post_side_bytes", "bin_new_fb_code",
    "exp_n_long", "exp_old_side_bytes", "exp_old_side_mode", "exp_pack_cand_bytes", "exp_pack_cand_mode",
    "exp_new_pre_side_bytes", "exp_new_side_mode", "exp_used_packed", "exp_res_bytes",
    "exp_old_pre_total_bytes", "exp_old_post_total_bytes", "exp_old_post_side_bytes", "exp_old_fb_code",
    "exp_new_pre_total_bytes", "exp_new_post_total_bytes", "exp_new_post_side_bytes", "exp_new_fb_code",
    "bit_exact_ok",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_r25_csv(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for c in INT_COLS:
                r[c] = int(r[c])
            assert r["bit_exact_ok"] == 1
            rows.append(r)
    return rows


def unit_bootstrap_ci(unit_base: np.ndarray, unit_alt: np.ndarray, n_reps: int = BOOT_REPS, seed: int = BOOT_SEED):
    """Clustered bootstrap over units for 100 * (sum(base) - sum(alt)) / sum(base)."""
    n = len(unit_base)
    if n < 2:
        val = 100.0 * float(unit_base.sum() - unit_alt.sum()) / float(unit_base.sum())
        return {"ci_lo_pct": val, "ci_med_pct": val, "ci_hi_pct": val}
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
    by_seg = defaultdict(list)
    units = []
    seen = set()
    for r in rows:
        by_seg[r["seg_len"]].append(r)
        if r["unit_id"] not in seen:
            seen.add(r["unit_id"])
            units.append(r["unit_id"])

    n_units = len(units)
    n_blocks = len(by_seg[ALL_SEGS[0]])
    for s in ALL_SEGS:
        assert len(by_seg[s]) == n_blocks

    out_rows = []
    for billing in ("post", "pre"):
        for version in ("old", "new"):
            col_b = f"bin_{version}_{billing}_total_bytes"
            col_e = f"exp_{version}_{billing}_total_bytes"
            col_b_old = f"bin_old_{billing}_total_bytes"
            col_e_old = f"exp_old_{billing}_total_bytes"
            col_b_side = (
                f"bin_{version}_post_side_bytes" if billing == "post"
                else ("bin_old_side_bytes" if version == "old" else "bin_new_pre_side_bytes")
            )
            col_e_side = (
                f"exp_{version}_post_side_bytes" if billing == "post"
                else ("exp_old_side_bytes" if version == "old" else "exp_new_pre_side_bytes")
            )
            col_b_fb = f"bin_{version}_fb_code"
            col_e_fb = f"exp_{version}_fb_code"

            for s in ALL_SEGS:
                sr = by_seg[s]
                K = BLOCK_T // s
                raw_b = sum(r["raw_bytes"] for r in sr)
                bin_tot = sum(r[col_b] for r in sr)
                exp_tot = sum(r[col_e] for r in sr)
                repl_b = bin_tot - exp_tot
                repl_pct = 100.0 * repl_b / bin_tot

                opt_b_list = [max(0, r[col_b] - r[col_e]) for r in sr]
                opt_tot = sum(opt_b_list)
                opt_pct = 100.0 * opt_tot / bin_tot
                opt_win_blk = sum(1 for d in opt_b_list if d > 0)

                diffs_blk = [r[col_b] - r[col_e] for r in sr]
                repl_win_blk = sum(1 for d in diffs_blk if d > 0)
                repl_tie_blk = sum(1 for d in diffs_blk if d == 0)
                repl_lose_blk = sum(1 for d in diffs_blk if d < 0)

                # Unit aggregates
                u_bin = np.array([sum(r[col_b] for r in sr if r["unit_id"] == u) for u in units], dtype=np.float64)
                u_exp = np.array([sum(r[col_e] for r in sr if r["unit_id"] == u) for u in units], dtype=np.float64)
                u_opt_alt = np.array([sum(min(r[col_b], r[col_e]) for r in sr if r["unit_id"] == u) for u in units], dtype=np.float64)
                u_diff = u_bin - u_exp
                u_opt_diff = u_bin - u_opt_alt

                ci_repl = unit_bootstrap_ci(u_bin, u_exp)
                ci_opt = unit_bootstrap_ci(u_bin, u_opt_alt)
                wp_repl = safe_wilcoxon(u_diff)

                bin_side = sum(r[col_b_side] for r in sr)
                exp_side = sum(r[col_e_side] for r in sr)
                bin_fb_cnt = sum(1 for r in sr if r[col_b_fb] != 0)
                exp_fb_cnt = sum(1 for r in sr if r[col_e_fb] != 0)
                exp_long_blks = sum(1 for r in sr if r["exp_n_long"] > 0)
                exp_long_segs = sum(r["exp_n_long"] for r in sr)
                exp_long_seg_pct = 100.0 * exp_long_segs / (n_blocks * K)

                if version == "new":
                    bin_used_pack = sum(r["bin_used_packed"] for r in sr)
                    exp_used_pack = sum(r["exp_used_packed"] for r in sr)
                    exp_used_pack_bin = sum(1 for r in sr if r["exp_used_packed"] == 1 and r["exp_new_side_mode"] == 0x10)
                    exp_used_pack_idx = sum(1 for r in sr if r["exp_used_packed"] == 1 and r["exp_new_side_mode"] in (0x11, 0x12))
                    bin_vs_old = sum(r[col_b_old] - r[col_b] for r in sr)
                    exp_vs_old = sum(r[col_e_old] - r[col_e] for r in sr)
                    bin_fb_flip = sum(1 for r in sr if r["bin_new_fb_code"] != r["bin_old_fb_code"])
                    exp_fb_flip = sum(1 for r in sr if r["exp_new_fb_code"] != r["exp_old_fb_code"])
                    # Count packed mode actually surviving post-fb
                    bin_post_pack = sum(1 for r in sr if r["bin_used_packed"] == 1 and r["bin_new_fb_code"] == 0)
                    exp_post_pack = sum(1 for r in sr if r["exp_used_packed"] == 1 and r["exp_new_fb_code"] == 0)
                else:
                    bin_used_pack = exp_used_pack = exp_used_pack_bin = exp_used_pack_idx = 0
                    bin_vs_old = exp_vs_old = bin_fb_flip = exp_fb_flip = 0
                    bin_post_pack = exp_post_pack = 0

                out_rows.append({
                    "dataset": dataset_name,
                    "billing": billing,
                    "version": version,
                    "seg_len": s,
                    "K": K,
                    "n_units": n_units,
                    "n_blocks": n_blocks,
                    "raw_bytes": raw_b,
                    "bin_total_bytes": bin_tot,
                    "exp_total_bytes": exp_tot,
                    "replace_saved_bytes": repl_b,
                    "replace_saved_pct": round(repl_pct, 6),
                    "replace_ci_lo_pct": round(ci_repl["ci_lo_pct"], 6),
                    "replace_ci_hi_pct": round(ci_repl["ci_hi_pct"], 6),
                    "replace_wilcoxon_p": "" if wp_repl is None else f"{wp_repl:.6g}",
                    "optional_saved_bytes": opt_tot,
                    "optional_saved_pct": round(opt_pct, 6),
                    "optional_ci_lo_pct": round(ci_opt["ci_lo_pct"], 6),
                    "optional_ci_hi_pct": round(ci_opt["ci_hi_pct"], 6),
                    "optional_win_blocks": opt_win_blk,
                    "optional_win_units": int((u_opt_diff > 0).sum()),
                    "replace_win_blocks": repl_win_blk,
                    "replace_tie_blocks": repl_tie_blk,
                    "replace_lose_blocks": repl_lose_blk,
                    "replace_win_units": int((u_diff > 0).sum()),
                    "replace_tie_units": int((u_diff == 0).sum()),
                    "replace_lose_units": int((u_diff < 0).sum()),
                    "bin_side_bytes": bin_side,
                    "exp_side_bytes": exp_side,
                    "bin_fb_blocks": bin_fb_cnt,
                    "exp_fb_blocks": exp_fb_cnt,
                    "exp_long_blocks": exp_long_blks,
                    "exp_long_segs": exp_long_segs,
                    "exp_long_seg_pct": round(exp_long_seg_pct, 4),
                    "bin_used_packed_pre_blocks": bin_used_pack,
                    "exp_used_packed_pre_blocks": exp_used_pack,
                    "exp_used_pack_bin_pre_blocks": exp_used_pack_bin,
                    "exp_used_pack_idx_pre_blocks": exp_used_pack_idx,
                    "bin_used_packed_post_blocks": bin_post_pack,
                    "exp_used_packed_post_blocks": exp_post_pack,
                    "bin_vs_old_saved_bytes": bin_vs_old,
                    "exp_vs_old_saved_bytes": exp_vs_old,
                    "bin_fb_flipped_blocks": bin_fb_flip,
                    "exp_fb_flipped_blocks": exp_fb_flip,
                })
    return out_rows


def analyze_loo_and_oracle(dataset_name: str, rows: list, r22_loo_ref: dict, r22_oracle_ref: dict, log):
    """
    1. 10-interval Leave-One-Out (LOO) global interval selection with coarse-interval tie-breaking (`-S`).
       Reports both replacement and optional gains on held-out blocks, verifies 100% match with R22 for `old`.
    2. Per-block 10-interval best (`bin_best10`, `exp_best10`, `union_best20`) for `old` and `new`.
    3. Exact zero-path-cost bound from actual serialized `new` packed streams (checking paper's formula).
    """
    by_block = defaultdict(dict)
    block_unit = {}
    for r in rows:
        b = r["block_global_idx"]
        by_block[b][r["seg_len"]] = r
        block_unit[b] = r["unit_id"]

    blocks = sorted(by_block.keys())
    units = sorted(set(block_unit.values()), key=lambda u: int(u))
    unit_to_blocks = {u: [b for b in blocks if block_unit[b] == u] for u in units}

    loo_fold_rows = []
    loo_summary_rows = []
    oracle_rows = []

    for billing in ("post", "pre"):
        for version in ("old", "new"):
            col_b = f"bin_{version}_{billing}_total_bytes"
            col_e = f"exp_{version}_{billing}_total_bytes"

            # Matrix: (n_blocks, 10)
            mat_b = np.array([[by_block[b][s][col_b] for s in ALL_SEGS] for b in blocks], dtype=np.int64)
            mat_e = np.array([[by_block[b][s][col_e] for s in ALL_SEGS] for b in blocks], dtype=np.int64)
            block_ids_arr = np.array([int(block_unit[b]) for b in blocks], dtype=np.int64)

            # --- 1. LOO ---
            tot_b = tot_e = tot_opt = 0
            opt_win_blks = 0
            u_b_list, u_e_list, u_opt_alt_list = [], [], []
            sel_b_counter, sel_e_counter = Counter(), Counter()

            for u in units:
                uid_int = int(u)
                test_mask = (block_ids_arr == uid_int)
                train_b = mat_b[~test_mask].sum(axis=0)
                train_e = mat_e[~test_mask].sum(axis=0)
                # Coarse-interval tie-breaking: minimize (train_bytes, -S)
                jb = min(range(len(ALL_SEGS)), key=lambda j: (int(train_b[j]), -ALL_SEGS[j]))
                je = min(range(len(ALL_SEGS)), key=lambda j: (int(train_e[j]), -ALL_SEGS[j]))
                sb, se = ALL_SEGS[jb], ALL_SEGS[je]
                sel_b_counter[sb] += 1
                sel_e_counter[se] += 1

                hb_arr = mat_b[test_mask, jb]
                he_arr = mat_e[test_mask, je]
                hb = int(hb_arr.sum())
                he = int(he_arr.sum())
                hopt_arr = np.maximum(hb_arr - he_arr, 0)
                hopt = int(hopt_arr.sum())
                hopt_blks = int((hopt_arr > 0).sum())

                # Verify exact match with R22 LOO for `old`
                if version == "old":
                    rref = r22_loo_ref[(dataset_name, billing, u)]
                    assert sb == int(rref["train_selected_bin_S"]), f"LOO bin S mismatch {dataset_name} {billing} {u}"
                    assert se == int(rref["train_selected_exp_S"]), f"LOO exp S mismatch {dataset_name} {billing} {u}"
                    assert hb == int(rref["heldout_bin_bytes"])
                    assert he == int(rref["heldout_exp_bytes"])

                tot_b += hb
                tot_e += he
                tot_opt += hopt
                opt_win_blks += hopt_blks
                u_b_list.append(hb)
                u_e_list.append(he)
                u_opt_alt_list.append(hb - hopt)

                loo_fold_rows.append({
                    "dataset": dataset_name,
                    "billing": billing,
                    "version": version,
                    "heldout_unit": u,
                    "n_heldout_blocks": int(test_mask.sum()),
                    "train_selected_bin_S": sb,
                    "train_selected_exp_S": se,
                    "heldout_bin_bytes": hb,
                    "heldout_exp_bytes": he,
                    "heldout_replace_saved_bytes": hb - he,
                    "heldout_optional_saved_bytes": hopt,
                    "heldout_optional_win_blocks": hopt_blks,
                })

            u_b_arr = np.array(u_b_list, dtype=np.float64)
            u_e_arr = np.array(u_e_list, dtype=np.float64)
            u_opt_alt_arr = np.array(u_opt_alt_list, dtype=np.float64)
            ci_repl = unit_bootstrap_ci(u_b_arr, u_e_arr)
            ci_opt = unit_bootstrap_ci(u_b_arr, u_opt_alt_arr)
            wp_repl = safe_wilcoxon(u_b_arr - u_e_arr)

            loo_summary_rows.append({
                "dataset": dataset_name,
                "billing": billing,
                "version": version,
                "n_folds": len(units),
                "n_blocks": len(blocks),
                "selected_bin_S_dist": json.dumps(dict(sorted(sel_b_counter.items()))),
                "selected_exp_S_dist": json.dumps(dict(sorted(sel_e_counter.items()))),
                "heldout_bin_total_bytes": tot_b,
                "heldout_exp_total_bytes": tot_e,
                "replace_saved_bytes": tot_b - tot_e,
                "replace_saved_pct": round(100.0 * (tot_b - tot_e) / tot_b, 6),
                "replace_ci_lo_pct": round(ci_repl["ci_lo_pct"], 6),
                "replace_ci_hi_pct": round(ci_repl["ci_hi_pct"], 6),
                "replace_wilcoxon_p": "" if wp_repl is None else f"{wp_repl:.6g}",
                "optional_saved_bytes": tot_opt,
                "optional_saved_pct": round(100.0 * tot_opt / tot_b, 6),
                "optional_ci_lo_pct": round(ci_opt["ci_lo_pct"], 6),
                "optional_ci_hi_pct": round(ci_opt["ci_hi_pct"], 6),
                "optional_win_blocks": opt_win_blks,
                "optional_win_units": int(((u_b_arr - u_opt_alt_arr) > 0).sum()),
            })

            # --- 2. Oracle Per-Block Best Across All 10 Intervals ---
            bin_best = mat_b.min(axis=1)
            exp_best = mat_e.min(axis=1)
            union_best = np.minimum(bin_best, exp_best)
            b10 = int(bin_best.sum())
            e10 = int(exp_best.sum())
            u20 = int(union_best.sum())
            opt10 = b10 - u20
            opt10_blks = int((bin_best > exp_best).sum())

            if version == "old":
                oref = r22_oracle_ref[(dataset_name, billing)]
                assert b10 == int(oref["bin10_total_bytes"])
                assert e10 == int(oref["exp10_total_bytes"])
                assert u20 == int(oref["union20_total_bytes"])
                assert opt10 == int(oref["union_vs_bin10_saved_bytes"])

            # Unit bootstrap for oracle-10 optional
            u_b10 = np.array([bin_best[block_ids_arr == int(u)].sum() for u in units], dtype=np.float64)
            u_e10 = np.array([exp_best[block_ids_arr == int(u)].sum() for u in units], dtype=np.float64)
            u_u20 = np.array([union_best[block_ids_arr == int(u)].sum() for u in units], dtype=np.float64)
            ci_o_repl = unit_bootstrap_ci(u_b10, u_e10)
            ci_o_opt = unit_bootstrap_ci(u_b10, u_u20)

            oracle_rows.append({
                "dataset": dataset_name,
                "billing": billing,
                "version": version,
                "n_blocks": len(blocks),
                "bin10_total_bytes": b10,
                "exp10_total_bytes": e10,
                "union20_total_bytes": u20,
                "replace_saved_bytes": b10 - e10,
                "replace_saved_pct": round(100.0 * (b10 - e10) / b10, 6),
                "replace_ci_lo_pct": round(ci_o_repl["ci_lo_pct"], 6),
                "replace_ci_hi_pct": round(ci_o_repl["ci_hi_pct"], 6),
                "optional_saved_bytes": opt10,
                "optional_saved_pct": round(100.0 * opt10 / b10, 6),
                "optional_ci_lo_pct": round(ci_o_opt["ci_lo_pct"], 6),
                "optional_ci_hi_pct": round(ci_o_opt["ci_hi_pct"], 6),
                "optional_win_blocks": opt10_blks,
                "optional_win_units": int(((u_b10 - u_u20) > 0).sum()),
            })

    # --- 3. Verify Paper's Zero-Path-Cost Bound Using Actual Serialized `new` Packed Streams ---
    # Post-fallback: A_b = min_S bin_new_post(b, S).
    # For each distinct expanded path (same_path_bin_exp == 0), zeroing its path cost gives:
    #   pre_zero = 18 + 0 + exp_res_bytes
    #   post_zero = 1 + min(pre_zero, huff_d1_bytes, huff_d2_bytes)
    zero_path_bound = {}
    for billing in ("post", "pre"):
        col_b = f"bin_new_{billing}_total_bytes"
        tot_A = 0
        tot_bound = 0
        win_blks = 0
        for b in blocks:
            Ab = min(by_block[b][s][col_b] for s in ALL_SEGS)
            tot_A += Ab
            distinct_L = []
            for s in ALL_SEGS:
                r = by_block[b][s]
                if r["same_path_bin_exp"] == 0:
                    pre_z = 18 + r["exp_res_bytes"]
                    if billing == "pre":
                        distinct_L.append(pre_z)
                    else:
                        distinct_L.append(1 + min(pre_z, r["huff_d1_bytes"], r["huff_d2_bytes"]))
            if distinct_L:
                Lb = min(distinct_L)
                g = max(0, Ab - Lb)
                tot_bound += g
                if g > 0:
                    win_blks += 1
        zero_path_bound[billing] = {
            "packed_local_best10_bytes": tot_A,
            "zero_path_optional_bound_bytes": tot_bound,
            "zero_path_optional_bound_pct": round(100.0 * tot_bound / tot_A, 6),
            "bound_positive_blocks": win_blks,
        }

    log(
        f"[LOO/ORACLE {dataset_name}] R22 old LOO & Oracle-10 100% VERIFIED | "
        f"Real packed zero-path bound (post): {zero_path_bound['post']['zero_path_optional_bound_bytes']:,} / "
        f"{zero_path_bound['post']['packed_local_best10_bytes']:,} B "
        f"({zero_path_bound['post']['zero_path_optional_bound_pct']:.4f}%)"
    )
    return loo_fold_rows, loo_summary_rows, oracle_rows, zero_path_bound


def analyze_ecg3(rows: list, log):
    assert len(rows) == 96
    records = ["200", "203", "205"]
    summary_rows = []
    for scope in ["ALL_3_RECORDS"] + records:
        sub = rows if scope == "ALL_3_RECORDS" else [r for r in rows if r["unit_id"] == scope]
        for billing in ("post", "pre"):
            for version in ("old", "new"):
                col_b = f"bin_{version}_{billing}_total_bytes"
                col_e = f"exp_{version}_{billing}_total_bytes"
                col_b_side = (
                    f"bin_{version}_post_side_bytes" if billing == "post"
                    else ("bin_old_side_bytes" if version == "old" else "bin_new_pre_side_bytes")
                )
                col_e_side = (
                    f"exp_{version}_post_side_bytes" if billing == "post"
                    else ("exp_old_side_bytes" if version == "old" else "exp_new_pre_side_bytes")
                )
                bt = sum(r[col_b] for r in sub)
                et = sum(r[col_e] for r in sub)
                repl = bt - et
                opt = sum(max(0, r[col_b] - r[col_e]) for r in sub)
                opt_blks = sum(1 for r in sub if r[col_b] > r[col_e])
                summary_rows.append({
                    "scope": scope,
                    "billing": billing,
                    "version": version,
                    "seg_len": 32,
                    "n_blocks": len(sub),
                    "bin_total_bytes": bt,
                    "exp_total_bytes": et,
                    "replace_saved_bytes": repl,
                    "replace_saved_pct": round(100.0 * repl / bt, 6),
                    "optional_saved_bytes": opt,
                    "optional_saved_pct": round(100.0 * opt / bt, 6),
                    "optional_win_blocks": opt_blks,
                    "bin_side_bytes": sum(r[col_b_side] for r in sub),
                    "exp_side_bytes": sum(r[col_e_side] for r in sub),
                    "exp_long_blocks": sum(1 for r in sub if r["exp_n_long"] > 0),
                    "exp_long_segs": sum(r["exp_n_long"] for r in sub),
                    "bin_used_packed_pre_blocks": sum(r["bin_used_packed"] for r in sub) if version == "new" else 0,
                    "exp_used_packed_pre_blocks": sum(r["exp_used_packed"] for r in sub) if version == "new" else 0,
                })

    long_blocks_detail = []
    for r in rows:
        if r["exp_n_long"] > 0:
            long_blocks_detail.append({
                "record": r["unit_id"],
                "block": r["unit_block_idx"],
                "exp_n_long": r["exp_n_long"],
                "bin_old_side": r["bin_old_side_bytes"],
                "bin_new_side": r["bin_new_pre_side_bytes"],
                "bin_new_mode": r["bin_new_side_mode"],
                "exp_old_side": r["exp_old_side_bytes"],
                "exp_new_side": r["exp_new_pre_side_bytes"],
                "exp_new_mode": r["exp_new_side_mode"],
                "res_saved_bin_minus_exp": r["bin_res_bytes"] - r["exp_res_bytes"],
                "old_post_diff": r["bin_old_post_total_bytes"] - r["exp_old_post_total_bytes"],
                "new_post_diff": r["bin_new_post_total_bytes"] - r["exp_new_post_total_bytes"],
                "old_pre_diff": r["bin_old_pre_total_bytes"] - r["exp_old_pre_total_bytes"],
                "new_pre_diff": r["bin_new_pre_total_bytes"] - r["exp_new_pre_total_bytes"],
            })

    log(f"[ECG-3 ORIG] Analyzed 96 blocks (17 long-lag blocks, {sum(r['exp_n_long'] for r in rows)} long-lag segments)")
    return summary_rows, long_blocks_detail


def write_csv(path: Path, rows: list):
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

    log("=== R25 Stage 2: Full Statistical Analysis & Verification ===")
    chest_rows = load_r25_csv(RESULTS_DIR / "r25_chest_per_block_all10.csv")
    ecg41_rows = load_r25_csv(RESULTS_DIR / "r25_ecg41_per_block_all10.csv")
    ecg3_rows = load_r25_csv(RESULTS_DIR / "r25_ecg3_orig_s32_per_block.csv")
    assert len(chest_rows) == 462 * 10
    assert len(ecg41_rows) == 1312 * 10
    assert len(ecg3_rows) == 96

    # Load R22 LOO and Oracle references for 100% alignment verification
    r22_loo_ref = {}
    with (REAL_DIR / "r22" / "results" / "r22_loo_folds.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r22_loo_ref[(r["dataset"], r["billing"], str(r["heldout_unit"]))] = r

    r22_oracle_ref = {}
    with (REAL_DIR / "r22" / "results" / "r22_oracle10_summary.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r22_oracle_ref[(r["dataset"], r["billing"])] = r

    fixed_rows = []
    fixed_rows.extend(analyze_fixed_intervals("chest", chest_rows))
    fixed_rows.extend(analyze_fixed_intervals("ECG", ecg41_rows))
    write_csv(RESULTS_DIR / "r25_fixed_interval_summary.csv", fixed_rows)

    loo_folds, loo_summary, oracle_summary = [], [], []
    zero_bounds = {}
    for ds, rlist in [("chest", chest_rows), ("ECG", ecg41_rows)]:
        lf, ls, osum, zb = analyze_loo_and_oracle(ds, rlist, r22_loo_ref, r22_oracle_ref, log)
        loo_folds.extend(lf)
        loo_summary.extend(ls)
        oracle_summary.extend(osum)
        zero_bounds[ds] = zb

    write_csv(RESULTS_DIR / "r25_loo_folds.csv", loo_folds)
    write_csv(RESULTS_DIR / "r25_loo_summary.csv", loo_summary)
    write_csv(RESULTS_DIR / "r25_oracle10_summary.csv", oracle_summary)

    ecg3_summary, ecg3_long_detail = analyze_ecg3(ecg3_rows, log)
    write_csv(RESULTS_DIR / "r25_ecg3_sensitivity_summary.csv", ecg3_summary)

    # Key summary JSON
    summary_obj = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        },
        "total_bit_exact_decodes": {
            "chest_all10": 462 * 10 * 8,
            "ecg41_all10": 1312 * 10 * 8,
            "ecg3_orig_s32": 96 * 8,
            "grand_total": (462 * 10 + 1312 * 10 + 96) * 8,
        },
        "s32_headline": {
            "chest": {
                f"{r['billing']}_{r['version']}": r
                for r in fixed_rows if r["dataset"] == "chest" and r["seg_len"] == 32
            },
            "ECG": {
                f"{r['billing']}_{r['version']}": r
                for r in fixed_rows if r["dataset"] == "ECG" and r["seg_len"] == 32
            },
            "ECG3_orig": {
                f"{r['billing']}_{r['version']}": r
                for r in ecg3_summary if r["scope"] == "ALL_3_RECORDS"
            },
        },
        "loo_summary": loo_summary,
        "oracle10_summary": oracle_summary,
        "zero_path_cost_bound_from_real_packed": zero_bounds,
        "ecg3_long_blocks_detail": ecg3_long_detail,
    }
    (RESULTS_DIR / "r25_summary.json").write_text(
        json.dumps(summary_obj, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Commands log (relative paths, directly replayable from offline package root)
    commands_txt = "\n".join([
        "# R25 Offline-Package Reproducible Commands (run from repository / offline-package root)",
        "# Single-threaded local CPU only; zero network, zero installs.",
        "python -X utf8 real/r25/scripts/run_r25_packed_paths.py --phase s32",
        "python -X utf8 real/r25/scripts/run_r25_packed_paths.py --phase all",
        "python -X utf8 real/r25/scripts/analyze_r25.py",
        "python -X utf8 real/r25/scripts/verify_r25.py",
    ]) + "\n"
    (RESULTS_DIR / "commands.log").write_text(commands_txt, encoding="utf-8")

    # Deliverables SHA-256 manifest
    manifest_targets = [
        "START.md",
        "REPORT.md",
        "scripts/r25_packed_codec.py",
        "scripts/run_r25_packed_paths.py",
        "scripts/analyze_r25.py",
        "scripts/verify_r25.py",
        "results/r25_codec_audit.json",
        "results/r25_chest_s32_per_block.csv",
        "results/r25_ecg41_s32_per_block.csv",
        "results/r25_ecg3_orig_s32_per_block.csv",
        "results/r25_chest_per_block_all10.csv",
        "results/r25_ecg41_per_block_all10.csv",
        "results/r25_fixed_interval_summary.csv",
        "results/r25_loo_folds.csv",
        "results/r25_loo_summary.csv",
        "results/r25_oracle10_summary.csv",
        "results/r25_ecg3_sensitivity_summary.csv",
        "results/r25_summary.json",
        "results/commands.log",
    ]
    sha_rows = []
    for rel in manifest_targets:
        p = R25_DIR / rel
        if p.exists():
            sha_rows.append({
                "relative_path": f"real/r25/{rel}",
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    write_csv(RESULTS_DIR / "deliverables_sha256.csv", sha_rows)

    # Print concise executive tables to stdout/log
    log("\n--- SUMMARY: LOO (10 intervals, coarse tie-break) ---")
    for r in loo_summary:
        log(
            f"  {r['dataset']:5s} {r['billing']:4s} {r['version']:3s} | "
            f"S_bin={r['selected_bin_S_dist']} S_exp={r['selected_exp_S_dist']} | "
            f"bin={r['heldout_bin_total_bytes']:,} exp={r['heldout_exp_total_bytes']:,} | "
            f"repl={r['replace_saved_bytes']:+d} ({r['replace_saved_pct']:+.4f}%) | "
            f"opt={r['optional_saved_bytes']:+d} ({r['optional_saved_pct']:+.4f}%, {r['optional_win_blocks']} blks)"
        )

    log("\n--- SUMMARY: Oracle-10 (per-block best across 10 intervals) ---")
    for r in oracle_summary:
        log(
            f"  {r['dataset']:5s} {r['billing']:4s} {r['version']:3s} | "
            f"bin10={r['bin10_total_bytes']:,} exp10={r['exp10_total_bytes']:,} union20={r['union20_total_bytes']:,} | "
            f"repl={r['replace_saved_bytes']:+d} ({r['replace_saved_pct']:+.4f}%) | "
            f"opt={r['optional_saved_bytes']:+d} ({r['optional_saved_pct']:+.4f}%, {r['optional_win_blocks']} blks)"
        )

    log(f"\n[DONE] R25 Stage 2 finished in {time.perf_counter() - t0:.1f}s")
    (LOGS_DIR / "analyze_r25.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

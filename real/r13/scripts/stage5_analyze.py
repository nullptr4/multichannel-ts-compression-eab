"""
R13 Stage 5: Comprehensive Descriptive Analysis, DiD Direction Check,
Seasonal Breakdown (NO pseudo-independent block CIs), Near-Zero Denominator Guard,
Limiting-Factor Diagnostics, and Counterexample Extraction.
"""

import csv
import json
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

R13_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = R13_DIR / "data"
RESULTS_DIR = R13_DIR / "results"

SEASONS_ORDER = ["DJF_Winter", "MAM_Spring", "JJA_Summer", "SON_Autumn"]
INTERVALS = [4096, 128, 32]
# Relative denominator guard: if total_gain <= 0 or |total_gain| / base_bytes < 0.5% (5e-3),
# omit percentage share ("分母接近零不算份额") and report exact raw byte differences instead.
DENOM_REL_GUARD = 5e-3


def desc_quantiles(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    if len(a) == 0:
        return {}
    return {
        "n": int(len(a)),
        "sum": float(np.sum(a)),
        "mean": round(float(np.mean(a)), 4),
        "median": round(float(np.median(a)), 4),
        "q25": round(float(np.percentile(a, 25)), 4),
        "q75": round(float(np.percentile(a, 75)), 4),
        "min": round(float(np.min(a)), 4),
        "max": round(float(np.max(a)), 4),
    }


def compute_factorial_metrics(rows: list[dict], mode: str = "post") -> dict:
    """Compute exact 3-interval net expansion contributions, DiD, and guarded decomposition."""
    suf = "post_bytes" if mode == "post" else "pre_bytes"
    out = {"n_blocks": len(rows), "intervals": {}}
    for I in INTERVALS:
        bin_list = [int(r[f"bin_{I}_{suf}"]) for r in rows]
        exp_list = [int(r[f"exp_{I}_{suf}"]) for r in rows]
        deltas = [b - e for b, e in zip(bin_list, exp_list)]
        b_sum = sum(bin_list)
        e_sum = sum(exp_list)
        d_sum = b_sum - e_sum
        out["intervals"][str(I)] = {
            "bin_bytes": b_sum,
            "exp_bytes": e_sum,
            "delta_exp_bytes": d_sum,
            "delta_exp_pct_of_bin": round(100.0 * d_sum / b_sum, 6) if b_sum > 0 else None,
            "exp_wins": sum(1 for d in deltas if d > 0),
            "exp_ties": sum(1 for d in deltas if d == 0),
            "exp_losses": sum(1 for d in deltas if d < 0),
            "per_block_delta": desc_quantiles(deltas),
        }

    b4096 = out["intervals"]["4096"]["bin_bytes"]
    e4096 = out["intervals"]["4096"]["exp_bytes"]
    b128 = out["intervals"]["128"]["bin_bytes"]
    e128 = out["intervals"]["128"]["exp_bytes"]
    b32 = out["intervals"]["32"]["bin_bytes"]
    e32 = out["intervals"]["32"]["exp_bytes"]

    d4096 = b4096 - e4096
    d128 = b128 - e128
    d32 = b32 - e32
    did_32_4096 = d32 - d4096
    did_128_4096 = d128 - d4096
    did_32_128 = d32 - d128

    per_blk_did = [
        (int(r[f"bin_32_{suf}"]) - int(r[f"exp_32_{suf}"]))
        - (int(r[f"bin_4096_{suf}"]) - int(r[f"exp_4096_{suf}"]))
        for r in rows
    ]

    # Total improvement from (4096, binary) -> (32, expanded)
    total_gain = b4096 - e32
    interval_first_gain = b4096 - b32          # (4096, bin) -> (32, bin)
    exp_after_interval_gain = b32 - e32        # (32, bin)   -> (32, exp)
    exp_first_gain = b4096 - e4096             # (4096, bin) -> (4096, exp)
    interval_after_exp_gain = e4096 - e32      # (4096, exp) -> (32, exp)

    # Guarded share calculation: omit shares when denominator is <= 0 or < 0.05% of b4096
    rel_denom = total_gain / b4096 if b4096 > 0 else 0.0
    if total_gain > 0 and abs(rel_denom) >= DENOM_REL_GUARD:
        share_status = "VALID"
        share_interval_first_pct = round(100.0 * interval_first_gain / total_gain, 4)
        share_exp_after_interval_pct = round(100.0 * exp_after_interval_gain / total_gain, 4)
        share_exp_first_pct = round(100.0 * exp_first_gain / total_gain, 4)
        share_interval_after_exp_pct = round(100.0 * interval_after_exp_gain / total_gain, 4)
    else:
        share_status = "OMITTED_DENOM_NEAR_ZERO_OR_NONPOS"
        share_interval_first_pct = None
        share_exp_after_interval_pct = None
        share_exp_first_pct = None
        share_interval_after_exp_pct = None

    out["did"] = {
        "did_32_vs_4096_bytes": did_32_4096,
        "did_32_vs_4096_pct_of_bin4096": round(100.0 * did_32_4096 / b4096, 6) if b4096 > 0 else None,
        "did_128_vs_4096_bytes": did_128_4096,
        "did_32_vs_128_bytes": did_32_128,
        "direction_matches_hypothesis": bool(did_32_4096 > 0),
        "per_block_did_32_vs_4096": desc_quantiles(per_blk_did),
        "did_pos_blocks": sum(1 for x in per_blk_did if x > 0),
        "did_zero_blocks": sum(1 for x in per_blk_did if x == 0),
        "did_neg_blocks": sum(1 for x in per_blk_did if x < 0),
    }
    out["decomposition_4096bin_to_32exp"] = {
        "total_gain_bytes": total_gain,
        "total_gain_pct_of_bin4096": round(100.0 * total_gain / b4096, 6) if b4096 > 0 else None,
        "interval_first_bytes": interval_first_gain,
        "exp_after_interval_bytes": exp_after_interval_gain,
        "exp_first_bytes": exp_first_gain,
        "interval_after_exp_bytes": interval_after_exp_gain,
        "denom_rel_guard": DENOM_REL_GUARD,
        "share_status": share_status,
        "share_interval_first_pct": share_interval_first_pct,
        "share_exp_after_interval_pct": share_exp_after_interval_pct,
        "share_exp_first_pct": share_exp_first_pct,
        "share_interval_after_exp_pct": share_interval_after_exp_pct,
    }
    return out


def compute_component_breakdown(long_rows: list[dict]) -> dict:
    out = {}
    for I in INTERVALS:
        for cand in ("binary", "expanded"):
            sub = [r for r in long_rows if int(r["interval"]) == I and r["cand_set"] == cand]
            n = len(sub)
            n_fb0 = sum(1 for r in sub if int(r["fell_back"]) == 0)
            n_fb1 = sum(1 for r in sub if int(r["fell_back"]) == 1)
            n_fb2 = sum(1 for r in sub if int(r["fell_back"]) == 2)
            long_ratios = [float(r["long_lag_seg_ratio"]) for r in sub]
            n_blks_any_long = sum(1 for r in sub if int(r["n_seg_long"]) > 0)
            n_blks_any_long_nofb = sum(1 for r in sub if int(r["n_seg_long"]) > 0 and int(r["fell_back"]) == 0)
            tot_segs = sum(int(r["n_seg_total"]) for r in sub)
            tot_long_segs = sum(int(r["n_seg_long"]) for r in sub)
            tot_lag0 = sum(int(r["n_seg_lag0"]) for r in sub)
            tot_lag1 = sum(int(r["n_seg_lag1"]) for r in sub)
            out[f"{cand}_{I}"] = {
                "n_blocks": n,
                "pre_fb_total_bytes": sum(int(r["pre_fb_total_bytes"]) for r in sub),
                "pre_fb_header_bytes": sum(int(r["pre_fb_header_bytes"]) for r in sub),
                "pre_fb_side_bytes": sum(int(r["pre_fb_side_bytes"]) for r in sub),
                "pre_fb_residual_bytes": sum(int(r["pre_fb_residual_bytes"]) for r in sub),
                "post_fb_total_bytes": sum(int(r["post_fb_total_bytes"]) for r in sub),
                "post_fb_selector_bytes": sum(int(r["post_fb_selector_bytes"]) for r in sub),
                "post_fb_header_bytes": sum(int(r["post_fb_header_bytes"]) for r in sub),
                "post_fb_side_bytes": sum(int(r["post_fb_side_bytes"]) for r in sub),
                "post_fb_residual_bytes": sum(int(r["post_fb_residual_bytes"]) for r in sub),
                "fb_primary_blocks": n_fb0,
                "fb_d1_blocks": n_fb1,
                "fb_d2_blocks": n_fb2,
                "fb_rate_pct": round(100.0 * (n_fb1 + n_fb2) / n, 2),
                "total_segments": tot_segs,
                "total_seg_lag0": tot_lag0,
                "total_seg_lag1": tot_lag1,
                "total_seg_long": tot_long_segs,
                "pooled_long_lag_seg_pct": round(100.0 * tot_long_segs / tot_segs, 4),
                "blocks_with_any_long_seg": n_blks_any_long,
                "blocks_with_long_seg_and_kept_primary": n_blks_any_long_nofb,
                "long_lag_seg_ratio_desc": desc_quantiles(long_ratios),
                "total_enc_prim_s": round(sum(float(r["enc_prim_ms"]) for r in sub) / 1000.0, 4),
                "total_enc_total_s": round(sum(float(r["enc_total_ms"]) for r in sub) / 1000.0, 4),
                "total_dec_post_fb_s": round(sum(float(r["dec_post_fb_ms"]) for r in sub) / 1000.0, 4),
            }
    return out


def stratify_by_signal_feature(wide_rows: list[dict], feat_key: str, n_bins: int = 4) -> list[dict]:
    vals = np.array([float(r[feat_key]) for r in wide_rows])
    edges = np.quantile(vals, np.linspace(0, 1, n_bins + 1))
    strata = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i < n_bins - 1:
            sub = [r for r in wide_rows if lo <= float(r[feat_key]) < hi]
        else:
            sub = [r for r in wide_rows if lo <= float(r[feat_key]) <= hi]
        if not sub:
            continue
        m_post = compute_factorial_metrics(sub, "post")
        m_pre = compute_factorial_metrics(sub, "pre")
        strata.append({
            "quartile": f"Q{i+1}",
            "range": [round(lo, 6), round(hi, 6)],
            "n_blocks": len(sub),
            "mean_zero_ratio": round(float(np.mean([float(r["zero_ratio"]) for r in sub])), 4),
            "mean_const_ratio": round(float(np.mean([float(r["const_ratio"]) for r in sub])), 4),
            "mean_exp32_long_ratio": round(float(np.mean([float(r["exp_32_long_ratio"]) for r in sub])), 4),
            "post_delta_4096": m_post["intervals"]["4096"]["delta_exp_bytes"],
            "post_delta_128": m_post["intervals"]["128"]["delta_exp_bytes"],
            "post_delta_32": m_post["intervals"]["32"]["delta_exp_bytes"],
            "post_did_32_vs_4096": m_post["did"]["did_32_vs_4096_bytes"],
            "pre_delta_32": m_pre["intervals"]["32"]["delta_exp_bytes"],
            "exp32_wins": m_post["intervals"]["32"]["exp_wins"],
            "exp32_losses": m_post["intervals"]["32"]["exp_losses"],
        })
    return strata


def main():
    print("=== R13 Stage 5: Analysis & Counterexample Extraction ===", flush=True)

    with open(RESULTS_DIR / "factorial_per_block_wide.csv", "r", encoding="utf-8") as f:
        wide_rows = list(csv.DictReader(f))
    with open(RESULTS_DIR / "factorial_per_block_long.csv", "r", encoding="utf-8") as f:
        long_rows = list(csv.DictReader(f))

    analysis = {
        "note_statistics_policy": (
            "Single-household time series; pseudo-independent block-level confidence intervals and p-values "
            "are strictly omitted. All breakdowns are purely descriptive."
        ),
        "r02_bitlen_huff_post_fb": compute_factorial_metrics(wide_rows, "post"),
        "r02_bitlen_huff_pre_fb": compute_factorial_metrics(wide_rows, "pre"),
        "r02_component_breakdown": compute_component_breakdown(long_rows),
        "seasonal_post_fb": {},
        "seasonal_pre_fb": {},
        "seasonal_signal_profile": {},
        "yearly_post_fb": {},
        "strata_by_zero_ratio": stratify_by_signal_feature(wide_rows, "zero_ratio", 4),
        "strata_by_const_ratio": stratify_by_signal_feature(wide_rows, "const_ratio", 4),
        "strata_by_lag1440_eq_ratio": stratify_by_signal_feature(wide_rows, "lag1440_eq_ratio", 4),
    }

    for s in SEASONS_ORDER:
        sub = [r for r in wide_rows if r["season"] == s]
        analysis["seasonal_post_fb"][s] = compute_factorial_metrics(sub, "post")
        analysis["seasonal_pre_fb"][s] = compute_factorial_metrics(sub, "pre")
        analysis["seasonal_signal_profile"][s] = {
            "n_blocks": len(sub),
            "zero_ratio": desc_quantiles([float(r["zero_ratio"]) for r in sub]),
            "all_zero_row_ratio": desc_quantiles([float(r["all_zero_row_ratio"]) for r in sub]),
            "const_ratio": desc_quantiles([float(r["const_ratio"]) for r in sub]),
            "lag1440_eq_ratio": desc_quantiles([float(r["lag1440_eq_ratio"]) for r in sub]),
            "exp32_long_ratio": desc_quantiles([float(r["exp_32_long_ratio"]) for r in sub]),
        }

    years = sorted({int(r["year"]) for r in wide_rows})
    for yr in years:
        sub = [r for r in wide_rows if int(r["year"]) == yr]
        analysis["yearly_post_fb"][str(yr)] = compute_factorial_metrics(sub, "post")

    # Extract Counterexamples & Extreme Cases
    def slim_row(r: dict, tag: str) -> dict:
        return {
            "category": tag,
            "block_idx": int(r["block_idx"]),
            "season": r["season"],
            "start_time": r["start_time"],
            "end_time": r["end_time"],
            "start_line": int(r["start_line"]),
            "end_line": int(r["end_line"]),
            "zero_ratio": float(r["zero_ratio"]),
            "const_ratio": float(r["const_ratio"]),
            "lag1440_eq_ratio": float(r["lag1440_eq_ratio"]),
            "bin_4096_post": int(r["bin_4096_post_bytes"]),
            "exp_4096_post": int(r["exp_4096_post_bytes"]),
            "bin_32_post": int(r["bin_32_post_bytes"]),
            "exp_32_post": int(r["exp_32_post_bytes"]),
            "delta_exp_post_4096": int(r["delta_exp_post_4096"]),
            "delta_exp_post_128": int(r["delta_exp_post_128"]),
            "delta_exp_post_32": int(r["delta_exp_post_32"]),
            "did_post_32_vs_4096": int(r["did_post_32_vs_4096"]),
            "delta_exp_pre_32": int(r["delta_exp_pre_32"]),
            "exp_32_long_ratio": float(r["exp_32_long_ratio"]),
            "exp_32_fb": int(r["exp_32_fb"]),
            "bin_32_fb": int(r["bin_32_fb"]),
            "exp_32_pre_side": int(r["exp_32_pre_side"]),
            "bin_32_pre_side": int(r["bin_32_pre_side"]),
        }

    # 1. Worst post-fb losses of expanded vs binary at seg_len=32
    losses_exp32 = sorted([r for r in wide_rows if int(r["delta_exp_post_32"]) < 0], key=lambda r: int(r["delta_exp_post_32"]))
    # 2. Worst pre-fb losses of expanded vs binary at seg_len=32
    losses_exp32_pre = sorted([r for r in wide_rows if int(r["delta_exp_pre_32"]) < 0], key=lambda r: int(r["delta_exp_pre_32"]))
    # 3. Blocks where seg_len=32 loses to seg_len=4096 under expanded (post-fb)
    losses_32_vs_4096_exp = sorted(
        [r for r in wide_rows if int(r["exp_32_post_bytes"]) > int(r["exp_4096_post_bytes"])],
        key=lambda r: int(r["exp_4096_post_bytes"]) - int(r["exp_32_post_bytes"]),
    )
    # 4. Blocks where expanded wins at 4096 (counterexample to 4096 never winning)
    wins_exp4096 = sorted(
        [r for r in wide_rows if int(r["delta_exp_post_4096"]) > 0],
        key=lambda r: -int(r["delta_exp_post_4096"]),
    )
    # 5. Blocks with negative DiD (post-fb)
    neg_did = sorted([r for r in wide_rows if int(r["did_post_32_vs_4096"]) < 0], key=lambda r: int(r["did_post_32_vs_4096"]))
    # 6. Top positive wins of expanded at seg_len=32 (for contrast)
    wins_exp32 = sorted([r for r in wide_rows if int(r["delta_exp_post_32"]) > 0], key=lambda r: -int(r["delta_exp_post_32"]))
    # 7. High-zero / near-constant blocks (zero_ratio >= 0.90)
    near_zero_blks = sorted([r for r in wide_rows if float(r["zero_ratio"]) >= 0.90], key=lambda r: -float(r["zero_ratio"]))

    counterexamples = {
        "counts": {
            "exp32_post_losses": len(losses_exp32),
            "exp32_pre_losses": len(losses_exp32_pre),
            "exp32_worse_than_exp4096_post": len(losses_32_vs_4096_exp),
            "exp4096_post_wins": len(wins_exp4096),
            "did_post_negative": len(neg_did),
            "exp32_post_wins": len(wins_exp32),
            "near_zero_blocks_ge_90pct": len(near_zero_blks),
        },
        "top_exp32_post_losses": [slim_row(r, "exp32_post_loss") for r in losses_exp32[:15]],
        "top_exp32_pre_losses": [slim_row(r, "exp32_pre_loss") for r in losses_exp32_pre[:15]],
        "top_exp32_worse_than_4096": [slim_row(r, "exp32_worse_than_4096") for r in losses_32_vs_4096_exp[:10]],
        "top_exp4096_post_wins": [slim_row(r, "exp4096_post_win") for r in wins_exp4096[:10]],
        "top_neg_did": [slim_row(r, "neg_did") for r in neg_did[:15]],
        "top_exp32_post_wins": [slim_row(r, "exp32_post_win") for r in wins_exp32[:15]],
        "top_near_zero_blocks": [slim_row(r, "near_zero_ge90") for r in near_zero_blks[:10]],
    }
    (RESULTS_DIR / "counterexamples.json").write_text(json.dumps(counterexamples, indent=2), encoding="utf-8")

    # Flat CSV of preserved counterexamples
    flat_ce = (
        counterexamples["top_exp32_post_losses"]
        + counterexamples["top_neg_did"]
        + counterexamples["top_exp4096_post_wins"]
        + counterexamples["top_exp32_worse_than_4096"]
        + counterexamples["top_near_zero_blocks"]
        + counterexamples["top_exp32_post_wins"]
    )
    if flat_ce:
        with open(RESULTS_DIR / "counterexamples.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(flat_ce[0].keys()))
            w.writeheader()
            w.writerows(flat_ce)

    # Rice-256 cross-check analysis (if Stage 4 ran)
    rice_wide_path = RESULTS_DIR / "rice256_per_block_wide.csv"
    if rice_wide_path.exists():
        with open(rice_wide_path, "r", encoding="utf-8") as f:
            rwide = list(csv.DictReader(f))
        analysis["rice256_post_fb"] = compute_factorial_metrics(rwide, "post")
        analysis["rice256_pre_fb"] = compute_factorial_metrics(rwide, "pre")
        analysis["rice256_seasonal_post_fb"] = {
            s: compute_factorial_metrics([r for r in rwide if r["season"] == s], "post")
            for s in SEASONS_ORDER
        }

    (RESULTS_DIR / "analysis_summary.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    # Print key findings
    p = analysis["r02_bitlen_huff_post_fb"]
    pre = analysis["r02_bitlen_huff_pre_fb"]
    print(f"[R02 POST-FB] Delta_exp(4096)={p['intervals']['4096']['delta_exp_bytes']:+,} B "
          f"Delta_exp(128)={p['intervals']['128']['delta_exp_bytes']:+,} B "
          f"Delta_exp(32)={p['intervals']['32']['delta_exp_bytes']:+,} B", flush=True)
    print(f"[R02 POST-FB] DiD(32-4096)={p['did']['did_32_vs_4096_bytes']:+,} B "
          f"(direction_matches={p['did']['direction_matches_hypothesis']})", flush=True)
    print(f"[R02 POST-FB] Decomp 4096bin->32exp: total={p['decomposition_4096bin_to_32exp']['total_gain_bytes']:+,} B "
          f"status={p['decomposition_4096bin_to_32exp']['share_status']}", flush=True)
    print(f"[R02 PRE-FB ] Delta_exp(4096)={pre['intervals']['4096']['delta_exp_bytes']:+,} B "
          f"Delta_exp(128)={pre['intervals']['128']['delta_exp_bytes']:+,} B "
          f"Delta_exp(32)={pre['intervals']['32']['delta_exp_bytes']:+,} B "
          f"DiD={pre['did']['did_32_vs_4096_bytes']:+,} B", flush=True)
    print(f"[COUNTEREXAMPLES] {counterexamples['counts']}", flush=True)
    if "rice256_post_fb" in analysis:
        rp = analysis["rice256_post_fb"]
        print(f"[RICE POST-FB] Delta_exp(4096)={rp['intervals']['4096']['delta_exp_bytes']:+,} B "
              f"Delta_exp(128)={rp['intervals']['128']['delta_exp_bytes']:+,} B "
              f"Delta_exp(32)={rp['intervals']['32']['delta_exp_bytes']:+,} B "
              f"DiD={rp['did']['did_32_vs_4096_bytes']:+,} B (matches={rp['did']['direction_matches_hypothesis']})", flush=True)


if __name__ == "__main__":
    main()

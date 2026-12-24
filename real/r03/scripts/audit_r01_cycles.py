"""
R03 Stage 1: Audit of R01 `run_destruction_control.py` Cycle Partitioning
on UCI HAR Dev Split (21 subjects, WALKING, 91 deduplicated segments, 6 raw IMU channels).

Verifies:
  1. Whether R01's `estimate_dominant_period` & `detect_variable_cycle_boundaries`
     truly partition gait cycles (stride periods at 50 Hz, cycle-length regularity,
     resampled waveform repeatability across consecutive & all-pair cycles, phase-lock
     at boundaries vs internal signal variance, potential template drift, edge cases).
  2. Whether boundary estimation uses all-channel signals (code-level + empirical
     per-channel audit: `estimate_dominant_period` uses all 6 channels; `start_b` uses
     ONLY ch0 `total_acc_x`; subsequent `b_1..b_M` use all 6 channels via unnormalized
     drifting template inner product).

Strictly read-only on R01/R02 files; writes outputs ONLY to `real/r03/`.
"""

import csv
import json
import os
import sys
import time
import numpy as np

R03_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_DIR = os.path.dirname(R03_DIR)
DATA_DIR = os.path.join(REAL_DIR, "data")
SCRIPTS_R01_DIR = os.path.join(REAL_DIR, "scripts")
RESULTS_DIR = os.path.join(R03_DIR, "results")
LOGS_DIR = os.path.join(R03_DIR, "logs")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

sys.path.insert(0, SCRIPTS_R01_DIR)
from run_destruction_control import (
    detect_variable_cycle_boundaries,
    estimate_dominant_period,
)

CH_NAMES = [
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
]
FS_HZ = 50.0


def resample_cycle(arr_1d: np.ndarray, n_grid: int = 64) -> np.ndarray:
    L = len(arr_1d)
    if L == 1:
        return np.full(n_grid, float(arr_1d[0]), dtype=np.float64)
    xp = np.linspace(0.0, 1.0, L)
    xnew = np.linspace(0.0, 1.0, n_grid)
    return np.interp(xnew, xp, arr_1d.astype(np.float64))


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    da = a - a.mean()
    db = b - b.mean()
    denom = np.sqrt(float(np.sum(da * da) * np.sum(db * db)))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(da * db) / denom)


def detect_boundaries_subset_diag(x6: np.ndarray, p0: int, ch_indices: list, anchor_ch: int = 0) -> list:
    """Diagnostic mirror of R01 boundary detector restricted to a channel subset."""
    C, T = x6.shape
    xm = (x6.astype(np.float64) - x6.mean(axis=1, keepdims=True)) / (x6.std(axis=1, keepdims=True) + 1e-8)
    s0 = np.convolve(xm[anchor_ch], np.ones(5) / 5.0, mode="same")
    start_b = int(np.argmax(s0[:min(p0, T)]))
    bounds = [start_b]
    min_step = max(20, int(round(0.75 * p0)))
    max_step = min(110, int(round(1.25 * p0)))
    win = min(15, p0 // 3)
    sub = xm[ch_indices]
    while True:
        cur = bounds[-1]
        if cur + min_step + win >= T:
            break
        t_lo = max(0, cur - win // 2)
        t_hi = min(T, t_lo + win)
        tmpl = sub[:, t_lo:t_hi]
        w_len = tmpl.shape[1]
        best_pos = cur + p0
        best_score = -1e18
        lo_cand = cur + min_step
        hi_cand = min(T - w_len, cur + max_step)
        if lo_cand >= hi_cand:
            break
        for pos in range(lo_cand, hi_cand + 1):
            p_lo = max(0, pos - win // 2)
            p_hi = p_lo + w_len
            if p_hi > T:
                continue
            patch = sub[:, p_lo:p_hi]
            sc = float(np.sum(tmpl * patch))
            if sc > best_score:
                best_score = sc
                best_pos = pos
        bounds.append(best_pos)
    return bounds


def main():
    t0 = time.time()
    log_lines = []

    def log(msg: str):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=== R03 Stage 1: R01 Cycle Partitioning Audit (UCI HAR Dev WALKING ONLY) ===")
    manifest = json.load(open(os.path.join(DATA_DIR, "data_manifest.json"), encoding="utf-8"))
    npz = np.load(os.path.join(DATA_DIR, "uci_har_dedup_segments.npz"))

    dev_meta = manifest["dev_segments_meta"]
    walk_meta = [s for s in dev_meta if s["activity_name"] == "WALKING"]
    dev_subjects = sorted(set(s["subject"] for s in walk_meta))
    assert len(dev_subjects) == 21, f"Expected 21 dev subjects, got {len(dev_subjects)}"
    assert len(walk_meta) == 91, f"Expected 91 dev WALKING segments, got {len(walk_meta)}"

    per_seg_rows = []
    ch_consec_r = [[] for _ in range(6)]
    ch_allpair_r = [[] for _ in range(6)]
    ch_first_last_r = [[] for _ in range(6)]
    ch_b_std = [[] for _ in range(6)]
    ch_nat_bjump = [[] for _ in range(6)]
    ch_int_step = [[] for _ in range(6)]
    ch_splice_jump = [[] for _ in range(6)]
    ch_halfshift_r = [[] for _ in range(6)]

    # Compare all-6 boundaries vs ch0-only and vs ch1..5-only
    diff_vs_ch0 = []
    diff_vs_ch15 = []
    exact_match_ch0 = []
    exact_match_ch15 = []

    tot_samples_t = 0
    tot_middle_t = 0
    edge_cases = []

    for s in walk_meta:
        sid = s["seg_id"]
        subj = s["subject"]
        key = f"dev_seg_{sid:04d}_f32"
        assert key.startswith("dev_seg_"), "Non-dev access blocked!"
        x6 = np.ascontiguousarray(npz[key][:6], dtype=np.float32)
        C, T = x6.shape
        assert C == 6

        p0 = estimate_dominant_period(x6)
        bounds = detect_variable_cycle_boundaries(x6, p0)
        M = len(bounds) - 1
        assert M >= 4, f"Unexpected M < 4 on seg {sid}: M={M}"

        lens = np.diff(bounds)
        pref = int(bounds[0])
        suff = int(T - bounds[-1])
        mid_len = int(bounds[-1] - bounds[0])
        tot_samples_t += T
        tot_middle_t += mid_len

        # Normalized signal for phase-lock & waveform repeatability audit
        xm = (x6.astype(np.float64) - x6.mean(axis=1, keepdims=True)) / (x6.std(axis=1, keepdims=True) + 1e-8)

        # Check autocorrelation at p0 and at 2*p0 (if feasible) to diagnose half-stride vs full-stride
        hi_ac = min(85, T // 3)
        ac_p0 = float(np.mean(xm[:, p0:] * xm[:, :-p0]))
        ac_half = float(np.mean(xm[:, p0 // 2:] * xm[:, :-(p0 // 2)])) if p0 // 2 >= 10 else float("nan")
        ac_double = float(np.mean(xm[:, 2 * p0:] * xm[:, :-(2 * p0)])) if 2 * p0 < T - 10 else float("nan")

        seg_consec_r = []
        seg_allpair_r = []
        seg_bstd = []
        seg_first_last_r = []

        for c in range(6):
            # Resample all M cycles
            cyc_rs = np.array([resample_cycle(xm[c, bounds[m]:bounds[m + 1]], 64) for m in range(M)])
            cr = [pearson_r(cyc_rs[m], cyc_rs[m + 1]) for m in range(M - 1)]
            apr = [pearson_r(cyc_rs[m1], cyc_rs[m2]) for m1 in range(M) for m2 in range(m1 + 1, M)]
            flr = pearson_r(cyc_rs[0], cyc_rs[-1])
            bvals = xm[c, bounds]
            bstd = float(np.std(bvals))

            # Half-period shifted control (shift interior cycles by p0//2) to confirm boundary phase locking
            shift = p0 // 2
            hs_r = []
            for m in range(M - 1):
                a_lo, a_hi = bounds[m] + shift, bounds[m + 1] + shift
                b_lo, b_hi = bounds[m + 1], bounds[m + 2]
                if a_hi <= T and b_hi <= T:
                    hs_r.append(pearson_r(resample_cycle(xm[c, a_lo:a_hi], 64), resample_cycle(xm[c, b_lo:b_hi], 64)))

            # Boundary jumps in raw units: natural step across b_m vs internal step vs all non-matching cycle splices
            int_steps = np.abs(np.diff(x6[c].astype(np.float64)))
            nat_bj = [abs(float(x6[c, b]) - float(x6[c, b - 1])) for b in bounds if b > 0]
            splice_bj = []
            for m_prev in range(M):
                end_val = float(x6[c, bounds[m_prev + 1] - 1])
                for m_next in range(M):
                    if m_next != m_prev + 1 and m_next != m_prev:
                        start_val = float(x6[c, bounds[m_next]])
                        splice_bj.append(abs(start_val - end_val))

            ch_consec_r[c].append(float(np.mean(cr)))
            ch_allpair_r[c].append(float(np.mean(apr)))
            ch_first_last_r[c].append(flr)
            ch_b_std[c].append(bstd)
            ch_nat_bjump[c].append(float(np.mean(nat_bj)) if nat_bj else 0.0)
            ch_int_step[c].append(float(np.mean(int_steps)))
            ch_splice_jump[c].append(float(np.mean(splice_bj)) if splice_bj else 0.0)
            if hs_r:
                ch_halfshift_r[c].append(float(np.mean(hs_r)))

            seg_consec_r.append(float(np.mean(cr)))
            seg_allpair_r.append(float(np.mean(apr)))
            seg_bstd.append(bstd)
            seg_first_last_r.append(flr)

        # Compare boundaries with ch0-only and ch1..5-only (same start_b & p0)
        b_ch0 = detect_boundaries_subset_diag(x6, p0, [0], anchor_ch=0)
        b_ch15 = detect_boundaries_subset_diag(x6, p0, [1, 2, 3, 4, 5], anchor_ch=0)
        k0 = min(len(bounds), len(b_ch0))
        k15 = min(len(bounds), len(b_ch15))
        d0 = np.abs(np.array(bounds[:k0]) - np.array(b_ch0[:k0]))
        d15 = np.abs(np.array(bounds[:k15]) - np.array(b_ch15[:k15]))
        diff_vs_ch0.append(float(np.mean(d0)))
        diff_vs_ch15.append(float(np.mean(d15)))
        exact_match_ch0.append(float(np.mean(d0 == 0)))
        exact_match_ch15.append(float(np.mean(d15 == 0)))

        # Check template drift: correlation of local window around b_m with window around start_b
        win = min(15, p0 // 3)
        t0_lo = max(0, bounds[0] - win // 2)
        t0_hi = min(T, t0_lo + win)
        tmpl0 = xm[:, t0_lo:t0_hi].reshape(-1)
        w_len = t0_hi - t0_lo
        b_tmpl0_corrs = []
        for bm in bounds[1:]:
            p_lo = max(0, bm - win // 2)
            p_hi = p_lo + w_len
            if p_hi <= T:
                b_tmpl0_corrs.append(pearson_r(tmpl0, xm[:, p_lo:p_hi].reshape(-1)))

        is_edge = (M < 9) or (p0 < 45) or (T < 500)
        row = {
            "seg_id": sid,
            "subject": subj,
            "T": T,
            "p0": int(p0),
            "p0_sec": round(p0 / FS_HZ, 3),
            "p_max_used": int(hi_ac),
            "ac_at_p0": round(ac_p0, 4),
            "ac_at_half_p0": round(ac_half, 4) if not np.isnan(ac_half) else None,
            "ac_at_2p0": round(ac_double, 4) if not np.isnan(ac_double) else None,
            "M_cycles": int(M),
            "prefix_len": pref,
            "suffix_len": suff,
            "middle_frac": round(mid_len / T, 4),
            "cycle_len_mean": round(float(np.mean(lens)), 3),
            "cycle_len_std": round(float(np.std(lens)), 3),
            "cycle_len_cv": round(float(np.std(lens) / np.mean(lens)), 4),
            "cycle_len_min": int(np.min(lens)),
            "cycle_len_max": int(np.max(lens)),
            "mean_6ch_consec_r": round(float(np.mean(seg_consec_r)), 4),
            "mean_6ch_allpair_r": round(float(np.mean(seg_allpair_r)), 4),
            "mean_6ch_first_last_r": round(float(np.mean(seg_first_last_r)), 4),
            "mean_6ch_boundary_zstd": round(float(np.mean(seg_bstd)), 4),
            "tmpl0_corr_first": round(b_tmpl0_corrs[0], 4) if b_tmpl0_corrs else None,
            "tmpl0_corr_last": round(b_tmpl0_corrs[-1], 4) if b_tmpl0_corrs else None,
            "mean_abs_diff_vs_ch0_only": round(float(np.mean(d0)), 3),
            "mean_abs_diff_vs_ch15_only": round(float(np.mean(d15)), 3),
            "bounds": [int(v) for v in bounds],
        }
        per_seg_rows.append(row)
        if is_edge:
            edge_cases.append(row)

    # Aggregate summaries
    p0s = np.array([r["p0"] for r in per_seg_rows])
    Ms = np.array([r["M_cycles"] for r in per_seg_rows])
    cvs = np.array([r["cycle_len_cv"] for r in per_seg_rows])
    consec_rs = np.array([r["mean_6ch_consec_r"] for r in per_seg_rows])
    allpair_rs = np.array([r["mean_6ch_allpair_r"] for r in per_seg_rows])
    fl_rs = np.array([r["mean_6ch_first_last_r"] for r in per_seg_rows])
    bstds = np.array([r["mean_6ch_boundary_zstd"] for r in per_seg_rows])
    ac_p0s = np.array([r["ac_at_p0"] for r in per_seg_rows])
    t0_first = np.array([r["tmpl0_corr_first"] for r in per_seg_rows if r["tmpl0_corr_first"] is not None])
    t0_last = np.array([r["tmpl0_corr_last"] for r in per_seg_rows if r["tmpl0_corr_last"] is not None])

    per_channel_summary = {}
    for c in range(6):
        per_channel_summary[CH_NAMES[c]] = {
            "channel_idx": c,
            "consec_cycle_r_mean": round(float(np.mean(ch_consec_r[c])), 4),
            "consec_cycle_r_median": round(float(np.median(ch_consec_r[c])), 4),
            "allpair_cycle_r_mean": round(float(np.mean(ch_allpair_r[c])), 4),
            "first_last_cycle_r_mean": round(float(np.mean(ch_first_last_r[c])), 4),
            "halfshift_null_r_mean": round(float(np.mean(ch_halfshift_r[c])), 4),
            "boundary_zstd_mean": round(float(np.mean(ch_b_std[c])), 4),
            "internal_step_abs_mean": round(float(np.mean(ch_int_step[c])), 5),
            "natural_boundary_jump_mean": round(float(np.mean(ch_nat_bjump[c])), 5),
            "permuted_splice_jump_mean": round(float(np.mean(ch_splice_jump[c])), 5),
            "splice_to_natural_jump_ratio": round(
                float(np.mean(ch_splice_jump[c]) / max(1e-12, np.mean(ch_nat_bjump[c]))), 4
            ),
        }

    code_audit = {
        "source_file": "real/scripts/run_destruction_control.py",
        "estimate_dominant_period": {
            "channels_used": "all 6 raw IMU channels (x[:min(6, C)]), per-channel z-scored mean autocorrelation",
            "lag_search_range": "[30, min(85, T // 3)]",
            "known_quirk": "For T < 255 (only seg_0154 with T=128 in Dev WALKING), p_max is clipped to T//3=42, yielding a half-stride/single-step period p0=31 (0.62s) instead of a full gait stride (~55-62 samples, 1.1-1.24s).",
        },
        "detect_variable_cycle_boundaries": {
            "anchor_start_b_channels_used": "SINGLE CHANNEL ONLY: channel 0 (total_acc_x) smoothed by 5-pt moving average argmax over [0, p0)",
            "subsequent_boundaries_channels_used": "ALL 6 raw IMU channels (x[:min(6, C)]), z-scored, sliding template matching with win=min(15, p0//3) over [cur+round(0.75*p0), cur+round(1.25*p0)]",
            "scoring_metric": "Unnormalized inner product np.sum(tmpl * patch) (NOT cosine/Pearson), with drifting template updated to `cur = bounds[-1]` at each step.",
            "note_for_9ch": "If called on 9 channels, x[:min(6, C)] still uses only the first 6 raw IMU channels (not the 3 derived body_acc channels).",
        },
    }

    summary = {
        "n_subjects": len(dev_subjects),
        "n_segments": len(walk_meta),
        "total_timestamps": tot_samples_t,
        "total_values_6ch": tot_samples_t * 6,
        "permuted_middle_timestamps": tot_middle_t,
        "permuted_middle_frac": round(tot_middle_t / tot_samples_t, 4),
        "p0_samples": {
            "min": int(np.min(p0s)),
            "p10": round(float(np.percentile(p0s, 10)), 2),
            "median": round(float(np.median(p0s)), 2),
            "mean": round(float(np.mean(p0s)), 2),
            "max": int(np.max(p0s)),
            "median_sec_at_50hz": round(float(np.median(p0s) / FS_HZ), 3),
        },
        "M_cycles_per_seg": {
            "min": int(np.min(Ms)),
            "median": round(float(np.median(Ms)), 2),
            "mean": round(float(np.mean(Ms)), 2),
            "max": int(np.max(Ms)),
            "count_M_lt_6": int(np.sum(Ms < 6)),
            "count_M_lt_9": int(np.sum(Ms < 9)),
        },
        "cycle_regularity": {
            "within_seg_len_cv_mean": round(float(np.mean(cvs)), 4),
            "within_seg_len_cv_median": round(float(np.median(cvs)), 4),
            "within_seg_len_cv_max": round(float(np.max(cvs)), 4),
            "autocorr_at_p0_mean": round(float(np.mean(ac_p0s)), 4),
            "autocorr_at_p0_min": round(float(np.min(ac_p0s)), 4),
            "consec_cycle_6ch_r_mean": round(float(np.mean(consec_rs)), 4),
            "consec_cycle_6ch_r_median": round(float(np.median(consec_rs)), 4),
            "consec_cycle_6ch_r_min": round(float(np.min(consec_rs)), 4),
            "allpair_cycle_6ch_r_mean": round(float(np.mean(allpair_rs)), 4),
            "first_vs_last_cycle_6ch_r_mean": round(float(np.mean(fl_rs)), 4),
            "boundary_zstd_6ch_mean": round(float(np.mean(bstds)), 4),
            "tmpl0_corr_at_b1_mean": round(float(np.mean(t0_first)), 4),
            "tmpl0_corr_at_bM_mean": round(float(np.mean(t0_last)), 4),
        },
        "all6_vs_subset_boundary_comparison": {
            "mean_abs_shift_all6_vs_ch0_only_samples": round(float(np.mean(diff_vs_ch0)), 3),
            "exact_match_frac_all6_vs_ch0_only": round(float(np.mean(exact_match_ch0)), 4),
            "mean_abs_shift_all6_vs_ch1to5_only_samples": round(float(np.mean(diff_vs_ch15)), 3),
            "exact_match_frac_all6_vs_ch1to5_only": round(float(np.mean(exact_match_ch15)), 4),
        },
        "per_channel": per_channel_summary,
        "edge_cases": edge_cases,
        "code_audit": code_audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    log(f"Loaded {len(walk_meta)} Dev WALKING segments across {len(dev_subjects)} subjects ({tot_samples_t:,} timestamps, {tot_samples_t*6:,} values).")
    log(f"Permuted interior covers {tot_middle_t:,}/{tot_samples_t:,} timestamps ({100*tot_middle_t/tot_samples_t:.2f}%); prefix+suffix frozen = {100*(1-tot_middle_t/tot_samples_t):.2f}%.")
    log(f"p0: min={summary['p0_samples']['min']}, med={summary['p0_samples']['median']} ({summary['p0_samples']['median_sec_at_50hz']}s at 50Hz), max={summary['p0_samples']['max']}")
    log(f"M cycles/seg: min={summary['M_cycles_per_seg']['min']}, med={summary['M_cycles_per_seg']['median']}, mean={summary['M_cycles_per_seg']['mean']}, max={summary['M_cycles_per_seg']['max']} (M<6: {summary['M_cycles_per_seg']['count_M_lt_6']})")
    log(
        f"Cycle quality: autocorr(p0) mean={summary['cycle_regularity']['autocorr_at_p0_mean']:.4f} (min={summary['cycle_regularity']['autocorr_at_p0_min']:.4f}), "
        f"consec_r={summary['cycle_regularity']['consec_cycle_6ch_r_mean']:.4f} (med={summary['cycle_regularity']['consec_cycle_6ch_r_median']:.4f}), "
        f"allpair_r={summary['cycle_regularity']['allpair_cycle_6ch_r_mean']:.4f}, first_last_r={summary['cycle_regularity']['first_vs_last_cycle_6ch_r_mean']:.4f}"
    )
    log(
        f"Boundary phase lock: z-std={summary['cycle_regularity']['boundary_zstd_6ch_mean']:.4f} (vs 1.0 overall), "
        f"tmpl0_corr(b1)={summary['cycle_regularity']['tmpl0_corr_at_b1_mean']:.4f} -> tmpl0_corr(bM)={summary['cycle_regularity']['tmpl0_corr_at_bM_mean']:.4f}"
    )
    log(
        f"Channel-usage check: all6 vs ch0-only mean shift = {summary['all6_vs_subset_boundary_comparison']['mean_abs_shift_all6_vs_ch0_only_samples']:.3f} samples "
        f"(exact match {100*summary['all6_vs_subset_boundary_comparison']['exact_match_frac_all6_vs_ch0_only']:.1f}%); "
        f"all6 vs ch1..5-only mean shift = {summary['all6_vs_subset_boundary_comparison']['mean_abs_shift_all6_vs_ch1to5_only_samples']:.3f} samples "
        f"(exact match {100*summary['all6_vs_subset_boundary_comparison']['exact_match_frac_all6_vs_ch1to5_only']:.1f}%)."
    )
    log("\nPer-channel cycle alignment summary:")
    for cname, cs in per_channel_summary.items():
        log(
            f"  ch{cs['channel_idx']} ({cname:11s}): consec_r={cs['consec_cycle_r_mean']:+.4f}, "
            f"allpair_r={cs['allpair_cycle_r_mean']:+.4f}, halfshift_r={cs['halfshift_null_r_mean']:+.4f}, "
            f"b_zstd={cs['boundary_zstd_mean']:.4f}, nat_jump={cs['natural_boundary_jump_mean']:.5f}, "
            f"splice_jump={cs['permuted_splice_jump_mean']:.5f} (ratio={cs['splice_to_natural_jump_ratio']:.2f}x)"
        )
    log(f"\nEdge cases flagged ({len(edge_cases)} segments):")
    for ec in edge_cases:
        log(
            f"  seg={ec['seg_id']:04d} subj={ec['subject']:2d} T={ec['T']:4d} p0={ec['p0']:2d} (p_max={ec['p_max_used']}) "
            f"M={ec['M_cycles']:2d} ac(p0)={ec['ac_at_p0']:.3f} ac(2*p0)={ec['ac_at_2p0']} consec_r={ec['mean_6ch_consec_r']:.3f}"
        )

    out_json = os.path.join(RESULTS_DIR, "stage1_cycle_audit.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_segment": per_seg_rows}, f, indent=2)

    out_csv = os.path.join(RESULTS_DIR, "stage1_cycle_audit_per_segment.csv")
    csv_cols = [k for k in per_seg_rows[0].keys() if k != "bounds"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in per_seg_rows:
            w.writerow({k: r[k] for k in csv_cols})

    out_log = os.path.join(LOGS_DIR, "stage1_cycle_audit.log")
    with open(out_log, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    log(f"\n[Stage 1] Completed in {time.time() - t0:.2f}s. Saved {out_json} and {out_csv}.")


if __name__ == "__main__":
    main()

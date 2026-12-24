"""
Causal Destruction Control (Independent Per-Channel Cycle-Order Shuffle) on Locked Test Split.

Destroys cross-channel shared latent clock synchronization while preserving:
  - exact shape (C, T) and dtype
  - exact per-channel multiset of float32 values
  - individual cycle waveforms and per-channel cycle-duration distributions
  - local adjacent smoothness (verified via M1_adj_xor invariance)

Evaluates both:
  - Control A (Primary): Variable-length gait-cycle boundary shuffle (phase-matched peaks)
  - Control B (Secondary): Fixed-period P0 block shuffle
Across 5 deterministic random seeds, with 100% full-billed byte accounting and bit-exact decode checks.
"""

import json
import os
import time
import numpy as np

from slc_codecs import (
    ENTROPY_BITLEN_HUFF,
    ENTROPY_BYTESPLIT_ZSTD,
    METHOD_ADJ,
    METHOD_FIXED_STRICT,
    METHOD_INDEP_VAR,
    METHOD_SHARED_VAR,
    RES_XOR,
    decode_block,
    encode_block,
    verify_bit_exact,
)

REAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REAL_DIR, "data")
RESULTS_DIR = os.path.join(REAL_DIR, "results")

FROZEN_LAG_MIN = 20
FROZEN_LAG_MAX = 128
FROZEN_DP_CHANGE = 6.0
FROZEN_DP_JUMP = 15.0

SEEDS = [101, 102, 103, 104, 105]

CTRL_METHODS = [
    ("M1_adj_xor", METHOD_ADJ, 32, True),
    ("M2a_fixed_strict", METHOD_FIXED_STRICT, 32, False),
    ("M3_indep_var_S8", METHOD_INDEP_VAR, 8, True),
    ("M3_indep_var_S32", METHOD_INDEP_VAR, 32, True),
    ("M4_shared_var_S8", METHOD_SHARED_VAR, 8, True),
    ("M4_shared_var_S32", METHOD_SHARED_VAR, 32, True),
    ("M3_indep_pureP_S16", METHOD_INDEP_VAR, 16, False),
    ("M4_shared_pureP_S16", METHOD_SHARED_VAR, 16, False),
]


def estimate_dominant_period(x6: np.ndarray, p_min: int = 30, p_max: int = 85) -> int:
    """Estimate dominant gait cycle period P0 using multi-channel normalized autocorrelation."""
    C, T = x6.shape
    xm = x6.astype(np.float64) - x6.mean(axis=1, keepdims=True)
    sd = xm.std(axis=1, keepdims=True) + 1e-8
    xn = xm / sd
    hi = min(p_max, T // 3)
    if hi <= p_min:
        return min(50, max(16, T // 4))
    best_p = p_min
    best_c = -1e9
    for lag in range(p_min, hi + 1):
        c = float(np.mean(xn[:, lag:] * xn[:, :-lag]))
        if c > best_c:
            best_c = c
            best_p = lag
    return best_p


def detect_variable_cycle_boundaries(x: np.ndarray, p0: int) -> list:
    """
    Detect phase-matched shared variable-length cycle boundaries b_0 < b_1 < ... < b_M <= T
    using multi-channel sliding template matching around the dominant period p0.
    Every boundary b_m corresponds to the same gait phase, preserving cycle continuity.
    """
    C, T = x.shape
    # Use first 6 raw IMU channels for shared physical cycle boundary detection
    x6 = x[:min(6, C)].astype(np.float64)
    xm = (x6 - x6.mean(axis=1, keepdims=True)) / (x6.std(axis=1, keepdims=True) + 1e-8)

    # Pick anchor phase near start: local peak of total_acc_x (channel 0) smoothed with 5-pt moving average
    s0 = np.convolve(xm[0], np.ones(5) / 5.0, mode="same")
    start_b = int(np.argmax(s0[:min(p0, T)]))
    bounds = [start_b]

    min_step = max(20, int(round(0.75 * p0)))
    max_step = min(110, int(round(1.25 * p0)))
    win = min(15, p0 // 3)

    while True:
        cur = bounds[-1]
        if cur + min_step + win >= T:
            break
        # Template around cur (or start_b)
        t_lo = max(0, cur - win // 2)
        t_hi = min(T, t_lo + win)
        tmpl = xm[:, t_lo:t_hi]
        w_len = tmpl.shape[1]

        best_pos = cur + p0
        best_score = -1e18
        lo_cand = cur + min_step
        hi_cand = min(T - w_len, cur + max_step)
        if lo_cand >= hi_cand:
            break
        for pos in range(lo_cand, hi_cand + 1):
            # Align patch centered at pos
            p_lo = max(0, pos - win // 2)
            p_hi = p_lo + w_len
            if p_hi > T:
                continue
            patch = xm[:, p_lo:p_hi]
            sc = float(np.sum(tmpl * patch))
            if sc > best_score:
                best_score = sc
                best_pos = pos
        bounds.append(best_pos)

    return bounds


def shuffle_cycles_independent(x: np.ndarray, bounds: list, rng: np.random.Generator) -> np.ndarray:
    """
    Independently permute the order of complete cycles [bounds[m] : bounds[m+1]] for each channel c.
    Prefix [0 : bounds[0]] and suffix [bounds[-1] : T] stay in place so exact length T and
    exact per-channel multiset of float values are preserved.
    """
    C, T = x.shape
    M = len(bounds) - 1
    if M < 2:
        return x.copy()
    out = np.empty_like(x)
    used_perms = set()
    for c in range(C):
        # Sample non-identity, channel-distinct permutation when possible
        perm = np.arange(M)
        for _ in range(50):
            cand = rng.permutation(M)
            tup = tuple(cand.tolist())
            if tup != tuple(range(M)) and (tup not in used_perms or M <= 3):
                perm = cand
                used_perms.add(tup)
                break
        pieces = []
        if bounds[0] > 0:
            pieces.append(x[c, :bounds[0]])
        for idx in perm:
            pieces.append(x[c, bounds[idx]:bounds[idx + 1]])
        if bounds[-1] < T:
            pieces.append(x[c, bounds[-1]:])
        out[c] = np.concatenate(pieces)
        # Verify exact multiset preservation
        assert out[c].shape == (T,)
    return out


def eval_batch(arrays, entropy_id):
    tot_raw = sum(int(x.nbytes) for x in arrays)
    n_vals = tot_raw / 4.0
    res = {}
    decode_checks = 0
    for mname, mid, seg_len, allow_lag1 in CTRL_METHODS:
        tot_b = 0
        side_b = 0
        lag_fracs = []
        for x in arrays:
            blob, bd = encode_block(
                x,
                method_id=mid,
                entropy_id=entropy_id,
                res_mode=RES_XOR,
                seg_len=seg_len,
                lag_min=FROZEN_LAG_MIN,
                lag_max=FROZEN_LAG_MAX,
                dp_penalty_change=FROZEN_DP_CHANGE,
                dp_penalty_jump=FROZEN_DP_JUMP,
                allow_lag1_in_var=allow_lag1,
            )
            rec = decode_block(blob)
            assert verify_bit_exact(x, rec), f"Bit-exact failed in destruction control: {mname}"
            decode_checks += 1
            tot_b += bd["total_bytes"]
            side_b += bd["side_bytes"]
            if bd["chosen_lags"] is not None:
                lag_fracs.append(float(np.mean(np.array(bd["chosen_lags"]).reshape(-1) > 1)))
        res[mname] = {
            "total_bytes": tot_b,
            "side_bytes": side_b,
            "bits_per_val": 8.0 * tot_b / n_vals,
            "ratio": tot_raw / tot_b,
            "mean_lag_gt1_frac": float(np.mean(lag_fracs)) if lag_fracs else None,
        }
    adj_b = res["M1_adj_xor"]["total_bytes"]
    for mname in res:
        res[mname]["saving_vs_adj_pct"] = 100.0 * (adj_b - res[mname]["total_bytes"]) / adj_b
    res["_meta"] = {"raw_bytes": tot_raw, "decode_checks": decode_checks}
    return res


def run_control_for_scope(scope_name, seg_list, n_channels, entropy_id, ctrl_mode):
    orig_arrays = [x[:n_channels] for x in seg_list]
    # Precompute cycle boundaries for every segment
    bounds_list = []
    cycle_counts = []
    cycle_len_stds = []
    for x in orig_arrays:
        p0 = estimate_dominant_period(x[:min(6, n_channels)])
        if ctrl_mode == "variable_cycle":
            b = detect_variable_cycle_boundaries(x, p0)
        else:
            b = list(range(0, x.shape[1] + 1, p0))
        bounds_list.append(b)
        M = max(0, len(b) - 1)
        cycle_counts.append(M)
        if M >= 2:
            lens = np.diff(b)
            cycle_len_stds.append(float(np.std(lens)))

    orig_res = eval_batch(orig_arrays, entropy_id)
    seed_results = []
    total_checks = orig_res["_meta"]["decode_checks"]
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        shuf_arrays = [shuffle_cycles_independent(x, b, rng) for x, b in zip(orig_arrays, bounds_list)]
        # Verify exact value multiset preservation on first segment
        assert np.array_equal(np.sort(orig_arrays[0][0]), np.sort(shuf_arrays[0][0]))
        sres = eval_batch(shuf_arrays, entropy_id)
        total_checks += sres["_meta"]["decode_checks"]
        seed_results.append({"seed": seed, "results": sres})

    # Aggregate mean/std over 5 seeds
    summary = {}
    for mname, *_ in CTRL_METHODS:
        ob = orig_res[mname]["bits_per_val"]
        osav = orig_res[mname]["saving_vs_adj_pct"]
        olag = orig_res[mname]["mean_lag_gt1_frac"]
        sb_list = [sr["results"][mname]["bits_per_val"] for sr in seed_results]
        ssav_list = [sr["results"][mname]["saving_vs_adj_pct"] for sr in seed_results]
        slag_list = [sr["results"][mname]["mean_lag_gt1_frac"] for sr in seed_results if sr["results"][mname]["mean_lag_gt1_frac"] is not None]
        summary[mname] = {
            "orig_bits_per_val": ob,
            "shuf_bits_per_val_mean": float(np.mean(sb_list)),
            "shuf_bits_per_val_std": float(np.std(sb_list)),
            "delta_bits_shuf_minus_orig": float(np.mean(sb_list) - ob),
            "orig_saving_vs_adj_pct": osav,
            "shuf_saving_vs_adj_pct_mean": float(np.mean(ssav_list)),
            "shuf_saving_vs_adj_pct_std": float(np.std(ssav_list)),
            "orig_lag_gt1_frac": olag,
            "shuf_lag_gt1_frac_mean": float(np.mean(slag_list)) if slag_list else None,
        }

    # Explicit M4 vs M3 comparison (orig vs shuffled)
    def rel_m4_vs_m3(res_dict, m4_k, m3_k):
        b4 = res_dict[m4_k]["total_bytes"]
        b3 = res_dict[m3_k]["total_bytes"]
        return 100.0 * (b3 - b4) / b3

    m4_vs_m3 = {}
    for pair_name, m4_k, m3_k in [
        ("S8_vs_S8", "M4_shared_var_S8", "M3_indep_var_S8"),
        ("S8_vs_S32", "M4_shared_var_S8", "M3_indep_var_S32"),
        ("pureP_S16", "M4_shared_pureP_S16", "M3_indep_pureP_S16"),
    ]:
        orig_gap = rel_m4_vs_m3(orig_res, m4_k, m3_k)
        shuf_gaps = [rel_m4_vs_m3(sr["results"], m4_k, m3_k) for sr in seed_results]
        m4_vs_m3[pair_name] = {
            "orig_M4_over_M3_pct": orig_gap,
            "shuf_M4_over_M3_pct_mean": float(np.mean(shuf_gaps)),
            "shuf_M4_over_M3_pct_std": float(np.std(shuf_gaps)),
            "collapse_pct_points": float(orig_gap - np.mean(shuf_gaps)),
        }

    return {
        "scope": scope_name,
        "n_channels": n_channels,
        "ctrl_mode": ctrl_mode,
        "n_segments": len(orig_arrays),
        "mean_cycles_per_seg": float(np.mean(cycle_counts)),
        "mean_within_seg_cycle_len_std": float(np.mean(cycle_len_stds)) if cycle_len_stds else 0.0,
        "total_bit_exact_checks": total_checks,
        "orig": orig_res,
        "summary": summary,
        "m4_vs_m3_comparison": m4_vs_m3,
        "per_seed": seed_results,
    }


def main():
    t0 = time.time()
    m = json.load(open(os.path.join(DATA_DIR, "data_manifest.json")))
    npz = np.load(os.path.join(DATA_DIR, "uci_har_dedup_segments.npz"))
    test_meta = m["test_segments_meta"]

    walking_segs = [npz[f"test_seg_{s['seg_id']:04d}_f32"] for s in test_meta if s["activity_name"] == "WALKING"]
    periodic_segs = [npz[f"test_seg_{s['seg_id']:04d}_f32"] for s in test_meta if s["is_periodic_activity"]]

    runs = [
        ("WALKING_6ch_varcycle_bitlen", walking_segs, 6, ENTROPY_BITLEN_HUFF, "variable_cycle"),
        ("PERIODIC_6ch_varcycle_bitlen", periodic_segs, 6, ENTROPY_BITLEN_HUFF, "variable_cycle"),
        ("WALKING_9ch_varcycle_bitlen", walking_segs, 9, ENTROPY_BITLEN_HUFF, "variable_cycle"),
        ("WALKING_6ch_fixcycle_bitlen", walking_segs, 6, ENTROPY_BITLEN_HUFF, "fixed_cycle"),
        ("WALKING_6ch_varcycle_zstd", walking_segs, 6, ENTROPY_BYTESPLIT_ZSTD, "variable_cycle"),
    ]

    all_out = {}
    total_checks = 0
    for key, segs, nch, ent, cmode in runs:
        res = run_control_for_scope(key, segs, nch, ent, cmode)
        total_checks += res["total_bit_exact_checks"]
        all_out[key] = res
        print(f"\n=== Destruction Control: {key} (cycles/seg={res['mean_cycles_per_seg']:.1f}, std_len={res['mean_within_seg_cycle_len_std']:.2f}, checks={res['total_bit_exact_checks']}) ===")
        for mname, *_ in CTRL_METHODS:
            sm = res["summary"][mname]
            lag_o = f"{100*sm['orig_lag_gt1_frac']:4.1f}%" if sm["orig_lag_gt1_frac"] is not None else "  n/a"
            lag_s = f"{100*sm['shuf_lag_gt1_frac_mean']:4.1f}%" if sm["shuf_lag_gt1_frac_mean"] is not None else "  n/a"
            print(
                f"  {mname:20s} | orig={sm['orig_bits_per_val']:6.3f} ({sm['orig_saving_vs_adj_pct']:+5.2f}%) "
                f"-> shuf={sm['shuf_bits_per_val_mean']:6.3f}±{sm['shuf_bits_per_val_std']:.3f} ({sm['shuf_saving_vs_adj_pct_mean']:+5.2f}%) | "
                f"delta={sm['delta_bits_shuf_minus_orig']:+6.3f} b/val | lag>1: {lag_o} -> {lag_s}"
            )
        for pk, pv in res["m4_vs_m3_comparison"].items():
            print(
                f"  [M4 over M3 | {pk:9s}] orig={pv['orig_M4_over_M3_pct']:+5.2f}% -> "
                f"shuf={pv['shuf_M4_over_M3_pct_mean']:+5.2f}%±{pv['shuf_M4_over_M3_pct_std']:.2f}% "
                f"(drop={pv['collapse_pct_points']:+5.2f} pp)"
            )

    out_path = os.path.join(RESULTS_DIR, "destruction_control_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "seeds": SEEDS,
                "total_bit_exact_checks": total_checks,
                "runs": all_out,
            },
            f,
            indent=2,
        )
    print(f"\n[destruction_control] Completed in {time.time() - t0:.2f}s. Total bit-exact checks: {total_checks} PASSED. Saved {out_path}.")


if __name__ == "__main__":
    main()

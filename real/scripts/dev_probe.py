import json
import os
import time
import numpy as np
from numba import njit

REAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REAL_DIR, "data")


@njit
def bitlen_u32(v):
    if v == 0:
        return 0
    n = 0
    while v > 0:
        v >>= 1
        n += 1
    return n


@njit
def ord_u32(bits):
    if (bits & np.uint32(0x80000000)) != 0:
        return ~bits
    else:
        return bits ^ np.uint32(0x80000000)


@njit
def zigzag_u32(diff_u32):
    # diff_u32 is modular uint32 difference treated as signed int32
    s = np.int32(diff_u32)
    return np.uint32((s << 1) ^ (s >> 31))


@njit
def eval_segment_costs_u32(u, max_lag, seg_len, mode):
    """
    u: (C, T) uint32 (raw IEEE-754 bits for mode=0 XOR, or ord_u32 for mode=1 ZigZag-Delta)
    Returns cost_table: (K, C, max_lag + 1) of total bit_length for each segment k, channel c, lag L in 1..max_lag.
    (lag 0 unused).
    """
    C, T = u.shape
    K = (T + seg_len - 1) // seg_len
    costs = np.zeros((K, C, max_lag + 1), dtype=np.int64)
    for k in range(K):
        t0 = k * seg_len
        t1 = min(T, t0 + seg_len)
        for c in range(C):
            for L in range(1, max_lag + 1):
                tot = 0
                for t in range(t0, t1):
                    if t == 0:
                        r = u[c, 0]
                    else:
                        prev_idx = t - L if t >= L else t - 1
                        if mode == 0:
                            r = u[c, t] ^ u[c, prev_idx]
                        else:
                            r = zigzag_u32(u[c, t] - u[c, prev_idx])
                    tot += bitlen_u32(r)
                costs[k, c, L] = tot
    return costs


def to_ord_u32(u):
    sign = (u & np.uint32(0x80000000)) != 0
    out = np.where(sign, ~u, u ^ np.uint32(0x80000000))
    return out.astype(np.uint32)


def main():
    t0 = time.time()
    m = json.load(open(os.path.join(DATA_DIR, "data_manifest.json")))
    npz = np.load(os.path.join(DATA_DIR, "uci_har_dedup_segments.npz"))

    # Warm up numba
    dummy = np.zeros((2, 32), dtype=np.uint32)
    _ = eval_segment_costs_u32(dummy, 8, 16, 0)

    max_lag = 128
    seg_len = 32
    print(f"Probing DEV split (seg_len={seg_len}, max_lag={max_lag}, 6 raw IMU channels, float32):")

    for mode, mode_name in [(0, "IEEE754-XOR"), (1, "OrdUint-ZigZagDelta")]:
        print(f"\n=== Residual Mode: {mode_name} ===")
        for act in ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]:
            segs = [s for s in m["dev_segments_meta"] if s["activity_name"] == act]
            tot_vals = 0
            tot_adj = 0
            tot_fix_shared = 0
            tot_fix_indep = 0
            tot_var_indep = 0
            tot_var_shared = 0
            chosen_shared_lags = []

            for s in segs:
                x = npz[f"dev_seg_{s['seg_id']:04d}_f32"][:6]  # (6, T)
                u = x.view(np.uint32)
                if mode == 1:
                    u = to_ord_u32(u)
                C, T = u.shape
                L_cap = min(max_lag, T - 1)
                costs = eval_segment_costs_u32(u, L_cap, seg_len, mode)  # (K, C, L_cap+1)
                K = costs.shape[0]
                tot_vals += C * T

                # Adjacent (L=1)
                tot_adj += int(costs[:, :, 1].sum())

                # Fixed shared lag across whole block (1..L_cap)
                block_shared = costs[:, :, 1:].sum(axis=(0, 1))
                tot_fix_shared += int(block_shared.min())

                # Fixed per-channel lag across whole block
                block_ch = costs[:, :, 1:].sum(axis=0)  # (C, L_cap)
                tot_fix_indep += int(block_ch.min(axis=1).sum())

                # Independent variable lag per segment per channel (ignoring path bits for probe)
                tot_var_indep += int(costs[:, :, 1:].min(axis=2).sum())

                # Shared variable lag per segment across all C channels (ignoring path bits for probe)
                seg_shared = costs[:, :, 1:].sum(axis=1)  # (K, L_cap)
                best_lags = np.argmin(seg_shared, axis=1) + 1
                tot_var_shared += int(seg_shared.min(axis=1).sum())
                chosen_shared_lags.extend(best_lags.tolist())

            # Raw bitlen/value (before adding bitlen-header or lag-path overhead)
            b_adj = tot_adj / tot_vals
            b_fix_s = tot_fix_shared / tot_vals
            b_fix_i = tot_fix_indep / tot_vals
            b_var_i = tot_var_indep / tot_vals
            b_var_s = tot_var_shared / tot_vals
            # Estimate path overhead roughly (~6 bits/seg for shared, ~6*C bits/seg for indep)
            n_segs_total = sum((s["length"] + seg_len - 1) // seg_len for s in segs)
            ov_shared = (n_segs_total * 6.0) / tot_vals
            ov_indep = (n_segs_total * 6.0 * 6.0) / tot_vals
            pct_lag1 = 100.0 * sum(1 for L in chosen_shared_lags if L == 1) / len(chosen_shared_lags)
            med_lag_gt1 = float(np.median([L for L in chosen_shared_lags if L > 1])) if any(L > 1 for L in chosen_shared_lags) else 0.0
            print(
                f"  {act:20s} | adj={b_adj:.3f} | fixS={b_fix_s:.3f} | fixI={b_fix_i:.3f} | "
                f"varS={b_var_s:.3f} (+{ov_shared:.3f}={b_var_s+ov_shared:.3f}) | "
                f"varI={b_var_i:.3f} (+{ov_indep:.3f}={b_var_i+ov_indep:.3f}) | "
                f"lag1%={pct_lag1:4.1f}% medL>1={med_lag_gt1:4.1f}"
            )
    print(f"\nElapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()

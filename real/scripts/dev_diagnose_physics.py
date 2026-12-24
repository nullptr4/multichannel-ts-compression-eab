import json
import os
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
def eval_mse_and_xor(x, u, max_lag, seg_len):
    C, T = x.shape
    K = (T + seg_len - 1) // seg_len
    mse_c = np.zeros((K, C, max_lag + 1), dtype=np.float64)
    xor_c = np.zeros((K, C, max_lag + 1), dtype=np.int64)
    for k in range(K):
        t0 = k * seg_len
        t1 = min(T, t0 + seg_len)
        for c in range(C):
            for L in range(1, max_lag + 1):
                s_mse = 0.0
                s_xor = 0
                for t in range(t0, t1):
                    if t == 0:
                        d = float(x[c, 0])
                        r = u[c, 0]
                    else:
                        p = t - L if t >= L else t - 1
                        d = float(x[c, t]) - float(x[c, p])
                        r = u[c, t] ^ u[c, p]
                    s_mse += d * d
                    s_xor += bitlen_u32(r)
                mse_c[k, c, L] = s_mse
                xor_c[k, c, L] = s_xor
    return mse_c, xor_c


def main():
    m = json.load(open(os.path.join(DATA_DIR, "data_manifest.json")))
    npz = np.load(os.path.join(DATA_DIR, "uci_har_dedup_segments.npz"))
    chs = m["channels_9"]

    # Check WALKING segments in dev
    walk_segs = [s for s in m["dev_segments_meta"] if s["activity_name"] == "WALKING"]
    print(f"Dev WALKING segments: {len(walk_segs)}")

    # 1. Per-channel RMSE and XOR bitlen: adj (L=1) vs best fixed periodic (L>=25) vs best varS (L>=25) vs best varS (L>=1)
    for seg_len in [8, 16, 32, 64]:
        tot_n = 0
        sse_adj = np.zeros(9)
        sse_fixP = np.zeros(9)
        sse_varS_P = np.zeros(9)
        sse_varS_all = np.zeros(9)
        xor_adj = 0
        xor_fixP = 0
        xor_varS_P = 0
        xor_varS_all = 0
        xor_varI_P = 0
        xor_varI_all = 0
        n_segs_tot = 0

        for s in walk_segs:
            x = npz[f"dev_seg_{s['seg_id']:04d}_f32"]  # (9, T)
            x6 = x[:6]
            u6 = x6.view(np.uint32)
            C, T = x6.shape
            L_cap = min(128, T - 1)
            mse_c, xor_c = eval_mse_and_xor(x6, u6, L_cap, seg_len)
            K = mse_c.shape[0]
            tot_n += T
            n_segs_tot += K

            # Adj
            sse_adj[:6] += mse_c[:, :, 1].sum(axis=0)
            xor_adj += int(xor_c[:, :, 1].sum())

            # Fixed periodic L in [25, L_cap]
            L_fixP = int(np.argmin(xor_c[:, :, 25:].sum(axis=(0, 1)))) + 25
            sse_fixP[:6] += mse_c[:, :, L_fixP].sum(axis=0)
            xor_fixP += int(xor_c[:, :, L_fixP].sum())

            # VarS periodic L in [25, L_cap]
            lags_P = np.argmin(xor_c[:, :, 25:].sum(axis=1), axis=1) + 25
            for k in range(K):
                sse_varS_P[:6] += mse_c[k, :, lags_P[k]]
                xor_varS_P += int(xor_c[k, :, lags_P[k]].sum())

            # VarS all L in [1, L_cap]
            lags_all = np.argmin(xor_c[:, :, 1:].sum(axis=1), axis=1) + 1
            for k in range(K):
                sse_varS_all[:6] += mse_c[k, :, lags_all[k]]
                xor_varS_all += int(xor_c[k, :, lags_all[k]].sum())

            # VarI periodic and all
            xor_varI_P += int(xor_c[:, :, 25:].min(axis=2).sum())
            xor_varI_all += int(xor_c[:, :, 1:].min(axis=2).sum())

        denom = 6 * tot_n
        ov_s = (n_segs_tot * 6.0) / denom
        ov_i = (n_segs_tot * 36.0) / denom
        print(
            f"seg_len={seg_len:2d} | RMSE(adj={np.sqrt(sse_adj[:6].sum()/denom):.4f}, "
            f"fixP={np.sqrt(sse_fixP[:6].sum()/denom):.4f}, varS_P={np.sqrt(sse_varS_P[:6].sum()/denom):.4f}, "
            f"varS_all={np.sqrt(sse_varS_all[:6].sum()/denom):.4f}) | "
            f"XOR bits/val: adj={xor_adj/denom:.3f}, fixP={xor_fixP/denom:.3f}, "
            f"varS_P={xor_varS_P/denom:.3f}(+{ov_s:.3f}), varI_P={xor_varI_P/denom:.3f}(+{ov_i:.3f}), "
            f"varS_all={xor_varS_all/denom:.3f}(+{ov_s:.3f}), varI_all={xor_varI_all/denom:.3f}(+{ov_i:.3f})"
        )

    # Also check: what does a single WALKING segment's lag trajectory look like across channels?
    s = walk_segs[0]
    x6 = npz[f"dev_seg_{s['seg_id']:04d}_f32"][:6]
    u6 = x6.view(np.uint32)
    mse_c, xor_c = eval_mse_and_xor(x6, u6, 128, 32)
    print(f"\nSample WALKING seg {s['seg_id']} (subj={s['subject']}, T={x6.shape[1]}):")
    # Compare best MSE lag per channel vs shared
    for k in range(min(15, mse_c.shape[0])):
        ch_lags = [int(np.argmin(mse_c[k, c, 25:])) + 25 for c in range(6)]
        sh_lag = int(np.argmin(mse_c[k, :, 25:].sum(axis=0))) + 25
        # Also compare RMSE(adj) vs RMSE(sh_lag)
        r_adj = np.sqrt(mse_c[k, :, 1].mean() / 32.0)
        r_sh = np.sqrt(mse_c[k, :, sh_lag].mean() / 32.0)
        print(f"  seg {k:2d}: shared_lag={sh_lag:3d} ch_lags={ch_lags} | rmse_adj={r_adj:.4f} rmse_sh={r_sh:.4f}")


if __name__ == "__main__":
    main()

"""
Quantitative root-cause diagnosis of why lossless savings on UCI HAR float32 are ~0.2% - 1.1%:
  1. Per-bit-plane Shannon entropy (bit 31 MSB down to bit 0 LSB) for M0_raw, M1_adj_xor, M4_shared_var_S8.
  2. Signal-level RMSE reduction vs theoretical log2(RMSE_adj / RMSE_shared) bit savings.
  3. Exact breakdown of incompressible mantissa noise floor vs predictable upper bits.
"""

import json
import os
import numpy as np

from slc_codecs import (
    METHOD_ADJ,
    METHOD_SHARED_VAR,
    RES_XOR,
    _apply_predictor_u32,
    _segment_costs_u32,
    _viterbi_lag_path,
)

REAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REAL_DIR, "data")
RESULTS_DIR = os.path.join(REAL_DIR, "results")


def bitplane_entropies_u32(u_list):
    all_u = np.concatenate([u.reshape(-1) for u in u_list])
    n = len(all_u)
    ents = []
    p1s = []
    for bit in range(31, -1, -1):
        ones = int(np.count_nonzero((all_u >> np.uint32(bit)) & np.uint32(1)))
        p1 = ones / n
        p0 = 1.0 - p1
        h = 0.0
        if p1 > 0:
            h -= p1 * np.log2(p1)
        if p0 > 0:
            h -= p0 * np.log2(p0)
        ents.append(h)
        p1s.append(p1)
    return ents, p1s  # ordered MSB (31) -> LSB (0)


def main():
    m = json.load(open(os.path.join(DATA_DIR, "data_manifest.json")))
    npz = np.load(os.path.join(DATA_DIR, "uci_har_dedup_segments.npz"))
    test_meta = m["test_segments_meta"]

    out = {}
    for scope_name, pred in [
        ("WALKING", lambda s: s["activity_name"] == "WALKING"),
        ("PERIODIC", lambda s: s["is_periodic_activity"]),
    ]:
        segs = [npz[f"test_seg_{s['seg_id']:04d}_f32"][:6] for s in test_meta if pred(s)]
        raw_u = []
        adj_r = []
        m4_r = []
        sse_adj = 0.0
        sse_m4 = 0.0
        sse_sig = 0.0
        n_pts = 0

        for x in segs:
            C, T = x.shape
            u = np.ascontiguousarray(x.view(np.uint32))
            raw_u.append(u)

            # Adj (L=1)
            K = (T + 7) // 8
            lt_adj = np.ones((C, K), dtype=np.int32)
            r1 = _apply_predictor_u32(u, lt_adj, 8, RES_XOR)
            adj_r.append(r1)

            # M4_S8 (frozen dev params: S=8, Lmin=20, Lmax=128, dp=(6,15))
            L_cap = min(128, T - 1)
            cand = np.unique(np.concatenate([np.array([1], dtype=np.int32), np.arange(min(20, L_cap), L_cap + 1, dtype=np.int32)]))
            costs = _segment_costs_u32(u, cand, 8, RES_XOR)
            path = _viterbi_lag_path(costs.sum(axis=1), cand, 6.0, 15.0)
            lt_m4 = np.broadcast_to(path.reshape(1, K), (C, K)).copy()
            r4 = _apply_predictor_u32(u, lt_m4, 8, RES_XOR)
            m4_r.append(r4)

            # Signal RMSE comparison (t >= 1)
            xf = x.astype(np.float64)
            sse_sig += float(np.sum((xf - xf.mean(axis=1, keepdims=True)) ** 2))
            sse_adj += float(np.sum((xf[:, 1:] - xf[:, :-1]) ** 2))
            # M4 float diff
            diff4 = np.zeros_like(xf)
            for t in range(1, T):
                L = int(path[t // 8])
                p = t - L if t >= L else t - 1
                diff4[:, t] = xf[:, t] - xf[:, p]
            sse_m4 += float(np.sum(diff4[:, 1:] ** 2))
            n_pts += C * (T - 1)

        ent_raw, _ = bitplane_entropies_u32(raw_u)
        ent_adj, _ = bitplane_entropies_u32(adj_r)
        ent_m4, _ = bitplane_entropies_u32(m4_r)

        rmse_sig = np.sqrt(sse_sig / n_pts)
        rmse_adj = np.sqrt(sse_adj / n_pts)
        rmse_m4 = np.sqrt(sse_m4 / n_pts)
        theo_bit_gain = float(np.log2(rmse_adj / rmse_m4)) if rmse_m4 > 0 else 0.0

        # Sum of marginal bit-plane entropies in top 14 bits (31..18) vs bottom 18 bits (17..0)
        # Note: index 0 is bit 31, index 13 is bit 18, index 14..31 are bits 17..0
        out[scope_name] = {
            "rmse_signal_std": float(rmse_sig),
            "rmse_adj_L1": float(rmse_adj),
            "rmse_m4_S8": float(rmse_m4),
            "rmse_reduction_pct": float(100.0 * (rmse_adj - rmse_m4) / rmse_adj),
            "theoretical_gaussian_bit_gain_log2_rmse_ratio": theo_bit_gain,
            "bitplane_entropy_sum_all32": {
                "raw": float(sum(ent_raw)),
                "adj": float(sum(ent_adj)),
                "m4_S8": float(sum(ent_m4)),
            },
            "bitplane_entropy_sum_top14_bits_31_to_18": {
                "raw": float(sum(ent_raw[:14])),
                "adj": float(sum(ent_adj[:14])),
                "m4_S8": float(sum(ent_m4[:14])),
            },
            "bitplane_entropy_sum_low18_bits_17_to_0": {
                "raw": float(sum(ent_raw[14:])),
                "adj": float(sum(ent_adj[14:])),
                "m4_S8": float(sum(ent_m4[14:])),
            },
            "bitplane_entropies_msb_to_lsb": {
                "raw": [round(v, 4) for v in ent_raw],
                "adj": [round(v, 4) for v in ent_adj],
                "m4_S8": [round(v, 4) for v in ent_m4],
            },
        }
        print(f"\n=== Ceiling Diagnosis: {scope_name} (test, 6ch, f32) ===")
        print(f"  Signal STD={rmse_sig:.4f} | RMSE(Adj)={rmse_adj:.4f} -> RMSE(M4_S8)={rmse_m4:.4f} (reduction={out[scope_name]['rmse_reduction_pct']:+.2f}%)")
        print(f"  Theoretical log2(RMSE_adj / RMSE_m4) = {theo_bit_gain:+.4f} bits/val")
        print(f"  Sum of marginal bit-plane entropies (all 32 bits): raw={sum(ent_raw):.3f}, adj={sum(ent_adj):.3f}, m4={sum(ent_m4):.3f}")
        print(f"  Top 14 bits (sign+exp+top5 mantissa, bits 31..18): raw={sum(ent_raw[:14]):.3f}, adj={sum(ent_adj[:14]):.3f}, m4={sum(ent_m4[:14]):.3f}")
        print(f"  Low 18 bits (fine mantissa, bits 17..0, max=18.0): raw={sum(ent_raw[14:]):.3f}, adj={sum(ent_adj[14:]):.3f}, m4={sum(ent_m4[14:]):.3f}")

    out_path = os.path.join(RESULTS_DIR, "ceiling_diagnosis.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()

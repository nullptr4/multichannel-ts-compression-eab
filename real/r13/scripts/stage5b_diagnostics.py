"""
R13 Stage 5b: Mechanism Diagnostics (Lack-of-History Window Check,
Seasonal/Yearly Appliance Activity Breakdown, and Counterexample Inspection).
"""

import csv
import json
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

R13_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R13_DIR.parent
DATA_DIR = R13_DIR / "data"
RESULTS_DIR = R13_DIR / "results"

sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "scripts"))
import task3_eval_mitbih as r02


def main():
    npz = np.load(DATA_DIR / "blocks_int16.npz")
    blocks = npz["blocks"]
    with open(DATA_DIR / "blocks_index.csv", "r", encoding="utf-8") as f:
        meta = list(csv.DictReader(f))
    with open(RESULTS_DIR / "factorial_per_block_wide.csv", "r", encoding="utf-8") as f:
        wide = list(csv.DictReader(f))

    # 1. Exact segment-position distribution of long-lag picks at seg_len=32 (K=128)
    # Segments 0..43 cover t=0..1407 (< 1416: ZERO history available for any lag in [1416..1464])
    # Segment 44 covers t=1408..1439 (partial history for lags 1416..1439)
    # Segment 45 covers t=1440..1471 (partial for lags 1441..1464, full for 1416..1440)
    # Segments 46..127 cover t=1472..4095 (FULL history for all lags 1416..1464)
    cand = np.unique(np.concatenate([np.array([0, 1], dtype=np.int32), np.arange(1416, 1465, dtype=np.int32)]))
    seg_long_counts = np.zeros(128, dtype=np.int64)
    lag_hist = {}
    chosen_in_no_hist = 0
    chosen_in_partial_hist = 0
    chosen_in_full_hist = 0
    total_long = 0

    for bi in range(len(blocks)):
        x = np.ascontiguousarray(blocks[bi], dtype=np.int16)
        costs = r02._int_segment_costs(x, cand, 32)
        sh = r02._viterbi_lag_path(costs.sum(axis=1), cand, 6.0, 15.0)
        for k in range(128):
            L = int(sh[k])
            if L > 1:
                total_long += 1
                seg_long_counts[k] += 1
                lag_hist[L] = lag_hist.get(L, 0) + 1
                if k <= 43:
                    chosen_in_no_hist += 1
                elif k in (44, 45):
                    chosen_in_partial_hist += 1
                else:
                    chosen_in_full_hist += 1

    # Also check how many blocks have ALL-ZERO or CONSTANT segments in t>=1472
    # And compute per-year & per-season SM1/SM2/SM3 non-zero rates and lag1440 exact match on active samples!
    def group_profile(indices):
        sub = blocks[indices]  # (n, 3, 4096)
        sm_nonzero = [round(float(np.mean(sub[:, c, :] > 0)), 4) for c in range(3)]
        sm_mean = [round(float(np.mean(sub[:, c, :])), 4) for c in range(3)]
        sm_d1_nonzero = [round(float(np.mean(sub[:, c, 1:] != sub[:, c, :-1])), 4) for c in range(3)]
        # On active (non-constant) steps at t>=1440: how often is |x[t]-x[t-1440]| < |x[t]-x[t-1]|?
        d1_abs = np.abs(sub[:, :, 1440:].astype(np.int32) - sub[:, :, 1439:-1].astype(np.int32))
        d1440_abs = np.abs(sub[:, :, 1440:].astype(np.int32) - sub[:, :, :-1440].astype(np.int32))
        lag1440_strictly_better_pct = round(100.0 * float(np.mean(d1440_abs < d1_abs)), 4)
        d1_strictly_better_pct = round(100.0 * float(np.mean(d1_abs < d1440_abs)), 4)
        sm3_1440_better = round(100.0 * float(np.mean(d1440_abs[:, 2, :] < d1_abs[:, 2, :])), 4)
        return {
            "n_blocks": len(indices),
            "sm_nonzero_rate": {"SM1": sm_nonzero[0], "SM2": sm_nonzero[1], "SM3": sm_nonzero[2]},
            "sm_mean_wh": {"SM1": sm_mean[0], "SM2": sm_mean[1], "SM3": sm_mean[2]},
            "sm_d1_change_rate": {"SM1": sm_d1_nonzero[0], "SM2": sm_d1_nonzero[1], "SM3": sm_d1_nonzero[2]},
            "lag1440_strictly_closer_than_d1_pct": lag1440_strictly_better_pct,
            "d1_strictly_closer_than_lag1440_pct": d1_strictly_better_pct,
            "sm3_lag1440_strictly_closer_pct": sm3_1440_better,
        }

    by_season = {}
    for s in ["DJF_Winter", "MAM_Spring", "JJA_Summer", "SON_Autumn"]:
        idxs = [i for i, m in enumerate(meta) if m["season"] == s]
        by_season[s] = group_profile(idxs)

    by_year = {}
    for yr in sorted({int(m["year"]) for m in meta}):
        idxs = [i for i, m in enumerate(meta) if int(m["year"]) == yr]
        by_year[str(yr)] = group_profile(idxs)

    # Top winning blocks details
    top_wins = sorted(wide, key=lambda r: -int(r["delta_exp_post_32"]))[:10]
    top_win_details = []
    for r in top_wins:
        bi = int(r["block_idx"])
        x = blocks[bi]
        # Check which column contributed most residual saving at exp_32 vs D1
        costs = r02._int_segment_costs(x, cand, 32)
        sh = r02._viterbi_lag_path(costs.sum(axis=1), cand, 6.0, 15.0)
        lt = np.broadcast_to(sh.reshape(1, 128), (3, 128)).copy()
        d_exp = r02._apply_int_lag_predictor(x, lt, 32)
        d_d1 = r02._encode_delta1_i16(x)
        # Sum of |residual| bit-lengths per channel
        ch_d1_bits = [int(np.sum(np.floor(np.log2(np.maximum(1, ((d_d1[c].astype(np.int32) << 1) ^ (d_d1[c].astype(np.int32) >> 31)) + 0))))) for c in range(3)]
        # Exact bitlen sum via R02
        ch_saved_approx = []
        for c in range(3):
            u1 = ((d_d1[c].astype(np.int32) << 1) ^ (d_d1[c].astype(np.int32) >> 31)).astype(np.uint32)
            u2 = ((d_exp[c].astype(np.int32) << 1) ^ (d_exp[c].astype(np.int32) >> 31)).astype(np.uint32)
            b1 = sum(max(0, int(v).bit_length() - 1) for v in u1)
            b2 = sum(max(0, int(v).bit_length() - 1) for v in u2)
            ch_saved_approx.append(b1 - b2)
        top_win_details.append({
            "block_idx": bi,
            "season": r["season"],
            "start_time": r["start_time"],
            "start_line": int(r["start_line"]),
            "end_line": int(r["end_line"]),
            "zero_ratio": float(r["zero_ratio"]),
            "const_ratio": float(r["const_ratio"]),
            "delta_exp_post_32": int(r["delta_exp_post_32"]),
            "exp_32_long_ratio": float(r["exp_32_long_ratio"]),
            "exp_32_pre_side": int(r["exp_32_pre_side"]),
            "ch_payload_bits_saved_SM1_SM2_SM3": ch_saved_approx,
        })

    # Inspect lag histogram top 10
    top_lags = sorted(lag_hist.items(), key=lambda kv: -kv[1])[:12]

    out = {
        "history_window_check_exp32": {
            "total_segments_all_blocks": 462 * 128,
            "total_long_lag_segments": total_long,
            "seg_0_to_43_no_history_count": chosen_in_no_hist,
            "seg_44_to_45_partial_history_count": chosen_in_partial_hist,
            "seg_46_to_127_full_history_count": chosen_in_full_hist,
            "no_history_segment_share_of_block_pct": round(100.0 * 44 / 128, 4),
            "partial_history_segment_share_of_block_pct": round(100.0 * 2 / 128, 4),
            "full_history_segment_share_of_block_pct": round(100.0 * 82 / 128, 4),
            "long_lag_rate_inside_full_history_pct": round(100.0 * chosen_in_full_hist / (462 * 82), 4),
            "top_chosen_lags": [{"lag_min": int(k), "count": int(v)} for k, v in top_lags],
        },
        "profile_by_season": by_season,
        "profile_by_year": by_year,
        "top_10_exp32_winning_blocks": top_win_details,
    }
    (RESULTS_DIR / "mechanism_diagnostics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["history_window_check_exp32"], indent=2))
    print("--- BY SEASON ---")
    print(json.dumps(by_season, indent=2))
    print("--- BY YEAR ---")
    print(json.dumps(by_year, indent=2))
    print("--- TOP 5 WINNING BLOCKS ---")
    for d in top_win_details[:5]:
        print(d)


if __name__ == "__main__":
    main()

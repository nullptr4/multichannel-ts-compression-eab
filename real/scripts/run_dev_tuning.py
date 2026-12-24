"""
Dev-only hyperparameter selection on the 21 dev subjects (ZERO test-set access).
Evaluates full-billed total bytes with 100% bit-exact decode verification on dev split.
"""

import json
import os
import time
import numpy as np

from slc_codecs import (
    ENTROPY_BITLEN_HUFF,
    ENTROPY_BYTESPLIT_ZSTD,
    ENTROPY_BYTESPLIT_ZLIB,
    ENTROPY_NAMES,
    METHOD_ADJ,
    METHOD_FIXED_ANY,
    METHOD_FIXED_STRICT,
    METHOD_INDEP_VAR,
    METHOD_RAW,
    METHOD_SHARED_VAR,
    RES_XOR,
    RES_ORD_DELTA,
    decode_block,
    encode_block,
    verify_bit_exact,
)

REAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REAL_DIR, "data")
RESULTS_DIR = os.path.join(REAL_DIR, "results")


def eval_config_on_segments(segments, method_id, entropy_id, res_mode, seg_len, lag_min, dp_change, dp_jump, verify=True):
    tot_raw = 0
    tot_bytes = 0
    tot_header = 0
    tot_side = 0
    tot_res = 0
    for x in segments:
        blob, bd = encode_block(
            x,
            method_id=method_id,
            entropy_id=entropy_id,
            res_mode=res_mode,
            seg_len=seg_len,
            lag_min=lag_min,
            lag_max=128,
            dp_penalty_change=dp_change,
            dp_penalty_jump=dp_jump,
        )
        if verify:
            rec = decode_block(blob)
            assert verify_bit_exact(x, rec), f"Bit-exact verification failed on dev!"
        tot_raw += bd["raw_bytes"]
        tot_bytes += bd["total_bytes"]
        tot_header += bd["header_bytes"]
        tot_side += bd["side_bytes"]
        tot_res += bd["residual_bytes"]
    return {
        "raw_bytes": tot_raw,
        "total_bytes": tot_bytes,
        "header_bytes": tot_header,
        "side_bytes": tot_side,
        "residual_bytes": tot_res,
        "ratio": tot_raw / tot_bytes,
        "bpb_pct": 100.0 * tot_bytes / tot_raw,
        "bits_per_val": 8.0 * tot_bytes / (tot_raw / 4.0),
    }


def main():
    t0 = time.time()
    m = json.load(open(os.path.join(DATA_DIR, "data_manifest.json")))
    npz = np.load(os.path.join(DATA_DIR, "uci_har_dedup_segments.npz"))

    # Load DEV periodic segments (WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS) + ALL dev segments
    dev_periodic_6 = []
    dev_all_6 = []
    dev_walking_6 = []
    for s in m["dev_segments_meta"]:
        x = npz[f"dev_seg_{s['seg_id']:04d}_f32"][:6]  # 6 raw independent IMU channels
        dev_all_6.append(x)
        if s["is_periodic_activity"]:
            dev_periodic_6.append(x)
        if s["activity_name"] == "WALKING":
            dev_walking_6.append(x)

    print(f"[dev_tuning] Loaded DEV segments: all={len(dev_all_6)}, periodic={len(dev_periodic_6)}, walking={len(dev_walking_6)}")

    # Baseline references on dev_periodic_6 and dev_all_6 (bitlen_huff & bytesplit_zstd, XOR)
    baselines = {}
    for ent in (ENTROPY_BITLEN_HUFF, ENTROPY_BYTESPLIT_ZSTD):
        ename = ENTROPY_NAMES[ent]
        baselines[ename] = {}
        for subset_name, segs in [("dev_periodic_6", dev_periodic_6), ("dev_walking_6", dev_walking_6), ("dev_all_6", dev_all_6)]:
            baselines[ename][subset_name] = {}
            for mid, mname in [(METHOD_RAW, "M0_raw"), (METHOD_ADJ, "M1_adj"), (METHOD_FIXED_STRICT, "M2a_fix_strict"), (METHOD_FIXED_ANY, "M2b_fix_any")]:
                r = eval_config_on_segments(segs, mid, ent, RES_XOR, seg_len=32, lag_min=20, dp_change=3.0, dp_jump=7.5, verify=True)
                baselines[ename][subset_name][mname] = r
                print(f"  [{ename:14s}] {subset_name:14s} {mname:14s}: total={r['total_bytes']:9d} ({r['bits_per_val']:.3f} b/val, ratio={r['ratio']:.4f}x)")

    # Grid search on dev_periodic_6 for M3_indep_var and M4_shared_var
    grid_results = []
    for ent in (ENTROPY_BITLEN_HUFF, ENTROPY_BYTESPLIT_ZSTD):
        ename = ENTROPY_NAMES[ent]
        print(f"\n--- Grid Search on dev_periodic_6 ({ename}, XOR) ---")
        for seg_len in (8, 16, 32, 64):
            for lag_min in (2, 20):
                for dp_pair in ((0.0, 0.0), (3.0, 7.5), (6.0, 15.0)):
                    dp_c, dp_j = dp_pair
                    r_m4 = eval_config_on_segments(dev_periodic_6, METHOD_SHARED_VAR, ent, RES_XOR, seg_len, lag_min, dp_c, dp_j, verify=True)
                    r_m3 = eval_config_on_segments(dev_periodic_6, METHOD_INDEP_VAR, ent, RES_XOR, seg_len, lag_min, dp_c, dp_j, verify=True)
                    adj_bytes = baselines[ename]["dev_periodic_6"]["M1_adj"]["total_bytes"]
                    sav_m4 = 100.0 * (adj_bytes - r_m4["total_bytes"]) / adj_bytes
                    sav_m3 = 100.0 * (adj_bytes - r_m3["total_bytes"]) / adj_bytes
                    rec = {
                        "entropy": ename,
                        "seg_len": seg_len,
                        "lag_min": lag_min,
                        "dp_change": dp_c,
                        "dp_jump": dp_j,
                        "M4_total_bytes": r_m4["total_bytes"],
                        "M4_side_bytes": r_m4["side_bytes"],
                        "M4_bits_per_val": r_m4["bits_per_val"],
                        "M4_vs_adj_pct": sav_m4,
                        "M3_total_bytes": r_m3["total_bytes"],
                        "M3_side_bytes": r_m3["side_bytes"],
                        "M3_bits_per_val": r_m3["bits_per_val"],
                        "M3_vs_adj_pct": sav_m3,
                        "M4_vs_M3_pct": 100.0 * (r_m3["total_bytes"] - r_m4["total_bytes"]) / r_m3["total_bytes"],
                    }
                    grid_results.append(rec)
                    print(
                        f"  S={seg_len:2d} Lmin={lag_min:2d} dp=({dp_c:3.1f},{dp_j:4.1f}) | "
                        f"M4={r_m4['bits_per_val']:.4f} ({sav_m4:+.2f}% vs adj, side={r_m4['side_bytes']:5d}B) | "
                        f"M3={r_m3['bits_per_val']:.4f} ({sav_m3:+.2f}% vs adj, side={r_m3['side_bytes']:6d}B) | "
                        f"M4 vs M3: {rec['M4_vs_M3_pct']:+.2f}%"
                    )

    # Pick best config per entropy backend for M4 and M3 on dev_periodic_6
    best_summary = {}
    for ename in ("bitlen_huff", "bytesplit_zstd"):
        sub = [g for g in grid_results if g["entropy"] == ename]
        best_m4 = min(sub, key=lambda g: g["M4_total_bytes"])
        best_m3 = min(sub, key=lambda g: g["M3_total_bytes"])
        best_summary[ename] = {"best_M4_on_dev": best_m4, "best_M3_on_dev": best_m3}
        print(f"\n[BEST on dev_periodic_6 | {ename}]")
        print(f"  Best M4: S={best_m4['seg_len']} Lmin={best_m4['lag_min']} dp=({best_m4['dp_change']},{best_m4['dp_jump']}) -> {best_m4['M4_bits_per_val']:.4f} b/val ({best_m4['M4_vs_adj_pct']:+.2f}% vs adj)")
        print(f"  Best M3: S={best_m3['seg_len']} Lmin={best_m3['lag_min']} dp=({best_m3['dp_change']},{best_m3['dp_jump']}) -> {best_m3['M3_bits_per_val']:.4f} b/val ({best_m3['M3_vs_adj_pct']:+.2f}% vs adj)")

    out_path = os.path.join(RESULTS_DIR, "dev_tuning_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "baselines": baselines,
                "grid_results": grid_results,
                "best_summary": best_summary,
            },
            f,
            indent=2,
        )
    print(f"\n[dev_tuning] Saved {out_path} in {time.time() - t0:.2f}s (all bit-exact decode checks PASSED).")


if __name__ == "__main__":
    main()

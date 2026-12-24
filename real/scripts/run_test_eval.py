"""
Locked Held-Out Test Split Evaluation (9 unseen subjects, 257 zero-overlap segments).
Uses frozen dev-selected hyperparameters ONLY.
Performs 100% full-billed byte accounting and 100% bit-exact decode verification on every block.
"""

import json
import os
import time
import numpy as np
from scipy.stats import wilcoxon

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

# Frozen from dev_tuning_results.json (dev_periodic_6, bitlen_huff)
FROZEN_LAG_MIN = 20
FROZEN_LAG_MAX = 128
FROZEN_DP_CHANGE = 6.0
FROZEN_DP_JUMP = 15.0

METHOD_SPECS = [
    ("M0_raw", METHOD_RAW, 32, True),
    ("M1_adj_xor", METHOD_ADJ, 32, True),
    ("M2a_fixed_strict", METHOD_FIXED_STRICT, 32, False),
    ("M2b_fixed_any", METHOD_FIXED_ANY, 32, True),
    ("M3_indep_var_S8", METHOD_INDEP_VAR, 8, True),
    ("M3_indep_var_S32", METHOD_INDEP_VAR, 32, True),
    ("M4_shared_var_S8", METHOD_SHARED_VAR, 8, True),
    ("M4_shared_var_S32", METHOD_SHARED_VAR, 32, True),
]


def run_suite(test_meta, npz, n_channels, dtype_suffix, entropy_id, res_mode):
    """Evaluate all methods in METHOD_SPECS across all 257 test segments with 100% bit-exact decode."""
    bytes_per_val = 4 if dtype_suffix == "f32" else 8
    per_seg_rows = []
    decode_checks = 0
    decode_failures = 0

    t_enc = {name: 0.0 for name, *_ in METHOD_SPECS}
    t_dec = {name: 0.0 for name, *_ in METHOD_SPECS}

    for s in test_meta:
        sid = s["seg_id"]
        x = npz[f"test_seg_{sid:04d}_{dtype_suffix}"][:n_channels]
        row = {
            "seg_id": sid,
            "subject": s["subject"],
            "activity": s["activity"],
            "activity_name": s["activity_name"],
            "is_periodic": s["is_periodic_activity"],
            "C": int(x.shape[0]),
            "T": int(x.shape[1]),
            "raw_bytes": int(x.nbytes),
            "methods": {},
        }
        for mname, mid, seg_len, allow_lag1 in METHOD_SPECS:
            t0 = time.perf_counter()
            blob, bd = encode_block(
                x,
                method_id=mid,
                entropy_id=entropy_id,
                res_mode=res_mode,
                seg_len=seg_len,
                lag_min=FROZEN_LAG_MIN,
                lag_max=FROZEN_LAG_MAX,
                dp_penalty_change=FROZEN_DP_CHANGE,
                dp_penalty_jump=FROZEN_DP_JUMP,
                allow_lag1_in_var=allow_lag1,
            )
            t_enc[mname] += time.perf_counter() - t0

            t1 = time.perf_counter()
            rec = decode_block(blob)
            t_dec[mname] += time.perf_counter() - t1

            ok = verify_bit_exact(x, rec)
            decode_checks += 1
            if not ok:
                decode_failures += 1
                raise AssertionError(f"Bit-exact decode failed: seg={sid} method={mname}")

            # Summarize lag usage for M4/M3/M2
            lag_gt1_frac = None
            if bd["chosen_lags"] is not None:
                flat_lags = np.array(bd["chosen_lags"]).reshape(-1)
                lag_gt1_frac = float(np.mean(flat_lags > 1))

            row["methods"][mname] = {
                "total_bytes": bd["total_bytes"],
                "header_bytes": bd["header_bytes"],
                "side_bytes": bd["side_bytes"],
                "residual_bytes": bd["residual_bytes"],
                "lag_gt1_frac": lag_gt1_frac,
            }
        per_seg_rows.append(row)

    def summarize(subset_rows):
        raw_sum = sum(r["raw_bytes"] for r in subset_rows)
        n_vals = raw_sum / bytes_per_val
        out = {"n_segments": len(subset_rows), "raw_bytes": raw_sum, "methods": {}}
        adj_bytes = sum(r["methods"]["M1_adj_xor"]["total_bytes"] for r in subset_rows)
        for mname, *_ in METHOD_SPECS:
            tot = sum(r["methods"][mname]["total_bytes"] for r in subset_rows)
            hdr = sum(r["methods"][mname]["header_bytes"] for r in subset_rows)
            side = sum(r["methods"][mname]["side_bytes"] for r in subset_rows)
            res = sum(r["methods"][mname]["residual_bytes"] for r in subset_rows)
            fracs = [r["methods"][mname]["lag_gt1_frac"] for r in subset_rows if r["methods"][mname]["lag_gt1_frac"] is not None]
            out["methods"][mname] = {
                "total_bytes": tot,
                "header_bytes": hdr,
                "side_bytes": side,
                "residual_bytes": res,
                "ratio": raw_sum / tot,
                "bits_per_val": 8.0 * tot / n_vals,
                "saving_vs_adj_pct": 100.0 * (adj_bytes - tot) / adj_bytes,
                "mean_lag_gt1_frac": float(np.mean(fracs)) if fracs else None,
            }
        return out

    # Aggregate summaries
    agg = {
        "ALL": summarize(per_seg_rows),
        "PERIODIC": summarize([r for r in per_seg_rows if r["is_periodic"]]),
        "STATIC": summarize([r for r in per_seg_rows if not r["is_periodic"]]),
    }
    for act in ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]:
        agg[act] = summarize([r for r in per_seg_rows if r["activity_name"] == act])

    # Subject-level paired analysis (9 independent test subjects) on PERIODIC and WALKING
    subjects = sorted(set(r["subject"] for r in per_seg_rows))
    subj_stats = {}
    for scope_name, pred in [("PERIODIC", lambda r: r["is_periodic"]), ("WALKING", lambda r: r["activity_name"] == "WALKING"), ("ALL", lambda r: True)]:
        per_subj = []
        for sid in subjects:
            srows = [r for r in per_seg_rows if r["subject"] == sid and pred(r)]
            adj_b = sum(r["methods"]["M1_adj_xor"]["total_bytes"] for r in srows)
            m4_s8 = sum(r["methods"]["M4_shared_var_S8"]["total_bytes"] for r in srows)
            m4_s32 = sum(r["methods"]["M4_shared_var_S32"]["total_bytes"] for r in srows)
            m3_s8 = sum(r["methods"]["M3_indep_var_S8"]["total_bytes"] for r in srows)
            m3_s32 = sum(r["methods"]["M3_indep_var_S32"]["total_bytes"] for r in srows)
            per_subj.append({
                "subject": sid,
                "M1_adj_bytes": adj_b,
                "M4_S8_bytes": m4_s8,
                "M3_S8_bytes": m3_s8,
                "M3_S32_bytes": m3_s32,
                "M4_S8_vs_adj_pct": 100.0 * (adj_b - m4_s8) / adj_b,
                "M4_S8_vs_M3_S8_pct": 100.0 * (m3_s8 - m4_s8) / m3_s8,
                "M4_S8_vs_M3_S32_pct": 100.0 * (m3_s32 - m4_s8) / m3_s32,
                "M4_S32_vs_M3_S32_pct": 100.0 * (m3_s32 - m4_s32) / m3_s32,
            })

        def paired_summary(key):
            vals = np.array([p[key] for p in per_subj], dtype=np.float64)
            wins = int(np.sum(vals > 0))
            losses = int(np.sum(vals < 0))
            try:
                p_val = float(wilcoxon(vals, alternative="two-sided").pvalue) if np.any(vals != 0) else 1.0
            except Exception:
                p_val = None
            return {
                "n_subjects": len(vals),
                "wins": wins,
                "losses": losses,
                "mean_pct": float(np.mean(vals)),
                "median_pct": float(np.median(vals)),
                "min_pct": float(np.min(vals)),
                "max_pct": float(np.max(vals)),
                "wilcoxon_p_two_sided": p_val,
            }

        subj_stats[scope_name] = {
            "per_subject": per_subj,
            "M4_S8_vs_adj": paired_summary("M4_S8_vs_adj_pct"),
            "M4_S8_vs_M3_S8": paired_summary("M4_S8_vs_M3_S8_pct"),
            "M4_S8_vs_M3_S32": paired_summary("M4_S8_vs_M3_S32_pct"),
            "M4_S32_vs_M3_S32": paired_summary("M4_S32_vs_M3_S32_pct"),
        }

    return {
        "config": {
            "n_channels": n_channels,
            "dtype": dtype_suffix,
            "entropy": ENTROPY_NAMES[entropy_id],
            "res_mode": "IEEE754-XOR" if res_mode == RES_XOR else "OrdUint-ZigZagDelta",
            "frozen_lag_min": FROZEN_LAG_MIN,
            "frozen_lag_max": FROZEN_LAG_MAX,
            "frozen_dp_change": FROZEN_DP_CHANGE,
            "frozen_dp_jump": FROZEN_DP_JUMP,
        },
        "decode_checks": decode_checks,
        "decode_failures": decode_failures,
        "encode_time_sec": {k: round(v, 3) for k, v in t_enc.items()},
        "decode_time_sec": {k: round(v, 3) for k, v in t_dec.items()},
        "aggregates": agg,
        "subject_level_stats": subj_stats,
        "per_segment": per_seg_rows,
    }


def print_summary_table(title, res):
    print(f"\n================ {title} ================")
    print(f"Bit-exact checks: {res['decode_checks']}/{res['decode_checks']} PASSED (failures={res['decode_failures']})")
    for scope in ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "PERIODIC", "STATIC", "ALL"]:
        s = res["aggregates"][scope]
        print(f"  [{scope:18s}] raw={s['raw_bytes']:9d}B (n={s['n_segments']})")
        for mname in ["M0_raw", "M1_adj_xor", "M2a_fixed_strict", "M2b_fixed_any", "M3_indep_var_S8", "M3_indep_var_S32", "M4_shared_var_S8", "M4_shared_var_S32"]:
            md = s["methods"][mname]
            lag_str = f" lag>1={100*md['mean_lag_gt1_frac']:4.1f}%" if md["mean_lag_gt1_frac"] is not None else ""
            print(
                f"    {mname:18s}: {md['total_bytes']:9d}B (side={md['side_bytes']:6d}B) | "
                f"{md['bits_per_val']:6.3f} b/val | ratio={md['ratio']:.4f}x | vs_adj={md['saving_vs_adj_pct']:+6.2f}%{lag_str}"
            )
    for scope in ["WALKING", "PERIODIC"]:
        ss = res["subject_level_stats"][scope]
        print(
            f"  [Subject-level {scope:8s} n=9] "
            f"M4_S8 vs Adj: mean={ss['M4_S8_vs_adj']['mean_pct']:+.2f}% med={ss['M4_S8_vs_adj']['median_pct']:+.2f}% "
            f"wins={ss['M4_S8_vs_adj']['wins']}/9 (p={ss['M4_S8_vs_adj']['wilcoxon_p_two_sided']:.4f}) | "
            f"M4_S8 vs M3_S8: mean={ss['M4_S8_vs_M3_S8']['mean_pct']:+.2f}% wins={ss['M4_S8_vs_M3_S8']['wins']}/9 | "
            f"M4_S8 vs M3_S32: mean={ss['M4_S8_vs_M3_S32']['mean_pct']:+.2f}% wins={ss['M4_S8_vs_M3_S32']['wins']}/9"
        )


def main():
    t_start = time.time()
    m = json.load(open(os.path.join(DATA_DIR, "data_manifest.json")))
    npz = np.load(os.path.join(DATA_DIR, "uci_har_dedup_segments.npz"))
    test_meta = m["test_segments_meta"]

    suites_to_run = [
        ("f32_6ch_xor_bitlen_huff", 6, "f32", ENTROPY_BITLEN_HUFF, RES_XOR),
        ("f32_6ch_xor_bytesplit_zstd", 6, "f32", ENTROPY_BYTESPLIT_ZSTD, RES_XOR),
        ("f32_6ch_xor_bytesplit_zlib", 6, "f32", ENTROPY_BYTESPLIT_ZLIB, RES_XOR),
        ("f32_9ch_xor_bitlen_huff", 9, "f32", ENTROPY_BITLEN_HUFF, RES_XOR),
        ("f32_9ch_xor_bytesplit_zstd", 9, "f32", ENTROPY_BYTESPLIT_ZSTD, RES_XOR),
        ("f32_6ch_orddelta_bitlen_huff", 6, "f32", ENTROPY_BITLEN_HUFF, RES_ORD_DELTA),
        ("f64_6ch_xor_bitlen_huff", 6, "f64", ENTROPY_BITLEN_HUFF, RES_XOR),
    ]

    all_summary = {}
    for key, nch, dt, ent, rmode in suites_to_run:
        res = run_suite(test_meta, npz, nch, dt, ent, rmode)
        print_summary_table(key, res)
        # Save detailed per-suite JSON (with per-segment data)
        suite_path = os.path.join(RESULTS_DIR, f"test_{key}.json")
        with open(suite_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        # Keep compact version in master summary
        compact = {k: v for k, v in res.items() if k != "per_segment"}
        all_summary[key] = compact

    master_path = os.path.join(RESULTS_DIR, "test_master_summary.json")
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_sec": round(time.time() - t_start, 2),
                "total_bit_exact_checks": sum(v["decode_checks"] for v in all_summary.values()),
                "total_bit_exact_failures": sum(v["decode_failures"] for v in all_summary.values()),
                "suites": all_summary,
            },
            f,
            indent=2,
        )
    print(f"\n[run_test_eval] Completed all {len(suites_to_run)} suites in {time.time() - t_start:.2f}s. Saved {master_path}.")


if __name__ == "__main__":
    main()

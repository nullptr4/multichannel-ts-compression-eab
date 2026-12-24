"""
R03 Stage 3: Backend Extensions & Diagnostic Sensitivity Checks
(Reusing the EXACT verified 12-seed cyclic Latin-square schedule from Stage 2).

Runs:
  1. `bitlen_huff + OrdDelta` (S=8, fbAdj): where M4 slightly beat M3j on original WALKING in R02.
  2. `bytesplit_zstd + XOR` (S=8, fbAdj): general byte-split backend with high fallback rate.
  3. `bitlen_huff + XOR` (S=8, fb=none): diagnostic without fallback capping to measure uncapped
     synchronization-loss degradation of M4 vs M3j (and side-info vs residual breakdown).
  4. Sensitivity check excluding the single T=128 clipped half-stride segment `seg_0154` (subj 8)
     on the primary `bitlen_huff + XOR` (S=8, fbAdj) setting.

100% bit-exact decode assertions on EVERY block and R02 `orig` byte-for-byte parity checks.
Strictly read-only on R01/R02; writes ONLY to `real/r03/`.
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
SCRIPTS_R02_DIR = os.path.join(REAL_DIR, "r02", "scripts")
SCRIPTS_R03_DIR = os.path.join(R03_DIR, "scripts")
R02_RESULTS_DIR = os.path.join(REAL_DIR, "r02", "results")
RESULTS_DIR = os.path.join(R03_DIR, "results")
LOGS_DIR = os.path.join(R03_DIR, "logs")

sys.path.insert(0, SCRIPTS_R01_DIR)
sys.path.insert(0, SCRIPTS_R02_DIR)
sys.path.insert(0, SCRIPTS_R03_DIR)

from slc_codecs import (
    ENTROPY_BITLEN_HUFF,
    ENTROPY_BYTESPLIT_ZSTD,
    METHOD_ADJ,
    METHOD_SHARED_VAR,
    RES_ORD_DELTA,
    RES_XOR,
)
from run_har_sync_control import (
    METHOD_SPECS,
    evaluate_backend,
)

METHOD_SPECS_NOFB = [
    ("M1", {"kind": "r01", "method_id": METHOD_ADJ}, "none"),
    ("M3j", {"kind": "indep_joint", "seg_len": 8, "lag_min": 20, "lag_max": 128, "dp_c": 6.0, "dp_j": 15.0, "allow_lag1": True}, "none"),
    ("M4", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "lag_max": 128, "dp_c": 6.0, "dp_j": 15.0, "allow_lag1": True}, "none"),
]


def verify_r02_parity_custom(res_dict: dict, r02_csv_path: str, col_map: dict, log_fn, label: str):
    r02_rows = {
        int(r["subject"]): r
        for r in csv.DictReader(open(r02_csv_path, encoding="utf-8"))
        if r["scope"] == "WALKING"
    }
    n_chk = 0
    for row in res_dict["per_subject"]:
        sid = row["subject"]
        for mn, col in col_map.items():
            got = int(round(row[f"{mn}_orig_bytes_mean"]))
            exp = int(r02_rows[sid][col])
            assert got == exp, f"[{label}] R02 parity mismatch subj={sid} {mn}: got {got}, expected {exp}"
            n_chk += 1
    log_fn(f"  [Parity {label}] R02 orig byte-for-byte parity PASSED ({n_chk}/{n_chk} subject-method pairs).")
    return n_chk


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    t0 = time.time()
    log_lines = []

    def log(msg: str):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=== R03 Stage 3: Backend Extensions & Diagnostic Sensitivity Checks ===")
    manifest = json.load(open(os.path.join(DATA_DIR, "data_manifest.json"), encoding="utf-8"))
    npz = np.load(os.path.join(DATA_DIR, "uci_har_dedup_segments.npz"))
    sched_blob = json.load(open(os.path.join(RESULTS_DIR, "permutation_schedule.json"), encoding="utf-8"))
    schedule = sched_blob["segments"]

    dev_meta = manifest["dev_segments_meta"]
    walk_meta = [s for s in dev_meta if s["activity_name"] == "WALKING"]
    assert len(walk_meta) == 91

    walk_segs = []
    for s in walk_meta:
        key = f"dev_seg_{s['seg_id']:04d}_f32"
        assert key.startswith("dev_seg_")
        x6 = np.ascontiguousarray(npz[key][:6], dtype=np.float32)
        bounds = schedule[str(s["seg_id"])]["bounds"]
        walk_segs.append((s, x6, bounds))

    r02_csv = os.path.join(R02_RESULTS_DIR, "task2_per_subject_dev.csv")
    all_ext = {}
    total_decode_checks = 0

    configs = [
        (
            "bitlen_huff_orddelta_fbAdj",
            ENTROPY_BITLEN_HUFF,
            RES_ORD_DELTA,
            METHOD_SPECS,
            walk_segs,
            {"M4": "M4_S8_fbAdj_ord_bl_huff_bytes"},
        ),
        (
            "bytesplit_zstd_xor_fbAdj",
            ENTROPY_BYTESPLIT_ZSTD,
            RES_XOR,
            METHOD_SPECS,
            walk_segs,
            {
                "M1": "adj_bs_zstd_bytes",
                "M3j": "M3j_S8_fbAdj_bs_zstd_bytes",
                "M4": "M4_S8_fbAdj_bs_zstd_bytes",
            },
        ),
        (
            "bitlen_huff_xor_nofb",
            ENTROPY_BITLEN_HUFF,
            RES_XOR,
            METHOD_SPECS_NOFB,
            walk_segs,
            {
                "M1": "adj_bl_huff_bytes",
                "M3j": "M3j_S8_bl_huff_bytes",
                "M4": "M4_S8_bl_huff_bytes",
            },
        ),
        (
            "bitlen_huff_xor_fbAdj_excl_seg0154",
            ENTROPY_BITLEN_HUFF,
            RES_XOR,
            METHOD_SPECS,
            [(s, x, b) for s, x, b in walk_segs if s["seg_id"] != 154],
            None,
        ),
    ]

    for cname, ent_id, res_mode, mspecs, segs_sub, parity_map in configs:
        log(f"\n--- Running Extension: {cname} (n_segs={len(segs_sub)}) ---")
        res = evaluate_backend(segs_sub, schedule, ent_id, res_mode, mspecs, log_fn=log, parity_csv_path=None)
        if parity_map is not None:
            res["r02_orig_parity_checks_passed"] = verify_r02_parity_custom(res, r02_csv, parity_map, log, cname)
        total_decode_checks += res["decode_checks_passed"]

        for arm in ("orig", "common", "indep"):
            ca = res["corpus_arm_summary"][arm]
            g = ca["M4"]["bpv_mean"] - ca["M3j"]["bpv_mean"]
            log(
                f"  Arm {arm:6s} | M1={ca['M1']['bpv_mean']:.5f} ({ca['M1']['total_bytes_mean']:.1f} B) | "
                f"M3j={ca['M3j']['bpv_mean']:.5f} ({ca['M3j']['total_bytes_mean']:.1f} B, side={ca['M3j']['side_bytes_mean']:.1f} B, fb={ca['M3j']['fallback_rate_pct']:.1f}%) | "
                f"M4={ca['M4']['bpv_mean']:.5f} ({ca['M4']['total_bytes_mean']:.1f} B, side={ca['M4']['side_bytes_mean']:.1f} B, fb={ca['M4']['fallback_rate_pct']:.1f}%) | "
                f"(M4-M3j)={g:+.5f}"
            )
        st = res["subject_level_stats"]
        for k in ["gap_orig", "gap_common", "gap_indep", "delta_gap_indep_minus_common", "delta_M1_common_minus_orig", "delta_M1_indep_minus_common", "delta_M3j_indep_minus_common", "delta_M4_indep_minus_common"]:
            s = st[k]
            log(
                f"    {k:30s}: mean={s['unweighted_mean']:+.5f} boot95={s['boot_unweighted_95ci']} | "
                f"pool={s['weighted_pooled']:+.5f} boot95={s['boot_weighted_95ci']} | "
                f"+/0/-={s['n_pos']}/{s['n_zero']}/{s['n_neg']} | p={s['wilcoxon_exact_p']}"
            )

        write_csv(os.path.join(RESULTS_DIR, f"stage3_{cname}_per_subject.csv"), res["per_subject"])
        write_csv(os.path.join(RESULTS_DIR, f"stage3_{cname}_per_seed.csv"), res["per_seed"])
        all_ext[cname] = {k: v for k, v in res.items() if k != "per_subject_per_seed"}

    out_json = os.path.join(RESULTS_DIR, "stage3_backend_extensions.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "total_decode_checks_passed": total_decode_checks,
                "extensions": all_ext,
            },
            f,
            indent=2,
        )

    out_log = os.path.join(LOGS_DIR, "stage3_backend_extensions.log")
    with open(out_log, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    log(f"\n[Stage 3] Completed in {time.time() - t0:.2f}s. Total decode checks: {total_decode_checks} PASS. Saved {out_json}.")


if __name__ == "__main__":
    main()

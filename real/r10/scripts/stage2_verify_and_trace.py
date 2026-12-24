"""
R10 Stage 2: Exhaustive bit-exact verification & explicit file read/seek range tracing
across all 6 layouts, all 15 UCI 287 subjects, all 462 blocks, all column projections,
and random cross-block row slices.

Explicitly verifies:
  1. 100% bit-exact reconstruction on full scans, every single block (462 x 4), middle-block
     cold opens, and seeded random row ranges (SEED=287).
  2. Explicit read/seek counts, logical requested bytes, and unique covered bytes for:
     - open_only (header + schema + directory)
     - cold & warm full scan (*)
     - cold & warm single-column scan (x, y, z)
     - cold & warm single-block all-column (*, both middle block and all-462 mean)
     - cold & warm single-block single-column (x, y, z, both middle block and all-462 mean)
  3. Zero cross-column residual byte overlap assertion for B, C, D1_col, D1D2_blk, D1D2_col
     on EVERY single-column read (full-file AND every one of the 462 blocks).
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

R10_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R10_DIR.parent
R08_DIR = REAL_DIR / "r08"
SCRIPTS_DIR = R10_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import r10_container as r10

CSV_DIR = R08_DIR / "data" / "extracted" / "Activity Recognition from Single Chest-Mounted Accelerometer"
R08_MANIFEST_PATH = R08_DIR / "results" / "blocks_manifest.json"
FILES_DIR = R10_DIR / "files"
RESULTS_DIR = R10_DIR / "results"

BLOCK_LEN = 4096
SEED = 287

PROJECTIONS = [
    ("*", [0, 1, 2]),
    ("x", [0]),
    ("y", [1]),
    ("z", [2]),
]


def load_subject_full(sid: int, expected_nb: int) -> np.ndarray:
    xs, ys, zs = [], [], []
    with open(CSV_DIR / f"{sid}.csv", "r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if not r:
                continue
            xs.append(int(r[1]))
            ys.append(int(r[2]))
            zs.append(int(r[3]))
    n_keep = expected_nb * BLOCK_LEN
    sig = np.vstack([
        np.array(xs[:n_keep], dtype=np.int16),
        np.array(ys[:n_keep], dtype=np.int16),
        np.array(zs[:n_keep], dtype=np.int16),
    ])
    assert sig.shape == (3, n_keep)
    return np.ascontiguousarray(sig)


def main() -> None:
    t0 = time.time()
    manifest = json.loads(R08_MANIFEST_PATH.read_text(encoding="utf-8"))
    per_subj_expected = {int(k): int(v) for k, v in manifest["per_subject_block_counts"].items()}

    # Load all 15 subjects' ground-truth arrays once in RAM (~11 MB total)
    gt_by_subj = {sid: load_subject_full(sid, per_subj_expected[sid]) for sid in range(1, 16)}
    print(f"[INFO] Loaded 15 ground-truth subjects ({time.time() - t0:.2f}s)", flush=True)

    rng = np.random.default_rng(SEED)

    trace_per_subject_rows = []
    block_trace_rows = []
    overlap_audit_rows = []

    counts = {
        "full_scan_bitexact_checks": 0,
        "all_462_block_bitexact_checks": 0,
        "cold_mid_block_bitexact_checks": 0,
        "random_row_slice_bitexact_checks": 0,
        "zero_other_col_residual_assertions": 0,
        "zero_other_col_path_assertions": 0,
        "b_shared_path_exact_assertions": 0,
        "zero_other_block_overlap_assertions": 0,
    }

    for lname in r10.ALL_LAYOUT_NAMES:
        tl = time.time()
        is_split = (lname != "A_shared_joint")
        is_b = (lname == "B_shared_split")
        is_c = (lname == "C_indep_binary")

        for sid in range(1, 16):
            orig = gt_by_subj[sid]
            nb = per_subj_expected[sid]
            mid_b = nb // 2
            fpath = FILES_DIR / lname / f"subj_{sid:02d}.r10p"
            fsize = fpath.stat().st_size

            # 1. Open-only trace
            with open(fpath, "rb") as raw_f:
                tf = r10.TracingFile(raw_f)
                reader = r10.R10Reader(tf)
                open_sum = tf.summary()
                open_ranges = list(tf.read_ranges)
                assert open_sum["logical_requested_bytes"] == open_sum["unique_covered_bytes"]
                assert open_sum["logical_requested_bytes"] == (reader.dir_offset + reader.dir_size)
                assert reader.n_blocks == nb and reader.total_rows == nb * BLOCK_LEN

                # Precompute per-block physical intervals strictly from file's own directory
                blk_ivs = [reader.get_block_layout_intervals(bi) for bi in range(nb)]

                trace_per_subject_rows.append({
                    "layout": lname,
                    "subject": sid,
                    "n_blocks": nb,
                    "file_size_bytes": fsize,
                    "access_mode": "open_only",
                    "projection": "meta",
                    "n_reads": open_sum["n_reads"],
                    "n_seeks": open_sum["n_seeks"],
                    "logical_requested_bytes": open_sum["logical_requested_bytes"],
                    "unique_covered_bytes": open_sum["unique_covered_bytes"],
                    "other_col_res_overlap_bytes": 0,
                    "shared_path_overlap_bytes": 0,
                })

            # 2. Cold & Warm full-file scans (*, x, y, z) + non-contiguous [x, z] check
            for pname, cols in PROJECTIONS + [("xz", [0, 2])]:
                # Cold open + read
                with open(fpath, "rb") as raw_f:
                    tf = r10.TracingFile(raw_f)
                    rec_cold = r10.decode_r10_file(tf, cols=cols)
                    cold_sum = tf.summary()
                    cold_ranges = list(tf.read_ranges)
                exp = np.ascontiguousarray(orig[cols, :])
                assert rec_cold.dtype == np.int16 and rec_cold.shape == exp.shape and rec_cold.tobytes() == exp.tobytes()
                counts["full_scan_bitexact_checks"] += 1

                # Warm (pre-read directory) + read
                with open(fpath, "rb") as raw_f:
                    tf = r10.TracingFile(raw_f)
                    reader = r10.R10Reader(tf)
                    tf.clear_trace()
                    rec_warm = reader.read(cols=cols)
                    warm_sum = tf.summary()
                    warm_ranges = list(tf.read_ranges)
                assert rec_warm.dtype == np.int16 and rec_warm.shape == exp.shape and rec_warm.tobytes() == exp.tobytes()
                counts["full_scan_bitexact_checks"] += 1

                # Verify cold == open + warm (disjoint metadata & data regions -> additive!)
                assert cold_sum["logical_requested_bytes"] == open_sum["logical_requested_bytes"] + warm_sum["logical_requested_bytes"]
                assert cold_sum["unique_covered_bytes"] == open_sum["unique_covered_bytes"] + warm_sum["unique_covered_bytes"]

                other_res_ov = 0
                shared_path_ov = 0
                if len(cols) == 1:
                    c = cols[0]
                    if is_split:
                        other_res_ivs = [
                            blk_ivs[bi][f"col{oc}_res"]
                            for bi in range(nb)
                            for oc in (0, 1, 2)
                            if oc != c
                        ]
                        other_res_ov = r10.intervals_overlap_bytes(cold_ranges, other_res_ivs)
                        assert other_res_ov == 0, f"CROSS-COL RESIDUAL TOUCHED! {lname} subj={sid} col={c}: {other_res_ov} B"
                        counts["zero_other_col_residual_assertions"] += 1

                        if is_b:
                            sp_ivs = [blk_ivs[bi]["shared_path"] for bi in range(nb)]
                            shared_path_ov = r10.intervals_overlap_bytes(warm_ranges, sp_ivs)
                            exp_sp = sum(b - a for a, b in sp_ivs)
                            assert shared_path_ov == exp_sp
                            counts["b_shared_path_exact_assertions"] += 1
                        if is_c:
                            other_p_ivs = [
                                blk_ivs[bi][f"col{oc}_path"]
                                for bi in range(nb)
                                for oc in (0, 1, 2)
                                if oc != c
                            ]
                            assert r10.intervals_overlap_bytes(cold_ranges, other_p_ivs) == 0
                            counts["zero_other_col_path_assertions"] += 1
                    else:
                        # Layout A: joint residual touched completely
                        j_ivs = [blk_ivs[bi]["joint_res"] for bi in range(nb)]
                        j_ov = r10.intervals_overlap_bytes(warm_ranges, j_ivs)
                        assert j_ov == sum(b - a for a, b in j_ivs)
                        other_res_ov = -1  # joint residual cannot be separated by column
                        sp_ivs = [blk_ivs[bi]["shared_path"] for bi in range(nb)]
                        shared_path_ov = r10.intervals_overlap_bytes(warm_ranges, sp_ivs)

                    overlap_audit_rows.append({
                        "layout": lname,
                        "subject": sid,
                        "projection": pname,
                        "other_col_res_overlap_bytes": other_res_ov,
                        "shared_path_overlap_bytes": shared_path_ov,
                        "warm_logical_bytes": warm_sum["logical_requested_bytes"],
                        "warm_unique_bytes": warm_sum["unique_covered_bytes"],
                    })

                if pname != "xz":
                    trace_per_subject_rows.append({
                        "layout": lname,
                        "subject": sid,
                        "n_blocks": nb,
                        "file_size_bytes": fsize,
                        "access_mode": "cold_full",
                        "projection": pname,
                        "n_reads": cold_sum["n_reads"],
                        "n_seeks": cold_sum["n_seeks"],
                        "logical_requested_bytes": cold_sum["logical_requested_bytes"],
                        "unique_covered_bytes": cold_sum["unique_covered_bytes"],
                        "other_col_res_overlap_bytes": other_res_ov,
                        "shared_path_overlap_bytes": shared_path_ov,
                    })
                    trace_per_subject_rows.append({
                        "layout": lname,
                        "subject": sid,
                        "n_blocks": nb,
                        "file_size_bytes": fsize,
                        "access_mode": "warm_full",
                        "projection": pname,
                        "n_reads": warm_sum["n_reads"],
                        "n_seeks": warm_sum["n_seeks"],
                        "logical_requested_bytes": warm_sum["logical_requested_bytes"],
                        "unique_covered_bytes": warm_sum["unique_covered_bytes"],
                        "other_col_res_overlap_bytes": other_res_ov,
                        "shared_path_overlap_bytes": shared_path_ov,
                    })

            # 3. Cold single-block (middle block bi = nb // 2) x (*, x, y, z)
            for pname, cols in PROJECTIONS:
                with open(fpath, "rb") as raw_f:
                    tf = r10.TracingFile(raw_f)
                    rec_mid = r10.decode_r10_file(tf, cols=cols, block_range=(mid_b, mid_b + 1))
                    mid_sum = tf.summary()
                    mid_ranges = list(tf.read_ranges)
                exp_mid = np.ascontiguousarray(orig[cols, mid_b * BLOCK_LEN:(mid_b + 1) * BLOCK_LEN])
                assert rec_mid.dtype == np.int16 and rec_mid.shape == exp_mid.shape and rec_mid.tobytes() == exp_mid.tobytes()
                counts["cold_mid_block_bitexact_checks"] += 1

                other_res_ov = 0
                shared_path_ov = 0
                if len(cols) == 1:
                    c = cols[0]
                    if is_split:
                        other_res_ivs = [
                            blk_ivs[bi][f"col{oc}_res"]
                            for bi in range(nb)
                            for oc in (0, 1, 2)
                            if oc != c
                        ]
                        other_res_ov = r10.intervals_overlap_bytes(mid_ranges, other_res_ivs)
                        assert other_res_ov == 0
                        counts["zero_other_col_residual_assertions"] += 1
                        if is_b:
                            sp_iv = [blk_ivs[mid_b]["shared_path"]]
                            shared_path_ov = r10.intervals_overlap_bytes(mid_ranges, sp_iv)
                            assert shared_path_ov == (sp_iv[0][1] - sp_iv[0][0])
                    else:
                        other_res_ov = -1
                        sp_iv = [blk_ivs[mid_b]["shared_path"]]
                        shared_path_ov = r10.intervals_overlap_bytes(mid_ranges, sp_iv)

                trace_per_subject_rows.append({
                    "layout": lname,
                    "subject": sid,
                    "n_blocks": nb,
                    "file_size_bytes": fsize,
                    "access_mode": "cold_mid_block",
                    "projection": pname,
                    "n_reads": mid_sum["n_reads"],
                    "n_seeks": mid_sum["n_seeks"],
                    "logical_requested_bytes": mid_sum["logical_requested_bytes"],
                    "unique_covered_bytes": mid_sum["unique_covered_bytes"],
                    "other_col_res_overlap_bytes": other_res_ov,
                    "shared_path_overlap_bytes": shared_path_ov,
                })

            # 4. Exhaustive EVERY-BLOCK warm random access (all nb blocks x {*, x, y, z})
            with open(fpath, "rb") as raw_f:
                tf = r10.TracingFile(raw_f)
                reader = r10.R10Reader(tf)
                # Compute exact [start, end) span of each block for zero-other-block assertion
                blk_spans = []
                for bi in range(nb):
                    ivs = blk_ivs[bi]
                    b_lo = min(a for a, _ in ivs.values())
                    b_hi = max(b for _, b in ivs.values())
                    blk_spans.append((b_lo, b_hi))

                for pname, cols in PROJECTIONS:
                    sum_reads = 0
                    sum_seeks = 0
                    sum_log = 0
                    sum_uniq = 0
                    mid_warm_sum = None
                    for bi in range(nb):
                        # Reset cursor to 0 before each independent block random access so seek count
                        # reflects true standalone random block lookup (not sequential carry-over).
                        raw_f.seek(0)
                        tf.clear_trace()
                        rec_b = reader.read(cols=cols, block_range=(bi, bi + 1))
                        bsum = tf.summary()
                        branges = list(tf.read_ranges)

                        exp_b = np.ascontiguousarray(orig[cols, bi * BLOCK_LEN:(bi + 1) * BLOCK_LEN])
                        assert rec_b.dtype == np.int16 and rec_b.shape == exp_b.shape and rec_b.tobytes() == exp_b.tobytes()
                        counts["all_462_block_bitexact_checks"] += 1

                        # Assert reads lie strictly inside block bi (zero other-block data touched)
                        b_lo, b_hi = blk_spans[bi]
                        for ra, rb in branges:
                            assert b_lo <= ra <= rb <= b_hi, (
                                f"Out-of-block read on {lname} subj={sid} blk={bi}: ({ra},{rb}) not in ({b_lo},{b_hi})"
                            )
                        counts["zero_other_block_overlap_assertions"] += 1

                        if len(cols) == 1 and is_split:
                            c = cols[0]
                            other_res_b = [blk_ivs[bi][f"col{oc}_res"] for oc in (0, 1, 2) if oc != c]
                            assert r10.intervals_overlap_bytes(branges, other_res_b) == 0
                            counts["zero_other_col_residual_assertions"] += 1
                            if is_c:
                                other_p_b = [blk_ivs[bi][f"col{oc}_path"] for oc in (0, 1, 2) if oc != c]
                                assert r10.intervals_overlap_bytes(branges, other_p_b) == 0
                                counts["zero_other_col_path_assertions"] += 1
                            if is_b:
                                sp_iv = blk_ivs[bi]["shared_path"]
                                assert r10.intervals_overlap_bytes(branges, [sp_iv]) == (sp_iv[1] - sp_iv[0])
                                counts["b_shared_path_exact_assertions"] += 1

                        sum_reads += bsum["n_reads"]
                        sum_seeks += bsum["n_seeks"]
                        sum_log += bsum["logical_requested_bytes"]
                        sum_uniq += bsum["unique_covered_bytes"]
                        if bi == mid_b:
                            mid_warm_sum = bsum

                        block_trace_rows.append({
                            "layout": lname,
                            "subject": sid,
                            "block_idx": bi,
                            "projection": pname,
                            "n_reads": bsum["n_reads"],
                            "n_seeks": bsum["n_seeks"],
                            "logical_requested_bytes": bsum["logical_requested_bytes"],
                            "unique_covered_bytes": bsum["unique_covered_bytes"],
                        })

                    trace_per_subject_rows.append({
                        "layout": lname,
                        "subject": sid,
                        "n_blocks": nb,
                        "file_size_bytes": fsize,
                        "access_mode": "warm_mid_block",
                        "projection": pname,
                        "n_reads": mid_warm_sum["n_reads"],
                        "n_seeks": mid_warm_sum["n_seeks"],
                        "logical_requested_bytes": mid_warm_sum["logical_requested_bytes"],
                        "unique_covered_bytes": mid_warm_sum["unique_covered_bytes"],
                        "other_col_res_overlap_bytes": 0 if (is_split or len(cols) == 3) else -1,
                        "shared_path_overlap_bytes": (blk_ivs[mid_b]["shared_path"][1] - blk_ivs[mid_b]["shared_path"][0]) if lname in ("A_shared_joint", "B_shared_split") else 0,
                    })
                    trace_per_subject_rows.append({
                        "layout": lname,
                        "subject": sid,
                        "n_blocks": nb,
                        "file_size_bytes": fsize,
                        "access_mode": "warm_all_blocks_indiv_sum",
                        "projection": pname,
                        "n_reads": sum_reads,
                        "n_seeks": sum_seeks,
                        "logical_requested_bytes": sum_log,
                        "unique_covered_bytes": sum_uniq,
                        "other_col_res_overlap_bytes": 0 if (is_split or len(cols) == 3) else -1,
                        "shared_path_overlap_bytes": sum(blk_ivs[bi]["shared_path"][1] - blk_ivs[bi]["shared_path"][0] for bi in range(nb)) if lname in ("A_shared_joint", "B_shared_split") else 0,
                    })

                # 5. Seeded random cross-block row_range checks (20 per subject x layout)
                total_r = nb * BLOCK_LEN
                col_choices = [[0], [1], [2], [0, 2], [2, 0], [0, 1, 2]]
                for _ in range(20):
                    r0 = int(rng.integers(0, total_r - 1))
                    max_span = min(total_r - r0, BLOCK_LEN * 3)
                    r1 = r0 + int(rng.integers(1, max_span + 1))
                    csel = col_choices[int(rng.integers(0, len(col_choices)))]
                    tf.clear_trace()
                    rec_rr = reader.read(cols=csel, row_range=(r0, r1))
                    exp_rr = np.ascontiguousarray(orig[csel, r0:r1])
                    assert rec_rr.dtype == np.int16 and rec_rr.shape == exp_rr.shape and rec_rr.tobytes() == exp_rr.tobytes()
                    counts["random_row_slice_bitexact_checks"] += 1
                    if len(csel) == 1 and is_split:
                        c = csel[0]
                        other_res_all = [
                            blk_ivs[bi][f"col{oc}_res"]
                            for bi in range(nb)
                            for oc in (0, 1, 2)
                            if oc != c
                        ]
                        assert r10.intervals_overlap_bytes(tf.read_ranges, other_res_all) == 0
                        counts["zero_other_col_residual_assertions"] += 1

        print(f"[VERIFIED] {lname:16s} | all 15 subjs, 462 blocks, random row slices passed ({time.time() - tl:.2f}s)", flush=True)

    # Save raw CSVs
    with open(RESULTS_DIR / "trace_per_subject.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trace_per_subject_rows[0].keys()))
        w.writeheader()
        w.writerows(trace_per_subject_rows)

    with open(RESULTS_DIR / "trace_per_block.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(block_trace_rows[0].keys()))
        w.writeheader()
        w.writerows(block_trace_rows)

    with open(RESULTS_DIR / "overlap_audit.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(overlap_audit_rows[0].keys()))
        w.writeheader()
        w.writerows(overlap_audit_rows)

    # Aggregate trace summary across all 15 files
    summary_rows = []
    modes_and_projs = [("open_only", "meta")]
    for am in ("cold_full", "warm_full", "cold_mid_block", "warm_mid_block", "warm_all_blocks_indiv_sum"):
        for pname, _ in PROJECTIONS:
            modes_and_projs.append((am, pname))

    for lname in r10.ALL_LAYOUT_NAMES:
        for am, pname in modes_and_projs:
            rows = [
                r for r in trace_per_subject_rows
                if r["layout"] == lname and r["access_mode"] == am and r["projection"] == pname
            ]
            assert len(rows) == 15
            tot_log = sum(r["logical_requested_bytes"] for r in rows)
            tot_uniq = sum(r["unique_covered_bytes"] for r in rows)
            tot_reads = sum(r["n_reads"] for r in rows)
            tot_seeks = sum(r["n_seeks"] for r in rows)
            tot_file = sum(r["file_size_bytes"] for r in rows)
            denom = 462 if am == "warm_all_blocks_indiv_sum" else 15
            summary_rows.append({
                "layout": lname,
                "access_mode": am,
                "projection": pname,
                "n_ops": denom,
                "total_file_bytes": tot_file,
                "total_reads": tot_reads,
                "total_seeks": tot_seeks,
                "total_logical_bytes": tot_log,
                "total_unique_bytes": tot_uniq,
                "mean_logical_bytes_per_op": round(tot_log / denom, 2),
                "mean_unique_bytes_per_op": round(tot_uniq / denom, 2),
                "mean_reads_per_op": round(tot_reads / denom, 3),
                "mean_seeks_per_op": round(tot_seeks / denom, 3),
            })

    with open(RESULTS_DIR / "trace_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    ver_meta = {
        "seed": SEED,
        "assertions": counts,
        "total_bitexact_assertions": (
            counts["full_scan_bitexact_checks"]
            + counts["all_462_block_bitexact_checks"]
            + counts["cold_mid_block_bitexact_checks"]
            + counts["random_row_slice_bitexact_checks"]
        ),
        "all_passed": True,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (RESULTS_DIR / "verification_summary.json").write_text(json.dumps(ver_meta, indent=2), encoding="utf-8")

    print("\n=== STAGE 2 VERIFICATION & I/O TRACE SUMMARY ===", flush=True)
    print(f"Total bit-exact assertions passed: {ver_meta['total_bitexact_assertions']:,d} (0 failures)", flush=True)
    print(f"Zero other-col residual overlap assertions passed: {counts['zero_other_col_residual_assertions']:,d} (0 failures)", flush=True)
    print(f"B shared-path exact overlap assertions passed: {counts['b_shared_path_exact_assertions']:,d} (0 failures)", flush=True)
    for am in ("open_only", "cold_full", "warm_full", "cold_mid_block", "warm_mid_block"):
        print(f"\n--- {am} ---", flush=True)
        for lname in r10.ALL_LAYOUT_NAMES:
            sub = [r for r in summary_rows if r["layout"] == lname and r["access_mode"] == am]
            parts = [f"{r['projection']}={r['total_logical_bytes']:,d}/{r['total_unique_bytes']:,d}(r={r['total_reads']},s={r['total_seeks']})" for r in sub]
            print(f"  {lname:16s} | " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()

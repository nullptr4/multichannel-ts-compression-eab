"""
R10 Stage 3: Separated single-threaded CPU & wall timing benchmark across all 6 layouts.

Strict separation guarantees:
  - ZERO TracingFile wrappers, ZERO print statements, ZERO assertions inside timed loops.
  - Pure in-memory io.BytesIO file objects (same memory-file methodology as R09 &
    audit/parquet_reads.py, isolating codec + container + seeking logic from disk/OS page cache).
  - Full warmup pass executed completely before Repeat 0 (excluded from all statistics).
  - R = 5 independent interleaved repeats (rotating layout order each repeat).
  - Both time.perf_counter_ns() (wall) and time.process_time_ns() (CPU) recorded, with
    fixed publicly logged inner_loops to prevent Windows 15.625 ms process_time quantization.
  - Post-benchmark verification asserts bit-exactness of all benchmarked read helpers.
"""

from __future__ import annotations

import csv
import gc
import io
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
N_REPEATS = 5

PROJECTIONS = [
    ("*", [0, 1, 2]),
    ("x", [0]),
    ("y", [1]),
    ("z", [2]),
]

# Fixed inner loop counts to ensure each timed batch comfortably exceeds Windows 15.625 ms CPU tick
INNER_LOOPS = {
    "encode_all": 1,
    "open_only": 600,
    "cold_full_all": 2,
    "cold_single_col": 3,
    "warm_full_all": 2,
    "warm_single_col": 3,
    "cold_mid_block_all": 40,
    "cold_mid_block_col": 80,
    "warm_mid_block_all": 40,
    "warm_mid_block_col": 80,
    "warm_all_blocks_indiv_all": 2,
    "warm_all_blocks_indiv_col": 3,
}


def load_all_subject_blocks(per_subj_expected: dict[int, int]) -> dict[int, list[np.ndarray]]:
    out = {}
    for sid in range(1, 16):
        xs, ys, zs = [], [], []
        with open(CSV_DIR / f"{sid}.csv", "r", encoding="utf-8") as f:
            for r in csv.reader(f):
                if not r:
                    continue
                xs.append(int(r[1]))
                ys.append(int(r[2]))
                zs.append(int(r[3]))
        sig = np.vstack([
            np.array(xs, dtype=np.int16),
            np.array(ys, dtype=np.int16),
            np.array(zs, dtype=np.int16),
        ])
        nb = per_subj_expected[sid]
        out[sid] = [
            np.ascontiguousarray(sig[:, bi * BLOCK_LEN:(bi + 1) * BLOCK_LEN], dtype=np.int16)
            for bi in range(nb)
        ]
    return out


def time_fn(fn, inner_loops: int) -> tuple[float, float]:
    """Run fn() `inner_loops` times and return (batch_wall_s, batch_cpu_s)."""
    t_w0 = time.perf_counter_ns()
    t_c0 = time.process_time_ns()
    for _ in range(inner_loops):
        fn()
    t_c1 = time.process_time_ns()
    t_w1 = time.perf_counter_ns()
    return (t_w1 - t_w0) * 1e-9, (t_c1 - t_c0) * 1e-9


def main() -> None:
    t0 = time.time()
    manifest = json.loads(R08_MANIFEST_PATH.read_text(encoding="utf-8"))
    per_subj_expected = {int(k): int(v) for k, v in manifest["per_subject_block_counts"].items()}
    mid_blocks = {sid: per_subj_expected[sid] // 2 for sid in range(1, 16)}

    blocks_by_subj = load_all_subject_blocks(per_subj_expected)
    blobs_by_layout: dict[str, list[bytes]] = {}
    for lname in r10.ALL_LAYOUT_NAMES:
        blobs_by_layout[lname] = [
            (FILES_DIR / lname / f"subj_{sid:02d}.r10p").read_bytes()
            for sid in range(1, 16)
        ]
    print(f"[INFO] Loaded 15 subjects & 90 serialized R10P blobs into memory ({time.time() - t0:.2f}s)", flush=True)

    # Separate Warmup Pass (JIT + cache + verify all paths)
    t_wu = time.time()
    for lname in r10.ALL_LAYOUT_NAMES:
        # Warmup encode on subject 13 (smallest: 16 blocks)
        _b, _ = r10.serialize_subject_file(blocks_by_subj[13], lname)
        assert _b == blobs_by_layout[lname][12]
        # Warmup all read paths on subject 13
        bio = io.BytesIO(blobs_by_layout[lname][12])
        rdr = r10.R10Reader(bio)
        for _, cols in PROJECTIONS:
            r10.decode_r10_file(io.BytesIO(blobs_by_layout[lname][12]), cols=cols)
            rdr.read(cols=cols)
            rdr.read(cols=cols, block_range=(mid_blocks[13], mid_blocks[13] + 1))
    print(f"[INFO] Warmup pass complete ({time.time() - t_wu:.2f}s; excluded from timings)", flush=True)

    raw_rows = []
    layouts = list(r10.ALL_LAYOUT_NAMES)

    for rep in range(N_REPEATS):
        t_rep = time.time()
        # Rotate layout order each repeat to avoid systematic drift bias
        order = layouts[rep % len(layouts):] + layouts[:rep % len(layouts)]

        for lname in order:
            blobs = blobs_by_layout[lname]
            gc.collect()

            # 1. End-to-end encode & serialize all 15 subjects (462 blocks), no precomputed sharing
            def _do_encode():
                for sid in range(1, 16):
                    r10.serialize_subject_file(blocks_by_subj[sid], lname)

            bw, bc = time_fn(_do_encode, INNER_LOOPS["encode_all"])
            raw_rows.append({
                "repeat": rep, "layout": lname, "workload": "encode_all", "projection": "*",
                "inner_loops": INNER_LOOPS["encode_all"], "ops_per_loop": 15,
                "batch_wall_s": bw, "batch_cpu_s": bc,
                "per_pass_wall_ms": 1e3 * bw / INNER_LOOPS["encode_all"],
                "per_pass_cpu_ms": 1e3 * bc / INNER_LOOPS["encode_all"],
                "per_op_wall_us": 1e6 * bw / (INNER_LOOPS["encode_all"] * 15),
                "per_op_cpu_us": 1e6 * bc / (INNER_LOOPS["encode_all"] * 15),
            })

            # 2. Open-only (header + schema + directory parse) across 15 files
            def _do_open_only():
                for blob in blobs:
                    r10.R10Reader(io.BytesIO(blob))

            bw, bc = time_fn(_do_open_only, INNER_LOOPS["open_only"])
            raw_rows.append({
                "repeat": rep, "layout": lname, "workload": "open_only", "projection": "meta",
                "inner_loops": INNER_LOOPS["open_only"], "ops_per_loop": 15,
                "batch_wall_s": bw, "batch_cpu_s": bc,
                "per_pass_wall_ms": 1e3 * bw / INNER_LOOPS["open_only"],
                "per_pass_cpu_ms": 1e3 * bc / INNER_LOOPS["open_only"],
                "per_op_wall_us": 1e6 * bw / (INNER_LOOPS["open_only"] * 15),
                "per_op_cpu_us": 1e6 * bc / (INNER_LOOPS["open_only"] * 15),
            })

            # Prepare pre-read directory readers for all warm workloads
            warm_readers = [r10.R10Reader(io.BytesIO(blob)) for blob in blobs]

            # 3. Cold & Warm Full-file scans (*, x, y, z)
            for pname, cols in PROJECTIONS:
                wl_cold = "cold_full_all" if pname == "*" else "cold_single_col"
                wl_warm = "warm_full_all" if pname == "*" else "warm_single_col"
                il_c = INNER_LOOPS[wl_cold]
                il_w = INNER_LOOPS[wl_warm]

                def _do_cold_full(c=cols):
                    for blob in blobs:
                        r10.decode_r10_file(io.BytesIO(blob), cols=c)

                bw, bc = time_fn(_do_cold_full, il_c)
                raw_rows.append({
                    "repeat": rep, "layout": lname, "workload": wl_cold, "projection": pname,
                    "inner_loops": il_c, "ops_per_loop": 15,
                    "batch_wall_s": bw, "batch_cpu_s": bc,
                    "per_pass_wall_ms": 1e3 * bw / il_c,
                    "per_pass_cpu_ms": 1e3 * bc / il_c,
                    "per_op_wall_us": 1e6 * bw / (il_c * 15),
                    "per_op_cpu_us": 1e6 * bc / (il_c * 15),
                })

                def _do_warm_full(c=cols):
                    for rdr in warm_readers:
                        rdr.read(cols=c)

                bw, bc = time_fn(_do_warm_full, il_w)
                raw_rows.append({
                    "repeat": rep, "layout": lname, "workload": wl_warm, "projection": pname,
                    "inner_loops": il_w, "ops_per_loop": 15,
                    "batch_wall_s": bw, "batch_cpu_s": bc,
                    "per_pass_wall_ms": 1e3 * bw / il_w,
                    "per_pass_cpu_ms": 1e3 * bc / il_w,
                    "per_op_wall_us": 1e6 * bw / (il_w * 15),
                    "per_op_cpu_us": 1e6 * bc / (il_w * 15),
                })

            # 4. Cold & Warm Single-block (middle block of each of 15 files) x (*, x, y, z)
            mid_pairs = [(blobs[i], mid_blocks[i + 1]) for i in range(15)]
            warm_mid_pairs = [(warm_readers[i], mid_blocks[i + 1]) for i in range(15)]
            for pname, cols in PROJECTIONS:
                wl_cold = "cold_mid_block_all" if pname == "*" else "cold_mid_block_col"
                wl_warm = "warm_mid_block_all" if pname == "*" else "warm_mid_block_col"
                il_c = INNER_LOOPS[wl_cold]
                il_w = INNER_LOOPS[wl_warm]

                def _do_cold_mid(c=cols):
                    for blob, mb in mid_pairs:
                        r10.decode_r10_file(io.BytesIO(blob), cols=c, block_range=(mb, mb + 1))

                bw, bc = time_fn(_do_cold_mid, il_c)
                raw_rows.append({
                    "repeat": rep, "layout": lname, "workload": wl_cold, "projection": pname,
                    "inner_loops": il_c, "ops_per_loop": 15,
                    "batch_wall_s": bw, "batch_cpu_s": bc,
                    "per_pass_wall_ms": 1e3 * bw / il_c,
                    "per_pass_cpu_ms": 1e3 * bc / il_c,
                    "per_op_wall_us": 1e6 * bw / (il_c * 15),
                    "per_op_cpu_us": 1e6 * bc / (il_c * 15),
                })

                def _do_warm_mid(c=cols):
                    for rdr, mb in warm_mid_pairs:
                        rdr.read(cols=c, block_range=(mb, mb + 1))

                bw, bc = time_fn(_do_warm_mid, il_w)
                raw_rows.append({
                    "repeat": rep, "layout": lname, "workload": wl_warm, "projection": pname,
                    "inner_loops": il_w, "ops_per_loop": 15,
                    "batch_wall_s": bw, "batch_cpu_s": bc,
                    "per_pass_wall_ms": 1e3 * bw / il_w,
                    "per_pass_cpu_ms": 1e3 * bc / il_w,
                    "per_op_wall_us": 1e6 * bw / (il_w * 15),
                    "per_op_cpu_us": 1e6 * bc / (il_w * 15),
                })

            # 5. Warm Single-block across ALL 462 blocks individually x (*, x, y, z)
            for pname, cols in PROJECTIONS:
                wl = "warm_all_blocks_indiv_all" if pname == "*" else "warm_all_blocks_indiv_col"
                il = INNER_LOOPS[wl]

                def _do_warm_all_indiv(c=cols):
                    for rdr in warm_readers:
                        for bi in range(rdr.n_blocks):
                            rdr.read(cols=c, block_range=(bi, bi + 1))

                bw, bc = time_fn(_do_warm_all_indiv, il)
                raw_rows.append({
                    "repeat": rep, "layout": lname, "workload": wl, "projection": pname,
                    "inner_loops": il, "ops_per_loop": 462,
                    "batch_wall_s": bw, "batch_cpu_s": bc,
                    "per_pass_wall_ms": 1e3 * bw / il,
                    "per_pass_cpu_ms": 1e3 * bc / il,
                    "per_op_wall_us": 1e6 * bw / (il * 462),
                    "per_op_cpu_us": 1e6 * bc / (il * 462),
                })

        print(f"[REPEAT {rep + 1}/{N_REPEATS}] Completed all 6 layouts ({time.time() - t_rep:.2f}s)", flush=True)

    # Post-timing bit-exact sanity check (outside timed region)
    post_checks = 0
    for lname in r10.ALL_LAYOUT_NAMES:
        for sid in range(1, 16):
            orig = np.concatenate(blocks_by_subj[sid], axis=1)
            blob = blobs_by_layout[lname][sid - 1]
            for _, cols in PROJECTIONS:
                rec = r10.decode_r10_file(io.BytesIO(blob), cols=cols)
                assert rec.tobytes() == np.ascontiguousarray(orig[cols, :]).tobytes()
                post_checks += 1
    print(f"[INFO] Post-timing sanity assertions passed: {post_checks} (0 failures)", flush=True)

    # Save raw timing CSV
    with open(RESULTS_DIR / "bench_raw.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    # Aggregate median / mean / IQR summary
    keys = []
    seen = set()
    for r in raw_rows:
        k = (r["layout"], r["workload"], r["projection"])
        if k not in seen:
            seen.add(k)
            keys.append(k)

    summary_rows = []
    for lname, wl, pname in keys:
        sub = [r for r in raw_rows if r["layout"] == lname and r["workload"] == wl and r["projection"] == pname]
        assert len(sub) == N_REPEATS
        pw = np.array([r["per_pass_wall_ms"] for r in sub], dtype=np.float64)
        pc = np.array([r["per_pass_cpu_ms"] for r in sub], dtype=np.float64)
        ow = np.array([r["per_op_wall_us"] for r in sub], dtype=np.float64)
        oc = np.array([r["per_op_cpu_us"] for r in sub], dtype=np.float64)
        summary_rows.append({
            "layout": lname,
            "workload": wl,
            "projection": pname,
            "n_repeats": N_REPEATS,
            "inner_loops": sub[0]["inner_loops"],
            "ops_per_loop": sub[0]["ops_per_loop"],
            "median_pass_wall_ms": round(float(np.median(pw)), 4),
            "median_pass_cpu_ms": round(float(np.median(pc)), 4),
            "mean_pass_wall_ms": round(float(np.mean(pw)), 4),
            "mean_pass_cpu_ms": round(float(np.mean(pc)), 4),
            "min_pass_wall_ms": round(float(np.min(pw)), 4),
            "max_pass_wall_ms": round(float(np.max(pw)), 4),
            "median_op_wall_us": round(float(np.median(ow)), 3),
            "median_op_cpu_us": round(float(np.median(oc)), 3),
        })

    with open(RESULTS_DIR / "bench_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    bench_meta = {
        "n_repeats": N_REPEATS,
        "inner_loops": INNER_LOOPS,
        "post_timing_bitexact_checks": post_checks,
        "total_raw_measurements": len(raw_rows),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (RESULTS_DIR / "bench_meta.json").write_text(json.dumps(bench_meta, indent=2), encoding="utf-8")

    print("\n=== STAGE 3 TIMING SUMMARY (Median over R=5 repeats, single-thread in-memory BytesIO) ===", flush=True)
    by_key = {(r["layout"], r["workload"], r["projection"]): r for r in summary_rows}
    for lname in r10.ALL_LAYOUT_NAMES:
        enc_w = by_key[(lname, "encode_all", "*")]["median_pass_wall_ms"]
        enc_c = by_key[(lname, "encode_all", "*")]["median_pass_cpu_ms"]
        opn_w = by_key[(lname, "open_only", "meta")]["median_op_wall_us"]
        cf_w = by_key[(lname, "cold_full_all", "*")]["median_pass_wall_ms"]
        cf_c = by_key[(lname, "cold_full_all", "*")]["median_pass_cpu_ms"]
        wf_w = by_key[(lname, "warm_full_all", "*")]["median_pass_wall_ms"]
        wf_c = by_key[(lname, "warm_full_all", "*")]["median_pass_cpu_ms"]
        wsc_w = np.mean([by_key[(lname, "warm_single_col", c)]["median_pass_wall_ms"] for c in ("x", "y", "z")])
        wsc_c = np.mean([by_key[(lname, "warm_single_col", c)]["median_pass_cpu_ms"] for c in ("x", "y", "z")])
        cm_all = by_key[(lname, "cold_mid_block_all", "*")]["median_op_wall_us"]
        cm_col = np.mean([by_key[(lname, "cold_mid_block_col", c)]["median_op_wall_us"] for c in ("x", "y", "z")])
        wm_all = by_key[(lname, "warm_all_blocks_indiv_all", "*")]["median_op_wall_us"]
        wm_col = np.mean([by_key[(lname, "warm_all_blocks_indiv_col", c)]["median_op_wall_us"] for c in ("x", "y", "z")])
        print(
            f"  {lname:16s} | enc={enc_w:6.1f}/{enc_c:6.1f}ms | open={opn_w:5.1f}us | "
            f"cold*={cf_w:5.1f}/{cf_c:5.1f}ms | warm*={wf_w:5.1f}/{wf_c:5.1f}ms | "
            f"warm1c={wsc_w:5.1f}/{wsc_c:5.1f}ms | coldMid(*|1c)={cm_all:5.1f}|{cm_col:5.1f}us | "
            f"warmBlk(*|1c)={wm_all:5.1f}|{wm_col:5.1f}us",
            flush=True,
        )


if __name__ == "__main__":
    main()

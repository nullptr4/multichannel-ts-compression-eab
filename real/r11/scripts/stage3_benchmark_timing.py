"""
R11 Stage 3: Separated single-threaded wall & process timing benchmark across all 7 layouts
(A_shared_joint, B_shared_split, B_shared_col, C_indep_binary, C_indep_col,
 D1D2_col_indep, D1D2_col_col).

Strict separation from Stage 2 tracing:
  - ZERO TracingFile / SpanBytesIO wrappers, ZERO assertions, ZERO print statements inside timed loops.
  - Pure in-memory io.BytesIO file objects (same single-thread memory-file protocol as R10 Stage 3;
    explicitly NOT a physical block-device I/O benchmark).
  - Dedicated warmup pass completed before Repeat 0 and excluded from all statistics.
  - R = 5 independent repeats with rotated layout order per repeat.
  - Records both time.perf_counter_ns() (wall) and time.process_time_ns() (CPU process time)
    with fixed, publicly logged inner_loops exceeding Windows 15.625 ms process_time tick.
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

R11_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R11_DIR.parent
R08_DIR = REAL_DIR / "r08"
R10_DIR = REAL_DIR / "r10"
RESULTS_DIR = R11_DIR / "results"
SCRIPTS_DIR = R11_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import r11_container as r11

R08_CSV_DIR = R08_DIR / "data" / "extracted" / "Activity Recognition from Single Chest-Mounted Accelerometer"
R08_MANIFEST_PATH = R08_DIR / "results" / "blocks_manifest.json"

BLOCK_LEN = 4096
N_REPEATS = 5

PROJECTIONS = [
    ("*", [0, 1, 2]),
    ("x", [0]),
    ("y", [1]),
    ("z", [2]),
]

INNER_LOOPS = {
    "open_only": 600,
    "cold_full_all": 2,
    "cold_single_col": 3,
    "warm_full_all": 2,
    "warm_single_col": 3,
    "cold_mid_block_all": 40,
    "cold_mid_block_col": 80,
    "warm_mid_block_all": 40,
    "warm_mid_block_col": 80,
    "cold_all_blocks_indiv_all": 2,
    "cold_all_blocks_indiv_col": 3,
    "warm_all_blocks_indiv_all": 2,
    "warm_all_blocks_indiv_col": 3,
}


def get_layout_file_path(src_root: str, folder: str, ext: str, sid: int) -> Path:
    base = R10_DIR / "files" if src_root == "r10" else R11_DIR / "files"
    return base / folder / f"subj_{sid:02d}{ext}"


def load_ground_truth(per_subj_expected: dict[int, int]) -> dict[int, np.ndarray]:
    gt = {}
    for sid in range(1, 16):
        n_keep = per_subj_expected[sid] * BLOCK_LEN
        xs, ys, zs = [], [], []
        with open(R08_CSV_DIR / f"{sid}.csv", "r", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                xs.append(int(row[1]))
                ys.append(int(row[2]))
                zs.append(int(row[3]))
        gt[sid] = np.ascontiguousarray(np.vstack([
            np.array(xs[:n_keep], dtype=np.int16),
            np.array(ys[:n_keep], dtype=np.int16),
            np.array(zs[:n_keep], dtype=np.int16),
        ]))
    return gt


def time_fn(fn, inner_loops: int) -> tuple[float, float]:
    t_w0 = time.perf_counter_ns()
    t_c0 = time.process_time_ns()
    for _ in range(inner_loops):
        fn()
    t_c1 = time.process_time_ns()
    t_w1 = time.perf_counter_ns()
    return (t_w1 - t_w0) * 1e-9, (t_c1 - t_c0) * 1e-9


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(R08_MANIFEST_PATH.read_text(encoding="utf-8"))
    per_subj_expected = {int(k): int(v) for k, v in manifest["per_subject_block_counts"].items()}
    mid_blocks = {sid: per_subj_expected[sid] // 2 for sid in range(1, 16)}

    blobs_by_layout: dict[str, list[bytes]] = {}
    layout_names = [x[0] for x in r11.PRIMARY_LAYOUTS]
    for lname, src_root, folder, ext in r11.PRIMARY_LAYOUTS:
        blobs_by_layout[lname] = [
            get_layout_file_path(src_root, folder, ext, sid).read_bytes()
            for sid in range(1, 16)
        ]
    print(f"[INFO] Loaded {len(layout_names) * 15} serialized blobs into RAM ({time.time() - t0:.2f}s)", flush=True)

    # Separate Warmup Pass (JIT + cache; excluded from all reported timings)
    t_wu = time.time()
    for lname in layout_names:
        b13 = blobs_by_layout[lname][12]
        rdr = r11.R11Reader(io.BytesIO(b13))
        for _, cols in PROJECTIONS:
            r11.decode_r11_file(io.BytesIO(b13), cols=cols)
            rdr.read(cols=cols)
            r11.decode_r11_file(io.BytesIO(b13), cols=cols, block_range=(mid_blocks[13], mid_blocks[13] + 1))
            rdr.read(cols=cols, block_range=(mid_blocks[13], mid_blocks[13] + 1))
    print(f"[INFO] Warmup pass complete ({time.time() - t_wu:.2f}s; excluded from timings)", flush=True)

    raw_rows = []
    n_blocks_list = [per_subj_expected[sid] for sid in range(1, 16)]

    for rep in range(N_REPEATS):
        t_rep = time.time()
        order = layout_names[rep % len(layout_names) :] + layout_names[: rep % len(layout_names)]

        for lname in order:
            blobs = blobs_by_layout[lname]
            gc.collect()

            # 1. open_only
            def _do_open_only():
                for blob in blobs:
                    r11.R11Reader(io.BytesIO(blob))

            il = INNER_LOOPS["open_only"]
            bw, bc = time_fn(_do_open_only, il)
            raw_rows.append({
                "repeat": rep, "layout": lname, "workload": "open_only", "projection": "meta",
                "inner_loops": il, "ops_per_loop": 15,
                "batch_wall_s": bw, "batch_cpu_s": bc,
                "per_pass_wall_ms": 1e3 * bw / il, "per_pass_cpu_ms": 1e3 * bc / il,
                "per_op_wall_us": 1e6 * bw / (il * 15), "per_op_cpu_us": 1e6 * bc / (il * 15),
            })

            warm_readers = [r11.R11Reader(io.BytesIO(blob)) for blob in blobs]

            # 2. cold & warm full scans (*, x, y, z)
            for pname, cols in PROJECTIONS:
                wl_c = "cold_full_all" if pname == "*" else "cold_single_col"
                wl_w = "warm_full_all" if pname == "*" else "warm_single_col"
                il_c, il_w = INNER_LOOPS[wl_c], INNER_LOOPS[wl_w]

                def _do_cold_full(c=cols):
                    for blob in blobs:
                        r11.decode_r11_file(io.BytesIO(blob), cols=c)

                bw, bc = time_fn(_do_cold_full, il_c)
                raw_rows.append({
                    "repeat": rep, "layout": lname, "workload": wl_c, "projection": pname,
                    "inner_loops": il_c, "ops_per_loop": 15,
                    "batch_wall_s": bw, "batch_cpu_s": bc,
                    "per_pass_wall_ms": 1e3 * bw / il_c, "per_pass_cpu_ms": 1e3 * bc / il_c,
                    "per_op_wall_us": 1e6 * bw / (il_c * 15), "per_op_cpu_us": 1e6 * bc / (il_c * 15),
                })

                def _do_warm_full(c=cols):
                    for rdr in warm_readers:
                        rdr.read(cols=c)

                bw, bc = time_fn(_do_warm_full, il_w)
                raw_rows.append({
                    "repeat": rep, "layout": lname, "workload": wl_w, "projection": pname,
                    "inner_loops": il_w, "ops_per_loop": 15,
                    "batch_wall_s": bw, "batch_cpu_s": bc,
                    "per_pass_wall_ms": 1e3 * bw / il_w, "per_pass_cpu_ms": 1e3 * bc / il_w,
                    "per_op_wall_us": 1e6 * bw / (il_w * 15), "per_op_cpu_us": 1e6 * bc / (il_w * 15),
                })

            # 3. cold & warm mid-block (15 subjects' middle block)
            mid_pairs = [(blobs[i], mid_blocks[i + 1]) for i in range(15)]
            warm_mid_pairs = [(warm_readers[i], mid_blocks[i + 1]) for i in range(15)]
            for pname, cols in PROJECTIONS:
                wl_c = "cold_mid_block_all" if pname == "*" else "cold_mid_block_col"
                wl_w = "warm_mid_block_all" if pname == "*" else "warm_mid_block_col"
                il_c, il_w = INNER_LOOPS[wl_c], INNER_LOOPS[wl_w]

                def _do_cold_mid(c=cols):
                    for blob, mb in mid_pairs:
                        r11.decode_r11_file(io.BytesIO(blob), cols=c, block_range=(mb, mb + 1))

                bw, bc = time_fn(_do_cold_mid, il_c)
                raw_rows.append({
                    "repeat": rep, "layout": lname, "workload": wl_c, "projection": pname,
                    "inner_loops": il_c, "ops_per_loop": 15,
                    "batch_wall_s": bw, "batch_cpu_s": bc,
                    "per_pass_wall_ms": 1e3 * bw / il_c, "per_pass_cpu_ms": 1e3 * bc / il_c,
                    "per_op_wall_us": 1e6 * bw / (il_c * 15), "per_op_cpu_us": 1e6 * bc / (il_c * 15),
                })

                def _do_warm_mid(c=cols):
                    for rdr, mb in warm_mid_pairs:
                        rdr.read(cols=c, block_range=(mb, mb + 1))

                bw, bc = time_fn(_do_warm_mid, il_w)
                raw_rows.append({
                    "repeat": rep, "layout": lname, "workload": wl_w, "projection": pname,
                    "inner_loops": il_w, "ops_per_loop": 15,
                    "batch_wall_s": bw, "batch_cpu_s": bc,
                    "per_pass_wall_ms": 1e3 * bw / il_w, "per_pass_cpu_ms": 1e3 * bc / il_w,
                    "per_op_wall_us": 1e6 * bw / (il_w * 15), "per_op_cpu_us": 1e6 * bc / (il_w * 15),
                })

            # 4. cold & warm ALL-462-blocks individual point reads
            blob_nb_pairs = list(zip(blobs, n_blocks_list))
            for pname, cols in PROJECTIONS:
                wl_c = "cold_all_blocks_indiv_all" if pname == "*" else "cold_all_blocks_indiv_col"
                wl_w = "warm_all_blocks_indiv_all" if pname == "*" else "warm_all_blocks_indiv_col"
                il_c, il_w = INNER_LOOPS[wl_c], INNER_LOOPS[wl_w]

                def _do_cold_all_indiv(c=cols):
                    for blob, nb in blob_nb_pairs:
                        for bi in range(nb):
                            r11.decode_r11_file(io.BytesIO(blob), cols=c, block_range=(bi, bi + 1))

                bw, bc = time_fn(_do_cold_all_indiv, il_c)
                raw_rows.append({
                    "repeat": rep, "layout": lname, "workload": wl_c, "projection": pname,
                    "inner_loops": il_c, "ops_per_loop": 462,
                    "batch_wall_s": bw, "batch_cpu_s": bc,
                    "per_pass_wall_ms": 1e3 * bw / il_c, "per_pass_cpu_ms": 1e3 * bc / il_c,
                    "per_op_wall_us": 1e6 * bw / (il_c * 462), "per_op_cpu_us": 1e6 * bc / (il_c * 462),
                })

                def _do_warm_all_indiv(c=cols):
                    for rdr in warm_readers:
                        for bi in range(rdr.n_blocks):
                            rdr.read(cols=c, block_range=(bi, bi + 1))

                bw, bc = time_fn(_do_warm_all_indiv, il_w)
                raw_rows.append({
                    "repeat": rep, "layout": lname, "workload": wl_w, "projection": pname,
                    "inner_loops": il_w, "ops_per_loop": 462,
                    "batch_wall_s": bw, "batch_cpu_s": bc,
                    "per_pass_wall_ms": 1e3 * bw / il_w, "per_pass_cpu_ms": 1e3 * bc / il_w,
                    "per_op_wall_us": 1e6 * bw / (il_w * 462), "per_op_cpu_us": 1e6 * bc / (il_w * 462),
                })

        print(f"[REPEAT {rep + 1}/{N_REPEATS}] Completed all 7 layouts ({time.time() - t_rep:.2f}s)", flush=True)

    # Post-timing bit-exact sanity check (outside timed region)
    gt = load_ground_truth(per_subj_expected)
    post_checks = 0
    for lname in layout_names:
        for sid in range(1, 16):
            orig = gt[sid]
            blob = blobs_by_layout[lname][sid - 1]
            for _, cols in PROJECTIONS:
                rec = r11.decode_r11_file(io.BytesIO(blob), cols=cols)
                assert rec.tobytes() == np.ascontiguousarray(orig[cols, :]).tobytes()
                post_checks += 1
    print(f"[INFO] Post-timing bit-exact sanity checks passed: {post_checks} (0 failures)", flush=True)

    with open(RESULTS_DIR / "bench_raw.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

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

    meta = {
        "n_repeats": N_REPEATS,
        "inner_loops": INNER_LOOPS,
        "post_timing_bitexact_checks": post_checks,
        "total_raw_measurements": len(raw_rows),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (RESULTS_DIR / "bench_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    by_k = {(r["layout"], r["workload"], r["projection"]): r for r in summary_rows}
    print("\n=== STAGE 3 TIMING SUMMARY (Median over R=5 repeats, single-thread in-memory BytesIO) ===", flush=True)
    for lname in layout_names:
        opn = by_k[(lname, "open_only", "meta")]["median_op_wall_us"]
        cf = by_k[(lname, "cold_full_all", "*")]["median_pass_wall_ms"]
        cf_c = by_k[(lname, "cold_full_all", "*")]["median_pass_cpu_ms"]
        csc = np.mean([by_k[(lname, "cold_single_col", c)]["median_pass_wall_ms"] for c in ("x", "y", "z")])
        wf = by_k[(lname, "warm_full_all", "*")]["median_pass_wall_ms"]
        wsc = np.mean([by_k[(lname, "warm_single_col", c)]["median_pass_wall_ms"] for c in ("x", "y", "z")])
        cb3 = by_k[(lname, "cold_all_blocks_indiv_all", "*")]["median_op_wall_us"]
        cb1 = np.mean([by_k[(lname, "cold_all_blocks_indiv_col", c)]["median_op_wall_us"] for c in ("x", "y", "z")])
        wb3 = by_k[(lname, "warm_all_blocks_indiv_all", "*")]["median_op_wall_us"]
        wb1 = np.mean([by_k[(lname, "warm_all_blocks_indiv_col", c)]["median_op_wall_us"] for c in ("x", "y", "z")])
        print(
            f"  {lname:15s} | open={opn:5.1f}us | cold*={cf:5.1f}/{cf_c:5.1f}ms | cold1c={csc:5.1f}ms | "
            f"warm*={wf:5.1f}ms | warm1c={wsc:5.1f}ms | coldBlk(*|1c)={cb3:5.1f}|{cb1:5.1f}us | "
            f"warmBlk(*|1c)={wb3:5.1f}|{wb1:5.1f}us",
            flush=True,
        )


if __name__ == "__main__":
    main()

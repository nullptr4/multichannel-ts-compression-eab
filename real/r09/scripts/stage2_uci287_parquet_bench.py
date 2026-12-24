"""
R09 Stage 2: Single-threaded in-memory Parquet benchmark on UCI 287
(15 subjects, 462 blocks x 4096 rows, 3 int16 measurement columns).

Measures with separated warmup, R=5 rotated repeats, NO printing inside timed sections,
and dual clocks (perf_counter_ns wall time + process_time_ns CPU time):
  1. write_all:               Write all 15 subject files via pa.BufferOutputStream
  2. read_full_all:           Full decode of all 15 subject files (all 3 cols, all 462 RGs)
  3. read_single_col_{x,y,z}: Single-column projection across all 15 files (462 RGs)
  4. read_rg_all_cols_warm:   Single-RG all-cols via pf.read_row_group(rg) across all 462 RGs (warm handle)
  5. read_rg_all_cols_cold:   Cold-open ParquetFile + read 1 middle RG (n_rg//2) per subject (15 RGs)
  6. read_rg_single_col_warm_{x,y,z}: Single-RG single-col across all 462 RGs (warm handle)
  7. read_rg_single_col_cold_{x,y,z}: Cold-open ParquetFile + read 1 middle RG single-col per subject (15 RGs)
"""
import csv
import json
import os
import platform
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

from stage1_uci287_parquet_audit import (
    BLOCK_LEN,
    COL_NAMES,
    CONFIGS,
    R08_MANIFEST_PATH,
    RESULTS_DIR,
    load_uci287_subjects,
    verify_col_exact,
)

N_REPS = 5
SHORT_COL = {"x_acceleration": "x", "y_acceleration": "y", "z_acceleration": "z"}

# Fixed inner loop counts per repeat so every timed measurement comfortably exceeds
# Windows process_time() 15.625 ms tick quantum while keeping total runtime ~1-2 min.
INNER_LOOPS = {
    "write_all": 5,
    "read_full_all": 10,
    "read_single_col": 20,
    "read_rg_all_cols_warm": 10,
    "read_rg_single_col_warm": 15,
    "read_rg_all_cols_cold": 100,
    "read_rg_single_col_cold": 100,
}


def build_buffers_for_config(subjects, cfg_kw):
    bufs = []
    meta_info = {
        "total_file_bytes": 0,
        "col_sum_bytes": 0,
        "col_bytes": {c: 0 for c in COL_NAMES},
        "meta_rem_bytes": 0,
        "mid_rg_all_bytes": 0,
        "mid_rg_col_bytes": {c: 0 for c in COL_NAMES},
        "mid_rg_indices": [],
    }
    for s in subjects:
        sink = pa.BufferOutputStream()
        pq.write_table(s["table"], sink, **cfg_kw)
        buf = sink.getvalue()
        bufs.append(buf)
        pf = pq.ParquetFile(pa.BufferReader(buf))
        md = pf.metadata
        mid_rg = s["n_blocks"] // 2
        meta_info["mid_rg_indices"].append(mid_rg)
        file_b = len(buf)
        meta_info["total_file_bytes"] += file_b
        c_sum = 0
        for rg_i in range(md.num_row_groups):
            rg = md.row_group(rg_i)
            for c_i, cname in enumerate(COL_NAMES):
                cb = rg.column(c_i).total_compressed_size
                meta_info["col_bytes"][cname] += cb
                c_sum += cb
                if rg_i == mid_rg:
                    meta_info["mid_rg_col_bytes"][cname] += cb
                    meta_info["mid_rg_all_bytes"] += cb
        meta_info["col_sum_bytes"] += c_sum
        meta_info["meta_rem_bytes"] += (file_b - c_sum)
    return bufs, meta_info


def run_timed(fn, inner_loops: int):
    tw0 = time.perf_counter_ns()
    tc0 = time.process_time_ns()
    acc = 0
    for _ in range(inner_loops):
        acc += fn()
    tc1 = time.process_time_ns()
    tw1 = time.perf_counter_ns()
    return (tw1 - tw0) / 1e9, (tc1 - tc0) / 1e9, acc


def main():
    t0 = time.perf_counter()
    assert pa.cpu_count() == 1 and pa.io_thread_count() == 1
    manifest = json.loads(R08_MANIFEST_PATH.read_text(encoding="utf-8"))
    subjects = load_uci287_subjects(manifest)
    n_files = len(subjects)
    tot_rgs = sum(s["n_blocks"] for s in subjects)
    tot_rows = sum(s["n_rows"] for s in subjects)
    tot_raw_bytes = sum(s["raw_bytes"] for s in subjects)
    single_col_raw_bytes = tot_rows * 2
    mid_rgs_count = n_files  # 1 middle RG per subject = 15 RGs
    mid_rgs_rows = mid_rgs_count * BLOCK_LEN
    mid_rgs_all_raw_bytes = mid_rgs_rows * 3 * 2
    mid_rgs_sc_raw_bytes = mid_rgs_rows * 2

    print(
        f"[INFO] Stage 2 UCI 287 Bench | files={n_files} rgs={tot_rgs} rows={tot_rows:,} "
        f"raw={tot_raw_bytes:,} B | R={N_REPS} | PyArrow {pa.__version__} (cpu={pa.cpu_count()}, io={pa.io_thread_count()})",
        flush=True,
    )

    # Pre-encode all 10 configs in memory and verify once during warmup phase
    cfg_bufs = {}
    cfg_meta = {}
    warmup_checks = 0

    t_warm0 = time.perf_counter()
    for cfg_name, cfg_kw in CONFIGS:
        bufs, minfo = build_buffers_for_config(subjects, cfg_kw)
        cfg_bufs[cfg_name] = bufs
        cfg_meta[cfg_name] = minfo

        # Warmup every read path + verify exactness outside timed loop
        for idx, (s, buf) in enumerate(zip(subjects, bufs)):
            pf = pq.ParquetFile(pa.BufferReader(buf))
            t_full = pf.read(use_threads=False)
            for cname in COL_NAMES:
                verify_col_exact(t_full.column(cname), s["arrays"][cname], f"warm/{cfg_name}/s{s['subject']}/full/{cname}")
                warmup_checks += 1
            for cname in COL_NAMES:
                t_sc = pf.read(columns=[cname], use_threads=False)
                verify_col_exact(t_sc.column(cname), s["arrays"][cname], f"warm/{cfg_name}/s{s['subject']}/sc/{cname}")
                warmup_checks += 1
            mid_rg = minfo["mid_rg_indices"][idx]
            st, ed = mid_rg * BLOCK_LEN, (mid_rg + 1) * BLOCK_LEN
            t_rg = pf.read_row_group(mid_rg, use_threads=False)
            for cname in COL_NAMES:
                verify_col_exact(t_rg.column(cname), s["arrays"][cname][st:ed], f"warm/{cfg_name}/s{s['subject']}/rg_all/{cname}")
                warmup_checks += 1
            for cname in COL_NAMES:
                t_rg_sc = pf.read_row_group(mid_rg, columns=[cname], use_threads=False)
                verify_col_exact(t_rg_sc.column(cname), s["arrays"][cname][st:ed], f"warm/{cfg_name}/s{s['subject']}/rg_sc/{cname}")
                warmup_checks += 1
    warmup_sec = time.perf_counter() - t_warm0
    print(f"[INFO] Warmup & pre-verification complete in {warmup_sec:.2f}s (checks passed={warmup_checks}, 0 failures)", flush=True)

    raw_records = []
    post_checks = 0

    def record(rep, cfg_name, workload, col_label, n_ops_per_loop, inner_loops,
               rows_per_loop, raw_bytes_per_loop, encoded_bytes_per_loop, wall_s, cpu_s, acc_rows):
        assert acc_rows == rows_per_loop * inner_loops, f"Row count mismatch in {cfg_name}/{workload}: {acc_rows}"
        wall_per_loop = wall_s / inner_loops
        cpu_per_loop = cpu_s / inner_loops
        wall_per_op_us = (wall_per_loop / n_ops_per_loop) * 1e6
        cpu_per_op_us = (cpu_per_loop / n_ops_per_loop) * 1e6
        raw_mib_per_loop = raw_bytes_per_loop / (1024.0 * 1024.0)
        raw_records.append({
            "rep": rep,
            "config": cfg_name,
            "workload": workload,
            "column": col_label,
            "inner_loops": inner_loops,
            "ops_per_loop": n_ops_per_loop,
            "rows_per_loop": rows_per_loop,
            "raw_bytes_per_loop": raw_bytes_per_loop,
            "encoded_bytes_per_loop": encoded_bytes_per_loop,
            "batch_wall_s": round(wall_s, 6),
            "batch_cpu_s": round(cpu_s, 6),
            "per_pass_wall_s": round(wall_per_loop, 6),
            "per_pass_cpu_s": round(cpu_per_loop, 6),
            "per_op_wall_us": round(wall_per_op_us, 3),
            "per_op_cpu_us": round(cpu_per_op_us, 3),
            "raw_mib_s_wall": round(raw_mib_per_loop / wall_per_loop, 3) if wall_per_loop > 0 else 0.0,
            "raw_mib_s_cpu": round(raw_mib_per_loop / cpu_per_loop, 3) if cpu_per_loop > 0 else 0.0,
            "verify_mode": "bit_exact_tobytes_pre_and_post",
        })

    for rep in range(N_REPS):
        t_rep = time.perf_counter()
        order = CONFIGS[rep % len(CONFIGS):] + CONFIGS[:rep % len(CONFIGS)]
        for cfg_name, cfg_kw in order:
            bufs = cfg_bufs[cfg_name]
            minfo = cfg_meta[cfg_name]
            mid_rgs = minfo["mid_rg_indices"]

            # 1. Write all 15 subject files
            def _do_write():
                r_acc = 0
                for s in subjects:
                    sink = pa.BufferOutputStream()
                    pq.write_table(s["table"], sink, **cfg_kw)
                    _b = sink.getvalue()
                    r_acc += s["n_rows"]
                return r_acc

            w_s, c_s, acc = run_timed(_do_write, INNER_LOOPS["write_all"])
            record(rep, cfg_name, "write_all", "all", n_files, INNER_LOOPS["write_all"],
                   tot_rows, tot_raw_bytes, minfo["total_file_bytes"], w_s, c_s, acc)

            # 2. Full decode of all 15 subject files (all 3 cols, all 462 RGs)
            def _do_read_full():
                r_acc = 0
                for buf in bufs:
                    pf = pq.ParquetFile(pa.BufferReader(buf))
                    t = pf.read(use_threads=False)
                    r_acc += t.num_rows
                return r_acc

            w_s, c_s, acc = run_timed(_do_read_full, INNER_LOOPS["read_full_all"])
            record(rep, cfg_name, "read_full_all", "all", n_files, INNER_LOOPS["read_full_all"],
                   tot_rows, tot_raw_bytes, minfo["total_file_bytes"], w_s, c_s, acc)

            # 3. Single-column projection across all 15 files (x, y, z individually)
            for cname in COL_NAMES:
                sc_enc_bytes = minfo["col_bytes"][cname] + minfo["meta_rem_bytes"]

                def _do_read_sc(col=cname):
                    r_acc = 0
                    for buf in bufs:
                        pf = pq.ParquetFile(pa.BufferReader(buf))
                        t = pf.read(columns=[col], use_threads=False)
                        r_acc += t.num_rows
                    return r_acc

                w_s, c_s, acc = run_timed(_do_read_sc, INNER_LOOPS["read_single_col"])
                record(rep, cfg_name, "read_single_col", SHORT_COL[cname], n_files, INNER_LOOPS["read_single_col"],
                       tot_rows, single_col_raw_bytes, sc_enc_bytes, w_s, c_s, acc)

            # Open warm handles for warm single-RG measurements
            warm_pfs = [(pq.ParquetFile(pa.BufferReader(buf)), s["n_blocks"]) for buf, s in zip(bufs, subjects)]

            # 4a. Single row group, all columns (warm handle, across all 462 RGs)
            def _do_rg_all_warm():
                r_acc = 0
                for pf, nb in warm_pfs:
                    for rg_i in range(nb):
                        t = pf.read_row_group(rg_i, use_threads=False)
                        r_acc += t.num_rows
                return r_acc

            w_s, c_s, acc = run_timed(_do_rg_all_warm, INNER_LOOPS["read_rg_all_cols_warm"])
            record(rep, cfg_name, "read_rg_all_cols_warm", "all", tot_rgs, INNER_LOOPS["read_rg_all_cols_warm"],
                   tot_rows, tot_raw_bytes, minfo["col_sum_bytes"], w_s, c_s, acc)

            # 4b. Single row group, all columns (cold open + middle RG per subject = 15 RGs)
            def _do_rg_all_cold():
                r_acc = 0
                for buf, mrg in zip(bufs, mid_rgs):
                    pf = pq.ParquetFile(pa.BufferReader(buf))
                    t = pf.read_row_group(mrg, use_threads=False)
                    r_acc += t.num_rows
                return r_acc

            w_s, c_s, acc = run_timed(_do_rg_all_cold, INNER_LOOPS["read_rg_all_cols_cold"])
            record(rep, cfg_name, "read_rg_all_cols_cold", "all", mid_rgs_count, INNER_LOOPS["read_rg_all_cols_cold"],
                   mid_rgs_rows, mid_rgs_all_raw_bytes, minfo["mid_rg_all_bytes"] + minfo["meta_rem_bytes"], w_s, c_s, acc)

            # 5a. Single row group, single column (warm handle, across all 462 RGs, x/y/z)
            for cname in COL_NAMES:
                def _do_rg_sc_warm(col=cname):
                    r_acc = 0
                    for pf, nb in warm_pfs:
                        for rg_i in range(nb):
                            t = pf.read_row_group(rg_i, columns=[col], use_threads=False)
                            r_acc += t.num_rows
                    return r_acc

                w_s, c_s, acc = run_timed(_do_rg_sc_warm, INNER_LOOPS["read_rg_single_col_warm"])
                record(rep, cfg_name, "read_rg_single_col_warm", SHORT_COL[cname], tot_rgs, INNER_LOOPS["read_rg_single_col_warm"],
                       tot_rows, single_col_raw_bytes, minfo["col_bytes"][cname], w_s, c_s, acc)

            # 5b. Single row group, single column (cold open + middle RG per subject, x/y/z)
            for cname in COL_NAMES:
                def _do_rg_sc_cold(col=cname):
                    r_acc = 0
                    for buf, mrg in zip(bufs, mid_rgs):
                        pf = pq.ParquetFile(pa.BufferReader(buf))
                        t = pf.read_row_group(mrg, columns=[col], use_threads=False)
                        r_acc += t.num_rows
                    return r_acc

                w_s, c_s, acc = run_timed(_do_rg_sc_cold, INNER_LOOPS["read_rg_single_col_cold"])
                record(rep, cfg_name, "read_rg_single_col_cold", SHORT_COL[cname], mid_rgs_count, INNER_LOOPS["read_rg_single_col_cold"],
                       mid_rgs_rows, mid_rgs_sc_raw_bytes, minfo["mid_rg_col_bytes"][cname] + minfo["meta_rem_bytes"], w_s, c_s, acc)

        print(f"  [REP {rep+1}/{N_REPS}] complete ({time.perf_counter()-t_rep:.2f}s)", flush=True)

    # Post-timing exact bit-for-bit verification (outside all timers)
    for cfg_name, cfg_kw in CONFIGS:
        bufs = cfg_bufs[cfg_name]
        for s, buf in zip(subjects, bufs):
            pf = pq.ParquetFile(pa.BufferReader(buf))
            t_full = pf.read(use_threads=False)
            for cname in COL_NAMES:
                verify_col_exact(t_full.column(cname), s["arrays"][cname], f"post/{cfg_name}/s{s['subject']}/{cname}")
                post_checks += 1

    # Save raw CSV
    raw_csv_path = RESULTS_DIR / "uci287_bench_raw.csv"
    with open(raw_csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_records[0].keys()))
        w.writeheader()
        w.writerows(raw_records)

    # Aggregate summary by (config, workload, column)
    groups = {}
    for r in raw_records:
        key = (r["config"], r["workload"], r["column"])
        groups.setdefault(key, []).append(r)

    summary_rows = []
    for (cfg_name, workload, col_label), rows in groups.items():
        pw = np.array([r["per_pass_wall_s"] for r in rows], dtype=np.float64)
        pc = np.array([r["per_pass_cpu_s"] for r in rows], dtype=np.float64)
        ow = np.array([r["per_op_wall_us"] for r in rows], dtype=np.float64)
        oc = np.array([r["per_op_cpu_us"] for r in rows], dtype=np.float64)
        bw = np.array([r["batch_wall_s"] for r in rows], dtype=np.float64)
        bc = np.array([r["batch_cpu_s"] for r in rows], dtype=np.float64)
        raw_mib = rows[0]["raw_bytes_per_loop"] / (1024.0 * 1024.0)
        med_pw = float(np.median(pw))
        med_pc = float(np.median(pc))
        summary_rows.append({
            "config": cfg_name,
            "workload": workload,
            "column": col_label,
            "n_reps": len(rows),
            "inner_loops": rows[0]["inner_loops"],
            "ops_per_loop": rows[0]["ops_per_loop"],
            "rows_per_loop": rows[0]["rows_per_loop"],
            "raw_bytes_per_loop": rows[0]["raw_bytes_per_loop"],
            "encoded_bytes_per_loop": rows[0]["encoded_bytes_per_loop"],
            "batch_wall_median_s": round(float(np.median(bw)), 4),
            "batch_cpu_median_s": round(float(np.median(bc)), 4),
            "per_pass_wall_median_ms": round(med_pw * 1e3, 4),
            "per_pass_wall_mean_ms": round(float(np.mean(pw)) * 1e3, 4),
            "per_pass_wall_std_ms": round(float(np.std(pw, ddof=1)) * 1e3, 4),
            "per_pass_cpu_median_ms": round(med_pc * 1e3, 4),
            "per_pass_cpu_mean_ms": round(float(np.mean(pc)) * 1e3, 4),
            "per_pass_cpu_std_ms": round(float(np.std(pc, ddof=1)) * 1e3, 4),
            "per_op_wall_median_us": round(float(np.median(ow)), 3),
            "per_op_cpu_median_us": round(float(np.median(oc)), 3),
            "raw_mib_s_wall_median": round(raw_mib / med_pw, 2) if med_pw > 0 else 0.0,
            "raw_mib_s_cpu_median": round(raw_mib / med_pc, 2) if med_pc > 0 else 0.0,
        })

    sum_csv_path = RESULTS_DIR / "uci287_bench_summary.csv"
    with open(sum_csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    meta_json = {
        "stage": "stage2_uci287_parquet_bench",
        "python_version": platform.python_version(),
        "pyarrow_version": pa.__version__,
        "numpy_version": np.__version__,
        "pa_cpu_count": pa.cpu_count(),
        "pa_io_thread_count": pa.io_thread_count(),
        "n_reps": N_REPS,
        "inner_loops": INNER_LOOPS,
        "warmup_sec": round(warmup_sec, 3),
        "warmup_bitexact_checks_passed": warmup_checks,
        "post_bitexact_checks_passed": post_checks,
        "total_raw_rows_recorded": len(raw_records),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (RESULTS_DIR / "uci287_bench_meta.json").write_text(json.dumps(meta_json, indent=2), encoding="utf-8")

    # Print compact summary table for key workloads
    print("\n--- UCI 287 Parquet Single-Threaded In-Memory Benchmark (Median of R=5) ---", flush=True)
    by_key = {(r["config"], r["workload"], r["column"]): r for r in summary_rows}
    for cfg_name, _ in CONFIGS:
        rw = by_key[(cfg_name, "write_all", "all")]
        rf = by_key[(cfg_name, "read_full_all", "all")]
        rx = by_key[(cfg_name, "read_single_col", "x")]
        rg_all_w = by_key[(cfg_name, "read_rg_all_cols_warm", "all")]
        rg_x_w = by_key[(cfg_name, "read_rg_single_col_warm", "x")]
        rg_all_c = by_key[(cfg_name, "read_rg_all_cols_cold", "all")]
        rg_x_c = by_key[(cfg_name, "read_rg_single_col_cold", "x")]
        print(
            f"  {cfg_name:16s} | W={rw['per_pass_wall_median_ms']:6.2f}ms (CPU {rw['per_pass_cpu_median_ms']:6.2f}) | "
            f"FullR={rf['per_pass_wall_median_ms']:6.2f}ms (CPU {rf['per_pass_cpu_median_ms']:6.2f}) | "
            f"ColX={rx['per_pass_wall_median_ms']:5.2f}ms | "
            f"RG_all(w/c)={rg_all_w['per_op_wall_median_us']:6.1f}/{rg_all_c['per_op_wall_median_us']:6.1f}us | "
            f"RG_x(w/c)={rg_x_w['per_op_wall_median_us']:5.1f}/{rg_x_c['per_op_wall_median_us']:6.1f}us",
            flush=True,
        )
    print(f"\n[DONE] Stage 2 completed in {meta_json['elapsed_sec']:.2f}s | post checks passed={post_checks}", flush=True)


if __name__ == "__main__":
    main()

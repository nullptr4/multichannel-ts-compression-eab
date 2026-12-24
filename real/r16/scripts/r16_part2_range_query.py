"""
R16 Part 2: Real Independent File Range-Query Correctness & Cold/Warm Interleaved Benchmark.

Strictly local CPU, single-threaded numerical libraries, zero external calls/installs, relative paths only.
Writes ONLY under real/r16/.

What this script does:
  1. Verifies all 24 real R16BLK01 container files in real/r16/files/ (fixed 64B header, explicit uint64
     byte offset table, monotonicity, and disk file length == header.total_file_bytes == offsets[-1]).
  2. Uses fixed random seed (default 20261224) to generate IDENTICAL full-column range queries of length
     q_len in {32, 512, 4096} for every parent block (ECG 96 x 3 = 288; chest 462 x 3 = 1,386),
     with start offsets uniformly sampled from legal positions [0, 4096 - q_len].
  3. Warms up Numba/libFLAC decoders on in-memory sample blocks (WITHOUT touching the 24 .r16c files).
  4. Cold-handle regime (`cold_open_nodir`, 1 full interleaved pass over all 20,088 query executions):
     - No in-memory directory, no persistent file handle: per query opens file, reads ONLY the required
       offset-table slice [g0..g1+1], seeks & reads ONLY hit subblock bytes, closes file, decodes & slices.
     - Explicitly disclosed: files were written locally earlier so OS page cache may still hit; this
       measures cold-handle / uncached-directory / first-read path, NOT cold physical disk random I/O.
     - Verifies 100% bit-exact equality against ground-truth parent slices (0 failures tolerated).
  5. Warm-handle + in-memory directory regime (`warm_memdir_fd`, default 5 interleaved rounds >= 3):
     - Explicitly disclosed: 64B header + byte offset table loaded once and kept resident in memory;
       persistent read-only file handles kept open; compressed payloads NOT cached in userspace.
     - Pre-warms all 24 files and handles, then executes `rounds` full randomly-interleaved passes over
       all 20,088 query executions, recording split `read_ns` (seek+read) and `decode_slice_ns` (decode+slice)
       plus 100% bit-exact verification outside the timer.
  6. Saves full per-query log (20,088 rows), per-round timing summary, aggregated summary CSV & JSON.
"""

import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numba
import numpy as np
import soundfile as sf

R16_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R16_DIR.parent
ROOT_DIR = REAL_DIR.parent
SCRIPTS_DIR = R16_DIR / "scripts"
RESULTS_DIR = R16_DIR / "results"
FILES_DIR = R16_DIR / "files"
LOGS_DIR = R16_DIR / "logs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(REAL_DIR / "r15" / "scripts"))

import r15_codecs as r15
import r16_container as r16c

SUB_SIZES = [512, 1024, 2048, 4096]
STRATEGIES = ["flac_l8", "strategy_a", "strategy_b"]
Q_LENS = [32, 512, 4096]


def log_msg(fp, msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    fp.write(line + "\n")
    fp.flush()


def decode_and_slice_range(
    raw_chunk: bytes,
    rel_starts: list,
    rel_ends: list,
    sub_first: int,
    sub_T: int,
    q_start: int,
    q_len: int,
    C: int,
    strategy: str,
) -> np.ndarray:
    """Decode only the hit subblocks in raw_chunk and return exact C-contiguous (C, q_len) int16 slice."""
    n_hit = len(rel_starts)
    is_flac = (strategy == "flac_l8")
    q_end = q_start + q_len

    if n_hit == 1:
        dec = r15.decode_flac_l8_block(raw_chunk) if is_flac else r15.decode_strategy_block(raw_chunk)
        lo = q_start - sub_first * sub_T
        return np.ascontiguousarray(dec[:, lo : lo + q_len], dtype=np.int16)

    out = np.empty((C, q_len), dtype=np.int16)
    out_pos = 0
    for k in range(n_hit):
        sub_blob = raw_chunk[rel_starts[k] : rel_ends[k]]
        dec = r15.decode_flac_l8_block(sub_blob) if is_flac else r15.decode_strategy_block(sub_blob)
        s = sub_first + k
        sub_row0 = s * sub_T
        sub_row1 = sub_row0 + sub_T
        lo = (q_start - sub_row0) if q_start > sub_row0 else 0
        hi = (q_end - sub_row0) if q_end < sub_row1 else sub_T
        cnt = hi - lo
        out[:, out_pos : out_pos + cnt] = dec[:, lo:hi]
        out_pos += cnt
    return out


def cv_pct(vals: list) -> float:
    if len(vals) < 2:
        return 0.0
    m = statistics.mean(vals)
    if m == 0:
        return 0.0
    return 100.0 * statistics.stdev(vals) / m


def main():
    parser = argparse.ArgumentParser(description="R16 Part 2 Range Query Benchmark")
    parser.add_argument("--seed", type=int, default=20261224, help="Fixed RNG seed")
    parser.add_argument("--rounds", type=int, default=5, help="Warm interleaved timing rounds (>=3)")
    args = parser.parse_args()
    assert args.rounds >= 3, "Must run at least 3 interleaved rounds after warmup"

    t0_all = time.perf_counter()
    log_path = LOGS_DIR / "run_part2.log"
    with open(log_path, "w", encoding="utf-8") as log_fp:
        log_msg(log_fp, f"=== R16 Part 2: Range Query Verification & Timing (seed={args.seed}, rounds={args.rounds}) ===")
        log_msg(log_fp, f"Python={platform.python_version()}, NumPy={np.__version__}, "
                        f"Numba={numba.__version__} (threads={numba.get_num_threads()}), "
                        f"soundfile={sf.__version__} ({sf.__libsndfile_version__})")

        # 1. Load ground-truth parent blocks
        items = r15.load_r12_workload()
        ds_items = {
            "ECG": [it for it in items if it["dataset"] == "ECG"],
            "chest": [it for it in items if it["dataset"] == "chest"],
        }
        assert len(ds_items["ECG"]) == 96 and len(ds_items["chest"]) == 462

        # 2. Warm up ALL Numba/libFLAC decode paths purely in-memory BEFORE touching .r16c files
        #    Explicitly compile delta1, delta2, primary lag-predictor, Huffman, Rice, and FLAC decoders
        #    so zero lazy JIT compilation occurs during cold-handle or warm timing passes.
        log_msg(log_fp, "Warming up ALL Numba/libFLAC decode kernels in memory (files untouched)...")
        r15.warmup_all_kernels(ds_items["ECG"][0]["x"][:, :512].copy(), ds_items["chest"][0]["x"][:, :512].copy())
        r15.warmup_all_kernels(ds_items["ECG"][0]["x"], ds_items["chest"][0]["x"])
        _wx = ds_items["chest"][0]["x"][:, :512].copy()
        _wd1 = r15.r02._encode_delta1_i16(_wx)
        _wd2 = r15.r02._encode_delta2_i16(_wx)
        assert r15.verify_bit_exact(_wx, r15.r02._decode_delta1_i16(_wd1))
        assert r15.verify_bit_exact(_wx, r15.r02._decode_delta2_i16(_wd2))
        for _m_id, _d_arr in [(r15.r02.INT_M_DELTA1, _wd1), (r15.r02.INT_M_DELTA2, _wd2)]:
            _hb = b"\xe1" + r15._pack_sli2_huff_block(_d_arr, _m_id, r15.SEG_LEN, b"")
            _rb = b"\xe2" + r15._pack_sli2_rice_block(_d_arr, _m_id, r15.SEG_LEN, b"")
            assert r15.verify_bit_exact(_wx, r15.r02.decode_int_block(_hb))
            assert r15.verify_bit_exact(_wx, r15.rc.decode_int_block_r12(_rb))
        log_msg(log_fp, "Decoder JIT warmup complete (all primary/delta1/delta2/Huffman/Rice/FLAC branches compiled).")

        # 3. Verify all 24 container file paths exist and inspect fixed headers (deferring full payload reads)
        file_paths = {}
        file_meta = {}
        file_offsets = {}
        for ds in ["ECG", "chest"]:
            for sub_T in SUB_SIZES:
                for strat in STRATEGIES:
                    fpath = FILES_DIR / f"{ds.lower()}_T{sub_T}_{strat}.r16c"
                    assert fpath.exists(), f"Missing container file: {fpath}"
                    meta, offs = r16c.read_container_header_and_dir(fpath)
                    assert meta["strategy_name"] == strat
                    assert meta["sub_T"] == sub_T
                    assert meta["n_parent_blocks"] == len(ds_items[ds])
                    file_paths[(ds, sub_T, strat)] = fpath
                    file_meta[(ds, sub_T, strat)] = meta
                    file_offsets[(ds, sub_T, strat)] = offs
        log_msg(log_fp, "Verified fixed 64B header, offset table, and disk length for all 24 .r16c files.")

        # 4. Generate fixed-seed identical range query workload per dataset
        rng = np.random.default_rng(args.seed)
        queries_by_ds = {}
        workload_rows = []
        for ds in ["ECG", "chest"]:
            qlist = []
            qid = 0
            for p_idx, it in enumerate(ds_items[ds]):
                C = it["x"].shape[0]
                for q_len in Q_LENS:
                    max_start = 4096 - q_len
                    q_start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
                    q_end = q_start + q_len
                    assert 0 <= q_start and q_end <= 4096
                    orig_slice = np.ascontiguousarray(it["x"][:, q_start:q_end], dtype=np.int16)
                    qobj = {
                        "dataset": ds,
                        "query_id": qid,
                        "subject": it["subject"],
                        "parent_idx": p_idx,
                        "parent_block": it["block"],
                        "C": C,
                        "q_len": q_len,
                        "q_start": q_start,
                        "q_end": q_end,
                        "raw_slice_bytes": int(orig_slice.nbytes),
                        "orig_bytes": orig_slice.tobytes(),
                    }
                    qlist.append(qobj)
                    workload_rows.append({
                        "dataset": ds,
                        "query_id": qid,
                        "subject": it["subject"],
                        "parent_idx": p_idx,
                        "parent_block": it["block"],
                        "C": C,
                        "q_len": q_len,
                        "q_start": q_start,
                        "q_end": q_end,
                        "raw_slice_bytes": int(orig_slice.nbytes),
                    })
                    qid += 1
            queries_by_ds[ds] = qlist
            log_msg(log_fp, f"Generated {len(qlist)} queries for {ds} ({len(ds_items[ds])} parent blocks x {len(Q_LENS)} q_lens).")

        workload_csv = RESULTS_DIR / "queries_workload.csv"
        with open(workload_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(workload_rows[0].keys()))
            w.writeheader()
            w.writerows(workload_rows)

        # Build flat task descriptors for all 20,088 (ds, sub_T, strategy, query_id) executions
        tasks = []
        for ds in ["ECG", "chest"]:
            for sub_T in SUB_SIZES:
                subs_per_parent = 4096 // sub_T
                for strat in STRATEGIES:
                    offs = file_offsets[(ds, sub_T, strat)]
                    fpath = file_paths[(ds, sub_T, strat)]
                    for q in queries_by_ds[ds]:
                        sub_first = q["q_start"] // sub_T
                        sub_last = (q["q_end"] - 1) // sub_T
                        n_hit = sub_last - sub_first + 1
                        g0 = q["parent_idx"] * subs_per_parent + sub_first
                        g1 = q["parent_idx"] * subs_per_parent + sub_last
                        b_start = int(offs[g0])
                        b_end = int(offs[g1 + 1])
                        hit_bytes = b_end - b_start
                        rel_starts = [int(offs[g]) - b_start for g in range(g0, g1 + 1)]
                        rel_ends = [int(offs[g + 1]) - b_start for g in range(g0, g1 + 1)]
                        span_4k = (((b_end + 4095) // 4096) - (b_start // 4096)) * 4096
                        tasks.append({
                            "task_id": len(tasks),
                            "dataset": ds,
                            "sub_T": sub_T,
                            "strategy": strat,
                            "fpath": fpath,
                            "q": q,
                            "sub_first": sub_first,
                            "sub_last": sub_last,
                            "n_hit": n_hit,
                            "g0": g0,
                            "g1": g1,
                            "b_start": b_start,
                            "b_end": b_end,
                            "hit_bytes": hit_bytes,
                            "dir_slice_bytes": 8 * (n_hit + 1),
                            "span_4k_bytes": span_4k,
                            "rel_starts": rel_starts,
                            "rel_ends": rel_ends,
                        })
        n_tasks = len(tasks)
        assert n_tasks == (96 + 462) * 3 * 4 * 3  # 20,088
        log_msg(log_fp, f"Prepared {n_tasks:,d} total query execution tasks across 24 files.")

        # 5. COLD-HANDLE PASS (`cold_open_nodir`): 1 full interleaved pass, open/seek-dir/read-dir/seek-data/read-data/close
        #    Also serves as Pass-0 100% bit-exact verification.
        log_msg(log_fp, "Running COLD-HANDLE pass (cold_open_nodir: per-query open + dir-slice read + payload read + decode + close)...")
        rng_cold = np.random.default_rng(args.seed + 101)
        cold_order = rng_cold.permutation(n_tasks)

        cold_io_ns = np.zeros(n_tasks, dtype=np.int64)
        cold_dec_ns = np.zeros(n_tasks, dtype=np.int64)
        cold_tot_ns = np.zeros(n_tasks, dtype=np.int64)
        bit_exact_ok = np.ones(n_tasks, dtype=np.int8)

        t_cold0 = time.perf_counter()
        for tid in cold_order:
            t = tasks[int(tid)]
            q = t["q"]
            g0 = t["g0"]
            n_hit = t["n_hit"]
            dir_off = r16c.HEADER_SIZE + 8 * g0
            dir_len = 8 * (n_hit + 1)

            ts0 = time.perf_counter_ns()
            with open(t["fpath"], "rb") as f:
                f.seek(dir_off)
                off_raw = f.read(dir_len)
                loc_offs = np.frombuffer(off_raw, dtype="<u8")
                bs = int(loc_offs[0])
                be = int(loc_offs[-1])
                f.seek(bs)
                raw_chunk = f.read(be - bs)
            ts1 = time.perf_counter_ns()

            # Compute relative offsets from the freshly read directory slice
            if n_hit == 1:
                r_starts = [0]
                r_ends = [be - bs]
            else:
                r_starts = [int(loc_offs[k]) - bs for k in range(n_hit)]
                r_ends = [int(loc_offs[k + 1]) - bs for k in range(n_hit)]

            rec = decode_and_slice_range(
                raw_chunk, r_starts, r_ends,
                t["sub_first"], t["sub_T"], q["q_start"], q["q_len"], q["C"], t["strategy"]
            )
            ts2 = time.perf_counter_ns()

            cold_io_ns[tid] = ts1 - ts0
            cold_dec_ns[tid] = ts2 - ts1
            cold_tot_ns[tid] = ts2 - ts0

            # Outside timing: verify offset consistency & bit-exact equality
            if bs != t["b_start"] or be != t["b_end"] or rec.shape != (q["C"], q["q_len"]) or rec.tobytes() != q["orig_bytes"]:
                bit_exact_ok[tid] = 0
                raise AssertionError(f"Cold pass verification FAILED on task {tid}: {t['dataset']} T={t['sub_T']} {t['strategy']} q={q['query_id']}")

        log_msg(log_fp, f"COLD-HANDLE pass complete in {time.perf_counter() - t_cold0:.2f}s — 20,088/20,088 bit-exact PASSED.")

        # 6. WARM-HANDLE + IN-MEMORY DIRECTORY PASSES (`warm_memdir_fd`):
        #    Open persistent FDs, warm up all files & decoders, then run `args.rounds` interleaved passes.
        open_fds = {key: open(path, "rb") for key, path in file_paths.items()}
        try:
            log_msg(log_fp, "Running warm-up pass across all 24 open file handles & in-memory directories...")
            t_wu0 = time.perf_counter()
            for key, fd in open_fds.items():
                # Read entire file once to ensure OS page cache & Python BufferedReader are warm
                fd.seek(0)
                _ = fd.read()
            # Run 100 sample queries across all combinations to warm decode/slice loop
            rng_wu = np.random.default_rng(args.seed + 202)
            for tid in rng_wu.choice(n_tasks, size=min(1000, n_tasks), replace=False):
                t = tasks[int(tid)]
                q = t["q"]
                fd = open_fds[(t["dataset"], t["sub_T"], t["strategy"])]
                fd.seek(t["b_start"])
                raw_chunk = fd.read(t["hit_bytes"])
                rec = decode_and_slice_range(
                    raw_chunk, t["rel_starts"], t["rel_ends"],
                    t["sub_first"], t["sub_T"], q["q_start"], q["q_len"], q["C"], t["strategy"]
                )
                assert rec.tobytes() == q["orig_bytes"]
            log_msg(log_fp, f"Warmup complete in {time.perf_counter() - t_wu0:.2f}s.")

            warm_read_ns = np.zeros((args.rounds, n_tasks), dtype=np.int64)
            warm_dec_ns = np.zeros((args.rounds, n_tasks), dtype=np.int64)
            warm_tot_ns = np.zeros((args.rounds, n_tasks), dtype=np.int64)

            for r_idx in range(args.rounds):
                t_r0 = time.perf_counter()
                rng_r = np.random.default_rng(args.seed + 1000 + r_idx)
                order = rng_r.permutation(n_tasks)
                for tid in order:
                    t = tasks[int(tid)]
                    q = t["q"]
                    fd = open_fds[(t["dataset"], t["sub_T"], t["strategy"])]
                    b_start = t["b_start"]
                    hit_bytes = t["hit_bytes"]

                    ts0 = time.perf_counter_ns()
                    fd.seek(b_start)
                    raw_chunk = fd.read(hit_bytes)
                    ts1 = time.perf_counter_ns()
                    rec = decode_and_slice_range(
                        raw_chunk, t["rel_starts"], t["rel_ends"],
                        t["sub_first"], t["sub_T"], q["q_start"], q["q_len"], q["C"], t["strategy"]
                    )
                    ts2 = time.perf_counter_ns()

                    warm_read_ns[r_idx, tid] = ts1 - ts0
                    warm_dec_ns[r_idx, tid] = ts2 - ts1
                    warm_tot_ns[r_idx, tid] = ts2 - ts0

                    # Outside timer: bit-exact verification every single round
                    if rec.tobytes() != q["orig_bytes"]:
                        bit_exact_ok[tid] = 0
                        raise AssertionError(f"Warm round {r_idx} bit-exact FAILED on task {tid}")
                log_msg(log_fp, f"Warm interleaved round {r_idx + 1}/{args.rounds} finished in {time.perf_counter() - t_r0:.2f}s (20,088/20,088 bit-exact OK).")
        finally:
            for fd in open_fds.values():
                fd.close()

        assert int(bit_exact_ok.sum()) == n_tasks
        total_verifications = n_tasks * (1 + args.rounds)
        log_msg(log_fp, f"ALL {total_verifications:,d} query executions (1 cold + {args.rounds} warm rounds) bit-exact PASSED (0 failures).")

        # 7. Write per-query execution log (20,088 rows)
        qlog_path = RESULTS_DIR / "query_execution_log.csv"
        qlog_fields = [
            "dataset", "subject", "parent_idx", "parent_block", "query_id",
            "q_len", "q_start", "q_end", "raw_slice_bytes",
            "sub_T", "strategy", "sub_first", "sub_last", "n_hit_subblocks", "decoded_rows",
            "file_byte_start", "file_byte_end", "read_payload_bytes", "read_dir_bytes_cold",
            "span_4k_aligned_bytes", "read_amp_vs_raw_slice", "row_amp",
            "bit_exact_ok",
            "cold_io_ns", "cold_dec_ns", "cold_total_ns",
            "warm_read_med_ns", "warm_dec_med_ns", "warm_total_med_ns",
            "warm_total_mean_ns", "warm_total_min_ns", "warm_total_max_ns",
        ]
        with open(qlog_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(qlog_fields)
            for tid, t in enumerate(tasks):
                q = t["q"]
                dec_rows = t["n_hit"] * t["sub_T"]
                w_r = warm_read_ns[:, tid]
                w_d = warm_dec_ns[:, tid]
                w_t = warm_tot_ns[:, tid]
                w.writerow([
                    t["dataset"], q["subject"], q["parent_idx"], q["parent_block"], q["query_id"],
                    q["q_len"], q["q_start"], q["q_end"], q["raw_slice_bytes"],
                    t["sub_T"], t["strategy"], t["sub_first"], t["sub_last"], t["n_hit"], dec_rows,
                    t["b_start"], t["b_end"], t["hit_bytes"], t["dir_slice_bytes"],
                    t["span_4k_bytes"], f"{t['hit_bytes'] / q['raw_slice_bytes']:.6f}", f"{dec_rows / q['q_len']:.6f}",
                    int(bit_exact_ok[tid]),
                    int(cold_io_ns[tid]), int(cold_dec_ns[tid]), int(cold_tot_ns[tid]),
                    int(np.median(w_r)), int(np.median(w_d)), int(np.median(w_t)),
                    f"{float(np.mean(w_t)):.1f}", int(np.min(w_t)), int(np.max(w_t)),
                ])
        log_msg(log_fp, f"Wrote {qlog_path.relative_to(ROOT_DIR)} ({n_tasks:,d} rows).")

        # 8. Aggregate per (dataset, q_len, sub_T, strategy) across rounds
        group_tids = defaultdict(list)
        for tid, t in enumerate(tasks):
            group_tids[(t["dataset"], t["q"]["q_len"], t["sub_T"], t["strategy"])].append(tid)

        round_rows = []
        summary_rows = []
        for ds in ["ECG", "chest"]:
            for q_len in Q_LENS:
                for sub_T in SUB_SIZES:
                    for strat in STRATEGIES:
                        tids = np.array(group_tids[(ds, q_len, sub_T, strat)], dtype=np.int64)
                        n_q = len(tids)
                        meta = file_meta[(ds, sub_T, strat)]

                        hits = [tasks[i]["n_hit"] for i in tids]
                        hit_bytes = [tasks[i]["hit_bytes"] for i in tids]
                        dir_bytes_cold = [tasks[i]["dir_slice_bytes"] for i in tids]
                        span_4k = [tasks[i]["span_4k_bytes"] for i in tids]
                        raw_slice_b = [tasks[i]["q"]["raw_slice_bytes"] for i in tids]
                        dec_rows_list = [tasks[i]["n_hit"] * sub_T for i in tids]

                        # Cold totals (ms)
                        c_io_ms = float(np.sum(cold_io_ns[tids])) / 1e6
                        c_dec_ms = float(np.sum(cold_dec_ns[tids])) / 1e6
                        c_tot_ms = float(np.sum(cold_tot_ns[tids])) / 1e6
                        c_q_med_us = float(np.median(cold_tot_ns[tids])) / 1e3
                        c_q_p95_us = float(np.percentile(cold_tot_ns[tids], 95)) / 1e3

                        # Warm per-round totals (ms)
                        r_read_ms = [float(np.sum(warm_read_ns[r, tids])) / 1e6 for r in range(args.rounds)]
                        r_dec_ms = [float(np.sum(warm_dec_ns[r, tids])) / 1e6 for r in range(args.rounds)]
                        r_tot_ms = [float(np.sum(warm_tot_ns[r, tids])) / 1e6 for r in range(args.rounds)]

                        for r in range(args.rounds):
                            round_rows.append({
                                "dataset": ds,
                                "q_len": q_len,
                                "sub_T": sub_T,
                                "strategy": strat,
                                "round": r + 1,
                                "n_queries": n_q,
                                "warm_read_ms": round(r_read_ms[r], 4),
                                "warm_dec_ms": round(r_dec_ms[r], 4),
                                "warm_total_ms": round(r_tot_ms[r], 4),
                            })

                        # Per-query median across rounds (us)
                        q_med_read_us = np.median(warm_read_ns[:, tids], axis=0) / 1e3
                        q_med_dec_us = np.median(warm_dec_ns[:, tids], axis=0) / 1e3
                        q_med_tot_us = np.median(warm_tot_ns[:, tids], axis=0) / 1e3

                        tot_hit_b = sum(hit_bytes)
                        tot_raw_b = sum(raw_slice_b)
                        tot_span_4k = sum(span_4k)

                        summary_rows.append({
                            "dataset": ds,
                            "q_len": q_len,
                            "sub_T": sub_T,
                            "strategy": strat,
                            "n_queries": n_q,
                            "file_total_bytes": meta["total_file_bytes"],
                            "file_meta_overhead_bytes": meta["meta_overhead_bytes"],
                            "total_raw_slice_bytes": tot_raw_b,
                            "total_read_payload_bytes": tot_hit_b,
                            "mean_read_payload_bytes": tot_hit_b / n_q,
                            "median_read_payload_bytes": float(np.median(hit_bytes)),
                            "total_read_dir_bytes_cold": sum(dir_bytes_cold),
                            "total_span_4k_bytes": tot_span_4k,
                            "read_ratio_vs_raw_slice": tot_hit_b / tot_raw_b,
                            "total_hit_subblocks": sum(hits),
                            "mean_hit_subblocks": sum(hits) / n_q,
                            "min_hit_subblocks": min(hits),
                            "max_hit_subblocks": max(hits),
                            "mean_decoded_rows": sum(dec_rows_list) / n_q,
                            "row_amp_mean": (sum(dec_rows_list) / n_q) / q_len,
                            "cold_total_ms": round(c_tot_ms, 4),
                            "cold_io_ms": round(c_io_ms, 4),
                            "cold_dec_ms": round(c_dec_ms, 4),
                            "cold_query_med_us": round(c_q_med_us, 2),
                            "cold_query_p95_us": round(c_q_p95_us, 2),
                            "warm_total_med_ms": round(statistics.median(r_tot_ms), 4),
                            "warm_read_med_ms": round(statistics.median(r_read_ms), 4),
                            "warm_dec_med_ms": round(statistics.median(r_dec_ms), 4),
                            "warm_total_cv_pct": round(cv_pct(r_tot_ms), 2),
                            "warm_dec_cv_pct": round(cv_pct(r_dec_ms), 2),
                            "warm_query_med_us": round(float(np.median(q_med_tot_us)), 2),
                            "warm_query_p95_us": round(float(np.percentile(q_med_tot_us, 95)), 2),
                            "warm_query_read_med_us": round(float(np.median(q_med_read_us)), 2),
                            "warm_query_dec_med_us": round(float(np.median(q_med_dec_us)), 2),
                            "warm_round_totals_ms": "|".join(f"{v:.3f}" for v in r_tot_ms),
                        })

        rounds_csv = RESULTS_DIR / "query_timing_rounds.csv"
        with open(rounds_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(round_rows[0].keys()))
            w.writeheader()
            w.writerows(round_rows)

        summary_csv = RESULTS_DIR / "part2_query_summary.csv"
        with open(summary_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

        # Compute key comparison ratios (B vs A, A vs FLAC, and sub_T=512 vs sub_T=4096)
        idx = {(r["dataset"], r["q_len"], r["sub_T"], r["strategy"]): r for r in summary_rows}
        comparisons = []
        for ds in ["ECG", "chest"]:
            for q_len in Q_LENS:
                for sub_T in SUB_SIZES:
                    rf = idx[(ds, q_len, sub_T, "flac_l8")]
                    ra = idx[(ds, q_len, sub_T, "strategy_a")]
                    rb = idx[(ds, q_len, sub_T, "strategy_b")]
                    b_vs_a_bytes = ra["total_read_payload_bytes"] - rb["total_read_payload_bytes"]
                    a_vs_f_bytes = rf["total_read_payload_bytes"] - ra["total_read_payload_bytes"]
                    comparisons.append({
                        "dataset": ds,
                        "q_len": q_len,
                        "sub_T": sub_T,
                        "flac_read_bytes": rf["total_read_payload_bytes"],
                        "a_read_bytes": ra["total_read_payload_bytes"],
                        "b_read_bytes": rb["total_read_payload_bytes"],
                        "b_vs_a_saved_read_bytes": b_vs_a_bytes,
                        "b_vs_a_saved_read_pct": 100.0 * b_vs_a_bytes / ra["total_read_payload_bytes"],
                        "a_vs_flac_saved_read_bytes": a_vs_f_bytes,
                        "a_vs_flac_saved_read_pct": 100.0 * a_vs_f_bytes / rf["total_read_payload_bytes"],
                        "flac_warm_ms": rf["warm_total_med_ms"],
                        "a_warm_ms": ra["warm_total_med_ms"],
                        "b_warm_ms": rb["warm_total_med_ms"],
                        "flac_cold_ms": rf["cold_total_ms"],
                        "a_cold_ms": ra["cold_total_ms"],
                        "b_cold_ms": rb["cold_total_ms"],
                    })

        part2_json = {
            "meta": {
                "experiment": "R16_Part2",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "seed": args.seed,
                "warm_rounds": args.rounds,
                "n_files": 24,
                "n_query_tasks": n_tasks,
                "total_bit_exact_verifications": total_verifications,
                "bit_exact_failures": 0,
                "directory_residency_disclosure": {
                    "warm_memdir_fd": "64B header + uint64 offset table resident in memory; persistent open read-only FD; payloads read from OS-buffered file on every query.",
                    "cold_open_nodir": "No in-memory directory, no persistent FD; each query opens file, reads only needed offset-table slice + hit subblock range, closes file. Note: local files were recently written so OS page cache may still hit; NOT cold physical disk random I/O.",
                },
                "methodological_disclosures": [
                    "Logical file byte-range reads (read_payload_bytes) are NOT physical disk I/O (OS read-ahead / 4 KiB page cache / NTFS cluster alignment apply).",
                    "Queries across (32, 512, 4096) share parent blocks and parent blocks within subjects are temporally correlated; queries are NOT treated as independent statistical samples.",
                ],
                "python": platform.python_version(),
                "numpy": np.__version__,
                "numba": numba.__version__,
                "numba_threads": numba.get_num_threads(),
                "soundfile": sf.__version__,
                "libsndfile": sf.__libsndfile_version__,
                "platform": platform.platform(),
                "processor": platform.processor(),
            },
            "summary_rows": summary_rows,
            "comparisons": comparisons,
        }
        with open(RESULTS_DIR / "part2_summary.json", "w", encoding="utf-8") as f:
            json.dump(part2_json, f, indent=2)

        log_msg(log_fp, "--- Key Range-Query Summary (Warm Median ms / Read Payload Bytes / Hit Subblocks) ---")
        for r in summary_rows:
            log_msg(
                log_fp,
                f"{r['dataset']:5s} q={r['q_len']:4d} T={r['sub_T']:4d} {r['strategy']:10s} | "
                f"read={r['total_read_payload_bytes']:>9,d} B (mean {r['mean_read_payload_bytes']:7.1f} B) | "
                f"hits={r['mean_hit_subblocks']:.3f} | "
                f"warm={r['warm_total_med_ms']:7.2f} ms (rd={r['warm_read_med_ms']:5.2f}, dec={r['warm_dec_med_ms']:6.2f}, CV={r['warm_total_cv_pct']:4.1f}%) | "
                f"cold={r['cold_total_ms']:7.2f} ms"
            )

        log_msg(log_fp, f"=== R16 Part 2 finished successfully in {time.perf_counter() - t0_all:.2f}s ===")


if __name__ == "__main__":
    main()

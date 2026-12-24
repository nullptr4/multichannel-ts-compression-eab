"""Stage 3b: Real single-threaded CPU encode & decode+readback timing on all 462 UCI 287 blocks (R=5 reps, rotated order)."""
import csv
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

R08_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R08_DIR.parent
R02_SCRIPTS = REAL_DIR / "r02" / "scripts"
sys.path.insert(0, str(R02_SCRIPTS))

import task3_eval_mitbih as r02

CSV_DIR = R08_DIR / "data" / "extracted" / "Activity Recognition from Single Chest-Mounted Accelerometer"
RESULTS_DIR = R08_DIR / "results"
BLOCK_LEN = 4096
SEG_LEN = 32
DP_C = 6.0
DP_J = 15.0
N_REPS = 5


def load_all_blocks() -> list[np.ndarray]:
    blocks = []
    for sid in range(1, 16):
        xs, ys, zs = [], [], []
        with open(CSV_DIR / f"{sid}.csv", "r", encoding="utf-8") as f:
            for r in csv.reader(f):
                if not r:
                    continue
                xs.append(int(r[1]))
                ys.append(int(r[2]))
                zs.append(int(r[3]))
        sig = np.ascontiguousarray(np.vstack([
            np.array(xs, dtype=np.int16),
            np.array(ys, dtype=np.int16),
            np.array(zs, dtype=np.int16),
        ]))
        nb = sig.shape[1] // BLOCK_LEN
        for bi in range(nb):
            st = bi * BLOCK_LEN
            blocks.append(np.ascontiguousarray(sig[:, st:st + BLOCK_LEN], dtype=np.int16))
    return blocks


def enc_d1(x):
    return r02.encode_int_block(x, r02.INT_M_DELTA1, r02.ENT_BITLEN_HUFF)[0]


def enc_d2(x):
    return r02.encode_int_block(x, r02.INT_M_DELTA2, r02.ENT_BITLEN_HUFF)[0]


def enc_B(x):
    b1 = r02.encode_int_block(x, r02.INT_M_DELTA1, r02.ENT_BITLEN_HUFF)[0]
    b2 = r02.encode_int_block(x, r02.INT_M_DELTA2, r02.ENT_BITLEN_HUFF)[0]
    if len(b1) <= len(b2):
        return b"\xE1" + b1
    return b"\xE2" + b2


def enc_S_bin(x):
    return r02.encode_int_block_fb(
        x, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, fb_mode="d1_d2",
        seg_len=SEG_LEN, lag_min=0, lag_max=1, dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True,
    )[0]


def enc_J_bin(x):
    return r02.encode_int_block_fb(
        x, r02.INT_M_INDEP_JOINT, r02.ENT_BITLEN_HUFF, fb_mode="d1_d2",
        seg_len=SEG_LEN, lag_min=0, lag_max=1, dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True,
    )[0]


def enc_S_long(x):
    return r02.encode_int_block_fb(
        x, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, fb_mode="d1_d2",
        seg_len=SEG_LEN, lag_min=20, lag_max=67, dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True,
    )[0]


def enc_J_long(x):
    return r02.encode_int_block_fb(
        x, r02.INT_M_INDEP_JOINT, r02.ENT_BITLEN_HUFF, fb_mode="d1_d2",
        seg_len=SEG_LEN, lag_min=20, lag_max=67, dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True,
    )[0]


def enc_pooled_binary(x):
    """Deduplicated 1-byte selector over {S_binary, J_binary, d1, d2}."""
    b_d1 = r02.encode_int_block(x, r02.INT_M_DELTA1, r02.ENT_BITLEN_HUFF)[0]
    b_d2 = r02.encode_int_block(x, r02.INT_M_DELTA2, r02.ENT_BITLEN_HUFF)[0]
    b_sb = r02.encode_int_block(x, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, seg_len=SEG_LEN, lag_min=0, lag_max=1, dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True)[0]
    b_jb = r02.encode_int_block(x, r02.INT_M_INDEP_JOINT, r02.ENT_BITLEN_HUFF, seg_len=SEG_LEN, lag_min=0, lag_max=1, dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True)[0]
    best_code, best_blob = 0xE0, b_sb
    for code, b in ((0xE0, b_jb), (0xE1, b_d1), (0xE2, b_d2)):
        if len(b) < len(best_blob):
            best_code, best_blob = code, b
    return bytes([best_code]) + best_blob


def enc_pooled_union(x):
    """Deduplicated 1-byte selector over {S_binary, J_binary, S_long, J_long, d1, d2}."""
    b_d1 = r02.encode_int_block(x, r02.INT_M_DELTA1, r02.ENT_BITLEN_HUFF)[0]
    b_d2 = r02.encode_int_block(x, r02.INT_M_DELTA2, r02.ENT_BITLEN_HUFF)[0]
    b_sb = r02.encode_int_block(x, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, seg_len=SEG_LEN, lag_min=0, lag_max=1, dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True)[0]
    b_jb = r02.encode_int_block(x, r02.INT_M_INDEP_JOINT, r02.ENT_BITLEN_HUFF, seg_len=SEG_LEN, lag_min=0, lag_max=1, dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True)[0]
    b_sl = r02.encode_int_block(x, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, seg_len=SEG_LEN, lag_min=20, lag_max=67, dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True)[0]
    b_jl = r02.encode_int_block(x, r02.INT_M_INDEP_JOINT, r02.ENT_BITLEN_HUFF, seg_len=SEG_LEN, lag_min=20, lag_max=67, dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True)[0]
    best_code, best_blob = 0xE0, b_sb
    for code, b in ((0xE0, b_jb), (0xE0, b_sl), (0xE0, b_jl), (0xE1, b_d1), (0xE2, b_d2)):
        if len(b) < len(best_blob):
            best_code, best_blob = code, b
    return bytes([best_code]) + best_blob


METHODS = [
    ("d1", enc_d1),
    ("d2", enc_d2),
    ("B", enc_B),
    ("S_binary", enc_S_bin),
    ("J_binary", enc_J_bin),
    ("S_long", enc_S_long),
    ("J_long", enc_J_long),
    ("Pooled_binary", enc_pooled_binary),
    ("Pooled_union", enc_pooled_union),
]


def main():
    t0 = time.time()
    blocks = load_all_blocks()
    n_blocks = len(blocks)
    raw_bytes = sum(x.nbytes for x in blocks)
    raw_mib = raw_bytes / (1024.0 * 1024.0)
    print(f"[INFO] Loaded {n_blocks} blocks ({raw_bytes:,} raw bytes = {raw_mib:.4f} MiB)", flush=True)

    # Full JIT warmup on first 3 real blocks across all methods
    for _, fn in METHODS:
        for x in blocks[:3]:
            b = fn(x)
            y = r02.decode_int_block(b)
            assert x.tobytes() == y.tobytes()
    print(f"[INFO] Warmup done ({time.time()-t0:.2f}s). Starting R={N_REPS} rotated full-dataset timing passes...", flush=True)

    stats = {
        name: {
            "enc_wall_s": [], "enc_cpu_s": [],
            "dec_wall_s": [], "dec_cpu_s": [],
            "total_bytes": None,
        }
        for name, _ in METHODS
    }
    total_checks = 0

    for rep in range(N_REPS):
        order = METHODS[rep % len(METHODS):] + METHODS[:rep % len(METHODS)]
        for name, fn in order:
            tw0 = time.perf_counter_ns()
            tc0 = time.process_time_ns()
            blobs = [fn(x) for x in blocks]
            tc1 = time.process_time_ns()
            tw1 = time.perf_counter_ns()

            enc_wall = (tw1 - tw0) / 1e9
            enc_cpu = (tc1 - tc0) / 1e9
            tot_b = sum(len(b) for b in blobs)

            dw0 = time.perf_counter_ns()
            dc0 = time.process_time_ns()
            sink = 0
            recs = []
            for b in blobs:
                y = r02.decode_int_block(b)
                sink += int(y[0, 0])
                recs.append(y)
            dc1 = time.process_time_ns()
            dw1 = time.perf_counter_ns()

            dec_wall = (dw1 - dw0) / 1e9
            dec_cpu = (dc1 - dc0) / 1e9

            # Verify bit-exact roundtrip after timing
            for x, y in zip(blocks, recs):
                assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
                total_checks += 1

            st = stats[name]
            st["enc_wall_s"].append(enc_wall)
            st["enc_cpu_s"].append(enc_cpu)
            st["dec_wall_s"].append(dec_wall)
            st["dec_cpu_s"].append(dec_cpu)
            if st["total_bytes"] is None:
                st["total_bytes"] = tot_b
            else:
                assert st["total_bytes"] == tot_b

        print(f"  [REP {rep+1}/{N_REPS}] complete ({time.time()-t0:.2f}s elapsed)", flush=True)

    # Cross-check total bytes against per_block_metrics.csv
    pb_rows = list(csv.DictReader(open(RESULTS_DIR / "per_block_metrics.csv", "r", encoding="utf-8")))
    assert len(pb_rows) == n_blocks
    expected_bytes = {
        "d1": sum(int(r["d1_bytes"]) for r in pb_rows),
        "d2": sum(int(r["d2_bytes"]) for r in pb_rows),
        "B": sum(int(r["base_bytes"]) for r in pb_rows),
        "S_binary": sum(int(r["S_binary_total_bytes"]) for r in pb_rows),
        "J_binary": sum(int(r["J_binary_total_bytes"]) for r in pb_rows),
        "S_long": sum(int(r["S_long_total_bytes"]) for r in pb_rows),
        "J_long": sum(int(r["J_long_total_bytes"]) for r in pb_rows),
        "Pooled_binary": sum(int(r["pooled_binary_bytes"]) for r in pb_rows),
        "Pooled_union": sum(int(r["pooled_union_bytes"]) for r in pb_rows),
    }
    for name, exp_b in expected_bytes.items():
        assert stats[name]["total_bytes"] == exp_b, f"Byte mismatch on {name}: {stats[name]['total_bytes']} vs {exp_b}"

    summary = {}
    print("\n--- CPU Benchmark Summary (all 462 blocks, 10.828 MiB raw int16, single-threaded, R=5) ---", flush=True)
    for name, _ in METHODS:
        st = stats[name]
        ew = np.array(st["enc_wall_s"])
        ec = np.array(st["enc_cpu_s"])
        dw = np.array(st["dec_wall_s"])
        dc = np.array(st["dec_cpu_s"])
        entry = {
            "total_bytes": st["total_bytes"],
            "enc_wall_median_s": round(float(np.median(ew)), 4),
            "enc_wall_mean_s": round(float(np.mean(ew)), 4),
            "enc_cpu_median_s": round(float(np.median(ec)), 4),
            "enc_cpu_mean_s": round(float(np.mean(ec)), 4),
            "enc_mib_s_wall_median": round(float(raw_mib / np.median(ew)), 2),
            "enc_mib_s_cpu_median": round(float(raw_mib / np.median(ec)), 2),
            "dec_wall_median_s": round(float(np.median(dw)), 4),
            "dec_wall_mean_s": round(float(np.mean(dw)), 4),
            "dec_cpu_median_s": round(float(np.median(dc)), 4),
            "dec_cpu_mean_s": round(float(np.mean(dc)), 4),
            "dec_mib_s_wall_median": round(float(raw_mib / np.median(dw)), 2),
            "dec_mib_s_cpu_median": round(float(raw_mib / np.median(dc)), 2),
            "enc_wall_runs": [round(float(v), 4) for v in ew],
            "enc_cpu_runs": [round(float(v), 4) for v in ec],
            "dec_wall_runs": [round(float(v), 4) for v in dw],
            "dec_cpu_runs": [round(float(v), 4) for v in dc],
        }
        summary[name] = entry
        print(
            f"  {name:14s} | bytes={entry['total_bytes']:7d} | "
            f"enc_cpu={entry['enc_cpu_median_s']:.4f}s ({entry['enc_mib_s_cpu_median']:6.2f} MiB/s) [wall={entry['enc_wall_median_s']:.4f}s] | "
            f"dec_cpu={entry['dec_cpu_median_s']:.4f}s ({entry['dec_mib_s_cpu_median']:6.2f} MiB/s) [wall={entry['dec_wall_median_s']:.4f}s]",
            flush=True,
        )

    out = {
        "n_blocks": n_blocks,
        "raw_bytes": raw_bytes,
        "raw_mib": round(raw_mib, 6),
        "n_reps": N_REPS,
        "single_thread_env": {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"},
        "bitexact_assertions_passed": total_checks,
        "methods": summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = RESULTS_DIR / "cpu_bench.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} | bit-exact checks passed={total_checks} (0 failures)", flush=True)


if __name__ == "__main__":
    main()

"""
R15 Stability Investigation Script.

Investigates the high round-to-round CV observed in short decode operations
(ECG A_dec CV=47.1%, ECG FLAC_dec CV=55.8%, chest A_dec CV=17.3%) by:
  1. Auditing wall_ns vs cpu_ns and selected codec mode on all per-block outliers
     from `results/per_block_timing_rounds.csv`.
  2. Running a controlled 5-round decode-only interleaved re-check under BOTH
     GC-enabled and GC-disabled modes, recording wall_ns, cpu_ns, and GC collection counts.

Writes `results/stability_investigation.json` (strictly inside real/r15/).
"""

import csv
import gc
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R15_DIR = SCRIPT_DIR.parent
RESULTS_DIR = R15_DIR / "results"
sys.path.insert(0, str(SCRIPT_DIR))
import r15_codecs as c15


def main():
    # 1. Inspect existing per_block_timing_rounds.csv + billing modes
    billing = {}
    with (RESULTS_DIR / "per_block_billing.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            billing[(r["dataset"], int(r["subject"]), int(r["block"]))] = r

    by_key_op = defaultdict(list)
    with (RESULTS_DIR / "per_block_timing_rounds.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            k = (r["dataset"], int(r["subject"]), int(r["block"]), r["op"])
            by_key_op[k].append((int(r["round"]), int(r["wall_ns"]), int(r["cpu_ns"])))

    major_spikes = []
    mode_counts_gt2x = Counter()
    op_counts_gt2x = Counter()
    wall_minus_cpu_spikes = 0

    for (ds, sid, blk, op), vals in by_key_op.items():
        vals.sort(key=lambda t: t[0])
        walls_ms = [v[1] / 1e6 for v in vals]
        cpus_ms = [v[2] / 1e6 for v in vals]
        mn, mx, med = min(walls_ms), max(walls_ms), float(np.median(walls_ms))
        if mn > 0 and mx / mn > 2.0 and mx > 1.0:
            op_counts_gt2x[op] += 1
            binfo = billing[(ds, sid, blk)]
            if op == "A_dec":
                m = binfo["strategy_a_mode"]
            elif op == "B_dec":
                m = binfo["strategy_b_mode"]
            elif op == "FLAC_dec":
                m = "flac_l8"
            else:
                m = "encode"
            mode_counts_gt2x[m] += 1
            if mx >= 5.0:
                max_idx = walls_ms.index(mx)
                w_ms = walls_ms[max_idx]
                c_ms = cpus_ms[max_idx]
                if w_ms - c_ms > 5.0:
                    wall_minus_cpu_spikes += 1
                major_spikes.append({
                    "dataset": ds,
                    "subject": sid,
                    "block": blk,
                    "op": op,
                    "decoded_mode": m,
                    "spike_round": max_idx,
                    "spike_wall_ms": round(w_ms, 4),
                    "spike_cpu_ms": round(c_ms, 4),
                    "other_rounds_wall_ms": [round(walls_ms[i], 4) for i in range(len(walls_ms)) if i != max_idx],
                    "median_wall_ms": round(med, 4),
                })

    major_spikes.sort(key=lambda r: r["spike_wall_ms"], reverse=True)

    # Compute trimmed round stats (replacing single-block >5ms OS preemption spikes with block median
    # purely for diagnostic attribution — NEVER replacing reported raw medians!)
    raw_vs_trimmed = {}
    for ds in ("ECG", "chest"):
        raw_vs_trimmed[ds] = {}
        for op in ("A_dec", "B_dec", "FLAC_dec"):
            raw_round_ms = [0.0] * 5
            clean_round_ms = [0.0] * 5
            n_replaced = 0
            for (d, sid, blk, o), vals in by_key_op.items():
                if d != ds or o != op:
                    continue
                vals.sort(key=lambda t: t[0])
                w = [v[1] / 1e6 for v in vals]
                med = float(np.median(w))
                for r_idx, wv in enumerate(w):
                    raw_round_ms[r_idx] += wv
                    if wv > 5.0 and wv > 10.0 * med:
                        clean_round_ms[r_idx] += med
                        n_replaced += 1
                    else:
                        clean_round_ms[r_idx] += wv
            raw_cv = 100.0 * float(np.std(raw_round_ms, ddof=1)) / float(np.mean(raw_round_ms))
            clean_cv = 100.0 * float(np.std(clean_round_ms, ddof=1)) / float(np.mean(clean_round_ms))
            raw_vs_trimmed[ds][op] = {
                "raw_rounds_ms": [round(v, 3) for v in raw_round_ms],
                "raw_median_ms": round(float(np.median(raw_round_ms)), 3),
                "raw_cv_pct": round(raw_cv, 2),
                "n_gt5ms_10x_single_block_spikes": n_replaced,
                "after_spike_attribution_rounds_ms": [round(v, 3) for v in clean_round_ms],
                "after_spike_attribution_median_ms": round(float(np.median(clean_round_ms)), 3),
                "after_spike_attribution_cv_pct": round(clean_cv, 2),
            }

    # 2. Controlled decode-only re-check: GC enabled vs GC disabled (5 rounds each, seed=20261225)
    items = c15.load_r12_workload()
    c15.warmup_all_kernels(items[0]["x"], next(it["x"] for it in items if it["dataset"] == "chest"))
    blobs_a = [c15.encode_strategy_a(it["x"], it["sr"]) for it in items]
    blobs_b = [c15.encode_strategy_b(it["x"], it["sr"], it["cand_exp"]) for it in items]
    blobs_flac = [c15.encode_flac_l8_block(it["x"], it["sr"]) for it in items]

    dec_ops = ["A_dec", "B_dec", "FLAC_dec"]
    recheck = {}
    for gc_mode in ("gc_enabled", "gc_disabled"):
        recheck[gc_mode] = {}
        ds_round_wall = {ds: {op: [] for op in dec_ops} for ds in ("ECG", "chest")}
        ds_round_cpu = {ds: {op: [] for op in dec_ops} for ds in ("ECG", "chest")}
        gc_triggers = []
        max_blk_spikes = []

        for r in range(5):
            gc.collect()
            if gc_mode == "gc_disabled":
                gc.disable()
            else:
                gc.enable()
            gc_before = gc.get_stats()
            rng = np.random.default_rng(20261225 + r)
            tasks = [(idx, op) for idx in range(len(items)) for op in dec_ops]
            perm = rng.permutation(len(tasks))
            acc_w = {ds: {op: 0 for op in dec_ops} for ds in ("ECG", "chest")}
            acc_c = {ds: {op: 0 for op in dec_ops} for ds in ("ECG", "chest")}
            for pos in perm:
                idx, op = tasks[int(pos)]
                ds = items[idx]["dataset"]
                w0 = time.perf_counter_ns()
                c0 = time.process_time_ns()
                if op == "A_dec":
                    _ = c15.decode_strategy_block(blobs_a[idx])
                elif op == "B_dec":
                    _ = c15.decode_strategy_block(blobs_b[idx])
                else:
                    _ = c15.decode_flac_l8_block(blobs_flac[idx])
                w1 = time.perf_counter_ns()
                c1 = time.process_time_ns()
                dw = w1 - w0
                dc = c1 - c0
                acc_w[ds][op] += dw
                acc_c[ds][op] += dc
                if dw > 5_000_000:
                    max_blk_spikes.append({
                        "round": r,
                        "dataset": ds,
                        "subject": items[idx]["subject"],
                        "block": items[idx]["block"],
                        "op": op,
                        "wall_ms": round(dw / 1e6, 3),
                        "cpu_ms": round(dc / 1e6, 3),
                    })
            gc_after = gc.get_stats()
            gc.enable()
            gc_triggers.append([gc_after[g]["collections"] - gc_before[g]["collections"] for g in range(3)])
            for ds in ("ECG", "chest"):
                for op in dec_ops:
                    ds_round_wall[ds][op].append(round(acc_w[ds][op] / 1e6, 3))
                    ds_round_cpu[ds][op].append(round(acc_c[ds][op] / 1e6, 3))

        for ds in ("ECG", "chest"):
            recheck[gc_mode][ds] = {}
            for op in dec_ops:
                w = ds_round_wall[ds][op]
                recheck[gc_mode][ds][op] = {
                    "rounds_wall_ms": w,
                    "rounds_cpu_ms": ds_round_cpu[ds][op],
                    "median_wall_ms": round(float(np.median(w)), 3),
                    "cv_pct": round(100.0 * float(np.std(w, ddof=1)) / float(np.mean(w)), 2),
                }
        recheck[gc_mode]["gc_collections_per_round_gen012"] = gc_triggers
        recheck[gc_mode]["single_block_gt5ms_spikes"] = max_blk_spikes

    out = {
        "main_run_outlier_op_counts_gt2x_gt1ms": dict(op_counts_gt2x),
        "main_run_outlier_decoded_mode_counts_gt2x_gt1ms": dict(mode_counts_gt2x),
        "main_run_major_spikes_gt5ms": major_spikes,
        "main_run_wall_minus_cpu_gt5ms_count": wall_minus_cpu_spikes,
        "main_run_spike_attribution_effect": raw_vs_trimmed,
        "controlled_decode_recheck": recheck,
    }
    out_path = RESULTS_DIR / "stability_investigation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

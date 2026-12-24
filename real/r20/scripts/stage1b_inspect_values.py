"""
R20 Stage 1b: Comprehensive Value, GCD/Step, Overflow, Duplicate & Timestamp Audit on all 165 *_01.txt files.

Strictly read-only on data/raw/; writes ONLY inside real/r20/data/.
Purely storage-byte audit: NO clinical/diagnostic grouping.

Usage (from repo root <repo_root>):
  python real/r20/scripts/stage1b_inspect_values.py
"""

import csv
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
R20_DIR = SCRIPT_DIR.parent
DATA_DIR = R20_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

NOMINAL_DT = Decimal("0.01")
DT_TOL = Decimal("0.001")
BLOCK_T = 4096
ALLOWED_SOURCES = ("Ga", "Ju", "Si")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    files = sorted(RAW_DIR.glob("*_01.txt"))
    print(f"Inspecting {len(files)} *_01.txt files...", flush=True)

    global_gcd = 0
    src_gcd = defaultdict(int)
    global_distinct = set()
    src_distinct = defaultdict(set)
    not_div11 = 0
    not_div11_examples = []
    dt_hist = Counter()
    src_stats = defaultdict(lambda: {
        "subjects_total": 0,
        "total_rows": 0,
        "valid_rows": 0,
        "min_scaled100": None,
        "max_scaled100": None,
        "rows_gt_32767": 0,
        "rows_gt_65535": 0,
        "subj_gt_32767": 0,
        "subj_gt_65535": 0,
        "dt_breakpoints": 0,
        "dt_jitter_within_tol": 0,
        "potential_blocks_4096": 0,
        "potential_retained_rows": 0,
        "potential_discarded_short_seg_rows": 0,
        "potential_discarded_tail_rows": 0,
        "potential_active_subjects": 0,
        "sum_sensor_exact_match_rows": 0,
        "sum_sensor_mismatch_rows": 0,
        "sum_sensor_max_abs_diff_x100": 0,
    })

    dt_break_examples = []
    dt_jitter_examples = []
    subject_rows = []
    hash_map = defaultdict(list)

    for p in files:
        fn = p.name
        subj = fn.split("_")[0]
        src = subj[:2]
        assert src in ALLOWED_SOURCES
        h = sha256_file(p)
        hash_map[h].append(fn)

        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        ss = src_stats[src]
        ss["subjects_total"] += 1
        ss["total_rows"] += len(lines)

        prev_t = None
        seg_lens = []
        cur_seg = 0
        f_min = None
        f_max = None
        f_gt32k = 0
        f_gt65k = 0
        f_breaks = 0
        f_jitter = 0
        f_gcd = 0
        f_not_div11 = 0
        f_sum_mismatch = 0

        for li, line in enumerate(lines):
            toks = line.strip().split()
            assert len(toks) == 19
            t_d = Decimal(toks[0])
            l_d = Decimal(toks[17])
            r_d = Decimal(toks[18])
            l_100 = int(l_d * 100)
            r_100 = int(r_d * 100)
            assert Decimal(l_100) == l_d * 100 and Decimal(r_100) == r_d * 100

            # Also check whether cols 17, 18 equal exact sum of cols 1..8 and 9..16
            lsum_100 = sum(int(Decimal(toks[c]) * 100) for c in range(1, 9))
            rsum_100 = sum(int(Decimal(toks[c]) * 100) for c in range(9, 17))
            diff_sum = max(abs(l_100 - lsum_100), abs(r_100 - rsum_100))
            if diff_sum == 0:
                ss["sum_sensor_exact_match_rows"] += 1
            else:
                ss["sum_sensor_mismatch_rows"] += 1
                f_sum_mismatch += 1
                if diff_sum > ss["sum_sensor_max_abs_diff_x100"]:
                    ss["sum_sensor_max_abs_diff_x100"] = diff_sum

            for v in (l_100, r_100):
                global_gcd = math.gcd(global_gcd, v)
                src_gcd[src] = math.gcd(src_gcd[src], v)
                f_gcd = math.gcd(f_gcd, v)
                global_distinct.add(v)
                src_distinct[src].add(v)
                if v % 11 != 0:
                    not_div11 += 1
                    f_not_div11 += 1
                    if len(not_div11_examples) < 20:
                        not_div11_examples.append({"subject": subj, "line": li, "val_x100": v, "mod11": v % 11})
                f_min = v if f_min is None else min(f_min, v)
                f_max = v if f_max is None else max(f_max, v)
                ss["min_scaled100"] = v if ss["min_scaled100"] is None else min(ss["min_scaled100"], v)
                ss["max_scaled100"] = v if ss["max_scaled100"] is None else max(ss["max_scaled100"], v)

            if l_100 > 32767 or r_100 > 32767:
                f_gt32k += 1
                ss["rows_gt_32767"] += 1
            if l_100 > 65535 or r_100 > 65535:
                f_gt65k += 1
                ss["rows_gt_65535"] += 1

            if prev_t is not None:
                dt = t_d - prev_t
                dt_hist[str(dt)] += 1
                if dt <= 0 or abs(dt - NOMINAL_DT) > DT_TOL:
                    f_breaks += 1
                    ss["dt_breakpoints"] += 1
                    if len(dt_break_examples) < 20:
                        dt_break_examples.append({"subject": subj, "line": li, "prev_t": str(prev_t), "cur_t": str(t_d), "dt": str(dt)})
                    if cur_seg > 0:
                        seg_lens.append(cur_seg)
                        cur_seg = 0
                elif dt != NOMINAL_DT:
                    f_jitter += 1
                    ss["dt_jitter_within_tol"] += 1
                    if len(dt_jitter_examples) < 20:
                        dt_jitter_examples.append({"subject": subj, "line": li, "prev_t": str(prev_t), "cur_t": str(t_d), "dt": str(dt)})
            cur_seg += 1
            prev_t = t_d

        if cur_seg > 0:
            seg_lens.append(cur_seg)
        ss["valid_rows"] += len(lines)
        if f_gt32k > 0:
            ss["subj_gt_32767"] += 1
        if f_gt65k > 0:
            ss["subj_gt_65535"] += 1

        f_blocks = sum(n // BLOCK_T for n in seg_lens)
        f_ret = f_blocks * BLOCK_T
        f_short = sum(n for n in seg_lens if n < BLOCK_T)
        f_tail = sum(n % BLOCK_T for n in seg_lens if n >= BLOCK_T)
        ss["potential_blocks_4096"] += f_blocks
        ss["potential_retained_rows"] += f_ret
        ss["potential_discarded_short_seg_rows"] += f_short
        ss["potential_discarded_tail_rows"] += f_tail
        if f_blocks > 0:
            ss["potential_active_subjects"] += 1

        subject_rows.append({
            "source": src,
            "subject_id": subj,
            "filename": fn,
            "file_bytes": p.stat().st_size,
            "sha256": h,
            "total_rows": len(lines),
            "min_x100": f_min,
            "max_x100": f_max,
            "gcd_x100": f_gcd,
            "not_div11_vals": f_not_div11,
            "rows_gt_32767": f_gt32k,
            "rows_gt_65535": f_gt65k,
            "dt_breakpoints": f_breaks,
            "dt_jitter_within_tol": f_jitter,
            "n_segments": len(seg_lens),
            "potential_blocks_4096": f_blocks,
            "potential_retained_rows": f_ret,
            "potential_discarded_short_seg_rows": f_short,
            "potential_discarded_tail_rows": f_tail,
            "sum_sensor_mismatch_rows": f_sum_mismatch,
        })

    # Write subject_audit_hardstop.csv
    with (DATA_DIR / "subject_audit_hardstop.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(subject_rows[0].keys()))
        w.writeheader()
        w.writerows(subject_rows)

    dups = {h: lst for h, lst in hash_map.items() if len(lst) > 1}
    top_dt = sorted(dt_hist.items(), key=lambda kv: (-kv[1], kv[0]))[:25]

    out = {
        "global_gcd_of_val_x100": global_gcd,
        "by_source_gcd_of_val_x100": dict(src_gcd),
        "global_distinct_exact_values": len(global_distinct),
        "by_source_distinct_exact_values": {k: len(v) for k, v in src_distinct.items()},
        "values_not_divisible_by_11": not_div11,
        "not_div11_examples": not_div11_examples,
        "duplicate_sha256_groups": dups,
        "unique_dt_values": len(dt_hist),
        "top_dt_counts": top_dt,
        "dt_break_examples": dt_break_examples,
        "dt_jitter_examples": dt_jitter_examples,
        "by_source_stats": {s: src_stats[s] for s in ALLOWED_SOURCES},
    }
    (DATA_DIR / "hardstop_diagnostics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== HARD-STOP DIAGNOSTICS ===", flush=True)
    print(f"Global GCD of (v * 100): {global_gcd} (by source: {dict(src_gcd)})", flush=True)
    print(f"Values not divisible by 11: {not_div11}", flush=True)
    print(f"Distinct exact values (global): {len(global_distinct)} (by source: { {k: len(v) for k, v in src_distinct.items()} })", flush=True)
    print(f"Duplicate SHA-256 groups: {dups}", flush=True)
    print(f"Top dt values: {top_dt[:10]}", flush=True)
    for s in ALLOWED_SOURCES:
        st = src_stats[s]
        print(f"  {s}: subj={st['subjects_total']}, rows={st['total_rows']:,}, range_x100=[{st['min_scaled100']}, {st['max_scaled100']}], "
              f"rows>32767={st['rows_gt_32767']:,} ({st['subj_gt_32767']} subj), rows>65535={st['rows_gt_65535']:,} ({st['subj_gt_65535']} subj), "
              f"dt_breaks={st['dt_breakpoints']}, jitter={st['dt_jitter_within_tol']}, pot_blocks={st['potential_blocks_4096']}", flush=True)


if __name__ == "__main__":
    main()

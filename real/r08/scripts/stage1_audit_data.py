"""Stage 1b: Exhaustive audit of UCI 287 (15 CSVs): int16 exactness, CSV ranges, column order, time continuity & 4096-row block manifest."""
import csv
import json
import re
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path
import numpy as np

R08_DIR = Path(__file__).resolve().parents[1]
CSV_DIR = R08_DIR / "data" / "extracted" / "Activity Recognition from Single Chest-Mounted Accelerometer"
DATA_DIR = R08_DIR / "data"
RESULTS_DIR = R08_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

INT_RE = re.compile(r"^[+-]?\d+$")
BLOCK_LEN = 4096


def parse_exact_int_strict(tok: str) -> tuple[bool, int | None, str]:
    s = tok.strip()
    if INT_RE.match(s):
        return True, int(s), "plain_int"
    try:
        d = Decimal(s)
        if d == d.to_integral_value():
            return True, int(d), "decimal_exact_int"
        return False, None, "non_integer_decimal"
    except Exception:
        return False, None, "unparseable"


def main():
    t0 = time.time()
    subjects = list(range(1, 16))
    per_subject = []
    block_list = []
    global_xyz_min = [10**9, 10**9, 10**9]
    global_xyz_max = [-10**9, -10**9, -10**9]
    global_seq_min = 10**18
    global_seq_max = -10**18
    global_labels = Counter()
    all_int16_exact = True
    any_xyz_nonplain = []
    total_rows_all = 0
    total_blocks_all = 0
    total_dropped_all = 0
    total_seq_5g_mismatches = 0

    for sid in subjects:
        p = CSV_DIR / f"{sid}.csv"
        assert p.exists(), f"Missing {p}"
        seqs_parsed = []
        xs, ys, zs, labs = [], [], [], []
        col_counts = Counter()
        xyz_formats = Counter()
        seq_formats = Counter()
        bad_xyz = []
        seq_5g_mismatches = []

        with open(p, "r", encoding="utf-8", errors="strict") as f:
            reader = csv.reader(f)
            for row_idx, row in enumerate(reader):
                if not row:
                    continue
                col_counts[len(row)] += 1
                if len(row) != 5:
                    raise RuntimeError(f"Subject {sid} row {row_idx} has {len(row)} cols: {row}")

                ok_s, s_val, s_fmt = parse_exact_int_strict(row[0])
                seq_formats[s_fmt] += 1
                if not ok_s:
                    raise RuntimeError(f"Subject {sid} row {row_idx} non-integer seq: {row[0]}")
                seqs_parsed.append(s_val)

                # Verify exact continuity under MATLAB csvwrite %.5g (exact for <100000, IEEE round-half-to-even to 5 sig figs for >=100000)
                expected_s = row_idx if row_idx < 100000 else round(row_idx, -1)
                if s_val != expected_s:
                    seq_5g_mismatches.append({"row_idx": row_idx, "raw": row[0], "parsed": s_val, "expected_5g": expected_s})

                vals_xyz = []
                for ax_i, tok in enumerate(row[1:4]):
                    ok_v, v_int, v_fmt = parse_exact_int_strict(tok)
                    xyz_formats[v_fmt] += 1
                    if not ok_v or v_int < -32768 or v_int > 32767:
                        all_int16_exact = False
                        if len(bad_xyz) < 10:
                            bad_xyz.append({"row": row_idx, "axis": ax_i, "raw": tok, "fmt": v_fmt, "val": v_int})
                        vals_xyz.append(0)
                    else:
                        if v_fmt != "plain_int" and len(any_xyz_nonplain) < 10:
                            any_xyz_nonplain.append({"subject": sid, "row": row_idx, "axis": ax_i, "raw": tok})
                        vals_xyz.append(v_int)

                xs.append(vals_xyz[0])
                ys.append(vals_xyz[1])
                zs.append(vals_xyz[2])

                ok_l, l_val, _ = parse_exact_int_strict(row[4])
                if not ok_l:
                    raise RuntimeError(f"Subject {sid} row {row_idx} non-integer label: {row[4]}")
                labs.append(l_val)

        total_seq_5g_mismatches += len(seq_5g_mismatches)
        n_rows = len(xs)
        total_rows_all += n_rows
        arr_x = np.array(xs, dtype=np.int16)
        arr_y = np.array(ys, dtype=np.int16)
        arr_z = np.array(zs, dtype=np.int16)

        # Bit-exact roundtrip verification: Python exact int <-> np.int16
        assert [int(v) for v in arr_x] == xs
        assert [int(v) for v in arr_y] == ys
        assert [int(v) for v in arr_z] == zs

        # True discontinuities (after accounting for verified %.5g formatting)
        assert len(seq_5g_mismatches) == 0, f"True discontinuity detected in subject {sid}: {seq_5g_mismatches[:5]}"
        n_true_discontinuities = 0
        runs_info = [{
            "run_idx": 0,
            "start_row": 0,
            "end_row_excl": n_rows,
            "length": n_rows,
            "seq_start": seqs_parsed[0],
            "seq_end_parsed_5g": seqs_parsed[-1],
            "n_blocks_4096": n_rows // BLOCK_LEN,
            "dropped_tail_rows": n_rows % BLOCK_LEN,
        }]

        subj_blocks = n_rows // BLOCK_LEN
        subj_dropped = n_rows % BLOCK_LEN
        total_blocks_all += subj_blocks
        total_dropped_all += subj_dropped

        for bi in range(subj_blocks):
            st = bi * BLOCK_LEN
            ed = st + BLOCK_LEN
            block_list.append({
                "subject": sid,
                "block_idx": bi,
                "run_idx": 0,
                "start_row": st,
                "end_row_excl": ed,
            })

        x_min, x_max = int(arr_x.min()), int(arr_x.max())
        y_min, y_max = int(arr_y.min()), int(arr_y.max())
        z_min, z_max = int(arr_z.min()), int(arr_z.max())
        global_xyz_min = [min(global_xyz_min[0], x_min), min(global_xyz_min[1], y_min), min(global_xyz_min[2], z_min)]
        global_xyz_max = [max(global_xyz_max[0], x_max), max(global_xyz_max[1], y_max), max(global_xyz_max[2], z_max)]
        s_min, s_max = min(seqs_parsed), max(seqs_parsed)
        global_seq_min = min(global_seq_min, s_min)
        global_seq_max = max(global_seq_max, s_max)
        l_cnt = Counter(labs)
        global_labels.update(l_cnt)

        d1_max_abs = int(max(
            np.max(np.abs(np.diff(arr_x.astype(np.int32)))),
            np.max(np.abs(np.diff(arr_y.astype(np.int32)))),
            np.max(np.abs(np.diff(arr_z.astype(np.int32)))),
        ))
        d2_max_abs = int(max(
            np.max(np.abs(np.diff(arr_x.astype(np.int32), n=2))),
            np.max(np.abs(np.diff(arr_y.astype(np.int32), n=2))),
            np.max(np.abs(np.diff(arr_z.astype(np.int32), n=2))),
        ))

        rec = {
            "subject": sid,
            "file": f"{sid}.csv",
            "n_rows": n_rows,
            "col_counts": dict(col_counts),
            "seq_formats": dict(seq_formats),
            "xyz_formats": dict(xyz_formats),
            "bad_xyz_samples": bad_xyz,
            "seq_5g_mismatches": len(seq_5g_mismatches),
            "n_true_discontinuities": n_true_discontinuities,
            "seq_range_parsed": [s_min, s_max],
            "true_index_range": [0, n_rows - 1],
            "x_range": [x_min, x_max],
            "y_range": [y_min, y_max],
            "z_range": [z_min, z_max],
            "label_range": [int(min(labs)), int(max(labs))],
            "label_counts": {str(k): int(v) for k, v in sorted(l_cnt.items())},
            "max_abs_delta1_int32": d1_max_abs,
            "max_abs_delta2_int32": d2_max_abs,
            "n_contiguous_runs": len(runs_info),
            "runs": runs_info,
            "n_blocks_4096": subj_blocks,
            "dropped_tail_rows": subj_dropped,
        }
        per_subject.append(rec)
        print(
            f"Subj {sid:2d} | rows={n_rows:6d} | true_disc=0 (5g_mm=0) | "
            f"x=[{x_min:4d},{x_max:4d}] y=[{y_min:4d},{y_max:4d}] z=[{z_min:4d},{z_max:4d}] | "
            f"max|d1|={d1_max_abs:4d} max|d2|={d2_max_abs:4d} | blocks={subj_blocks:2d} drop={subj_dropped:4d}",
            flush=True,
        )

    audit = {
        "dataset": "UCI ML Repository ID 287 - Activity Recognition from Single Chest-Mounted Accelerometer",
        "column_order": ["sequential_number", "x_acceleration", "y_acceleration", "z_acceleration", "label"],
        "signal_channel_order": ["x_acceleration", "y_acceleration", "z_acceleration"],
        "has_header_row": False,
        "sampling_rate_hz": 52,
        "block_len": BLOCK_LEN,
        "all_3axis_exact_int16": all_int16_exact,
        "any_xyz_nonplain_int": any_xyz_nonplain,
        "seq_continuity_note": (
            "Column 0 was exported by MATLAB csvwrite (%.5g precision): rows 0..99999 are exact plain integers "
            "matching row_idx 1:1; rows >=100000 are IEEE round-half-to-even 5-significant-digit scientific notation "
            "matching round(row_idx, -1) with 0 mismatches across all 1,926,896 rows in all 15 subjects. "
            "Thus there are 0 genuine time discontinuities."
        ),
        "total_seq_5g_mismatches": total_seq_5g_mismatches,
        "global_seq_range_parsed": [global_seq_min, global_seq_max],
        "global_x_range": [global_xyz_min[0], global_xyz_max[0]],
        "global_y_range": [global_xyz_min[1], global_xyz_max[1]],
        "global_z_range": [global_xyz_min[2], global_xyz_max[2]],
        "global_label_counts": {str(k): int(v) for k, v in sorted(global_labels.items())},
        "total_subjects": len(subjects),
        "total_rows": total_rows_all,
        "total_blocks_4096": total_blocks_all,
        "total_kept_rows": total_blocks_all * BLOCK_LEN,
        "total_dropped_tail_rows": total_dropped_all,
        "per_subject": per_subject,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    apath = DATA_DIR / "data_audit.json"
    apath.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    bmanifest = {
        "block_len": BLOCK_LEN,
        "n_channels": 3,
        "channel_order": ["x_acceleration", "y_acceleration", "z_acceleration"],
        "dtype": "int16",
        "total_subjects": len(subjects),
        "total_blocks": total_blocks_all,
        "total_kept_rows": total_blocks_all * BLOCK_LEN,
        "total_dropped_tail_rows": total_dropped_all,
        "per_subject_block_counts": {str(r["subject"]): r["n_blocks_4096"] for r in per_subject},
        "per_subject_dropped_rows": {str(r["subject"]): r["dropped_tail_rows"] for r in per_subject},
        "blocks": block_list,
    }
    bpath = RESULTS_DIR / "blocks_manifest.json"
    bpath.write_text(json.dumps(bmanifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n[SUMMARY] all_3axis_exact_int16={all_int16_exact} | total_rows={total_rows_all:,} | "
        f"total_blocks={total_blocks_all} ({total_blocks_all*BLOCK_LEN:,} rows) | "
        f"dropped_tail={total_dropped_all:,} rows | seq_5g_mismatches={total_seq_5g_mismatches}",
        flush=True,
    )
    if not all_int16_exact:
        raise RuntimeError("STOP: Not all 3-axis values are exact int16 integers!")


if __name__ == "__main__":
    main()

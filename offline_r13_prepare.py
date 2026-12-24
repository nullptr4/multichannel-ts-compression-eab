"""
Offline replacement for real/r13/scripts/stage1_download_and_audit.py (VLDB2 R28).

Strictly offline: contains ZERO network imports (no urllib, no http, no socket).
Reuses the frozen raw archive real/r13/data/uci_235_raw.zip, verifies archive and
extracted text SHA-256 digests, audits exact lossless int16 representation for
Sub_metering_1/2/3 (zero rounding), splits continuous 1-minute segments on any
missing value or timestamp discontinuity, and slices non-overlapping 4096-sample
blocks to regenerate:
  - real/r13/data/extracted/household_power_consumption.txt
  - real/r13/data/blocks_int16.npz
  - real/r13/data/blocks_index.csv
  - real/r13/data/data_audit.json
  - real/r13/data/offline_extract_record.json
"""

from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

EXPECTED_ZIP_SHA256 = "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff"
EXPECTED_TXT_SHA256 = "4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7"
BLOCK_LEN = 4096


def resolve_default_root() -> Path:
    here = Path(__file__).resolve()
    # Works at package root (<root>/offline_r13_prepare.py), under real/r28/, or under real/r13/scripts/
    for candidate in (here.parent, here.parents[2] if len(here.parents) > 2 else here.parent):
        if (candidate / "real" / "r13" / "data" / "uci_235_raw.zip").is_file():
            return candidate
    return here.parents[2] if len(here.parents) > 2 else here.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_offline_uci_235(data_dir: Path, extract_dir: Path) -> Path:
    zip_path = data_dir / "uci_235_raw.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"Missing frozen raw archive: {zip_path}")

    zip_sha = sha256_file(zip_path)
    if zip_sha != EXPECTED_ZIP_SHA256:
        raise ValueError(f"uci_235_raw.zip SHA-256 mismatch: got {zip_sha}, expected {EXPECTED_ZIP_SHA256}")
    print(f"[OFFLINE] Verified uci_235_raw.zip ({zip_path.stat().st_size:,} B, sha256={zip_sha})", flush=True)

    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        txt_members = [m for m in members if m.lower().endswith(".txt")]
        assert len(txt_members) == 1, f"Expected 1 txt member in zip, found {txt_members}"
        txt_member = txt_members[0]
        extracted_txt = extract_dir / Path(txt_member).name
        with zf.open(txt_member, "r") as src, open(extracted_txt, "wb") as dst:
            while True:
                buf = src.read(1 << 20)
                if not buf:
                    break
                dst.write(buf)

    txt_sha = sha256_file(extracted_txt)
    if txt_sha != EXPECTED_TXT_SHA256:
        raise ValueError(f"Extracted txt SHA-256 mismatch: got {txt_sha}, expected {EXPECTED_TXT_SHA256}")
    print(
        f"[OFFLINE] Extracted {extracted_txt.name} ({extracted_txt.stat().st_size:,} B, sha256={txt_sha})",
        flush=True,
    )

    rec = {
        "mode": "offline_from_frozen_archive",
        "uci_id": 235,
        "dataset_name": "Individual Household Electric Power Consumption",
        "zip_relpath": "real/r13/data/uci_235_raw.zip",
        "zip_size_bytes": int(zip_path.stat().st_size),
        "zip_sha256": zip_sha,
        "extracted_txt_relpath": "real/r13/data/extracted/household_power_consumption.txt",
        "extracted_txt_size_bytes": int(extracted_txt.stat().st_size),
        "extracted_txt_sha256": txt_sha,
    }
    (data_dir / "offline_extract_record.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return extracted_txt


def parse_exact_int16(raw: str, line_no: int, col_name: str, fmt_counts: dict) -> int:
    """Strictly parse raw string as an exact integer with ZERO rounding, asserting int16 bounds."""
    s = raw.strip()
    if "." in s:
        int_part, frac_part = s.split(".", 1)
        if not frac_part or not all(ch == "0" for ch in frac_part):
            raise ValueError(f"Non-integer value at line {line_no} col {col_name}: {raw!r}")
        fmt_key = f"dec_{len(frac_part)}zeros"
    else:
        int_part = s
        fmt_key = "plain_int"
    fmt_counts[fmt_key] = fmt_counts.get(fmt_key, 0) + 1
    try:
        v = int(int_part)
    except ValueError as e:
        raise ValueError(f"Invalid integer at line {line_no} col {col_name}: {raw!r}") from e
    if v < -32768 or v > 32767:
        raise ValueError(f"Out of int16 range at line {line_no} col {col_name}: {v}")
    return v


def parse_timestamp_utc_naive(date_s: str, time_s: str, line_no: int) -> tuple[int, str, int, int]:
    """Parse dd/mm/yyyy and HH:MM:SS to exact UTC-naive epoch seconds (no local DST distortion)."""
    d_parts = date_s.split("/")
    t_parts = time_s.split(":")
    if len(d_parts) != 3 or len(t_parts) != 3:
        raise ValueError(f"Bad timestamp at line {line_no}: {date_s!r} {time_s!r}")
    day = int(d_parts[0])
    month = int(d_parts[1])
    year = int(d_parts[2])
    hour = int(t_parts[0])
    minute = int(t_parts[1])
    sec = int(t_parts[2])
    ts = int(calendar.timegm((year, month, day, hour, minute, sec, 0, 0, 0)))
    iso = f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{sec:02d}"
    return ts, iso, year, month


def month_to_season(m: int) -> str:
    if m in (12, 1, 2):
        return "DJF_Winter"
    elif m in (3, 4, 5):
        return "MAM_Spring"
    elif m in (6, 7, 8):
        return "JJA_Summer"
    else:
        return "SON_Autumn"


def audit_and_slice(txt_path: Path, data_dir: Path) -> dict:
    t0 = time.time()
    print(f"[OFFLINE] Auditing and slicing {txt_path.name} ...", flush=True)

    total_data_rows = 0
    any_missing_rows = 0
    sub3_missing_rows = 0
    other_only_missing_rows = 0
    sub3_only_missing_rows = 0
    valid_rows = 0

    col_fmt_counts = {"Sub_metering_1": {}, "Sub_metering_2": {}, "Sub_metering_3": {}}
    col_mins = [32767, 32767, 32767]
    col_maxs = [-32768, -32768, -32768]
    col_uniques = [set(), set(), set()]

    discontinuities = []
    segments_meta = []
    blocks_list = []
    blocks_meta = []

    cur_lines = []
    cur_ts = []
    cur_iso = []
    cur_ym = []
    cur_v1 = []
    cur_v2 = []
    cur_v3 = []

    seg_id = 0
    short_seg_count = 0
    short_seg_dropped_rows = 0
    long_seg_count = 0
    tail_rem_dropped_rows = 0

    def flush_segment(reason_end: str):
        nonlocal seg_id, short_seg_count, short_seg_dropped_rows, long_seg_count, tail_rem_dropped_rows
        n = len(cur_lines)
        if n == 0:
            return
        n_blk = n // BLOCK_LEN
        rem = n % BLOCK_LEN
        if n_blk == 0:
            short_seg_count += 1
            short_seg_dropped_rows += n
        else:
            long_seg_count += 1
            tail_rem_dropped_rows += rem
            arr_seg = np.vstack([
                np.array(cur_v1, dtype=np.int16),
                np.array(cur_v2, dtype=np.int16),
                np.array(cur_v3, dtype=np.int16),
            ])
            for bi in range(n_blk):
                s0 = bi * BLOCK_LEN
                s1 = s0 + BLOCK_LEN
                blk = np.ascontiguousarray(arr_seg[:, s0:s1], dtype=np.int16)
                assert blk.shape == (3, BLOCK_LEN) and blk.dtype == np.int16
                ts_slice = np.array(cur_ts[s0:s1], dtype=np.int64)
                assert np.all(np.diff(ts_slice) == 60), f"Non-60s step inside block seg={seg_id} bi={bi}"
                ln_slice = np.array(cur_lines[s0:s1], dtype=np.int64)
                assert np.all(np.diff(ln_slice) == 1), f"Non-contiguous lines inside block seg={seg_id} bi={bi}"

                y0, m0 = cur_ym[s0]
                y1, m1 = cur_ym[s1 - 1]
                s_start = month_to_season(m0)
                s_end = month_to_season(m1)

                zero_ratio = float(np.mean(blk == 0))
                all_zero_row_ratio = float(np.mean(np.all(blk == 0, axis=0)))
                d1_eq = (blk[:, 1:] == blk[:, :-1])
                const_ratio = float(np.mean(d1_eq))
                all_const_step_ratio = float(np.mean(np.all(d1_eq, axis=0)))
                lag1440_eq_ratio = float(np.mean(blk[:, 1440:] == blk[:, :-1440]))

                b_idx = len(blocks_list)
                blocks_list.append(blk)
                blocks_meta.append({
                    "block_idx": b_idx,
                    "segment_id": seg_id,
                    "seg_block_idx": bi,
                    "start_line": int(cur_lines[s0]),
                    "end_line": int(cur_lines[s1 - 1]),
                    "start_time": cur_iso[s0],
                    "end_time": cur_iso[s1 - 1],
                    "start_ts": int(cur_ts[s0]),
                    "end_ts": int(cur_ts[s1 - 1]),
                    "year": int(y0),
                    "month": int(m0),
                    "season": s_start,
                    "end_season": s_end,
                    "spans_season": int(s_start != s_end),
                    "zero_ratio": round(zero_ratio, 6),
                    "all_zero_row_ratio": round(all_zero_row_ratio, 6),
                    "const_ratio": round(const_ratio, 6),
                    "all_const_step_ratio": round(all_const_step_ratio, 6),
                    "lag1440_eq_ratio": round(lag1440_eq_ratio, 6),
                    "sm1_zero_ratio": round(float(np.mean(blk[0] == 0)), 6),
                    "sm2_zero_ratio": round(float(np.mean(blk[1] == 0)), 6),
                    "sm3_zero_ratio": round(float(np.mean(blk[2] == 0)), 6),
                    "sm1_const_ratio": round(float(np.mean(d1_eq[0])), 6),
                    "sm2_const_ratio": round(float(np.mean(d1_eq[1])), 6),
                    "sm3_const_ratio": round(float(np.mean(d1_eq[2])), 6),
                    "sm1_max": int(blk[0].max()),
                    "sm2_max": int(blk[1].max()),
                    "sm3_max": int(blk[2].max()),
                })

        segments_meta.append({
            "segment_id": seg_id,
            "start_line": int(cur_lines[0]),
            "end_line": int(cur_lines[-1]),
            "start_time": cur_iso[0],
            "end_time": cur_iso[-1],
            "n_rows": n,
            "n_blocks": n_blk,
            "remainder_rows": rem,
            "end_reason": reason_end,
        })
        seg_id += 1
        cur_lines.clear()
        cur_ts.clear()
        cur_iso.clear()
        cur_ym.clear()
        cur_v1.clear()
        cur_v2.clear()
        cur_v3.clear()

    prev_valid_ts = None
    prev_valid_line = None
    prev_valid_iso = None
    first_time_all = None
    last_time_all = None

    with open(txt_path, "r", encoding="utf-8") as f:
        header_line = f.readline().strip()
        cols = header_line.split(";")
        expected_cols = [
            "Date", "Time", "Global_active_power", "Global_reactive_power",
            "Voltage", "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
        ]
        assert cols == expected_cols, f"Unexpected header: {cols}"

        for line_no, raw_line in enumerate(f, start=2):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            total_data_rows += 1
            parts = line.split(";")
            assert len(parts) == 9, f"Expected 9 fields at line {line_no}, got {len(parts)}: {line!r}"

            date_s, time_s = parts[0], parts[1]
            ts, iso, yr, mo = parse_timestamp_utc_naive(date_s, time_s, line_no)
            if first_time_all is None:
                first_time_all = iso
            last_time_all = iso

            missing_flags = [(p == "" or p == "?") for p in parts]
            any_miss = any(missing_flags)
            sub3_miss = any(missing_flags[6:9])

            if any_miss:
                any_missing_rows += 1
            if sub3_miss:
                sub3_missing_rows += 1
            if any_miss and not sub3_miss:
                other_only_missing_rows += 1
            if sub3_miss and not any_miss:
                sub3_only_missing_rows += 1

            if any_miss:
                flush_segment("missing_value")
                prev_valid_ts = None
                prev_valid_line = None
                prev_valid_iso = None
                continue

            v1 = parse_exact_int16(parts[6], line_no, "Sub_metering_1", col_fmt_counts["Sub_metering_1"])
            v2 = parse_exact_int16(parts[7], line_no, "Sub_metering_2", col_fmt_counts["Sub_metering_2"])
            v3 = parse_exact_int16(parts[8], line_no, "Sub_metering_3", col_fmt_counts["Sub_metering_3"])
            valid_rows += 1

            for idx, v in enumerate((v1, v2, v3)):
                if v < col_mins[idx]:
                    col_mins[idx] = v
                if v > col_maxs[idx]:
                    col_maxs[idx] = v
                col_uniques[idx].add(v)

            if prev_valid_ts is not None:
                dt = ts - prev_valid_ts
                if dt != 60:
                    discontinuities.append({
                        "prev_line": prev_valid_line,
                        "prev_time": prev_valid_iso,
                        "cur_line": line_no,
                        "cur_time": iso,
                        "dt_seconds": int(dt),
                    })
                    flush_segment(f"time_discontinuity_dt_{dt}s")

            cur_lines.append(line_no)
            cur_ts.append(ts)
            cur_iso.append(iso)
            cur_ym.append((yr, mo))
            cur_v1.append(v1)
            cur_v2.append(v2)
            cur_v3.append(v3)
            prev_valid_ts = ts
            prev_valid_line = line_no
            prev_valid_iso = iso

    flush_segment("eof")

    n_blocks = len(blocks_list)
    blocks_arr = np.stack(blocks_list, axis=0)
    assert blocks_arr.shape == (n_blocks, 3, BLOCK_LEN) and blocks_arr.dtype == np.int16

    max_abs = max(abs(min(col_mins)), abs(max(col_maxs)))
    assert 4 * max_abs < 32767, f"Potential delta2 int16 overflow: max_abs={max_abs}"

    retained_rows = n_blocks * BLOCK_LEN
    total_remainder_rows = short_seg_dropped_rows + tail_rem_dropped_rows
    total_dropped_rows = any_missing_rows + total_remainder_rows
    assert retained_rows + total_remainder_rows == valid_rows, "Valid row accounting mismatch!"
    assert valid_rows + any_missing_rows == total_data_rows, "Total row accounting mismatch!"
    assert retained_rows + total_dropped_rows == total_data_rows, "Retained + dropped != total!"

    npz_path = data_dir / "blocks_int16.npz"
    np.savez_compressed(npz_path, blocks=blocks_arr)
    blocks_raw_sha256 = hashlib.sha256(blocks_arr.tobytes()).hexdigest()

    idx_csv = data_dir / "blocks_index.csv"
    with open(idx_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(blocks_meta[0].keys()))
        w.writeheader()
        w.writerows(blocks_meta)

    season_counts = {}
    year_counts = {}
    for m in blocks_meta:
        season_counts[m["season"]] = season_counts.get(m["season"], 0) + 1
        year_counts[str(m["year"])] = year_counts.get(str(m["year"]), 0) + 1

    audit = {
        "source_txt": str(txt_path),
        "header": cols,
        "selected_columns": ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"],
        "sampling_interval_seconds": 60,
        "block_len": BLOCK_LEN,
        "first_timestamp_all": first_time_all,
        "last_timestamp_all": last_time_all,
        "total_data_rows": total_data_rows,
        "valid_rows": valid_rows,
        "any_missing_rows": any_missing_rows,
        "sub3_missing_rows": sub3_missing_rows,
        "other_only_missing_rows": other_only_missing_rows,
        "sub3_only_missing_rows": sub3_only_missing_rows,
        "missing_identical_between_any_and_sub3": (other_only_missing_rows == 0 and sub3_only_missing_rows == 0),
        "discontinuity_count_among_valid": len(discontinuities),
        "discontinuities_sample": discontinuities[:20],
        "n_continuous_segments": len(segments_meta),
        "n_segments_lt_4096": short_seg_count,
        "n_segments_ge_4096": long_seg_count,
        "n_complete_blocks_4096": n_blocks,
        "retained_rows": retained_rows,
        "short_segment_dropped_rows": short_seg_dropped_rows,
        "long_segment_tail_remainder_rows": tail_rem_dropped_rows,
        "total_remainder_rows": total_remainder_rows,
        "total_dropped_rows": total_dropped_rows,
        "retained_pct_of_total_rows": round(100.0 * retained_rows / total_data_rows, 4),
        "retained_pct_of_valid_rows": round(100.0 * retained_rows / valid_rows, 4),
        "int16_lossless_verified": True,
        "rounding_applied": False,
        "column_format_patterns": col_fmt_counts,
        "column_stats": {
            "Sub_metering_1": {"min": col_mins[0], "max": col_maxs[0], "n_unique": len(col_uniques[0])},
            "Sub_metering_2": {"min": col_mins[1], "max": col_maxs[1], "n_unique": len(col_uniques[1])},
            "Sub_metering_3": {"min": col_mins[2], "max": col_maxs[2], "n_unique": len(col_uniques[2])},
        },
        "max_abs_value": max_abs,
        "delta2_int16_overflow_impossible": True,
        "blocks_array_shape": list(blocks_arr.shape),
        "blocks_array_dtype": str(blocks_arr.dtype),
        "blocks_raw_bytes": int(blocks_arr.nbytes),
        "blocks_raw_sha256": blocks_raw_sha256,
        "season_block_counts": season_counts,
        "year_block_counts": year_counts,
        "global_block_stats": {
            "mean_zero_ratio": round(float(np.mean(blocks_arr == 0)), 6),
            "mean_all_zero_row_ratio": round(float(np.mean(np.all(blocks_arr == 0, axis=1))), 6),
            "mean_const_ratio": round(float(np.mean(blocks_arr[:, :, 1:] == blocks_arr[:, :, :-1])), 6),
            "mean_all_const_step_ratio": round(float(np.mean(np.all(blocks_arr[:, :, 1:] == blocks_arr[:, :, :-1], axis=1))), 6),
            "mean_lag1440_eq_ratio": round(float(np.mean(blocks_arr[:, :, 1440:] == blocks_arr[:, :, :-1440])), 6),
        },
        "segments_summary": segments_meta,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    (data_dir / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"[OFFLINE DONE] {total_data_rows:,} rows -> {valid_rows:,} valid ({any_missing_rows:,} missing), "
        f"{len(segments_meta)} segments, {n_blocks} blocks, blocks_raw_sha256={blocks_raw_sha256[:16]}... "
        f"({audit['elapsed_seconds']}s)",
        flush=True,
    )
    return audit


def main():
    ap = argparse.ArgumentParser(description="Offline UCI 235 extractor & lossless int16 block slicer (R13 replacement).")
    ap.add_argument("--root", type=Path, default=None, help="Root directory containing real/r13/data/uci_235_raw.zip")
    args = ap.parse_args()
    root = args.root.resolve() if args.root else resolve_default_root()
    data_dir = root / "real" / "r13" / "data"
    extract_dir = data_dir / "extracted"
    txt_path = extract_offline_uci_235(data_dir, extract_dir)
    audit_and_slice(txt_path, data_dir)


if __name__ == "__main__":
    main()

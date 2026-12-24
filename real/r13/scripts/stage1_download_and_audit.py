"""
R13 Stage 1: Download UCI 235 (Individual Household Electric Power Consumption),
verify source / license / SHA-256, audit exact lossless int16 representation for
Sub_metering_1/2/3 (zero rounding), split continuous 1-minute segments on any
missing value or timestamp discontinuity, and slice non-overlapping 4096-sample blocks.
"""

import calendar
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

R13_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = R13_DIR / "data"
EXTRACT_DIR = DATA_DIR / "extracted"
RESULTS_DIR = R13_DIR / "results"
LOGS_DIR = R13_DIR / "logs"
for d in (DATA_DIR, EXTRACT_DIR, RESULTS_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

OFFICIAL_PAGE = "https://archive.ics.uci.edu/dataset/235/"
API_URL = "https://archive.ics.uci.edu/api/dataset?id=235"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; VLDB2-R13-Verification/1.0)"}

BLOCK_LEN = 4096


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_bytes(url: str, timeout: int = 60, retries: int = 3) -> tuple[bytes, str]:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(), resp.geturl()
        except Exception as e:
            last_err = e
            if attempt + 1 < retries:
                time.sleep(2 * (attempt + 1))
    raise last_err


def probe_url(url: str, timeout: int = 30) -> bool:
    req = urllib.request.Request(url, headers=HEADERS, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        try:
            req_g = urllib.request.Request(url, headers={**HEADERS, "Range": "bytes=0-15"})
            with urllib.request.urlopen(req_g, timeout=timeout) as resp:
                return resp.status in (200, 206)
        except Exception:
            return False


def download_uci_235() -> dict:
    t0 = time.time()
    page_path = DATA_DIR / "uci_235_page.html"
    api_path = DATA_DIR / "uci_235_api.json"

    page_html = ""
    final_page_url = "https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption"
    if page_path.exists() and page_path.stat().st_size > 0:
        page_html = page_path.read_text(encoding="utf-8", errors="replace")
    else:
        print(f"[INFO] Fetching official UCI page: {OFFICIAL_PAGE}", flush=True)
        try:
            page_bytes, final_page_url = fetch_bytes(OFFICIAL_PAGE, timeout=45, retries=2)
            page_path.write_bytes(page_bytes)
            page_html = page_bytes.decode("utf-8", errors="replace")
        except Exception as e:
            print(f"[WARN] Could not fetch UCI HTML page ({e}); proceeding with API & official archive URLs.", flush=True)

    api_meta = None
    if api_path.exists() and api_path.stat().st_size > 0:
        api_meta = json.loads(api_path.read_text(encoding="utf-8"))
    else:
        try:
            api_bytes, _ = fetch_bytes(API_URL, timeout=45, retries=2)
            api_path.write_bytes(api_bytes)
            api_meta = json.loads(api_bytes.decode("utf-8"))
        except Exception as e:
            print(f"[WARN] Could not fetch UCI API JSON: {e}", flush=True)

    candidates = [
        "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip",
    ]
    # Also check URLFolder in HTML
    m_folder = re.search(r'\\?"URLFolder\\?":\\?"([^"\\]+)\\?"', page_html)
    if m_folder:
        folder_clean = m_folder.group(1).lstrip("./")
        ml_dir_url = f"https://archive.ics.uci.edu/ml/{folder_clean}"
        if not ml_dir_url.endswith("/"):
            ml_dir_url += "/"
        try:
            dir_bytes, dir_final = fetch_bytes(ml_dir_url, timeout=45)
            dir_html = dir_bytes.decode("utf-8", errors="replace")
            (DATA_DIR / "uci_00235_dir.html").write_bytes(dir_bytes)
            for h in re.findall(r'href="([^"]+)"', dir_html, flags=re.I):
                if h.lower().endswith(".zip"):
                    candidates.insert(0, urllib.parse.urljoin(dir_final, h))
        except Exception as e:
            print(f"[WARN] Could not list {ml_dir_url}: {e}", flush=True)

    zip_path = DATA_DIR / "uci_235_raw.zip"
    dl_url = None
    if zip_path.exists() and zip_path.stat().st_size > 0 and zipfile.is_zipfile(zip_path):
        print(f"[INFO] Valid zip already exists ({zip_path.stat().st_size:,} bytes); reusing.", flush=True)
        dl_url = candidates[0]
    else:
        if zip_path.exists():
            print(f"[WARN] Removing incomplete/invalid zip ({zip_path.stat().st_size:,} bytes).", flush=True)
            zip_path.unlink()
        for cand in candidates:
            print(f"[INFO] Probing official URL: {cand}", flush=True)
            if probe_url(cand):
                dl_url = cand
                break
        if not dl_url:
            raise RuntimeError(f"No UCI 235 download URL reachable: {candidates}")
        tmp_zip = DATA_DIR / "uci_235_raw.zip.part"
        print(f"[INFO] Downloading {dl_url} -> {zip_path}", flush=True)
        req = urllib.request.Request(dl_url, headers={**HEADERS, "Connection": "close", "Accept-Encoding": "identity"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_zip, "wb") as out:
            clen = resp.headers.get("Content-Length")
            print(f"[INFO] HTTP {resp.status}, Content-Length={clen}", flush=True)
            total = 0
            next_mark = 2 * 1024 * 1024
            while True:
                buf = resp.read(65536)
                if not buf:
                    break
                out.write(buf)
                total += len(buf)
                if total >= next_mark:
                    print(f"  [DL] {total / (1024 * 1024):.1f} MB ({time.time() - t0:.1f}s)", flush=True)
                    next_mark += 2 * 1024 * 1024
        tmp_zip.replace(zip_path)
        print(f"[INFO] Downloaded {total:,} bytes in {time.time() - t0:.2f}s", flush=True)

    zip_sha = sha256_file(zip_path)
    print(f"[INFO] Zip SHA-256: {zip_sha}", flush=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        print(f"[INFO] Zip members: {members}", flush=True)
        txt_members = [m for m in members if m.lower().endswith(".txt")]
        assert len(txt_members) == 1, f"Expected 1 txt member, found {txt_members}"
        txt_member = txt_members[0]
        extracted_txt = EXTRACT_DIR / Path(txt_member).name
        if not extracted_txt.exists() or extracted_txt.stat().st_size == 0:
            zf.extract(txt_member, EXTRACT_DIR)
            src = EXTRACT_DIR / txt_member
            if src != extracted_txt:
                src.replace(extracted_txt)

    txt_sha = sha256_file(extracted_txt)
    print(f"[INFO] Extracted {extracted_txt.name}: {extracted_txt.stat().st_size:,} bytes, SHA-256: {txt_sha}", flush=True)

    dataset_name = None
    doi = None
    uci_license = None
    if isinstance(api_meta, dict) and isinstance(api_meta.get("data"), dict):
        d = api_meta["data"]
        dataset_name = d.get("name")
        doi = d.get("dataset_doi") or d.get("doi")
        uci_license = d.get("license") or d.get("data_license")

    lic_matches = re.findall(r'(Creative Commons Attribution[^<"\']+|CC BY[^<"\']+|ODC-[^<"\']+)', page_html, flags=re.I)
    license_from_html = sorted(set(m.strip() for m in lic_matches))

    manifest = {
        "uci_id": 235,
        "dataset_name": dataset_name or "Individual Household Electric Power Consumption",
        "official_page": OFFICIAL_PAGE,
        "final_page_url": final_page_url,
        "api_url": API_URL,
        "download_url": dl_url,
        "doi": doi,
        "license_api": uci_license,
        "license_from_html": license_from_html,
        "zip_path": str(zip_path),
        "zip_size_bytes": int(zip_path.stat().st_size),
        "zip_sha256": zip_sha,
        "extracted_txt_path": str(extracted_txt),
        "extracted_txt_size_bytes": int(extracted_txt.stat().st_size),
        "extracted_txt_sha256": txt_sha,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (DATA_DIR / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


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


def audit_and_slice(txt_path: Path) -> dict:
    t0 = time.time()
    print(f"[INFO] Auditing and slicing {txt_path} ...", flush=True)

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

    # Current continuous segment buffers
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
                # Verify 1-minute continuity inside block strictly
                ts_slice = np.array(cur_ts[s0:s1], dtype=np.int64)
                assert np.all(np.diff(ts_slice) == 60), f"Non-60s step inside block seg={seg_id} bi={bi}"
                # Also verify line numbers strictly monotonic (no missing rows inside block)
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
                # Exact same-minute-yesterday equality ratio (t >= 1440)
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

            # Strictly verify exact lossless int16 (no rounding)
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
    blocks_arr = np.stack(blocks_list, axis=0)  # (N_blocks, 3, 4096) int16
    assert blocks_arr.shape == (n_blocks, 3, BLOCK_LEN) and blocks_arr.dtype == np.int16

    # Verify delta1 / delta2 / lag residual int16 safety globally
    max_abs = max(abs(min(col_mins)), abs(max(col_maxs)))
    # Worst-case delta2 magnitude is 4 * max_abs; assert << 32767
    assert 4 * max_abs < 32767, f"Potential delta2 int16 overflow: max_abs={max_abs}"

    # Verify exact row accounting
    retained_rows = n_blocks * BLOCK_LEN
    total_remainder_rows = short_seg_dropped_rows + tail_rem_dropped_rows
    total_dropped_rows = any_missing_rows + total_remainder_rows
    assert retained_rows + total_remainder_rows == valid_rows, "Valid row accounting mismatch!"
    assert valid_rows + any_missing_rows == total_data_rows, "Total row accounting mismatch!"
    assert retained_rows + total_dropped_rows == total_data_rows, "Retained + dropped != total!"

    # Save lossless npz & blocks index CSV
    npz_path = DATA_DIR / "blocks_int16.npz"
    np.savez_compressed(npz_path, blocks=blocks_arr)
    blocks_raw_sha256 = hashlib.sha256(blocks_arr.tobytes()).hexdigest()

    idx_csv = DATA_DIR / "blocks_index.csv"
    with open(idx_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(blocks_meta[0].keys()))
        w.writeheader()
        w.writerows(blocks_meta)

    # Seasonal & yearly block counts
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

    (DATA_DIR / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"[DONE] Audited {total_data_rows:,} rows -> {valid_rows:,} valid ({any_missing_rows:,} missing), "
        f"{len(segments_meta)} continuous segments ({len(discontinuities)} time discontinuities), "
        f"{n_blocks} complete 4096-blocks ({retained_rows:,} rows retained, {total_remainder_rows:,} remainder dropped) "
        f"in {audit['elapsed_seconds']}s.",
        flush=True,
    )
    print(
        f"[INFO] Columns min/max: SM1=[{col_mins[0]},{col_maxs[0]}], SM2=[{col_mins[1]},{col_maxs[1]}], SM3=[{col_mins[2]},{col_maxs[2]}]",
        flush=True,
    )
    print(f"[INFO] Global block stats: {audit['global_block_stats']}", flush=True)
    print(f"[INFO] Season block counts: {season_counts}", flush=True)
    return audit


def main():
    args = set(sys.argv[1:])
    if "--audit-only" in args:
        manifest = json.loads((DATA_DIR / "download_manifest.json").read_text(encoding="utf-8"))
        audit_and_slice(Path(manifest["extracted_txt_path"]))
    elif "--download-only" in args:
        download_uci_235()
    else:
        manifest = download_uci_235()
        audit_and_slice(Path(manifest["extracted_txt_path"]))


if __name__ == "__main__":
    main()

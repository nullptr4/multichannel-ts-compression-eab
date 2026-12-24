"""
Strictly offline Stage 1 fixed-point hard-stop audit for VLDB2 R20 (PhysioNet gaitpdb v1.0.0).

Contains ZERO network imports (no urllib, no http, no socket).
Reads ONLY the bundled raw files under real/r20/data/raw/:
  - SHA256SUMS.txt (official PhysioNet checksums)
  - format.txt (official 19-column format description)
  - 165 usual-walk *_01.txt recordings across Ga / Ju / Si

Behavior:
  1. Verifies every bundled *_01.txt and format.txt against official SHA256SUMS.txt
     and asserts exact set equality with all Ga/Ju/Si *_01.txt entries listed in SHA256SUMS.txt.
  2. Executes the exact original pure power-of-10 decimal fixed-point -> int16 gate from
     real/r20/scripts/stage1_download_and_audit.py (no rounding, no clipping).
  3. Preserves the original preset failure verbatim: writes real/r20/data/data_audit.json
     with status="HARD_STOP_INT16_OVERFLOW" (scaled_max_int=191103 > 32767 across 165/165
     subjects, 1,847,751 overflow rows; duplicate pair JuCo26_01.txt == JuPt01_01.txt)
     and exits with exit code 2.
  4. Writes real/r20/data/offline_stage1_record.json recording verified raw input hashes.

Portable relative-path resolution: works both when placed at the root of an offline
reproducibility bundle and when staged inside <run_dir>/real/r20/scripts/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

ALLOWED_SOURCES = ("Ga", "Ju", "Si")
COL_TIME = 0
COL_LEFT_TOTAL = 17
COL_RIGHT_TOTAL = 18


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2 and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            fname = parts[1].lstrip("./")
            out[fname] = parts[0].lower()
    return out


def parse_decimal_exact(token: str):
    s = token.strip()
    if not s or s.lower() in ("nan", "na", "null", "inf", "-inf", "+inf", "?"):
        return None
    try:
        d = Decimal(s)
    except InvalidOperation:
        return None
    if not d.is_finite():
        return None
    d_norm = d.normalize()
    exp = d_norm.as_tuple().exponent
    dec_places = -exp if exp < 0 else 0
    return d, dec_places


def resolve_default_root() -> Path:
    here = Path(__file__).resolve()
    candidates = [here.parent]
    if len(here.parents) > 2:
        candidates.append(here.parents[2])
    if len(here.parents) > 3:
        candidates.append(here.parents[3])
    for cand in candidates:
        if (cand / "real" / "r20" / "data" / "raw" / "SHA256SUMS.txt").is_file():
            return cand
    return here.parent


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline R20 Stage 1 pure power-of-10 int16 gate audit.")
    ap.add_argument("--root", type=Path, default=None, help="Root directory containing real/r20/data/raw/")
    args = ap.parse_args()

    root = args.root.resolve() if args.root else resolve_default_root()
    data_dir = root / "real" / "r20" / "data"
    raw_dir = data_dir / "raw"
    sums_path = raw_dir / "SHA256SUMS.txt"
    format_path = raw_dir / "format.txt"

    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing official SHA256SUMS.txt: {sums_path}")
    if not format_path.is_file():
        raise FileNotFoundError(f"Missing official format.txt: {format_path}")

    sha_map = parse_sha256sums(sums_path.read_text(encoding="utf-8", errors="replace"))
    format_text = format_path.read_text(encoding="utf-8", errors="replace")
    fmt_sha = sha256_file(format_path)
    if "format.txt" in sha_map:
        assert fmt_sha == sha_map["format.txt"], f"format.txt SHA-256 mismatch: {fmt_sha} != {sha_map['format.txt']}"

    # Match exact selection rule of stage1_download_and_audit.py over official SHA256SUMS members
    all_members = sorted(sha_map.keys())
    by_subject: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for fn in all_members:
        if fn.endswith(".txt") and fn not in ("SHA256SUMS.txt", "format.txt", "LICENSE.txt", "README.txt", "demographics.txt"):
            m = re.match(r"^([A-Za-z0-9]+)_(\d+)\.txt$", fn)
            if m:
                by_subject[m.group(1)].append((m.group(2), fn))

    included_files: list[tuple[str, str, str]] = []
    excluded_subjects: list[dict] = []
    for subj in sorted(by_subject.keys()):
        src = subj[:2]
        recs = sorted(by_subject[subj])
        rec01 = [fn for tag, fn in recs if tag == "01"]
        if src not in ALLOWED_SOURCES:
            excluded_subjects.append({"subject_id": subj, "source": src, "reason": "source_not_in_Ga_Ju_Si", "files": [fn for _, fn in recs]})
            continue
        if len(rec01) == 0:
            excluded_subjects.append({"subject_id": subj, "source": src, "reason": "missing_01_txt", "files": [fn for _, fn in recs]})
            continue
        if len(rec01) > 1:
            excluded_subjects.append({"subject_id": subj, "source": src, "reason": "duplicate_01_txt", "files": rec01})
            continue
        included_files.append((src, subj, rec01[0]))

    # Assert exact match between bundled *_01.txt files on disk and official Ga/Ju/Si *_01.txt list
    disk_01 = sorted(p.name for p in raw_dir.glob("*_01.txt"))
    expected_01 = sorted(fn for _, _, fn in included_files)
    assert disk_01 == expected_01, f"Bundled *_01.txt mismatch: disk={len(disk_01)} vs official={len(expected_01)}"
    assert len(included_files) == 165, f"Expected 165 *_01.txt files, got {len(included_files)}"

    hash_to_files: dict[str, list[list[str]]] = defaultdict(list)
    verified_count = 0
    for src, subj, fn in included_files:
        p = raw_dir / fn
        assert p.is_file(), f"Missing bundled raw file: {p}"
        h = sha256_file(p)
        official_h = sha_map.get(fn)
        assert official_h is not None and h == official_h, f"Official SHA-256 mismatch for {fn}: {h} != {official_h}"
        hash_to_files[h].append([src, subj, fn])
        verified_count += 1

    duplicate_content_groups = {h: lst for h, lst in hash_to_files.items() if len(lst) > 1}
    print(f"[OFFLINE R20 STAGE 1] Verified {verified_count}/165 *_01.txt + format.txt against official SHA256SUMS.txt", flush=True)
    print(f"[OFFLINE R20 STAGE 1] Duplicate SHA-256 content groups: {len(duplicate_content_groups)}", flush=True)

    # Exact Pass 1: Pure power-of-10 decimal fixed-point -> int16 gate
    global_max_dec_places = 0
    dec_places_hist: Counter[int] = Counter()
    col_count_hist: Counter[int] = Counter()
    global_min_dec = None
    global_max_dec = None
    total_raw_lines = 0
    total_empty_lines = 0
    total_malformed_lines = 0
    total_missing_val_lines = 0

    parsed_files = []
    for src, subj, fn in included_files:
        p = raw_dir / fn
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        file_rows = []
        for li, line in enumerate(lines):
            total_raw_lines += 1
            s = line.strip()
            if not s:
                total_empty_lines += 1
                file_rows.append(None)
                continue
            toks = s.split()
            col_count_hist[len(toks)] += 1
            if len(toks) < 19:
                total_malformed_lines += 1
                file_rows.append(None)
                continue
            pt = parse_decimal_exact(toks[COL_TIME])
            pl = parse_decimal_exact(toks[COL_LEFT_TOTAL])
            pr = parse_decimal_exact(toks[COL_RIGHT_TOTAL])
            if pt is None or pl is None or pr is None:
                total_missing_val_lines += 1
                file_rows.append(None)
                continue
            t_d, _ = pt
            l_d, l_dp = pl
            r_d, r_dp = pr
            dec_places_hist[l_dp] += 1
            dec_places_hist[r_dp] += 1
            if l_dp > global_max_dec_places:
                global_max_dec_places = l_dp
            if r_dp > global_max_dec_places:
                global_max_dec_places = r_dp
            for v in (l_d, r_d):
                if global_min_dec is None or v < global_min_dec:
                    global_min_dec = v
                if global_max_dec is None or v > global_max_dec:
                    global_max_dec = v
            file_rows.append((li, t_d, l_d, r_d))
        parsed_files.append({"subject_id": subj, "rows": file_rows})

    scale_factor = Decimal(10) ** global_max_dec_places
    scaled_min = global_min_dec * scale_factor
    scaled_max = global_max_dec * scale_factor
    assert scaled_min == int(scaled_min) and scaled_max == int(scaled_max)
    scaled_min_int = int(scaled_min)
    scaled_max_int = int(scaled_max)
    fits_int16 = (-32768 <= scaled_min_int) and (scaled_max_int <= 32767)

    gate_audit = {
        "global_max_dec_places": global_max_dec_places,
        "global_scale_factor": int(scale_factor),
        "dec_places_hist": {str(k): int(v) for k, v in sorted(dec_places_hist.items())},
        "raw_min_decimal": str(global_min_dec),
        "raw_max_decimal": str(global_max_dec),
        "scaled_min_int": scaled_min_int,
        "scaled_max_int": scaled_max_int,
        "fits_int16": fits_int16,
        "col_count_hist": {str(k): int(v) for k, v in sorted(col_count_hist.items())},
        "total_raw_lines": total_raw_lines,
        "total_empty_lines": total_empty_lines,
        "total_malformed_lines": total_malformed_lines,
        "total_missing_val_lines": total_missing_val_lines,
    }

    (data_dir / "offline_stage1_record.json").write_text(
        json.dumps(
            {
                "mode": "offline_from_bundled_raw_dir",
                "network_calls": 0,
                "sha256sums_sha256": sha256_file(sums_path),
                "format_txt_sha256": fmt_sha,
                "verified_01_files": verified_count,
                "format_txt_lines": len(format_text.splitlines()),
                "fits_int16_pure_pow10": fits_int16,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if not fits_int16:
        overflow_examples = []
        overflow_subjects: Counter[str] = Counter()
        for pf in parsed_files:
            for item in pf["rows"]:
                if item is None:
                    continue
                li, t_d, l_d, r_d = item
                li_int = int(l_d * scale_factor)
                ri_int = int(r_d * scale_factor)
                if li_int < -32768 or li_int > 32767 or ri_int < -32768 or ri_int > 32767:
                    overflow_subjects[pf["subject_id"]] += 1
                    if len(overflow_examples) < 20:
                        overflow_examples.append({
                            "subject_id": pf["subject_id"],
                            "line_0based": li,
                            "time": str(t_d),
                            "left_raw": str(l_d),
                            "right_raw": str(r_d),
                            "left_scaled": li_int,
                            "right_scaled": ri_int,
                        })
        gate_audit["hard_stop_triggered"] = True
        gate_audit["overflow_subject_count"] = len(overflow_subjects)
        gate_audit["overflow_row_count"] = int(sum(overflow_subjects.values()))
        gate_audit["overflow_examples"] = overflow_examples
        (data_dir / "data_audit.json").write_text(
            json.dumps(
                {
                    "status": "HARD_STOP_INT16_OVERFLOW",
                    "fixed_point_gate": gate_audit,
                    "excluded_subjects": excluded_subjects,
                    "duplicate_content_groups": {k: v for k, v in duplicate_content_groups.items()},
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(
            f"[HARD STOP PRESERVED] Pure 10^{global_max_dec_places} decimal fixed-point range "
            f"[{scaled_min_int}, {scaled_max_int}] overflows int16 on "
            f"{len(overflow_subjects)}/165 subjects ({sum(overflow_subjects.values()):,} rows). "
            f"Wrote real/r20/data/data_audit.json and exiting with code 2.",
            flush=True,
        )
        sys.exit(2)

    raise RuntimeError("Unexpected: pure 10^d fixed-point did not overflow int16!")


if __name__ == "__main__":
    main()

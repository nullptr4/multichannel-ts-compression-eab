"""
R20 Stage 1: Download PhysioNet Gait in Parkinson's Disease v1.0.0 and Run Lossless Fixed-Point & Block Audit.

Strictly writes ONLY inside real/r20/ (resolved via relative paths).
Purely storage-byte research: NO clinical/diagnostic labels are parsed, grouped, or emitted.

Usage (from repo root <repo_root>):
  python real/r20/scripts/stage1_download_and_audit.py
"""

import csv
import datetime
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R20_DIR = SCRIPT_DIR.parent
DATA_DIR = R20_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = R20_DIR / "results"
LOGS_DIR = R20_DIR / "logs"

for d in (DATA_DIR, RAW_DIR, RESULTS_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

BASE_PAGE_URL = "https://physionet.org/content/gaitpdb/1.0.0/"
FILES_BASE_URL = "https://physionet.org/files/gaitpdb/1.0.0/"
OFFICIAL_ZIP_URL = "https://physionet.org/static/published-projects/gaitpdb/gait-in-parkinsons-disease-1.0.0.zip"
USER_AGENT = "VLDB2-R20-StorageAudit/1.0 (academic storage compression benchmark)"

BLOCK_T = 4096
NOMINAL_DT = Decimal("0.01")
DT_TOL = Decimal("0.001")
ALLOWED_SOURCES = ("Ga", "Ju", "Si")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def http_get_bytes(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed GET {url}: {last_err}")


def http_download_file(url: str, dst: Path, timeout: int = 180, retries: int = 3) -> int:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            tmp = dst.with_suffix(dst.suffix + ".part")
            total = 0
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    out.write(chunk)
                    total += len(chunk)
            tmp.replace(dst)
            return total
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed download {url} -> {dst}: {last_err}")


def parse_sha256sums(text: str) -> dict:
    """Parse PhysioNet SHA256SUMS.txt into {relative_filename: sha256_hex}."""
    out = {}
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
    """Return (Decimal, dec_places) or None if missing/non-finite."""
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
    tup = d_norm.as_tuple()
    exp = tup.exponent
    dec_places = -exp if exp < 0 else 0
    return d, dec_places


def download_dataset():
    """Download official PhysioNet gaitpdb v1.0.0 (prefer official zip; fallback to low-concurrency manifest)."""
    start_md = R20_DIR / "START.md"
    assert start_md.exists(), "START.md must exist before downloading!"
    start_md_sha = sha256_file(start_md)
    print(f"[INIT] Frozen START.md SHA-256: {start_md_sha}", flush=True)

    # Fetch official landing page to record metadata/license/citation
    page_path = DATA_DIR / "physionet_page.html"
    if not page_path.exists():
        print(f"[NET] Fetching official page: {BASE_PAGE_URL}", flush=True)
        page_bytes = http_get_bytes(BASE_PAGE_URL, timeout=60)
        page_path.write_bytes(page_bytes)
    else:
        page_bytes = page_path.read_bytes()
    page_html = page_bytes.decode("utf-8", errors="replace")

    # Detect official zip link from landing page if present
    zip_url = OFFICIAL_ZIP_URL
    m_zip = re.search(r'href="([^"]*gait-in-parkinsons-disease-1\.0\.0\.zip)"', page_html)
    if m_zip:
        href = m_zip.group(1)
        zip_url = href if href.startswith("http") else ("https://physionet.org" + href)

    zip_path = DATA_DIR / "gait-in-parkinsons-disease-1.0.0.zip"
    download_mode = None
    zip_sha256 = None
    zip_size = None

    if zip_path.exists() and zipfile.is_zipfile(zip_path):
        download_mode = "official_zip_cached"
        zip_sha256 = sha256_file(zip_path)
        zip_size = zip_path.stat().st_size
        print(f"[DATA] Using cached official zip ({zip_size:,} B, sha256={zip_sha256[:16]}...)", flush=True)
    else:
        print(f"[NET] Attempting official zip download: {zip_url}", flush=True)
        try:
            t0 = time.perf_counter()
            zip_size = http_download_file(zip_url, zip_path, timeout=300, retries=2)
            assert zipfile.is_zipfile(zip_path), "Downloaded file is not a valid zip"
            zip_sha256 = sha256_file(zip_path)
            download_mode = "official_zip"
            print(f"[NET] Downloaded official zip: {zip_size:,} B in {time.perf_counter()-t0:.1f}s (sha256={zip_sha256[:16]}...)", flush=True)
        except Exception as e:
            print(f"[WARN] Official zip failed ({e}); falling back to low-concurrency manifest download.", flush=True)
            if zip_path.exists():
                zip_path.unlink()
            download_mode = "manifest_low_concurrency"

    file_records = []
    sha_map = {}

    if download_mode.startswith("official_zip"):
        # Extract metadata files and ALL *_01.txt files to RAW_DIR (without altering zip)
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            # Find SHA256SUMS.txt, format.txt, LICENSE.txt, README.txt etc.
            meta_targets = {"SHA256SUMS.txt", "format.txt", "LICENSE.txt", "README.txt", "demographics.txt"}
            extracted = {}
            for member in names:
                if member.endswith("/"):
                    continue
                base = Path(member).name
                if base in meta_targets or base.endswith("_01.txt"):
                    raw_b = zf.read(member)
                    out_p = RAW_DIR / base
                    out_p.write_bytes(raw_b)
                    extracted[base] = (member, len(raw_b), sha256_bytes(raw_b))
            all_zip_members = [Path(m).name for m in names if not m.endswith("/")]
        if (RAW_DIR / "SHA256SUMS.txt").exists():
            sha_map = parse_sha256sums((RAW_DIR / "SHA256SUMS.txt").read_text(encoding="utf-8", errors="replace"))
        for base, (member, sz, h) in sorted(extracted.items()):
            official_h = sha_map.get(base)
            if official_h is not None and base != "SHA256SUMS.txt":
                assert h == official_h, f"SHA-256 mismatch for {base}: got {h}, official {official_h}"
            file_records.append({
                "filename": base,
                "source_url": f"{zip_url}#{member}",
                "bytes": sz,
                "sha256": h,
                "official_sha256": official_h,
                "sha256_verified": (h == official_h) if official_h else None,
            })
    else:
        # Low-concurrency sequential download from official SHA256SUMS.txt
        sums_url = FILES_BASE_URL + "SHA256SUMS.txt"
        sums_bytes = http_get_bytes(sums_url)
        (RAW_DIR / "SHA256SUMS.txt").write_bytes(sums_bytes)
        sha_map = parse_sha256sums(sums_bytes.decode("utf-8", errors="replace"))
        all_zip_members = sorted(sha_map.keys())
        meta_targets = {"format.txt", "LICENSE.txt", "README.txt"}
        to_fetch = sorted(
            fn for fn in sha_map
            if Path(fn).name in meta_targets or Path(fn).name.endswith("_01.txt")
        )
        print(f"[NET] Downloading {len(to_fetch)} files sequentially from {FILES_BASE_URL}", flush=True)
        for idx, rel in enumerate(to_fetch, 1):
            base = Path(rel).name
            dst = RAW_DIR / base
            url = FILES_BASE_URL + rel
            if not dst.exists() or sha256_file(dst) != sha_map[rel]:
                http_download_file(url, dst, timeout=60, retries=3)
                time.sleep(0.05)
            h = sha256_file(dst)
            assert h == sha_map[rel], f"SHA-256 mismatch for {rel}: {h} != {sha_map[rel]}"
            file_records.append({
                "filename": base,
                "source_url": url,
                "bytes": dst.stat().st_size,
                "sha256": h,
                "official_sha256": sha_map[rel],
                "sha256_verified": True,
            })
            if idx % 30 == 0 or idx == len(to_fetch):
                print(f"  downloaded {idx}/{len(to_fetch)}", flush=True)

    # Extract license & citation text from official files / page
    license_text = ""
    if (RAW_DIR / "LICENSE.txt").exists():
        license_text = (RAW_DIR / "LICENSE.txt").read_text(encoding="utf-8", errors="replace").strip()
    format_text = ""
    if (RAW_DIR / "format.txt").exists():
        format_text = (RAW_DIR / "format.txt").read_text(encoding="utf-8", errors="replace").strip()

    # Check license mention on landing page
    license_mention_in_page = "Open Data Commons Attribution License v1.0" in page_html or "ODC-By" in page_html or "opendatacommons.org/licenses/by/1.0" in page_html

    # Official citations from PhysioNet gaitpdb v1.0.0
    manifest = {
        "round": "R20",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "start_md_sha256": start_md_sha,
        "dataset_name": "Gait in Parkinson's Disease (gaitpdb) v1.0.0",
        "official_url": BASE_PAGE_URL,
        "official_zip_url": zip_url,
        "download_mode": download_mode,
        "zip_bytes": zip_size,
        "zip_sha256": zip_sha256,
        "license_expected": "Open Data Commons Attribution License v1.0 (ODC-By 1.0)",
        "license_page_verified": license_mention_in_page,
        "license_url": "https://opendatacommons.org/licenses/by/1.0/",
        "license_file_excerpt": license_text[:1000] if license_text else None,
        "citations": {
            "physionet_dataset": "Hausdorff, J. (2008). Gait in Parkinson's Disease (version 1.0.0). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/C24H3N",
            "physionet_platform": "Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., ... & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. Circulation, 101(23), e215-e220.",
            "source_studies": [
                "Ga: Yogev G, Giladi N, Peretz C, Springer S, Simon ES, Hausdorff JM. Dual tasking, gait rhythmicity, and Parkinson's disease: which aspects of gait are attention demanding? Eur J Neurosci. 2005;22(5):1248-1256.",
                "Ju: Hausdorff JM, Lowenthal J, Herman T, Gruendlinger L, Peretz C, Giladi N. Rhythmic auditory stimulation modulates gait variability in Parkinson's disease. Eur J Neurosci. 2007;26(8):2369-2375.",
                "Si: Frenkel-Toledo S, Giladi N, Peretz C, Herman T, Gruendlinger L, Hausdorff JM. Treadmill walking as an external pacemaker to improve gait rhythm and stability in Parkinson's disease. Mov Disord. 2005;20(9):1109-1114.",
            ],
        },
        "total_members_in_archive_or_sums": len(all_zip_members),
        "all_txt_data_files_in_manifest": sorted(fn for fn in all_zip_members if re.match(r"^(Ga|Ju|Si).+_\d+\.txt$", fn)),
        "downloaded_file_count": len(file_records),
        "files": file_records,
    }
    (DATA_DIR / "download_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[MANIFEST] Wrote {DATA_DIR / 'download_manifest.json'} ({len(file_records)} files verified)", flush=True)
    return manifest, format_text, all_zip_members


def audit_and_build_blocks(manifest: dict, format_text: str, all_members: list):
    """Audit format, subject coverage, exact lossless fixed-point -> int16 gate, timestamps, and build 4096-row blocks."""
    print("\n--- Format verification (format.txt) ---", flush=True)
    print(format_text[:1200], flush=True)

    # Verify official format describes 19 columns: col 1 = time, cols 2-9 = left 8 sensors,
    # cols 10-17 = right 8 sensors, col 18 = total force under left foot, col 19 = total force under right foot.
    # (0-based indices: 0 = time, 17 = total left force, 18 = total right force).
    COL_TIME = 0
    COL_LEFT_TOTAL = 17
    COL_RIGHT_TOTAL = 18

    # Inventory all data files in archive / SHA256SUMS
    data_files_all = sorted(fn for fn in all_members if re.match(r"^[A-Za-z0-9]+_\d+\.txt$", fn))
    by_subject = defaultdict(list)
    other_txt = []
    for fn in all_members:
        if fn.endswith(".txt") and fn not in ("SHA256SUMS.txt", "format.txt", "LICENSE.txt", "README.txt", "demographics.txt"):
            m = re.match(r"^([A-Za-z0-9]+)_(\d+)\.txt$", fn)
            if m:
                by_subject[m.group(1)].append((m.group(2), fn))
            else:
                other_txt.append(fn)

    all_subjects_sorted = sorted(by_subject.keys())
    print(f"[INVENTORY] Total data txt files: {len(data_files_all)}, unique subject prefixes: {len(all_subjects_sorted)}, other txt: {other_txt}", flush=True)

    # Select ONLY <subject>_01.txt across Ga/Ju/Si
    included_files = []
    excluded_subjects = []
    non_01_files_excluded = 0
    for subj in all_subjects_sorted:
        src = subj[:2]
        recs = sorted(by_subject[subj])
        rec01 = [fn for tag, fn in recs if tag == "01"]
        non_01_files_excluded += sum(1 for tag, _ in recs if tag != "01")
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

    print(f"[SELECTION] Subjects with _01.txt across Ga/Ju/Si: {len(included_files)}, excluded subjects: {len(excluded_subjects)}, non-_01 files excluded: {non_01_files_excluded}", flush=True)

    # Check duplicate content SHA-256 across all included _01.txt files
    hash_to_files = defaultdict(list)
    for src, subj, fn in included_files:
        p = RAW_DIR / fn
        assert p.exists(), f"Missing file {p}"
        h = sha256_file(p)
        hash_to_files[h].append((src, subj, fn))
    duplicate_content_groups = {h: lst for h, lst in hash_to_files.items() if len(lst) > 1}
    print(f"[DEDUP] Duplicate SHA-256 content groups among _01.txt: {len(duplicate_content_groups)}", flush=True)
    if duplicate_content_groups:
        for h, lst in duplicate_content_groups.items():
            print(f"  DUPLICATE CONTENT {h[:16]}: {lst}", flush=True)

    # Pass 1: Exact Decimal scan across ALL included _01.txt files to verify lossless fixed-point -> int16 gate
    print("\n--- Pass 1: Exact Decimal & Timestamp Scan across all _01.txt files ---", flush=True)
    global_max_dec_places = 0
    dec_places_hist = Counter()
    dt_hist = Counter()
    col_count_hist = Counter()
    global_min_dec = None
    global_max_dec = None
    total_raw_lines = 0
    total_empty_lines = 0
    total_malformed_lines = 0
    total_missing_val_lines = 0

    parsed_files = []  # store parsed rows per file for Pass 2 (after global scale confirmed)

    for src, subj, fn in included_files:
        p = RAW_DIR / fn
        raw_text = p.read_text(encoding="utf-8", errors="replace")
        lines = raw_text.splitlines()
        file_rows = []  # list of (line_idx_0based, t_dec, L_dec, R_dec) or None for bad/missing
        f_empty = 0
        f_malformed = 0
        f_missing = 0
        for li, line in enumerate(lines):
            total_raw_lines += 1
            s = line.strip()
            if not s:
                f_empty += 1
                total_empty_lines += 1
                file_rows.append(None)
                continue
            toks = s.split()
            col_count_hist[len(toks)] += 1
            if len(toks) < 19:
                f_malformed += 1
                total_malformed_lines += 1
                file_rows.append(None)
                continue
            pt = parse_decimal_exact(toks[COL_TIME])
            pl = parse_decimal_exact(toks[COL_LEFT_TOTAL])
            pr = parse_decimal_exact(toks[COL_RIGHT_TOTAL])
            if pt is None or pl is None or pr is None:
                f_missing += 1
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

        parsed_files.append({
            "source": src,
            "subject_id": subj,
            "filename": fn,
            "file_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
            "total_lines": len(lines),
            "empty_lines": f_empty,
            "malformed_lines": f_malformed,
            "missing_val_lines": f_missing,
            "rows": file_rows,
        })

    scale_factor = Decimal(10) ** global_max_dec_places
    scaled_min = global_min_dec * scale_factor
    scaled_max = global_max_dec * scale_factor
    assert scaled_min == int(scaled_min) and scaled_max == int(scaled_max)
    scaled_min_int = int(scaled_min)
    scaled_max_int = int(scaled_max)
    fits_int16 = (-32768 <= scaled_min_int) and (scaled_max_int <= 32767)

    print(f"[GATE] Global max decimal places d = {global_max_dec_places} (scale = 10^{global_max_dec_places} = {int(scale_factor)})", flush=True)
    print(f"[GATE] Decimal places histogram: {dict(sorted(dec_places_hist.items()))}", flush=True)
    print(f"[GATE] Raw value range: [{global_min_dec}, {global_max_dec}]", flush=True)
    print(f"[GATE] Scaled exact integer range: [{scaled_min_int}, {scaled_max_int}] -> fits int16 [-32768, 32767]? {fits_int16}", flush=True)
    print(f"[GATE] Column count histogram: {dict(sorted(col_count_hist.items()))}", flush=True)
    print(f"[GATE] Lines: total={total_raw_lines}, empty={total_empty_lines}, malformed={total_malformed_lines}, missing_val={total_missing_val_lines}", flush=True)

    # Also check per-scale what max decimal places would be if scaled by 10^d for d=0..global_max_dec_places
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

    if not fits_int16:
        # HARD STOP per frozen START.md rule!
        # Record diagnostic details on which files/values exceed int16 after lossless scaling
        overflow_examples = []
        overflow_subjects = Counter()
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
        (DATA_DIR / "data_audit.json").write_text(json.dumps({
            "status": "HARD_STOP_INT16_OVERFLOW",
            "fixed_point_gate": gate_audit,
            "excluded_subjects": excluded_subjects,
            "duplicate_content_groups": {k: v for k, v in duplicate_content_groups.items()},
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[HARD STOP] Global lossless decimal fixed-point to int16 FAILED! Wrote data/data_audit.json and stopping.", flush=True)
        sys.exit(2)

    # Pass 2: Timestamp breakpoint audit, contiguous segmentation, non-overlapping 4096 blocks, exact round-trip verify
    print("\n--- Pass 2: Timestamp Breakpoint Audit & 4096-Row Blocking ---", flush=True)
    all_blocks = []
    blocks_index_rows = []
    subject_audit_rows = []
    source_summary = defaultdict(lambda: {
        "subjects_total": 0,
        "subjects_with_blocks": 0,
        "subjects_zero_blocks": 0,
        "total_rows": 0,
        "valid_rows": 0,
        "missing_or_bad_rows": 0,
        "dt_breakpoints": 0,
        "dt_jitter_within_tol": 0,
        "segments_total": 0,
        "blocks_4096": 0,
        "retained_rows": 0,
        "discarded_short_seg_rows": 0,
        "discarded_tail_rows": 0,
    })

    total_dt_breakpoints = 0
    total_dt_jitter_within_tol = 0
    dt_breakpoint_examples = []
    dt_jitter_examples = []
    scale_int = int(scale_factor)

    for pf in parsed_files:
        src = pf["source"]
        subj = pf["subject_id"]
        rows = pf["rows"]

        segments = []  # each segment is list of (li, t_d, l_i16, r_i16)
        cur_seg = []
        f_dt_breaks = 0
        f_dt_jitter = 0
        f_valid_rows = 0
        prev_t = None

        for item in rows:
            if item is None:
                if cur_seg:
                    segments.append(cur_seg)
                    cur_seg = []
                prev_t = None
                continue
            li, t_d, l_d, r_d = item
            f_valid_rows += 1
            # Exact conversion + lossless round-trip assertion
            l_scaled = l_d * scale_factor
            r_scaled = r_d * scale_factor
            l_i = int(l_scaled)
            r_i = int(r_scaled)
            assert Decimal(l_i) == l_scaled and Decimal(r_i) == r_scaled
            assert -32768 <= l_i <= 32767 and -32768 <= r_i <= 32767
            # Verify exact inverse Decimal recovery
            assert Decimal(l_i) / scale_factor == l_d
            assert Decimal(r_i) / scale_factor == r_d

            if prev_t is not None:
                dt = t_d - prev_t
                dt_hist[str(dt)] += 1
                if dt <= 0 or abs(dt - NOMINAL_DT) > DT_TOL:
                    f_dt_breaks += 1
                    total_dt_breakpoints += 1
                    if len(dt_breakpoint_examples) < 30:
                        dt_breakpoint_examples.append({
                            "subject_id": subj,
                            "line_0based": li,
                            "prev_t": str(prev_t),
                            "cur_t": str(t_d),
                            "dt": str(dt),
                        })
                    if cur_seg:
                        segments.append(cur_seg)
                        cur_seg = []
                elif dt != NOMINAL_DT:
                    f_dt_jitter += 1
                    total_dt_jitter_within_tol += 1
                    if len(dt_jitter_examples) < 20:
                        dt_jitter_examples.append({
                            "subject_id": subj,
                            "line_0based": li,
                            "prev_t": str(prev_t),
                            "cur_t": str(t_d),
                            "dt": str(dt),
                        })
            cur_seg.append((li, t_d, l_i, r_i))
            prev_t = t_d

        if cur_seg:
            segments.append(cur_seg)

        # Slice non-overlapping 4096-row blocks per segment (NEVER concatenate across segments)
        subj_blocks = 0
        subj_retained = 0
        subj_short_seg = 0
        subj_tail = 0
        f_min = None
        f_max = None

        for seg_idx, seg in enumerate(segments):
            n_seg = len(seg)
            if n_seg < BLOCK_T:
                subj_short_seg += n_seg
                continue
            nb = n_seg // BLOCK_T
            rem = n_seg - nb * BLOCK_T
            subj_tail += rem
            for bi in range(nb):
                chunk = seg[bi * BLOCK_T : (bi + 1) * BLOCK_T]
                arr_l = np.array([c[2] for c in chunk], dtype=np.int16)
                arr_r = np.array([c[3] for c in chunk], dtype=np.int16)
                x = np.ascontiguousarray(np.vstack([arr_l, arr_r]), dtype=np.int16)
                assert x.shape == (2, BLOCK_T) and x.dtype == np.int16
                gidx = len(all_blocks)
                all_blocks.append(x)
                bmin = int(x.min())
                bmax = int(x.max())
                f_min = bmin if f_min is None else min(f_min, bmin)
                f_max = bmax if f_max is None else max(f_max, bmax)
                blocks_index_rows.append({
                    "block_global_idx": gidx,
                    "source": src,
                    "subject_id": subj,
                    "subject_block_idx": subj_blocks,
                    "seg_idx": seg_idx,
                    "start_row_0based": chunk[0][0],
                    "end_row_0based": chunk[-1][0],
                    "start_time": str(chunk[0][1]),
                    "end_time": str(chunk[-1][1]),
                    "min_L_i16": int(arr_l.min()),
                    "max_L_i16": int(arr_l.max()),
                    "min_R_i16": int(arr_r.min()),
                    "max_R_i16": int(arr_r.max()),
                    "block_sha256": sha256_bytes(x.tobytes()),
                })
                subj_blocks += 1
                subj_retained += BLOCK_T

        f_bad = pf["empty_lines"] + pf["malformed_lines"] + pf["missing_val_lines"]
        subject_audit_rows.append({
            "source": src,
            "subject_id": subj,
            "filename": pf["filename"],
            "file_bytes": pf["file_bytes"],
            "sha256": pf["sha256"],
            "total_lines": pf["total_lines"],
            "valid_rows": f_valid_rows,
            "missing_or_bad_rows": f_bad,
            "dt_breakpoints": f_dt_breaks,
            "dt_jitter_within_tol": f_dt_jitter,
            "n_segments": len(segments),
            "n_blocks_4096": subj_blocks,
            "retained_rows": subj_retained,
            "discarded_short_seg_rows": subj_short_seg,
            "discarded_tail_rows": subj_tail,
            "retained_min_i16": f_min if f_min is not None else "",
            "retained_max_i16": f_max if f_max is not None else "",
        })

        ss = source_summary[src]
        ss["subjects_total"] += 1
        if subj_blocks > 0:
            ss["subjects_with_blocks"] += 1
        else:
            ss["subjects_zero_blocks"] += 1
        ss["total_rows"] += pf["total_lines"]
        ss["valid_rows"] += f_valid_rows
        ss["missing_or_bad_rows"] += f_bad
        ss["dt_breakpoints"] += f_dt_breaks
        ss["dt_jitter_within_tol"] += f_dt_jitter
        ss["segments_total"] += len(segments)
        ss["blocks_4096"] += subj_blocks
        ss["retained_rows"] += subj_retained
        ss["discarded_short_seg_rows"] += subj_short_seg
        ss["discarded_tail_rows"] += subj_tail

    X = np.stack(all_blocks, axis=0)  # (N_blocks, 2, 4096) int16
    assert X.dtype == np.int16 and X.ndim == 3 and X.shape[1:] == (2, BLOCK_T)

    # Audit residual int16 wraparound counts (d1, d2, lag 38..129)
    X64 = X.astype(np.int64)
    d1_64 = X64[:, :, 1:] - X64[:, :, :-1]
    d2_64 = X64[:, :, 2:] - 2 * X64[:, :, 1:-1] + X64[:, :, :-2]
    d1_wrap = int(((d1_64 < -32768) | (d1_64 > 32767)).sum())
    d2_wrap = int(((d2_64 < -32768) | (d2_64 > 32767)).sum())
    # Check max |x[t] - x[t-L]| across L in 38..129
    long_wrap_any = 0
    for L in (38, 64, 100, 129):
        dl = X64[:, :, L:] - X64[:, :, :-L]
        long_wrap_any += int(((dl < -32768) | (dl > 32767)).sum())

    # Save blocks_int16.npz & CSVs & data_audit.json
    npz_path = DATA_DIR / "blocks_int16.npz"
    np.savez(
        npz_path,
        X=X,
        block_global_idx=np.array([r["block_global_idx"] for r in blocks_index_rows], dtype=np.int32),
        source=np.array([r["source"] for r in blocks_index_rows]),
        subject_id=np.array([r["subject_id"] for r in blocks_index_rows]),
        subject_block_idx=np.array([r["subject_block_idx"] for r in blocks_index_rows], dtype=np.int32),
        scale_exp10=np.int32(global_max_dec_places),
        scale_factor=np.int32(scale_int),
    )

    def write_csv(path: Path, rows: list):
        if not rows:
            return
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(DATA_DIR / "subject_audit.csv", subject_audit_rows)
    write_csv(DATA_DIR / "blocks_index.csv", blocks_index_rows)

    overall_summary = {
        k: sum(source_summary[s][k] for s in ALLOWED_SOURCES)
        for k in next(iter(source_summary.values())).keys()
    }
    overall_summary["coverage_pct_of_valid_rows"] = (
        100.0 * overall_summary["retained_rows"] / overall_summary["valid_rows"]
        if overall_summary["valid_rows"] > 0 else 0.0
    )
    for s in ALLOWED_SOURCES:
        ss = source_summary[s]
        ss["coverage_pct_of_valid_rows"] = (
            100.0 * ss["retained_rows"] / ss["valid_rows"] if ss["valid_rows"] > 0 else 0.0
        )

    top_dt = sorted(dt_hist.items(), key=lambda kv: (-kv[1], kv[0]))[:25]
    dataset_bytes_sha256 = sha256_bytes(X.tobytes())

    audit_obj = {
        "status": "PASS_LOSSLESS_INT16",
        "columns_used": {
            "time_col_0based": COL_TIME,
            "left_total_force_col_0based": COL_LEFT_TOTAL,
            "right_total_force_col_0based": COL_RIGHT_TOTAL,
            "sample_rate_hz": 100,
        },
        "fixed_point_gate": {
            **gate_audit,
            "hard_stop_triggered": False,
        },
        "duplicate_content_groups": {k: v for k, v in duplicate_content_groups.items()},
        "excluded_subjects": excluded_subjects,
        "non_01_files_excluded_count": non_01_files_excluded,
        "timestamp_audit": {
            "nominal_dt": str(NOMINAL_DT),
            "tolerance_dt": str(DT_TOL),
            "unique_dt_values": len(dt_hist),
            "top_dt_counts": top_dt,
            "total_dt_breakpoints": total_dt_breakpoints,
            "total_dt_jitter_within_tol": total_dt_jitter_within_tol,
            "dt_breakpoint_examples": dt_breakpoint_examples,
            "dt_jitter_examples": dt_jitter_examples,
        },
        "residual_wraparound_audit": {
            "d1_int16_wrap_count": d1_wrap,
            "d2_int16_wrap_count": d2_wrap,
            "sample_lags_38_64_100_129_wrap_count": long_wrap_any,
        },
        "overall_coverage": overall_summary,
        "by_source_coverage": {s: source_summary[s] for s in ALLOWED_SOURCES},
        "blocks_npz_sha256": sha256_file(npz_path),
        "blocks_raw_payload_sha256": dataset_bytes_sha256,
        "blocks_shape": list(X.shape),
        "blocks_raw_bytes_total": int(X.nbytes),
    }
    (DATA_DIR / "data_audit.json").write_text(json.dumps(audit_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Stage 1 Summary ===", flush=True)
    print(f"Status: PASS_LOSSLESS_INT16 (scale = 10^{global_max_dec_places}, int16 range [{scaled_min_int}, {scaled_max_int}])", flush=True)
    print(f"Overall: {overall_summary['subjects_total']} subjects ({overall_summary['subjects_with_blocks']} with >=1 block, {overall_summary['subjects_zero_blocks']} with 0 blocks), {overall_summary['blocks_4096']} blocks of 4096x2 ({X.nbytes:,} raw B), coverage={overall_summary['coverage_pct_of_valid_rows']:.2f}%", flush=True)
    for s in ALLOWED_SOURCES:
        ss = source_summary[s]
        print(f"  Source {s}: {ss['subjects_total']} subj ({ss['subjects_with_blocks']} active), {ss['blocks_4096']} blocks, valid_rows={ss['valid_rows']:,}, retained={ss['retained_rows']:,} ({ss['coverage_pct_of_valid_rows']:.2f}%), dt_breaks={ss['dt_breakpoints']}, jitter={ss['dt_jitter_within_tol']}", flush=True)
    print(f"Top dt values: {top_dt[:8]}", flush=True)
    print(f"Residual int16 wrap counts: d1={d1_wrap}, d2={d2_wrap}, sample_long={long_wrap_any}", flush=True)


def main():
    manifest, format_text, all_members = download_dataset()
    audit_and_build_blocks(manifest, format_text, all_members)


if __name__ == "__main__":
    main()

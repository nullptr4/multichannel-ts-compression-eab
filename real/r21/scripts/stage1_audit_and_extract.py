"""
R21 Stage 1: Wait/Verify READY, Audit 41 Unseen MIT-BIH Records Against R02 Manifests,
Verify WFDB Format 212 Checksums, and Extract Frozen 32 x 4096 Native Integer Blocks.

Strictly writes ONLY inside real/r21/ (relative paths).
Reads real/r02/data/mitdb/{RECORDS, SHA256SUMS.txt} and real/mit_holdout/ read-only.
Never filters records by results; never modifies or fabricates data if any record fails.

Usage (from repo root <repo_root>):
  python real/r21/scripts/stage1_audit_and_extract.py
"""

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R21_DIR = SCRIPT_DIR.parent
REAL_DIR = R21_DIR.parent
R02_DATA_DIR = REAL_DIR / "r02" / "data" / "mitdb"
HOLDOUT_DIR = REAL_DIR / "mit_holdout"
DATA_DIR = R21_DIR / "data"
LOGS_DIR = R21_DIR / "logs"

DATA_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
import task3_download_mitbih as r02_dl

EXCLUDED_PRIOR_RECORDS = ("100", "101", "102", "200", "203", "205")
EXCLUDED_SAME_SUBJECT = ("202",)  # 201/202 same individual; keep 201, exclude 202
ALL_EXCLUDED = set(EXCLUDED_PRIOR_RECORDS) | set(EXCLUDED_SAME_SUBJECT)

BLOCK_LEN = 4096
N_BLOCKS_PER_RECORD = 32
EXPECTED_FS = 360.0
EXPECTED_N_SIG = 2
EXPECTED_FMT = 212


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(path: Path) -> dict:
    out = {}
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            parts = ln.strip().split()
            if len(parts) >= 2:
                out[parts[1].lstrip("./")] = parts[0].lower()
    return out


def find_ready_file(holdout_dir: Path):
    for cand in ("READY", "READY.txt", "READY.json", "READY.md"):
        p = holdout_dir / cand
        if p.exists() and p.is_file():
            return p
    matches = sorted(p for p in holdout_dir.glob("*READY*") if p.is_file())
    return matches[0] if matches else None


def main():
    t0 = time.perf_counter()
    log_lines = []

    def log(msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== R21 Stage 1: MIT-BIH 41-Record Holdout Audit & Frozen Block Extraction ===")

    ready_path = find_ready_file(HOLDOUT_DIR)
    if ready_path is None:
        raise FileNotFoundError(
            f"READY file not found in {HOLDOUT_DIR}. Wait for Codex to finish providing data before running Stage 1."
        )
    ready_text = ready_path.read_text(encoding="utf-8", errors="replace")
    ready_sha = sha256_file(ready_path)
    log(f"[READY] Found {ready_path.name} ({ready_path.stat().st_size} B, sha256={ready_sha[:16]}...)")

    records_path = R02_DATA_DIR / "RECORDS"
    sha_path = R02_DATA_DIR / "SHA256SUMS.txt"
    assert records_path.exists(), f"Missing R02 RECORDS: {records_path}"
    assert sha_path.exists(), f"Missing R02 SHA256SUMS.txt: {sha_path}"

    all_records = [ln.strip() for ln in records_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(all_records) == 48, f"Expected 48 records in RECORDS, got {len(all_records)}"
    assert len(set(all_records)) == 48, "Duplicate entries in RECORDS!"
    official_sha = parse_sha256sums(sha_path)
    log(
        f"[MANIFEST] R02 RECORDS ({len(all_records)} records, sha256={sha256_file(records_path)[:16]}...), "
        f"SHA256SUMS.txt ({len(official_sha)} entries, sha256={sha256_file(sha_path)[:16]}...)"
    )

    target_records = [r for r in all_records if r not in ALL_EXCLUDED]
    assert len(target_records) == 41, f"Expected 41 target records, got {len(target_records)}"
    assert "201" in target_records and "202" not in target_records
    assert len(set(target_records) & ALL_EXCLUDED) == 0, "Excluded record leaked into target list!"
    log(f"[TARGET] Frozen 41 target records: {', '.join(target_records)}")

    # Inventory holdout directory (read-only)
    holdout_files = sorted(p.name for p in HOLDOUT_DIR.iterdir() if p.is_file())
    expected_holdout_set = {f"{r}{ext}" for r in target_records for ext in (".hea", ".dat")}
    unexpected_files = [fn for fn in holdout_files if fn not in expected_holdout_set and fn != ready_path.name]
    log(f"[DIR] {HOLDOUT_DIR} contains {len(holdout_files)} files (unexpected non-target/non-READY: {len(unexpected_files)})")

    valid_records = []
    failed_records = []
    per_record_audit = []

    X_list = []
    rec_arr = []
    blk_idx_arr = []
    start_arr = []
    block_index_rows = []
    global_idx = 0

    for rec in target_records:
        hea_path = HOLDOUT_DIR / f"{rec}.hea"
        dat_path = HOLDOUT_DIR / f"{rec}.dat"
        rec_info = {
            "record": rec,
            "status": "PENDING",
            "errors": [],
            "files": {},
        }

        # 1. File existence & official SHA-256 verification
        for ext, fp in ((".hea", hea_path), (".dat", dat_path)):
            rel = f"{rec}{ext}"
            exp_sha = official_sha.get(rel)
            if exp_sha is None:
                rec_info["errors"].append(f"Missing official SHA-256 entry for {rel}")
            if not fp.exists():
                rec_info["errors"].append(f"Missing file in mit_holdout: {rel}")
                rec_info["files"][rel] = {"exists": False, "official_sha256": exp_sha}
            else:
                got_sha = sha256_file(fp)
                nbytes = fp.stat().st_size
                sha_ok = (exp_sha is not None) and (got_sha == exp_sha)
                rec_info["files"][rel] = {
                    "exists": True,
                    "bytes": nbytes,
                    "sha256": got_sha,
                    "official_sha256": exp_sha,
                    "sha256_match": sha_ok,
                }
                if not sha_ok:
                    rec_info["errors"].append(f"SHA-256 mismatch for {rel}: got={got_sha}, exp={exp_sha}")

        # 2. Header parse, format 212 lossless decode, init_val & 16-bit checksum verification
        if not rec_info["errors"]:
            try:
                hdr = r02_dl.parse_wfdb_header(str(hea_path))
                rec_info["n_sig"] = hdr["n_sig"]
                rec_info["fs"] = hdr["fs"]
                rec_info["n_samples"] = hdr["n_samples"]
                rec_info["channels"] = [
                    {
                        "idx": i,
                        "filename": c["filename"],
                        "format": c["format"],
                        "adc_res": c["adc_res"],
                        "adc_zero": c["adc_zero"],
                        "init_val": c["init_val"],
                        "checksum": c["checksum"],
                        "desc": c["desc"],
                    }
                    for i, c in enumerate(hdr["channels"])
                ]

                if hdr["n_sig"] != EXPECTED_N_SIG:
                    rec_info["errors"].append(f"n_sig={hdr['n_sig']} != {EXPECTED_N_SIG}")
                if hdr["fs"] != EXPECTED_FS:
                    rec_info["errors"].append(f"fs={hdr['fs']} != {EXPECTED_FS}")
                for ci, ch in enumerate(hdr["channels"]):
                    if ch["format"] != EXPECTED_FMT:
                        rec_info["errors"].append(f"ch{ci} format={ch['format']} != {EXPECTED_FMT}")
                    if ch["filename"] != f"{rec}.dat":
                        rec_info["errors"].append(f"ch{ci} filename={ch['filename']} != {rec}.dat")

                min_needed = N_BLOCKS_PER_RECORD * BLOCK_LEN
                if hdr["n_samples"] < min_needed:
                    rec_info["errors"].append(f"n_samples={hdr['n_samples']} < {min_needed}")

                if not rec_info["errors"]:
                    sig = r02_dl.decode_wfdb_fmt212(str(dat_path), hdr["n_samples"], hdr["n_sig"])
                    assert sig.shape == (EXPECTED_N_SIG, hdr["n_samples"]) and sig.dtype == np.int16

                    for ci, ch in enumerate(hdr["channels"]):
                        got_init = int(sig[ci, 0])
                        if got_init != ch["init_val"]:
                            rec_info["errors"].append(f"ch{ci} init_val={got_init} != {ch['init_val']}")
                        cs = int(np.sum(sig[ci], dtype=np.int64)) & 0xFFFF
                        if cs >= 32768:
                            cs -= 65536
                        if cs != ch["checksum"]:
                            rec_info["errors"].append(f"ch{ci} checksum={cs} != {ch['checksum']}")

                    if not rec_info["errors"]:
                        T_tot = sig.shape[1]
                        stride = (T_tot - BLOCK_LEN) // max(1, N_BLOCKS_PER_RECORD - 1)
                        if stride < BLOCK_LEN:
                            rec_info["errors"].append(f"stride={stride} < {BLOCK_LEN} (overlapping blocks!)")
                        else:
                            rec_info["stride"] = int(stride)
                            rec_info["first_block_start"] = 0
                            rec_info["last_block_end"] = int((N_BLOCKS_PER_RECORD - 1) * stride + BLOCK_LEN)
                            rec_info["sig_min"] = int(sig.min())
                            rec_info["sig_max"] = int(sig.max())
                            rec_info["ch0_min"] = int(sig[0].min())
                            rec_info["ch0_max"] = int(sig[0].max())
                            rec_info["ch1_min"] = int(sig[1].min())
                            rec_info["ch1_max"] = int(sig[1].max())
                            rec_info["wfdb_checksum_verified"] = True

                            # Exact R02 equidistant 32 non-overlapping 4096-row blocks, preserving channel order
                            prev_end = -1
                            for bi in range(N_BLOCKS_PER_RECORD):
                                st = bi * stride
                                en = st + BLOCK_LEN
                                assert st >= prev_end and en <= T_tot, "Overlap or out-of-bounds!"
                                prev_end = en
                                blk = np.ascontiguousarray(sig[:, st:en], dtype=np.int16)
                                assert blk.shape == (2, BLOCK_LEN) and blk.dtype == np.int16
                                X_list.append(blk)
                                rec_arr.append(rec)
                                blk_idx_arr.append(bi)
                                start_arr.append(st)
                                block_index_rows.append({
                                    "block_global_idx": global_idx,
                                    "record": rec,
                                    "record_block_idx": bi,
                                    "start_sample": st,
                                    "end_sample": en,
                                    "stride": stride,
                                    "n_samples_record": T_tot,
                                    "ch0_min": int(blk[0].min()),
                                    "ch0_max": int(blk[0].max()),
                                    "ch1_min": int(blk[1].min()),
                                    "ch1_max": int(blk[1].max()),
                                    "block_sha256": hashlib.sha256(blk.tobytes()).hexdigest(),
                                })
                                global_idx += 1
            except Exception as e:
                rec_info["errors"].append(f"Exception during header/212 verification: {type(e).__name__}: {e}")

        if not rec_info["errors"]:
            rec_info["status"] = "PASS"
            valid_records.append(rec)
            log(
                f"  [PASS] rec={rec} | {rec_info['n_sig']}ch x {rec_info['n_samples']} @ {rec_info['fs']}Hz | "
                f"chs={[c['desc'] for c in rec_info['channels']]} | range=[{rec_info['sig_min']},{rec_info['sig_max']}] | "
                f"stride={rec_info['stride']} | SHA256+WFDB212 OK"
            )
        else:
            rec_info["status"] = "FAIL"
            failed_records.append(rec)
            log(f"  [FAIL] rec={rec} | errors={rec_info['errors']}")

        per_record_audit.append(rec_info)

    assert len(set(valid_records) & ALL_EXCLUDED) == 0, "Excluded record in valid_records!"
    X = np.ascontiguousarray(np.stack(X_list, axis=0), dtype=np.int16) if X_list else np.empty((0, 2, BLOCK_LEN), dtype=np.int16)
    tensor_sha256 = hashlib.sha256(X.tobytes()).hexdigest()

    # Check if any int16 wraparound occurs in delta1/delta2 (diagnostic only; all codecs are 100% lossless mod 2^16)
    d1_min = int(np.diff(X.astype(np.int32), axis=2).min()) if len(X) else 0
    d1_max = int(np.diff(X.astype(np.int32), axis=2).max()) if len(X) else 0
    d2_vals = X[:, :, 2:].astype(np.int32) - 2 * X[:, :, 1:-1].astype(np.int32) + X[:, :, :-2].astype(np.int32) if len(X) else np.zeros((1,), dtype=np.int32)
    d2_min, d2_max = int(d2_vals.min()), int(d2_vals.max())

    npz_path = DATA_DIR / "blocks_int16.npz"
    np.savez(
        npz_path,
        X=X,
        record=np.array(rec_arr),
        record_block_idx=np.array(blk_idx_arr, dtype=np.int32),
        start_sample=np.array(start_arr, dtype=np.int32),
    )

    idx_csv = DATA_DIR / "blocks_index.csv"
    if block_index_rows:
        with idx_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(block_index_rows[0].keys()))
            w.writeheader()
            w.writerows(block_index_rows)

    audit_obj = {
        "round": "R21",
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ready_file": {
            "name": ready_path.name,
            "bytes": ready_path.stat().st_size,
            "sha256": ready_sha,
            "content_preview": ready_text[:2000],
        },
        "r02_manifests": {
            "RECORDS_sha256": sha256_file(records_path),
            "SHA256SUMS_sha256": sha256_file(sha_path),
            "total_records_in_RECORDS": len(all_records),
        },
        "exclusion_rule": {
            "excluded_prior_records": list(EXCLUDED_PRIOR_RECORDS),
            "excluded_same_subject": list(EXCLUDED_SAME_SUBJECT),
            "retained_from_pair": "201",
            "target_count": len(target_records),
            "target_records": target_records,
        },
        "holdout_dir_unexpected_files": unexpected_files,
        "extraction_params": {
            "block_len": BLOCK_LEN,
            "blocks_per_record": N_BLOCKS_PER_RECORD,
            "expected_fs": EXPECTED_FS,
            "expected_n_sig": EXPECTED_N_SIG,
            "expected_format": EXPECTED_FMT,
            "channel_order": "preserved_as_in_hea",
            "filtering_or_scaling": "none",
        },
        "summary": {
            "valid_record_count": len(valid_records),
            "failed_record_count": len(failed_records),
            "valid_records": valid_records,
            "failed_records": failed_records,
            "total_blocks": int(X.shape[0]),
            "raw_int16_bytes": int(X.nbytes),
            "tensor_sha256": tensor_sha256,
            "blocks_npz_sha256": sha256_file(npz_path),
            "blocks_index_csv_sha256": sha256_file(idx_csv) if idx_csv.exists() else None,
            "delta1_i32_range": [d1_min, d1_max],
            "delta2_i32_range": [d2_min, d2_max],
            "int16_diff_overflow_possible": bool(
                d1_min < -32768 or d1_max > 32767 or d2_min < -32768 or d2_max > 32767
            ),
            "status": "PASS_ALL_41_RECORDS" if (len(valid_records) == 41 and len(failed_records) == 0) else "PARTIAL_OR_FAILED_CHECK_ERRORS",
        },
        "per_record_audit": per_record_audit,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    audit_path = DATA_DIR / "data_audit.json"
    audit_path.write_text(json.dumps(audit_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    log(
        f"\n[DONE] Stage 1 complete in {time.perf_counter()-t0:.2f}s | "
        f"valid={len(valid_records)}/41, failed={len(failed_records)}, blocks={X.shape[0]}, "
        f"tensor_sha256={tensor_sha256[:16]}..., status={audit_obj['summary']['status']}"
    )
    (LOGS_DIR / "stage1_audit_and_extract.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    if failed_records:
        log(f"[WARNING] {len(failed_records)} records failed verification: {failed_records}. Inspect data_audit.json before proceeding!")


if __name__ == "__main__":
    main()

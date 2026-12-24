"""
R02 Task 3 (Part 1): Download and verify PhysioNet MIT-BIH Arrhythmia Database (mitdb v1.0.0),
a native 11-bit ADC integer 2-channel 360 Hz ECG dataset (ODC-By 1.0 license).

Features:
  - Resumes cleanly from already-downloaded files (skips existing verified files).
  - Bounded concurrency (3 workers), 90s per-request timeout, 240s total budget.
  - Downloads official SHA256SUMS.txt, RECORDS, and license metadata from PhysioNet.
  - Strictly subject-isolated split (6 Dev subjects + 6 Held-out Test subjects = 12 unique patients,
    excluding duplicate-subject pair 201/202; 0 overlap asserted).
  - Verifies every file against official SHA256SUMS.txt AND verifies our pure-NumPy
    WFDB Format 212 integer decoder against every channel's official .hea initial_value & 16-bit checksum.
  - Writes ONLY inside real/r02/data/mitdb/ and real/r02/logs/.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import re
import time
import urllib.request
import numpy as np

R02_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(R02_DIR, "data", "mitdb")
LOGS_DIR = os.path.join(R02_DIR, "logs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

BASE_URL = "https://physionet.org/files/mitdb/1.0.0/"
CONTENT_URL = "https://physionet.org/content/mitdb/1.0.0/"
LICENSE_NAME = "Open Data Commons Attribution License v1.0 (ODC-By 1.0)"
LICENSE_URL = "https://physionet.org/content/mitdb/view-license/1.0.0/"

# 6 distinct Dev subjects (100-series) + 6 distinct Held-out Test subjects (200-series, no 201/202)
DEV_RECORDS = ["100", "101", "102", "103", "104", "105"]
TEST_RECORDS = ["200", "203", "205", "207", "208", "209"]

PER_REQ_TIMEOUT_SEC = 90
TOTAL_BUDGET_SEC = 240


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dst_path: str, timeout: int = PER_REQ_TIMEOUT_SEC):
    req = urllib.request.Request(url, headers={"User-Agent": "VLDB2-R02-Research/1.0"})
    tmp_path = dst_path + ".part"
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    with open(tmp_path, "wb") as f:
        f.write(data)
    os.replace(tmp_path, dst_path)
    return url, len(data), hashlib.sha256(data).hexdigest()


def parse_wfdb_header(hea_path: str):
    with open(hea_path, "r", encoding="utf-8", errors="replace") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    parts0 = lines[0].split()
    rec_name = parts0[0]
    n_sig = int(parts0[1])
    fs = float(parts0[2].split("/")[0])
    n_samples = int(parts0[3])
    channels = []
    for i in range(1, 1 + n_sig):
        p = lines[i].split()
        fname = p[0]
        fmt = int(p[1].split("x")[0].split(":")[0].split("+")[0])
        adc_res = int(p[3])
        adc_zero = int(p[4])
        init_val = int(p[5])
        checksum = int(p[6])
        desc = " ".join(p[8:]) if len(p) > 8 else ""
        channels.append({
            "filename": fname,
            "format": fmt,
            "adc_res": adc_res,
            "adc_zero": adc_zero,
            "init_val": init_val,
            "checksum": checksum,
            "desc": desc,
        })
    return {"record": rec_name, "n_sig": n_sig, "fs": fs, "n_samples": n_samples, "channels": channels}


def decode_wfdb_fmt212(dat_path: str, n_samples: int, n_sig: int) -> np.ndarray:
    """
    Pure-NumPy WFDB Format 212 decoder.
    Returns (n_sig, n_samples) int16 native ADC integer array.
    """
    raw = np.fromfile(dat_path, dtype=np.uint8)
    n_total = n_samples * n_sig
    assert n_total % 2 == 0
    n_triplets = n_total // 2
    assert len(raw) >= n_triplets * 3, f"Short .dat file: {len(raw)} < {n_triplets * 3}"
    tri = raw[: n_triplets * 3].reshape(-1, 3).astype(np.int32)
    b0 = tri[:, 0]
    b1 = tri[:, 1]
    b2 = tri[:, 2]
    v0 = b0 | ((b1 & 0x0F) << 8)
    v1 = b2 | ((b1 & 0xF0) << 4)
    v0 = np.where(v0 >= 2048, v0 - 4096, v0)
    v1 = np.where(v1 >= 2048, v1 - 4096, v1)
    interleaved = np.empty(n_total, dtype=np.int16)
    interleaved[0::2] = v0.astype(np.int16)
    interleaved[1::2] = v1.astype(np.int16)
    return np.ascontiguousarray(interleaved.reshape(n_samples, n_sig).T)


def verify_wfdb_record(hea_path: str, dat_path: str):
    hdr = parse_wfdb_header(hea_path)
    assert hdr["n_sig"] == 2 and all(c["format"] == 212 for c in hdr["channels"])
    sig = decode_wfdb_fmt212(dat_path, hdr["n_samples"], hdr["n_sig"])
    for c_i, ch in enumerate(hdr["channels"]):
        assert int(sig[c_i, 0]) == ch["init_val"], f"init_val mismatch ch {c_i}: {sig[c_i,0]} vs {ch['init_val']}"
        cs = int(np.sum(sig[c_i], dtype=np.int64)) & 0xFFFF
        if cs >= 32768:
            cs -= 65536
        assert cs == ch["checksum"], f"checksum mismatch ch {c_i}: {cs} vs {ch['checksum']}"
    return hdr, sig


def fetch_one_record(split: str, rec: str, official_sha: dict, t_deadline: float):
    rec_entry = {"record": rec, "split": split, "files": {}}
    for ext in (".hea", ".dat"):
        rel = f"{rec}{ext}"
        dst = os.path.join(DATA_DIR, rel)
        exp_sha = official_sha.get(rel)
        need_dl = True
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            cur_sha = sha256_file(dst)
            if exp_sha is None or cur_sha == exp_sha:
                need_dl = False
                url = BASE_URL + rel
                nbytes = os.path.getsize(dst)
                sha = cur_sha
        if need_dl:
            rem = t_deadline - time.time()
            if rem <= 5:
                return split, rec, None, f"budget exhausted before {rel}"
            url, nbytes, sha = download_url(BASE_URL + rel, dst, timeout=min(PER_REQ_TIMEOUT_SEC, int(rem)))
        sha_match = (sha == exp_sha) if exp_sha else None
        if exp_sha and not sha_match:
            return split, rec, None, f"SHA-256 mismatch for {rel}: got {sha}, exp {exp_sha}"
        rec_entry["files"][rel] = {"url": url, "bytes": nbytes, "sha256": sha, "official_sha256_match": sha_match}

    hdr, sig = verify_wfdb_record(os.path.join(DATA_DIR, f"{rec}.hea"), os.path.join(DATA_DIR, f"{rec}.dat"))
    rec_entry["n_sig"] = hdr["n_sig"]
    rec_entry["fs"] = hdr["fs"]
    rec_entry["n_samples"] = hdr["n_samples"]
    rec_entry["channels"] = [c["desc"] for c in hdr["channels"]]
    rec_entry["adc_res"] = [c["adc_res"] for c in hdr["channels"]]
    rec_entry["min_val"] = int(sig.min())
    rec_entry["max_val"] = int(sig.max())
    rec_entry["wfdb_checksum_verified"] = True
    return split, rec, rec_entry, None


def main():
    t0 = time.time()
    t_deadline = t0 + TOTAL_BUDGET_SEC
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=== R02 Task 3: Downloading PhysioNet MIT-BIH Arrhythmia Database (mitdb v1.0.0) ===")
    assert len(set(DEV_RECORDS) & set(TEST_RECORDS)) == 0, "Subject overlap!"

    manifest = {
        "dataset": "PhysioNet MIT-BIH Arrhythmia Database (mitdb v1.0.0)",
        "base_url": BASE_URL,
        "content_url": CONTENT_URL,
        "license": LICENSE_NAME,
        "license_url": LICENSE_URL,
        "native_format": "WFDB Format 212 (native 11-bit ADC integer ECG, 2 channels, 360 Hz)",
        "download_start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meta_files": {},
        "dev_records": [],
        "test_records": [],
        "failed_records": [],
    }

    # 1. Metadata & official license page
    for mf, url in [
        ("SHA256SUMS.txt", BASE_URL + "SHA256SUMS.txt"),
        ("RECORDS", BASE_URL + "RECORDS"),
        ("LICENSE_PAGE.html", LICENSE_URL),
    ]:
        dst = os.path.join(DATA_DIR, mf)
        try:
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                nbytes = os.path.getsize(dst)
                sha = sha256_file(dst)
            else:
                _, nbytes, sha = download_url(url, dst, timeout=30)
            manifest["meta_files"][mf] = {"url": url, "bytes": nbytes, "sha256": sha}
            log(f"  [OK] {mf}: {nbytes} bytes, sha256={sha[:16]}...")
        except Exception as e:
            log(f"  [ERR] {mf}: {e}")
            manifest["meta_files"][mf] = {"url": url, "error": str(e)}

    # Check license text presence in LICENSE_PAGE.html
    lic_html = os.path.join(DATA_DIR, "LICENSE_PAGE.html")
    if os.path.exists(lic_html):
        txt = open(lic_html, "r", encoding="utf-8", errors="replace").read()
        if "Open Data Commons Attribution License" in txt:
            manifest["license_verified_on_physionet"] = True
            log("  [OK] Verified license text on PhysioNet page: Open Data Commons Attribution License v1.0 (ODC-By 1.0).")

    official_sha = {}
    sha_path = os.path.join(DATA_DIR, "SHA256SUMS.txt")
    if os.path.exists(sha_path):
        with open(sha_path, "r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                parts = ln.strip().split()
                if len(parts) >= 2:
                    official_sha[parts[1].lstrip("./")] = parts[0].lower()
        log(f"  Parsed {len(official_sha)} official SHA-256 checksums.")

    # 2. Download alternating dev/test with 3 concurrent workers
    ordered = []
    for d_rec, t_rec in zip(DEV_RECORDS, TEST_RECORDS):
        ordered.append(("dev", d_rec))
        ordered.append(("test", t_rec))

    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(fetch_one_record, sp, rc, official_sha, t_deadline) for sp, rc in ordered]
        for fut in as_completed(futs):
            try:
                sp, rc, entry, err = fut.result()
                if err is None:
                    if sp == "dev":
                        manifest["dev_records"].append(entry)
                    else:
                        manifest["test_records"].append(entry)
                    log(
                        f"  [OK] {sp:4s} rec={rc} ({entry['n_sig']}ch x {entry['n_samples']} @ {entry['fs']}Hz, "
                        f"range=[{entry['min_val']},{entry['max_val']}], SHA256+WFDB_CS verified) [{time.time()-t0:.1f}s]"
                    )
                else:
                    manifest["failed_records"].append({"record": rc, "split": sp, "error": err})
                    log(f"  [ERR] {sp:4s} rec={rc}: {err} [{time.time()-t0:.1f}s]")
            except Exception as e:
                manifest["failed_records"].append({"error": str(e)})
                log(f"  [ERR] worker exception: {e}")

            manifest["dev_records"].sort(key=lambda r: r["record"])
            manifest["test_records"].sort(key=lambda r: r["record"])
            manifest["elapsed_sec"] = round(time.time() - t0, 2)
            with open(os.path.join(DATA_DIR, "mitdb_manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)

    dev_ids = {r["record"] for r in manifest["dev_records"]}
    test_ids = {r["record"] for r in manifest["test_records"]}
    assert len(dev_ids & test_ids) == 0, "Subject overlap detected!"
    log(
        f"\n[DONE] MIT-BIH download finished in {time.time()-t0:.1f}s: "
        f"dev={len(manifest['dev_records'])} subjects ({sorted(dev_ids)}), "
        f"test={len(manifest['test_records'])} subjects ({sorted(test_ids)}), "
        f"failed={len(manifest['failed_records'])}, overlap=0."
    )
    with open(os.path.join(LOGS_DIR, "task3_download_mitbih.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()

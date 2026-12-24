import hashlib
import json
import os
import sys
import time
import urllib.request
import urllib.error
import zipfile
from datetime import datetime, timezone

URLS = [
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
]

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ZIP_PATH = os.path.join(DATA_DIR, "uci_har_download.zip")
EXTRACT_DIR = os.path.join(DATA_DIR, "uci_har_extracted")
RECORD_PATH = os.path.join(DATA_DIR, "download_record.json")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (R01-VLDB2-Research)"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp:
        status = getattr(resp, "status", 200)
        final_url = resp.geturl()
        content_length = resp.headers.get("Content-Length")
        with open(dest, "wb") as out:
            total = 0
            while True:
                buf = resp.read(1 << 18)
                if not buf:
                    break
                out.write(buf)
                total += len(buf)
    elapsed = time.time() - t0
    return {
        "requested_url": url,
        "final_url": final_url,
        "http_status": status,
        "content_length_header": content_length,
        "bytes_written": total,
        "elapsed_sec": round(elapsed, 3),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def extract_recursive(zip_path: str, extract_dir: str) -> list:
    os.makedirs(extract_dir, exist_ok=True)
    extracted_zips = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
        names = zf.namelist()
    # UCI static public archive wraps "UCI HAR Dataset.zip" inside an outer zip
    for root, _, files in os.walk(extract_dir):
        for fn in files:
            if fn.lower().endswith(".zip"):
                inner = os.path.join(root, fn)
                inner_sha = sha256_file(inner)
                with zipfile.ZipFile(inner, "r") as zf2:
                    zf2.extractall(extract_dir)
                extracted_zips.append({
                    "path": os.path.relpath(inner, DATA_DIR),
                    "size_bytes": os.path.getsize(inner),
                    "sha256": inner_sha,
                })
    return extracted_zips


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    attempts = []
    success_meta = None
    for url in URLS:
        try:
            print(f"[download] trying {url} ...", flush=True)
            meta = download_file(url, ZIP_PATH)
            success_meta = meta
            attempts.append({"url": url, "status": "ok", "meta": meta})
            break
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            print(f"[download] failed {url}: {err}", flush=True)
            attempts.append({"url": url, "status": "error", "error": err})

    if success_meta is None:
        with open(RECORD_PATH, "w", encoding="utf-8") as f:
            json.dump({"success": False, "attempts": attempts}, f, indent=2)
        sys.exit(1)

    outer_sha = sha256_file(ZIP_PATH)
    print(f"[download] saved {ZIP_PATH} ({os.path.getsize(ZIP_PATH)} bytes) sha256={outer_sha}", flush=True)
    inner_zips = extract_recursive(ZIP_PATH, EXTRACT_DIR)

    # Locate Inertial Signals directory
    dataset_root = None
    for root, dirs, _ in os.walk(EXTRACT_DIR):
        if "train" in dirs and "test" in dirs:
            if os.path.isdir(os.path.join(root, "train", "Inertial Signals")):
                dataset_root = root
                break

    record = {
        "success": dataset_root is not None,
        "dataset_name": "UCI Human Activity Recognition Using Smartphones (Inertial Signals)",
        "citation": "Anguita et al., A Public Domain Dataset for Human Activity Recognition Using Smartphones, ESANN 2013",
        "outer_zip_path": os.path.relpath(ZIP_PATH, DATA_DIR),
        "outer_zip_size_bytes": os.path.getsize(ZIP_PATH),
        "outer_zip_sha256": outer_sha,
        "inner_zips": inner_zips,
        "dataset_root": os.path.relpath(dataset_root, DATA_DIR) if dataset_root else None,
        "download_meta": success_meta,
        "attempts": attempts,
    }
    with open(RECORD_PATH, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(f"[download] dataset_root={dataset_root}", flush=True)
    if dataset_root is None:
        sys.exit(2)


if __name__ == "__main__":
    main()

"""
Fetch official dblalock/sprintz source from GitHub with full provenance (commit SHA,
archive SHA-256, license metadata) into real/r14/third_party/.
"""

import hashlib
import json
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

R14_DIR = Path(__file__).resolve().parents[1]
TP_DIR = R14_DIR / "third_party"
TP_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "VLDB2-R14-Sprintz-Audit/1.0",
    "Accept": "application/vnd.github+json",
}


def fetch_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main():
    t0 = time.time()
    repo_meta = json.loads(fetch_bytes("https://api.github.com/repos/dblalock/sprintz").decode("utf-8"))
    default_branch = repo_meta["default_branch"]
    commit_meta = json.loads(
        fetch_bytes(f"https://api.github.com/repos/dblalock/sprintz/commits/{default_branch}").decode("utf-8")
    )
    sha = commit_meta["sha"]
    commit_date = commit_meta["commit"]["committer"]["date"]
    commit_msg = commit_meta["commit"]["message"]

    zip_url = f"https://github.com/dblalock/sprintz/archive/{sha}.zip"
    zip_path = TP_DIR / f"sprintz-{sha}.zip"
    print(f"[INFO] Repo: {repo_meta['html_url']}, branch={default_branch}, sha={sha}", flush=True)
    print(f"[INFO] Downloading {zip_url} ...", flush=True)
    zbytes = fetch_bytes(zip_url, timeout=120)
    zip_path.write_bytes(zbytes)
    zip_sha256 = hashlib.sha256(zbytes).hexdigest()
    print(f"[INFO] Saved {zip_path} ({len(zbytes)} B, sha256={zip_sha256})", flush=True)

    extract_root = TP_DIR / "sprintz_orig"
    work_root = TP_DIR / "sprintz"
    for d in (extract_root, work_root):
        if d.exists():
            shutil.rmtree(d)

    tmp_dir = TP_DIR / "_tmp_extract"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_dir)

    subdirs = [p for p in tmp_dir.iterdir() if p.is_dir()]
    assert len(subdirs) == 1, f"Expected 1 top dir in archive, found {subdirs}"
    shutil.copytree(subdirs[0], extract_root)
    shutil.copytree(subdirs[0], work_root)
    shutil.rmtree(tmp_dir)

    license_files = [str(p.relative_to(extract_root)) for p in extract_root.rglob("*") if "licen" in p.name.lower()]
    manifest = {
        "repo_url": repo_meta["html_url"],
        "api_url": repo_meta["url"],
        "default_branch": default_branch,
        "commit_sha": sha,
        "commit_date": commit_date,
        "commit_message": commit_msg,
        "repo_license_api": repo_meta.get("license"),
        "license_files_in_repo": license_files,
        "archive_url": zip_url,
        "archive_path": str(zip_path),
        "archive_size_bytes": len(zbytes),
        "archive_sha256": zip_sha256,
        "orig_dir": str(extract_root),
        "work_dir": str(work_root),
        "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    mpath = TP_DIR / "sprintz_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote manifest {mpath} ({manifest['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

"""
Portable offline clean regeneration & verification driver for VLDB2 R01, R02, R03, and R07.

Design invariants:
  - Relative-path first: resolves source root, manifest, checksums, and run output parent
    relative to __file__ (works both inside real/r27/ of the repository AND at the root of an
    unpacked reproducibility checkpoint bundle).
  - Non-destructive: NEVER modifies existing directories or deletes existing files. Every fresh
    invocation creates a brand-new run directory (r27-run-<YYYYMMDD-HHMMSS>-<rand>/).
  - Zero cached result inputs: copies ONLY verified raw inputs, frozen settings, and required
    source scripts listed in early_rounds_manifest.json into the brand-new run tree, then asserts
    zero pre-generated .npz / data_manifest.json / mitdb_manifest.json / results/ artifacts.
  - Resumable: persists r27_stage_state.json after every stage so long runs (e.g., R02 Task 1)
    can be resumed in place via --resume-dir <existing_run_dir> without touching prior outputs.
  - Hard offline protection + single-threaded CPU: injects socket/urllib/http.client blockers and
    single-thread env vars into every child Python process and runs a negative self-test first.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import secrets
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

GROUP_PRESETS = {
    "priority": ["ecg_r02_r07", "har_r01_data", "r02_r03_perm", "r01_core_eval"],
    "ecg": ["ecg_r02_r07"],
    "perm": ["ecg_r02_r07", "har_r01_data", "r02_r03_perm"],
    "all": ["ecg_r02_r07", "har_r01_data", "r02_r03_perm", "r01_core_eval", "r02_task1_low18"],
}

OFFLINE_BOOTSTRAP = r"""
import http.client
import os
import runpy
import socket
import sys
import urllib.request

def _blocked(api_name):
    def _deny(*args, **kwargs):
        raise RuntimeError(f"OFFLINE_GUARD: blocked network call via {api_name}")
    return _deny

socket.socket.connect = _blocked("socket.socket.connect")
socket.socket.connect_ex = _blocked("socket.socket.connect_ex")
socket.create_connection = _blocked("socket.create_connection")
socket.getaddrinfo = _blocked("socket.getaddrinfo")
urllib.request.urlopen = _blocked("urllib.request.urlopen")
urllib.request.OpenerDirector.open = _blocked("urllib.request.OpenerDirector.open")
http.client.HTTPConnection.connect = _blocked("http.client.HTTPConnection.connect")
http.client.HTTPSConnection.connect = _blocked("http.client.HTTPSConnection.connect")

target = sys.argv[1]
if target == "__SELFTEST__":
    mode = sys.argv[2] if len(sys.argv) > 2 else "urllib"
    if mode == "urllib":
        urllib.request.urlopen("https://physionet.org/files/mitdb/1.0.0/RECORDS", timeout=1)
    elif mode == "socket":
        socket.create_connection(("127.0.0.1", 80), timeout=1)
    elif mode == "dns":
        socket.getaddrinfo("archive.ics.uci.edu", 443)
    raise SystemExit(0)

if target == "__BUILD_MITDB_MANIFEST__":
    import hashlib, json
    from pathlib import Path
    root = Path(sys.argv[2]).resolve()
    proto = json.loads(sys.argv[3])
    scripts_dir = root / "real/r02/scripts"
    data_dir = root / "real/r02/data/mitdb"
    sys.path.insert(0, str(scripts_dir))
    from task3_download_mitbih import verify_wfdb_record

    def sha256_p(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    sha_map = {}
    for line in (data_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            sha_map[parts[1]] = parts[0]

    records_list = [ln.strip() for ln in (data_dir / "RECORDS").read_text(encoding="utf-8").splitlines() if ln.strip()]
    base_url = proto["base_url"]

    def build_rec_list(rec_ids, split_name):
        out = []
        for rec in rec_ids:
            assert rec in records_list, f"Record {rec} not listed in RECORDS"
            files_obj = {}
            for ext in (".hea", ".dat"):
                fname = rec + ext
                fpath = data_dir / fname
                assert fpath.is_file(), f"Missing raw WFDB file: {fname}"
                digest = sha256_p(fpath)
                assert fname in sha_map and digest == sha_map[fname], f"Official SHA-256 mismatch for {fname}"
                files_obj[fname] = {
                    "url": base_url + fname,
                    "bytes": fpath.stat().st_size,
                    "sha256": digest,
                    "official_sha256_match": True,
                }
            hdr, sig = verify_wfdb_record(str(data_dir / f"{rec}.hea"), str(data_dir / f"{rec}.dat"))
            out.append({
                "record": rec,
                "split": split_name,
                "files": files_obj,
                "n_sig": int(hdr["n_sig"]),
                "fs": float(hdr["fs"]),
                "n_samples": int(hdr["n_samples"]),
                "channels": [ch["desc"] for ch in hdr["channels"]],
                "adc_res": [int(ch["adc_res"]) for ch in hdr["channels"]],
                "min_val": int(sig.min()),
                "max_val": int(sig.max()),
                "wfdb_checksum_verified": True,
            })
        return out

    manifest = {
        "dataset": proto["dataset"],
        "base_url": proto["base_url"],
        "content_url": proto["content_url"],
        "license": proto["license"],
        "license_url": proto["license_url"],
        "native_format": proto["native_format"],
        "reconstructed_offline_from_raw_wfdb": True,
        "meta_files": {
            "SHA256SUMS.txt": {
                "url": base_url + "SHA256SUMS.txt",
                "bytes": (data_dir / "SHA256SUMS.txt").stat().st_size,
                "sha256": sha256_p(data_dir / "SHA256SUMS.txt"),
            },
            "RECORDS": {
                "url": base_url + "RECORDS",
                "bytes": (data_dir / "RECORDS").stat().st_size,
                "sha256": sha256_p(data_dir / "RECORDS"),
            },
        },
        "dev_records": build_rec_list(proto["dev_records"], "dev"),
        "test_records": build_rec_list(proto["test_records"], "test"),
        "failed_records": [],
    }
    out_path = data_dir / "mitdb_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Reconstructed mitdb_manifest.json offline: dev={proto['dev_records']} test={proto['test_records']} "
        f"(12 files SHA-256 verified + 6 WFDB 16-bit checksums PASSED)",
        flush=True,
    )
    raise SystemExit(0)

script_path = os.path.abspath(target)
sys.argv = [script_path] + sys.argv[2:]
script_dir = os.path.dirname(script_path)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)
runpy.run_path(script_path, run_name="__main__")
"""

FORBIDDEN_PREEXISTING_PATHS = [
    "real/data/uci_har_extracted",
    "real/data/uci_har_dedup_segments.npz",
    "real/data/data_manifest.json",
    "real/r02/data/mitdb/mitdb_manifest.json",
    "real/results",
    "real/r02/results",
    "real/r03/results",
    "real/r07/results",
    "audit/ecg.csv",
    "audit/ecg_control.csv",
]

TIMING_KEYS_TO_STRIP = {
    "elapsed_sec",
    "encode_time_sec",
    "decode_time_sec",
    "cpu_benchmarks",
    "single_column_readback_bench",
    "cpu_bench_test_heldout",
    "timing_s",
    "encode_sec_median",
    "decode_sec_median",
    "encode_mb_s_median",
    "decode_mb_s_median",
    "encode_runs",
    "decode_runs",
    "timing",
    "eval_sec",
    "enc_speedup_A_over_B_x",
    "dec_speedup_A_over_B_x",
    "stage1_wall_sec",
    "stage2_wall_sec",
    "stage3_wall_sec",
}

TIMING_CSV_COLS = {
    "enc_med_ms",
    "enc_mean_ms",
    "enc_vs_base_x",
    "enc_mb_s",
    "dec_med_ms",
    "dec_mean_ms",
    "dec_vs_base_x",
    "dec_mb_s",
    "enc_med_ns",
    "dec_med_ns",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_posix(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return os.path.relpath(path.resolve(), base.resolve()).replace("\\", "/")


def resolve_manifest(manifest_arg: str | None) -> Path:
    if manifest_arg:
        return Path(manifest_arg).resolve()
    here = Path(__file__).resolve().parent
    cand = here / "early_rounds_manifest.json"
    if cand.is_file():
        return cand
    raise SystemExit(f"Cannot locate early_rounds_manifest.json next to {__file__}; pass --manifest.")


def resolve_source_root(source_arg: str | None) -> Path:
    if source_arg:
        return Path(source_arg).resolve()
    here = Path(__file__).resolve().parent
    for cand in (here, here.parent, here.parents[1] if len(here.parents) > 1 else here):
        if (cand / "real/data/uci_har_download.zip").is_file() and (cand / "real/r02/data/mitdb/100.dat").is_file():
            return cand
    raise SystemExit("Cannot auto-locate repository or checkpoint root; pass --source-root <DIR>.")


def resolve_default_checksums(source_root: Path, explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit).resolve()
    for cand in (
        source_root / "checksums.json",
        source_root / "reproducibility/verify-070036/checksums.json",
    ):
        if cand.is_file():
            return cand
    return None


def resolve_default_expected_dir(source_root: Path, explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit).resolve()
    for cand in (
        source_root / "expected",
        source_root / "reproducibility/verify-070036/expected",
    ):
        if cand.is_dir():
            return cand
    return None


def offline_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
        "OFFLINE_MODE": "1",
        "NO_PROXY": "*",
        "HTTP_PROXY": "http://0.0.0.0:1",
        "HTTPS_PROXY": "http://0.0.0.0:1",
    })
    return env


def run_offline_python(
    cwd: Path,
    target: str,
    extra_args: list[str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-X", "utf8", "-c", OFFLINE_BOOTSTRAP, target]
    if extra_args:
        cmd.extend(extra_args)
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=offline_env(),
        text=True,
        capture_output=True,
        check=check,
    )


def run_offline_guard_selftest(cwd: Path) -> dict[str, Any]:
    checks = {}
    for mode in ("urllib", "socket", "dns"):
        proc = run_offline_python(cwd, "__SELFTEST__", [mode], check=False)
        blocked = (proc.returncode != 0) and ("OFFLINE_GUARD:" in proc.stderr)
        checks[mode] = {
            "blocked": blocked,
            "returncode": proc.returncode,
            "stderr_tail": proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "",
        }
        if not blocked:
            raise RuntimeError(f"Offline guard self-test FAILED for {mode}: rc={proc.returncode} err={proc.stderr}")
    return checks


def iter_staged_inputs(manifest: dict[str, Any]):
    for grp in ("raw_inputs", "frozen_settings", "source_files_already_in_checkpoint"):
        for entry in manifest[grp]:
            yield grp, entry
    for grp in ("r03_scripts", "r07_scripts"):
        for entry in manifest["extra_relative_paths_to_package"][grp]:
            yield f"extra:{grp}", entry


def create_fresh_run_tree(source_root: Path, out_parent: Path, manifest: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    out_parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    token = secrets.token_hex(3)
    run_dir = out_parent / f"r27-run-{ts}-{token}"
    if run_dir.exists():
        raise RuntimeError(f"Refusing to overwrite existing directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)

    staged = []
    for grp, entry in iter_staged_inputs(manifest):
        rel = entry["path"]
        src = (source_root / rel).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Required input missing in source_root ({source_root}): {rel}")
        dst = (run_dir / rel).resolve()
        if run_dir.resolve() not in dst.parents:
            raise ValueError(f"Unsafe relative path in manifest: {rel}")
        data = src.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest.lower() != entry["sha256"].lower():
            raise ValueError(f"Input SHA-256 mismatch for {rel}: got {digest}, expected {entry['sha256']}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        staged.append({"group": grp, "path": rel, "size_bytes": len(data), "sha256": digest})

    # Assert zero cached/pre-generated artifacts exist in the newly staged clean tree
    stale = []
    for rel in FORBIDDEN_PREEXISTING_PATHS:
        p = run_dir / rel
        if p.exists():
            stale.append(rel)
    if stale:
        raise RuntimeError(f"Fresh tree violated clean-input invariant; unexpected paths present: {stale}")

    return run_dir, {
        "staged_file_count": len(staged),
        "staged_total_bytes": sum(x["size_bytes"] for x in staged),
        "clean_tree_verified_zero_cached_results": True,
        "staged_files": staged,
    }


def extract_uci_har_offline(run_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    data_dir = run_dir / "real/data"
    zip_path = data_dir / "uci_har_download.zip"
    rec_path = data_dir / "download_record.json"
    expected_outer = next(x["sha256"] for x in manifest["raw_inputs"] if x["path"] == "real/data/uci_har_download.zip")
    actual_outer = sha256_file(zip_path)
    if actual_outer != expected_outer:
        raise ValueError(f"uci_har_download.zip SHA-256 mismatch: {actual_outer} != {expected_outer}")

    dl_rec = json.loads(rec_path.read_text(encoding="utf-8"))
    expected_inner = dl_rec["inner_zips"][0]["sha256"]
    with zipfile.ZipFile(zip_path, "r") as zf:
        inner_raw = zf.read("UCI HAR Dataset.zip")
    actual_inner = hashlib.sha256(inner_raw).hexdigest()
    if actual_inner != expected_inner:
        raise ValueError(f"Inner UCI HAR Dataset.zip SHA-256 mismatch: {actual_inner} != {expected_inner}")

    extract_root = data_dir / "uci_har_extracted"
    extract_root.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(io.BytesIO(inner_raw), "r") as iz:
        for name in iz.namelist():
            norm = Path(name)
            if norm.is_absolute() or ".." in norm.parts:
                raise ValueError(f"Unsafe zip member: {name}")
            if name.startswith("UCI HAR Dataset/") and name.endswith(".txt"):
                iz.extract(name, extract_root)
                extracted += 1
    return {
        "outer_zip_sha256": actual_outer,
        "inner_zip_sha256": actual_inner,
        "extracted_txt_files": extracted,
    }


def strip_timing_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: strip_timing_json(v) for k, v in obj.items() if k not in TIMING_KEYS_TO_STRIP}
    if isinstance(obj, list):
        return [strip_timing_json(v) for v in obj]
    return obj


def compare_csv_excluding_timing(gen_path: Path, ref_path: Path) -> dict[str, Any]:
    with gen_path.open("r", encoding="utf-8", newline="") as f:
        gen_rows = list(csv.DictReader(f))
        gen_cols = list(gen_rows[0].keys()) if gen_rows else []
    with ref_path.open("r", encoding="utf-8", newline="") as f:
        ref_rows = list(csv.DictReader(f))
        ref_cols = list(ref_rows[0].keys()) if ref_rows else []
    stable_cols = [c for c in ref_cols if c not in TIMING_CSV_COLS]
    mismatches = []
    if gen_cols != ref_cols:
        mismatches.append({"kind": "header_mismatch", "gen_cols": gen_cols, "ref_cols": ref_cols})
    elif len(gen_rows) != len(ref_rows):
        mismatches.append({"kind": "row_count_mismatch", "gen": len(gen_rows), "ref": len(ref_rows)})
    else:
        for idx, (gr, rr) in enumerate(zip(gen_rows, ref_rows)):
            for c in stable_cols:
                if gr.get(c) != rr.get(c):
                    mismatches.append({"row": idx, "col": c, "gen": gr.get(c), "ref": rr.get(c)})
                    if len(mismatches) >= 25:
                        break
            if len(mismatches) >= 25:
                break
    return {
        "row_count_gen": len(gen_rows),
        "row_count_ref": len(ref_rows),
        "stable_cols_checked": len(stable_cols),
        "timing_cols_excluded": [c for c in ref_cols if c in TIMING_CSV_COLS],
        "stable_exact_match": len(mismatches) == 0,
        "mismatch_count_capped": len(mismatches),
        "sample_mismatches": mismatches[:10],
    }


def compare_json_excluding_timing(gen_path: Path, ref_path: Path) -> dict[str, Any]:
    gen_obj = strip_timing_json(json.loads(gen_path.read_text(encoding="utf-8")))
    ref_obj = strip_timing_json(json.loads(ref_path.read_text(encoding="utf-8")))
    exact = gen_obj == ref_obj
    diff_keys = []
    if not exact and isinstance(gen_obj, dict) and isinstance(ref_obj, dict):
        for k in sorted(set(gen_obj) | set(ref_obj)):
            if gen_obj.get(k) != ref_obj.get(k):
                diff_keys.append(k)
    return {
        "stable_exact_match": exact,
        "diff_top_keys": diff_keys,
    }


def verify_run_outputs(
    run_dir: Path,
    manifest: dict[str, Any],
    checksums_path: Path | None,
    expected_dir: Path | None,
    ref_root: Path | None,
) -> dict[str, Any]:
    ck = json.loads(checksums_path.read_text(encoding="utf-8")) if (checksums_path and checksums_path.is_file()) else {}
    gen_spec = manifest["generated_results"]

    det_rows = []
    det_present = 0
    det_matched = 0
    det_mismatched = 0
    for rel in gen_spec["deterministic_exact_sha256_checkpoint"]:
        p = run_dir / rel
        expected = ck.get(rel)
        if not p.is_file():
            det_rows.append({"path": rel, "status": "NOT_YET_GENERATED", "expected_sha256": expected, "actual_sha256": None})
            continue
        det_present += 1
        actual = sha256_file(p)
        ok = (expected is not None and actual == expected)
        if ok:
            det_matched += 1
        else:
            det_mismatched += 1
        det_rows.append({
            "path": rel,
            "status": "EXACT_MATCH" if ok else "SHA256_MISMATCH",
            "size_bytes": p.stat().st_size,
            "expected_sha256": expected,
            "actual_sha256": actual,
        })

    timing_rows = []
    for rel in gen_spec["timing_bearing_stable_metrics_checkpoint"]:
        p = run_dir / rel
        expected = ck.get(rel)
        if not p.is_file():
            timing_rows.append({"path": rel, "status": "NOT_YET_GENERATED"})
            continue
        actual = sha256_file(p)
        entry: dict[str, Any] = {
            "path": rel,
            "status": "GENERATED",
            "size_bytes": p.stat().st_size,
            "actual_sha256": actual,
            "expected_sha256": expected,
            "raw_sha256_match": (expected is not None and actual == expected),
        }
        if ref_root is not None and (ref_root / rel).is_file():
            if rel.endswith(".csv"):
                entry["stable_check"] = compare_csv_excluding_timing(p, ref_root / rel)
            elif rel.endswith(".json"):
                entry["stable_check"] = compare_json_excluding_timing(p, ref_root / rel)
        timing_rows.append(entry)

    audit_csv_rows = []
    for item in gen_spec["audit_expected_csvs"]:
        gen_p = run_dir / item["generated"]
        if not gen_p.is_file():
            audit_csv_rows.append({"generated": item["generated"], "status": "NOT_YET_GENERATED"})
            continue
        actual = sha256_file(gen_p)
        exp_rel = item["expected"]
        exp_sha = ck.get(exp_rel)
        norm_match = None
        if expected_dir is not None and (expected_dir / Path(exp_rel).name).is_file():
            exp_p = expected_dir / Path(exp_rel).name
            norm_match = (
                gen_p.read_bytes().replace(b"\r\n", b"\n") == exp_p.read_bytes().replace(b"\r\n", b"\n")
            )
        audit_csv_rows.append({
            "generated": item["generated"],
            "expected": exp_rel,
            "actual_sha256": actual,
            "expected_sha256": exp_sha,
            "raw_sha256_match": (exp_sha is not None and actual == exp_sha),
            "lf_normalized_exact_match": norm_match,
        })

    return {
        "deterministic_present": det_present,
        "deterministic_total_in_manifest": len(gen_spec["deterministic_exact_sha256_checkpoint"]),
        "deterministic_exact_match": det_matched,
        "deterministic_mismatch": det_mismatched,
        "deterministic_all_present_matched": (det_mismatched == 0 and det_present > 0),
        "deterministic_details": det_rows,
        "timing_bearing_details": timing_rows,
        "audit_expected_csv_details": audit_csv_rows,
    }


def collect_environment_info() -> dict[str, Any]:
    import llvmlite
    import numba
    import numpy
    import scipy

    return {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python_version": sys.version,
        "assertions_enabled": __debug__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "single_thread_env": {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMBA_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
        },
        "packages": {
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "numba": numba.__version__,
            "llvmlite": llvmlite.__version__,
        },
    }


def parse_groups(groups_arg: str) -> list[str]:
    if groups_arg in GROUP_PRESETS:
        return GROUP_PRESETS[groups_arg]
    out = [g.strip() for g in groups_arg.split(",") if g.strip()]
    valid = {"ecg_r02_r07", "har_r01_data", "r02_r03_perm", "r01_core_eval", "r02_task1_low18"}
    bad = [g for g in out if g not in valid]
    if bad:
        raise SystemExit(f"Unknown stage group(s): {bad}. Valid: {sorted(valid)} or presets {sorted(GROUP_PRESETS)}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Portable offline non-destructive clean regeneration driver for VLDB2 R01/R02/R03/R07."
    )
    parser.add_argument("--manifest", type=str, default=None, help="Path to early_rounds_manifest.json (defaults to __file__ dir).")
    parser.add_argument("--source-root", type=str, default=None, help="Read-only source root containing raw inputs & scripts.")
    parser.add_argument("--out-parent", type=str, default=None, help="Parent directory where a new r27-run-* directory will be created.")
    parser.add_argument("--resume-dir", type=str, default=None, help="Existing run directory to resume remaining stages (never deletes files).")
    parser.add_argument(
        "--groups",
        type=str,
        default="priority",
        help="Stage group preset (priority|ecg|perm|all) or comma-separated list of groups.",
    )
    parser.add_argument("--checksums", type=str, default=None, help="Reference checksums.json path (auto-detected if omitted).")
    parser.add_argument("--expected-dir", type=str, default=None, help="Reference expected/ directory for ecg.csv & ecg_control.csv.")
    parser.add_argument("--ref-root", type=str, default=None, help="Optional read-only reference root for stable-metric diff of timing-bearing outputs.")
    parser.add_argument("--report-json", type=str, default=None, help="Optional additional output path for run summary JSON.")
    parser.add_argument("--self-test-offline", action="store_true", help="Run offline guard negative self-test only and exit.")
    args = parser.parse_args()

    if sys.version_info[:2] != (3, 14) or not __debug__:
        raise SystemExit("Use CPython 3.14 with assertions enabled (do not pass -O).")

    manifest_path = resolve_manifest(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_root = resolve_source_root(args.source_root)
    here = Path(__file__).resolve().parent
    out_parent = Path(args.out_parent).resolve() if args.out_parent else (here / "runs")
    selected_groups = parse_groups(args.groups)

    # Always run offline guard self-test first
    guard_selftest = run_offline_guard_selftest(here)
    print(f"[R27-DRIVER] Offline guard self-test PASSED: {list(guard_selftest.keys())} hard-blocked.", flush=True)
    if args.self_test_offline:
        print(json.dumps(guard_selftest, indent=2))
        return

    if args.resume_dir:
        run_dir = Path(args.resume_dir).resolve()
        state_path = run_dir / "r27_stage_state.json"
        if not run_dir.is_dir() or not state_path.is_file():
            raise SystemExit(f"Cannot resume: missing run directory or r27_stage_state.json at {run_dir}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        completed_ids = {s["stage"] for s in state.get("completed_stages", [])}
        staging_info = state.get("staging", {})
        print(f"[R27-DRIVER] Resuming existing run directory: {rel_posix(run_dir, source_root)} ({len(completed_ids)} stages already DONE)", flush=True)
    else:
        run_dir, staging_info = create_fresh_run_tree(source_root, out_parent, manifest)
        state_path = run_dir / "r27_stage_state.json"
        completed_ids = set()
        state = {
            "run_dir_rel": rel_posix(run_dir, source_root),
            "manifest_rel": rel_posix(manifest_path, source_root),
            "created_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "staging": {k: v for k, v in staging_info.items() if k != "staged_files"},
            "completed_stages": [],
        }
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(
            f"[R27-DRIVER] Created brand-new clean run tree: {rel_posix(run_dir, source_root)} "
            f"(staged {staging_info['staged_file_count']} verified files, 0 cached results)",
            flush=True,
        )

    # Ensure empty output dirs needed by R01 scripts exist inside run_dir (never touches existing files)
    (run_dir / "real/results").mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    env_info = collect_environment_info()
    stage_logs: list[dict[str, Any]] = []

    for st in manifest["pipeline_stages"]:
        sid = st["id"]
        grp = st["group"]
        if grp not in selected_groups:
            stage_logs.append({"stage": sid, "group": grp, "status": "SKIPPED_GROUP"})
            continue
        if sid in completed_ids:
            stage_logs.append({"stage": sid, "group": grp, "status": "SKIPPED_ALREADY_COMPLETED"})
            print(f"[STAGE SKIP]  {sid} (already completed in resumed run)", flush=True)
            continue

        t0 = time.perf_counter()
        print(f"[STAGE START] {sid} [{grp}]", flush=True)

        if st["kind"] == "builtin":
            if sid == "r02_build_mitdb_manifest_offline":
                proto_json = json.dumps(manifest["frozen_protocol"]["mitbih_ecg"])
                proc = run_offline_python(run_dir, "__BUILD_MITDB_MANIFEST__", [str(run_dir), proto_json], check=False)
                dt = round(time.perf_counter() - t0, 3)
                if proc.returncode != 0:
                    print(proc.stderr[-3000:], flush=True)
                    raise SystemExit(f"Stage {sid} failed (rc={proc.returncode})")
                entry = {
                    "stage": sid,
                    "group": grp,
                    "status": "OK",
                    "elapsed_s": dt,
                    "stdout_tail": [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-3:],
                }
            elif sid == "r01_extract_uci_har_offline":
                info = extract_uci_har_offline(run_dir, manifest)
                dt = round(time.perf_counter() - t0, 3)
                entry = {"stage": sid, "group": grp, "status": "OK", "elapsed_s": dt, "detail": info}
            else:
                raise ValueError(f"Unknown builtin stage: {sid}")
        else:
            script_rel = st["script"]
            script_abs = run_dir / script_rel
            if not script_abs.is_file():
                raise FileNotFoundError(f"Missing staged script in run tree: {script_rel}")
            proc = run_offline_python(run_dir, str(script_abs), check=False)
            dt = round(time.perf_counter() - t0, 3)
            if proc.returncode != 0:
                print(f"[STAGE FAIL]  {sid} (rc={proc.returncode}, {dt:.2f}s)", flush=True)
                print("--- STDOUT ---\n" + proc.stdout[-4000:], flush=True)
                print("--- STDERR ---\n" + proc.stderr[-4000:], flush=True)
                raise SystemExit(f"Stage {sid} failed with exit code {proc.returncode}")
            tail = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-4:]
            entry = {
                "stage": sid,
                "group": grp,
                "script": script_rel,
                "status": "OK",
                "returncode": 0,
                "elapsed_s": dt,
                "stdout_tail": tail,
            }

        stage_logs.append(entry)
        state["completed_stages"].append(entry)
        completed_ids.add(sid)
        state["last_updated_local"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
        state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[STAGE OK]    {sid} in {dt:.2f}s", flush=True)

    ck_path = resolve_default_checksums(source_root, args.checksums)
    exp_dir = resolve_default_expected_dir(source_root, args.expected_dir)
    ref_root = Path(args.ref_root).resolve() if args.ref_root else source_root
    verification = verify_run_outputs(run_dir, manifest, ck_path, exp_dir, ref_root)

    print(
        f"[VERIFY] Deterministic checkpoint SHA-256: "
        f"{verification['deterministic_exact_match']}/{verification['deterministic_present']} EXACT MATCH "
        f"(mismatch={verification['deterministic_mismatch']}, total_in_manifest={verification['deterministic_total_in_manifest']})",
        flush=True,
    )
    if verification["deterministic_mismatch"] > 0:
        bad = [r for r in verification["deterministic_details"] if r["status"] == "SHA256_MISMATCH"]
        print(f"[VERIFY WARN] Deterministic SHA-256 mismatches detected: {bad}", flush=True)

    total_s = round(time.perf_counter() - t_all, 3)
    remaining_groups = sorted({
        st["group"] for st in manifest["pipeline_stages"] if st["id"] not in completed_ids
    })
    resume_cmd = None
    if remaining_groups:
        resume_cmd = (
            f"python -X utf8 {rel_posix(Path(__file__), source_root)} "
            f"--resume-dir {rel_posix(run_dir, source_root)} --groups {','.join(remaining_groups)}"
        )

    report = {
        "run_dir_rel": rel_posix(run_dir, source_root),
        "manifest_rel": rel_posix(manifest_path, source_root),
        "checksums_rel": rel_posix(ck_path, source_root) if ck_path else None,
        "selected_groups": selected_groups,
        "remaining_groups": remaining_groups,
        "resume_command_rel": resume_cmd,
        "environment": env_info,
        "offline_guard_selftest": guard_selftest,
        "staging": {k: v for k, v in staging_info.items() if k != "staged_files"},
        "stages_this_invocation": stage_logs,
        "all_completed_stages": state["completed_stages"],
        "verification": verification,
        "elapsed_this_invocation_s": total_s,
    }

    run_report_path = run_dir / "r27_run_report.json"
    run_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.report_json:
        rp = Path(args.report_json).resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[R27-DRIVER] Saved report JSON to {rel_posix(rp, source_root)}", flush=True)

    print(
        f"[R27-DRIVER] Invocation finished in {total_s:.2f}s | run_dir={rel_posix(run_dir, source_root)} "
        f"| remaining_groups={remaining_groups}",
        flush=True,
    )


if __name__ == "__main__":
    main()

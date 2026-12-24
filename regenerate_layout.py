"""
Portable offline clean regeneration & verification driver for VLDB2 R08 -> R09 -> R10 -> R11.

Designed for drop-in integration into the reproducibility artifact bundle (offline-checkpoint.zip)
OR standalone execution against an isolated tree (e.g., real/r24/sandbox).

Root resolution:
  - Explicit:  --root <PATH>
  - Automatic: directory containing this script (__file__), or <script_dir>/sandbox if
               real/r08/data/uci_287_raw.zip resides under sandbox/.

Offline protection:
  - Never executes stage1_download.py or task3_download_mitbih.py as __main__.
  - Extracts real/r08/data/uci_287_raw.zip locally after asserting the frozen SHA-256 digest.
  - Injects a hard socket/urllib/http.client network blocker into EVERY child Python process
    via an inline bootstrap before runpy.run_path(), plus non-routable proxy env vars.
  - Runs an explicit negative self-test confirming network attempts raise RuntimeError("OFFLINE_GUARD...").
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

UCI287_ZIP_REL = "real/r08/data/uci_287_raw.zip"
UCI287_ZIP_SHA256 = "0a056f0032e2e06e7af2309998af21bd3bdeee43bb3c0eff877f54e944198eed"
R08_SPEC_REL = "coordination/R08.md"
R08_SPEC_SHA256 = "5a5d247e8f0e9426b65c76923db4e03ad2cd675792d1f84a05ce6d13906a0138"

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
        urllib.request.urlopen("https://archive.ics.uci.edu/dataset/287/", timeout=1)
    elif mode == "socket":
        socket.create_connection(("127.0.0.1", 80), timeout=1)
    elif mode == "dns":
        socket.getaddrinfo("archive.ics.uci.edu", 443)
    raise SystemExit(0)

script_path = os.path.abspath(target)
sys.argv = [script_path] + sys.argv[2:]
script_dir = os.path.dirname(script_path)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)
runpy.run_path(script_path, run_name="__main__")
"""

DEFAULT_STAGES = [
    ("r08_extract_offline", None, False),
    ("r08_stage1_audit", "real/r08/scripts/stage1_audit_data.py", False),
    ("r08_stage2_compat", "real/r08/scripts/stage2_test_3col_compat.py", False),
    ("r08_stage3_eval", "real/r08/scripts/stage3_eval_all.py", False),
    ("r08_stage3_cpu_bench", "real/r08/scripts/stage3_cpu_bench.py", True),
    ("r08_stage4_stats", "real/r08/scripts/stage4_analyze_stats.py", False),
    ("audit_r08_raw", "audit/r08_raw.py", False),
    ("r09_stage1_parquet_audit", "real/r09/scripts/stage1_uci287_parquet_audit.py", False),
    ("audit_parquet_reads", "audit/parquet_reads.py", False),
    ("r09_stage2_parquet_bench", "real/r09/scripts/stage2_uci287_parquet_bench.py", True),
    ("r10_stage1_build", "real/r10/scripts/stage1_build_and_audit.py", False),
    ("r10_stage2_trace", "real/r10/scripts/stage2_verify_and_trace.py", False),
    ("audit_layout_pages", "audit/layout_pages.py", False),
    ("audit_stripes", "audit/stripes.py", False),
    ("r10_stage3_timing", "real/r10/scripts/stage3_benchmark_timing.py", True),
    ("r10_stage4_crossover", "real/r10/scripts/stage4_analyze_crossover.py", True),
    ("r11_stage1_repack", "real/r11/scripts/stage1_repack_and_hash_audit.py", False),
    ("r11_stage2_trace_pages", "real/r11/scripts/stage2_verify_trace_and_pages.py", False),
    ("audit_placement", "audit/placement.py", False),
    ("r11_stage3_timing", "real/r11/scripts/stage3_benchmark_timing.py", True),
    ("r11_stage4_analysis", "real/r11/scripts/stage4_analyze_results.py", True),
]

CLEAN_TARGET_DIRS = [
    "real/r08/data/extracted",
    "real/r08/results",
    "real/r08/logs",
    "real/r09/results",
    "real/r09/logs",
    "real/r10/files",
    "real/r10/results",
    "real/r10/logs",
    "real/r11/files",
    "real/r11/results",
    "real/r11/logs",
]

CLEAN_TARGET_FILES = [
    "real/r08/data/data_audit.json",
    "audit/r08_raw.json",
    "audit/parquet_reads.csv",
    "audit/layout_pages.csv",
    "audit/stripes.csv",
    "audit/placement.csv",
]

DETERMINISTIC_CHECKPOINT_FILES = [
    "real/r08/results/per_block_metrics.csv",
    "real/r09/results/uci287_per_subject_bytes.csv",
    "real/r10/results/per_block_bytes.csv",
    "real/r10/results/trace_summary.csv",
    "real/r11/results/repack_per_subject.csv",
    "real/r11/results/slice_hash_per_block.csv",
    "real/r11/results/trace_per_subject.csv",
    "real/r11/results/trace_per_block.csv",
]

TIMING_BEARING_CHECKPOINT_FILES = [
    "real/r08/results/summary_metrics.json",
    "real/r09/results/uci287_bench_summary.csv",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_root(root_arg: str | None) -> Path:
    if root_arg:
        return Path(root_arg).resolve()
    here = Path(__file__).resolve().parent
    if (here / UCI287_ZIP_REL).is_file():
        return here
    sandbox = here / "sandbox"
    if (sandbox / UCI287_ZIP_REL).is_file():
        return sandbox
    raise SystemExit(
        f"Cannot locate {UCI287_ZIP_REL} under {here} or {sandbox}; pass --root <DIR>."
    )


def offline_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
        "OFFLINE_MODE": "1",
        "NO_PROXY": "*",
        "HTTP_PROXY": "http://0.0.0.0:1",
        "HTTPS_PROXY": "http://0.0.0.0:1",
    })
    return env


def run_offline_python(
    root: Path,
    target: str,
    extra_args: list[str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-X", "utf8", "-c", OFFLINE_BOOTSTRAP, target]
    if extra_args:
        cmd.extend(extra_args)
    return subprocess.run(
        cmd,
        cwd=root,
        env=offline_env(),
        text=True,
        capture_output=True,
        check=check,
    )


def run_offline_guard_selftest(root: Path) -> dict[str, Any]:
    checks = {}
    for mode in ("urllib", "socket", "dns"):
        proc = run_offline_python(root, "__SELFTEST__", [mode], check=False)
        blocked = (proc.returncode != 0) and ("OFFLINE_GUARD:" in proc.stderr)
        checks[mode] = {
            "blocked": blocked,
            "returncode": proc.returncode,
            "stderr_tail": proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "",
        }
        if not blocked:
            raise RuntimeError(f"Offline guard self-test FAILED for {mode}: rc={proc.returncode} err={proc.stderr}")
    return checks


def assert_clean_tree(root: Path) -> None:
    stale = []
    for rel in CLEAN_TARGET_FILES:
        p = root / rel
        if p.exists():
            stale.append(rel)
    for rel in CLEAN_TARGET_DIRS:
        d = root / rel
        if d.exists() and any(d.rglob("*")):
            stale.append(rel)
    if stale:
        raise RuntimeError(f"Tree is NOT clean (pre-generated artifacts present): {stale}")


def clean_tree(root: Path) -> list[str]:
    removed = []
    for rel in CLEAN_TARGET_FILES:
        p = root / rel
        if p.exists():
            p.unlink()
            removed.append(rel)
    for rel in CLEAN_TARGET_DIRS:
        d = root / rel
        if d.exists():
            shutil.rmtree(d)
            removed.append(rel)
    return removed


def extract_uci287_offline(root: Path) -> dict[str, Any]:
    zip_path = root / UCI287_ZIP_REL
    if not zip_path.is_file():
        raise FileNotFoundError(f"Missing raw input archive: {zip_path}")
    actual_sha = sha256_file(zip_path)
    if actual_sha != UCI287_ZIP_SHA256:
        raise ValueError(f"Raw archive SHA-256 mismatch: {actual_sha} != {UCI287_ZIP_SHA256}")

    spec_path = root / R08_SPEC_REL
    if not spec_path.is_file():
        raise FileNotFoundError(f"Missing frozen spec: {spec_path}")
    spec_sha = sha256_file(spec_path)
    if spec_sha != R08_SPEC_SHA256:
        raise ValueError(f"Frozen spec SHA-256 mismatch: {spec_sha} != {R08_SPEC_SHA256}")

    extract_dir = root / "real/r08/data/extracted"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    extracted_csvs = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            # Prevent path traversal and extract cleanly
            norm = Path(member.filename)
            if norm.is_absolute() or ".." in norm.parts:
                raise ValueError(f"Unsafe zip member path: {member.filename}")
            zf.extract(member, extract_dir)
            if not member.is_dir() and member.filename.endswith(".csv") and "__MACOSX" not in member.filename:
                extracted_csvs.append(member.filename)

    if len(extracted_csvs) != 15:
        raise RuntimeError(f"Expected 15 subject CSVs in {zip_path}, found {len(extracted_csvs)}")
    return {
        "zip_path": UCI287_ZIP_REL,
        "zip_sha256": actual_sha,
        "spec_sha256": spec_sha,
        "extracted_csv_count": len(extracted_csvs),
    }


def compare_r08_summary_stable(gen_path: Path, ref_path: Path) -> dict[str, Any]:
    gen = json.loads(gen_path.read_text(encoding="utf-8"))
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    gen_det = {k: v for k, v in gen.items() if k != "cpu_bench"}
    ref_det = {k: v for k, v in ref.items() if k != "cpu_bench"}
    non_timing_exact = (gen_det == ref_det)
    diff_keys = [k for k in sorted(set(gen_det) | set(ref_det)) if gen_det.get(k) != ref_det.get(k)]

    cpu_stable_exact = None
    cpu_diffs = []
    if gen.get("cpu_bench") is not None and ref.get("cpu_bench") is not None:
        gc, rc = gen["cpu_bench"], ref["cpu_bench"]
        for k in ("n_blocks", "raw_bytes", "raw_mib", "n_reps", "bitexact_assertions_passed"):
            if gc.get(k) != rc.get(k):
                cpu_diffs.append(f"cpu_bench.{k}: {gc.get(k)} != {rc.get(k)}")
        gm, rm = gc.get("methods", {}), rc.get("methods", {})
        if set(gm.keys()) != set(rm.keys()):
            cpu_diffs.append(f"cpu_bench.methods keys mismatch")
        else:
            for m in sorted(rm):
                if gm[m].get("total_bytes") != rm[m].get("total_bytes"):
                    cpu_diffs.append(f"cpu_bench.methods.{m}.total_bytes: {gm[m].get('total_bytes')} != {rm[m].get('total_bytes')}")
        cpu_stable_exact = (len(cpu_diffs) == 0)
    return {
        "non_timing_sections_exact_match": non_timing_exact,
        "non_timing_diff_keys": diff_keys,
        "cpu_bench_present_in_gen": gen.get("cpu_bench") is not None,
        "cpu_bench_stable_fields_exact_match": cpu_stable_exact,
        "cpu_bench_stable_diffs": cpu_diffs,
    }


def compare_r09_bench_stable(gen_path: Path, ref_path: Path) -> dict[str, Any]:
    stable_cols = [
        "config", "workload", "column", "n_reps", "inner_loops",
        "ops_per_loop", "rows_per_loop", "raw_bytes_per_loop", "encoded_bytes_per_loop",
    ]
    with gen_path.open("r", encoding="utf-8", newline="") as f:
        gen_rows = list(csv.DictReader(f))
    with ref_path.open("r", encoding="utf-8", newline="") as f:
        ref_rows = list(csv.DictReader(f))
    row_count_match = (len(gen_rows) == len(ref_rows))
    mismatches = []
    for i, (gr, rr) in enumerate(zip(gen_rows, ref_rows)):
        for c in stable_cols:
            if gr.get(c) != rr.get(c):
                mismatches.append({"row": i, "col": c, "gen": gr.get(c), "ref": rr.get(c)})
                if len(mismatches) >= 20:
                    break
    return {
        "row_count_gen": len(gen_rows),
        "row_count_ref": len(ref_rows),
        "row_count_match": row_count_match,
        "stable_columns_checked": stable_cols,
        "stable_mismatch_count": len(mismatches),
        "stable_exact_match": row_count_match and (len(mismatches) == 0),
        "sample_mismatches": mismatches[:10],
    }


def verify_against_checksums(
    root: Path,
    checksums_path: Path,
    ref_root: Path | None,
    with_timing: bool,
) -> dict[str, Any]:
    ck = json.loads(checksums_path.read_text(encoding="utf-8"))
    target_det = list(DETERMINISTIC_CHECKPOINT_FILES)
    for k in sorted(ck):
        if k.startswith("real/r10/files/") and k.endswith(".r10p"):
            target_det.append(k)
        elif k.startswith("real/r11/files/") and k.endswith(".r11p"):
            target_det.append(k)

    det_results = []
    det_matched = 0
    det_mismatched = 0
    det_missing = 0
    for rel in target_det:
        expected = ck[rel]
        p = root / rel
        if not p.is_file():
            det_missing += 1
            det_results.append({"path": rel, "status": "MISSING", "expected_sha256": expected, "actual_sha256": None})
            continue
        actual = sha256_file(p)
        ok = (actual == expected)
        if ok:
            det_matched += 1
        else:
            det_mismatched += 1
        det_results.append({
            "path": rel,
            "status": "EXACT_MATCH" if ok else "SHA256_MISMATCH",
            "size_bytes": p.stat().st_size,
            "expected_sha256": expected,
            "actual_sha256": actual,
        })

    timing_results = {}
    for rel in TIMING_BEARING_CHECKPOINT_FILES:
        p = root / rel
        if not p.is_file():
            timing_results[rel] = {
                "present": False,
                "note": "Skipped (requires --with-timing)" if (rel.endswith("bench_summary.csv") and not with_timing) else "MISSING",
            }
            continue
        actual = sha256_file(p)
        expected = ck.get(rel)
        entry: dict[str, Any] = {
            "present": True,
            "size_bytes": p.stat().st_size,
            "actual_sha256": actual,
            "expected_sha256": expected,
            "raw_sha256_match": (actual == expected),
        }
        if ref_root is not None and (ref_root / rel).is_file():
            if rel.endswith("summary_metrics.json"):
                entry["stable_metric_check"] = compare_r08_summary_stable(p, ref_root / rel)
            elif rel.endswith("uci287_bench_summary.csv"):
                entry["stable_metric_check"] = compare_r09_bench_stable(p, ref_root / rel)
        timing_results[rel] = entry

    return {
        "checksums_path": str(checksums_path),
        "deterministic_total": len(target_det),
        "deterministic_exact_match": det_matched,
        "deterministic_mismatch": det_mismatched,
        "deterministic_missing": det_missing,
        "deterministic_all_passed": (det_matched == len(target_det) and det_mismatched == 0 and det_missing == 0),
        "deterministic_details": det_results,
        "timing_bearing_results": timing_results,
    }


def collect_environment_info() -> dict[str, Any]:
    import llvmlite
    import numba
    import numpy
    import pyarrow
    import scipy

    return {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "assertions_enabled": __debug__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": {
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "numba": numba.__version__,
            "llvmlite": llvmlite.__version__,
            "pyarrow": pyarrow.__version__,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Portable offline clean regeneration & verification driver for VLDB2 R08->R09->R10->R11."
    )
    parser.add_argument("--root", type=str, default=None, help="Independent tree root (defaults to __file__ dir or __file__/sandbox).")
    parser.add_argument("--clean", action="store_true", help="Remove generated artifacts inside --root before running.")
    parser.add_argument("--require-clean", action="store_true", help="Abort if pre-generated results/containers exist before starting.")
    parser.add_argument("--with-timing", action="store_true", help="Also run R08/R09/R10/R11 timing benchmarks & R10/R11 Stage 4 analyses.")
    parser.add_argument("--skip-compat", action="store_true", help="Skip R08 Stage 2 C=3 compatibility regression test.")
    parser.add_argument("--checksums", type=str, default=None, help="Reference checksums.json to verify regenerated outputs against.")
    parser.add_argument("--ref-root", type=str, default=None, help="Read-only reference root for stable-metric diff of timing-bearing artifacts.")
    parser.add_argument("--report-json", type=str, default=None, help="Optional output path for machine-readable run & verification summary JSON.")
    parser.add_argument("--self-test-offline", action="store_true", help="Run offline guard negative self-test only and exit.")
    args = parser.parse_args()

    if sys.version_info[:2] != (3, 14) or not __debug__:
        raise SystemExit("Use CPython 3.14 with assertions enabled (do not pass -O).")

    root = resolve_root(args.root)
    print(f"[R24-DRIVER] Resolved root: {root}", flush=True)

    # Always verify offline guard before doing anything else
    guard_selftest = run_offline_guard_selftest(root)
    print(f"[R24-DRIVER] Offline guard self-test PASSED: {list(guard_selftest.keys())} all hard-blocked.", flush=True)
    if args.self_test_offline:
        print(json.dumps(guard_selftest, indent=2))
        return

    removed = []
    if args.clean:
        removed = clean_tree(root)
        print(f"[R24-DRIVER] Cleaned {len(removed)} generated paths inside {root}.", flush=True)
    if args.require_clean:
        assert_clean_tree(root)
        print(f"[R24-DRIVER] Clean-tree assertion PASSED (zero pre-generated results/containers).", flush=True)

    t_all = time.perf_counter()
    env_info = collect_environment_info()
    stage_logs: list[dict[str, Any]] = []

    for stage_id, script_rel, timing_only in DEFAULT_STAGES:
        if timing_only and not args.with_timing:
            stage_logs.append({"stage": stage_id, "script": script_rel, "status": "SKIPPED_NO_TIMING"})
            continue
        if stage_id == "r08_stage2_compat" and args.skip_compat:
            stage_logs.append({"stage": stage_id, "script": script_rel, "status": "SKIPPED_BY_FLAG"})
            continue

        t0 = time.perf_counter()
        print(f"[STAGE START] {stage_id} ({script_rel or 'builtin'})", flush=True)
        if stage_id == "r08_extract_offline":
            info = extract_uci287_offline(root)
            dt = round(time.perf_counter() - t0, 3)
            stage_logs.append({"stage": stage_id, "status": "OK", "elapsed_s": dt, "detail": info})
            print(f"[STAGE OK]    {stage_id} in {dt:.2f}s | extracted {info['extracted_csv_count']} CSVs", flush=True)
            continue

        script_abs = root / script_rel
        if not script_abs.is_file():
            raise FileNotFoundError(f"Required stage script missing in tree: {script_abs}")

        proc = run_offline_python(root, str(script_abs), check=False)
        dt = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0:
            print(f"[STAGE FAIL]  {stage_id} (rc={proc.returncode}, {dt:.2f}s)", flush=True)
            print("--- STDOUT ---\n" + proc.stdout[-4000:], flush=True)
            print("--- STDERR ---\n" + proc.stderr[-4000:], flush=True)
            stage_logs.append({
                "stage": stage_id,
                "script": script_rel,
                "status": "FAILED",
                "returncode": proc.returncode,
                "elapsed_s": dt,
                "stderr_tail": proc.stderr[-2000:],
            })
            raise SystemExit(f"Stage {stage_id} failed with exit code {proc.returncode}")

        tail_lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-3:]
        stage_logs.append({
            "stage": stage_id,
            "script": script_rel,
            "status": "OK",
            "returncode": 0,
            "elapsed_s": dt,
            "stdout_tail": tail_lines,
        })
        print(f"[STAGE OK]    {stage_id} in {dt:.2f}s", flush=True)

    # Checksums & stable metric verification
    ck_path = Path(args.checksums).resolve() if args.checksums else (root / "checksums.json")
    ref_root = Path(args.ref_root).resolve() if args.ref_root else None
    verification = None
    if ck_path.is_file():
        verification = verify_against_checksums(root, ck_path, ref_root, args.with_timing)
        print(
            f"[VERIFY] Deterministic SHA-256: "
            f"{verification['deterministic_exact_match']}/{verification['deterministic_total']} EXACT MATCH "
            f"(mismatch={verification['deterministic_mismatch']}, missing={verification['deterministic_missing']})",
            flush=True,
        )
        if not verification["deterministic_all_passed"]:
            bad = [r for r in verification["deterministic_details"] if r["status"] != "EXACT_MATCH"]
            raise SystemExit(f"Deterministic SHA-256 verification FAILED on {len(bad)} files: {bad[:5]}")

    total_s = round(time.perf_counter() - t_all, 3)
    report = {
        "root": str(root),
        "with_timing": args.with_timing,
        "cleaned_paths": removed,
        "environment": env_info,
        "offline_guard_selftest": guard_selftest,
        "stages": stage_logs,
        "verification": verification,
        "total_elapsed_s": total_s,
    }
    if args.report_json:
        rp = Path(args.report_json).resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[R24-DRIVER] Saved report JSON to {rp}", flush=True)

    print(f"[R24-DRIVER] ALL STAGES & CHECKS PASSED OFFLINE in {total_s:.2f}s.", flush=True)


if __name__ == "__main__":
    main()

"""
Portable offline clean regeneration & verification driver for VLDB2 R12, R13, R14, and R15.

Design invariants:
  - Relative-path first: resolves source root, manifest, checksums, and run output parent
    relative to __file__ (works identically inside real/r28/ of the repository AND when
    packaged at the root of an offline reproducibility bundle).
  - Non-destructive: NEVER modifies or overwrites existing directories/files. Every fresh
    invocation creates a brand-new run directory (r28-run-<YYYYMMDD-HHMMSS>-<rand>/).
  - Strict 4-way boundary: copies ONLY verified raw_inputs, frozen_external_dependencies,
    and non-network source_scripts listed in r12_r15_manifest.json into the brand-new tree;
    NEVER copies cached_intermediates, network scripts (stage1_download_and_audit.py /
    fetch_sprintz.py), or comparison_only_reference_outputs. Asserts clean tree before start.
  - Hard offline protection + single-threaded CPU: injects socket/urllib/http.client blockers
    and single-thread env vars into every child Python process, with --self-test-offline.
  - Resumable: persists r28_stage_state.json after every stage and writes per-stage logs under
    <run_dir>/r28_logs/ so long or split runs (e.g. R14 / R15) can be resumed via --resume-dir.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

GROUP_PRESETS = {
    "priority": ["r12_core", "r13_core"],
    "r12": ["r12_core"],
    "r13": ["r12_core", "r13_core"],
    "r14": ["r12_core", "r13_core", "r14_sprintz"],
    "r12_r14": ["r12_core", "r13_core", "r14_sprintz"],
    "r15": ["r12_core", "r13_core", "r15_timing"],
    "all": ["r12_core", "r13_core", "r14_sprintz", "r15_timing"],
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
        urllib.request.urlopen("https://archive.ics.uci.edu/dataset/235/", timeout=1)
    elif mode == "socket":
        socket.create_connection(("127.0.0.1", 80), timeout=1)
    elif mode == "dns":
        socket.getaddrinfo("github.com", 443)
    raise SystemExit(0)

if target == "__BUILD_FACTORIAL_FROM_RAW__":
    import csv, zipfile
    from pathlib import Path
    import numpy as np

    root = Path(sys.argv[2]).resolve()
    real = root / "real"
    sys.path.insert(0, str(real / "r02" / "scripts"))
    sys.path.insert(0, str(real / "scripts"))
    import task3_eval_mitbih as c

    def inputs():
        for b in c.load_blocks_from_records([{"record": str(i)} for i in [200, 203, 205]], 4096, 32):
            yield "ECG", int(b["subject"]), int(b["block_idx"]), np.ascontiguousarray(b["x"], dtype=np.int16), 140, 460
        with zipfile.ZipFile(real / "r08" / "data" / "uci_287_raw.zip") as z:
            for sid in range(1, 16):
                p, = [n for n in z.namelist() if Path(n).name == f"{sid}.csv"]
                with z.open(p) as f:
                    x = np.loadtxt(f, dtype=np.int16, delimiter=",", usecols=(1, 2, 3)).T
                for j in range(x.shape[1] // 4096):
                    yield "chest", sid, j, np.ascontiguousarray(x[:, 4096 * j : 4096 * (j + 1)], dtype=np.int16), 20, 67

    rows = []
    n_decoded = 0
    for ds, sid, b, x, lo, hi in inputs():
        for length in [4096, 128, 32]:
            sizes = []
            for _name, l, h in [("binary", 0, 1), ("full", lo, hi)]:
                stream, _ = c.encode_int_block_fb(
                    x, c.INT_M_SHARED_VAR, c.ENT_BITLEN_HUFF, "d1_d2",
                    seg_len=length, lag_min=l, lag_max=h,
                )
                y = c.decode_int_block(stream)
                assert y.shape == x.shape and y.dtype == x.dtype and y.tobytes() == x.tobytes()
                n_decoded += 1
                sizes.append(len(stream))
            rows.append([ds, sid, b, length, *sizes])

    out_csv = root / "audit" / "factorial.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "subject", "block", "interval", "binary", "expanded"])
        w.writerows(rows)

    print(f"[RAW FACTORIAL] Wrote {out_csv.name} ({len(rows)} rows, {n_decoded} bit-exact decode assertions, 0 failures)", flush=True)
    for ds in ["ECG", "chest"]:
        for n in [4096, 128, 32]:
            a = np.array([r[4:] for r in rows if r[0] == ds and r[3] == n])
            print(ds, n, len(a), a.sum(0), a.min(1).sum(), "expanded wins", int(sum(a[:, 1] < a[:, 0])), flush=True)
    raise SystemExit(0)

if target == "__BUILD_MITDB_MANIFEST__":
    import hashlib, json
    from pathlib import Path

    root = Path(sys.argv[2]).resolve()
    proto = json.loads(sys.argv[3])
    scripts_dir = root / "real" / "r02" / "scripts"
    data_dir = root / "real" / "r02" / "data" / "mitdb"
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
        "test_records": build_rec_list(proto["test_records"], "test_heldout"),
        "overlap_dev_test": 0,
    }
    out_path = data_dir / "mitdb_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OFFLINE MITDB] Verified 6 records (12 files + WFDB checksums), wrote {out_path.name}", flush=True)
    raise SystemExit(0)

if target == "__RUN_MENU_BOUND_TO_CSV__":
    import io, contextlib
    from pathlib import Path

    root = Path(sys.argv[2]).resolve()
    script_path = root / "audit" / "menu_bound.py"
    buf = io.StringIO()
    sys.argv = [str(script_path)]
    with contextlib.redirect_stdout(buf):
        runpy.run_path(str(script_path), run_name="__main__")
    text = buf.getvalue()
    out_csv = root / "audit" / "menu_bound.csv"
    # Match Windows CRLF CSV formatting of audit/menu_bound.csv
    crlf_bytes = text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
    out_csv.write_bytes(crlf_bytes)
    print(text, end="", flush=True)
    print(f"[MENU_BOUND] Wrote {out_csv.name} ({len(crlf_bytes)} B)", flush=True)
    raise SystemExit(0)

sys.argv = [target, *sys.argv[2:]]
script_parent = os.path.dirname(os.path.abspath(target))
if script_parent not in sys.path:
    sys.path.insert(0, script_parent)
runpy.run_path(target, run_name="__main__")
"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_layout() -> tuple[Path, Path, Path, Path, bool]:
    """
    Resolve (script_dir, source_root, manifest_path, default_checksums_path, is_bundle_root)
    using only relative paths from __file__.
    """
    script_dir = Path(__file__).resolve().parent
    manifest_path = script_dir / "r12_r15_manifest.json"
    if (script_dir / "real" / "r13" / "data" / "uci_235_raw.zip").is_file():
        # Running from root of an unpacked reproducibility bundle
        return script_dir, script_dir, manifest_path, script_dir / "checksums.json", True
    # Running inside <repo>/real/r28/
    repo_root = script_dir.parents[1]
    return (
        script_dir,
        repo_root,
        manifest_path,
        repo_root / "reproducibility" / "verify-074516" / "checksums.json",
        False,
    )


def make_offline_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONUTF8": "1",
        "OFFLINE_MODE": "1",
        "NO_PROXY": "*",
        "HTTP_PROXY": "",
        "HTTPS_PROXY": "",
    })
    if extra:
        env.update(extra)
    return env


def run_offline_selftest(cwd: Path) -> dict[str, Any]:
    results = {}
    env = make_offline_env()
    for mode in ("urllib", "socket", "dns"):
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", OFFLINE_BOOTSTRAP, "__SELFTEST__", mode],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        blocked = (proc.returncode != 0) and ("OFFLINE_GUARD" in (proc.stderr + proc.stdout))
        results[mode] = {
            "blocked": blocked,
            "returncode": proc.returncode,
            "stderr_tail": (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else ""),
        }
        if not blocked:
            raise RuntimeError(f"Offline self-test failed for {mode}: rc={proc.returncode}, stderr={proc.stderr}")
    return results


def safe_rel_dest(dest_root: Path, rel_path: str) -> Path:
    dest_root_res = dest_root.resolve()
    target = (dest_root_res / rel_path).resolve()
    if dest_root_res not in target.parents:
        raise ValueError(f"Path escapes destination root: {rel_path}")
    return target


def stage_clean_tree(
    source_root: Path,
    script_dir: Path,
    manifest: dict[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    """Copy ONLY raw_inputs, frozen_external_dependencies, and non-network source_scripts."""
    staged = {"raw_inputs": 0, "frozen_external_dependencies": 0, "source_scripts": 0, "offline_replacements": 0}
    for group_key in ("raw_inputs", "frozen_external_dependencies", "source_scripts"):
        for entry in manifest[group_key]:
            rel = entry["path"]
            src = (source_root / rel).resolve()
            if not src.is_file():
                raise FileNotFoundError(f"Missing required {group_key} file: {src}")
            digest = sha256_file(src)
            if digest.lower() != entry["sha256"].lower():
                raise ValueError(f"SHA-256 mismatch for {rel}: got {digest}, expected {entry['sha256']}")
            dst = safe_rel_dest(run_dir, rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            staged[group_key] += 1

    # Stage standalone offline replacement for R13 Stage 1 (no network imports!)
    off_src = script_dir / "offline_r13_prepare.py"
    if not off_src.is_file():
        raise FileNotFoundError(f"Missing offline replacement script: {off_src}")
    off_entry = next(
        (e for e in manifest.get("new_relative_paths_to_package", []) if Path(e["path"]).name == "offline_r13_prepare.py"),
        None,
    )
    if off_entry is not None and off_entry.get("sha256"):
        got = sha256_file(off_src)
        if got.lower() != off_entry["sha256"].lower():
            raise ValueError(f"SHA-256 mismatch for offline_r13_prepare.py: got {got}, expected {off_entry['sha256']}")
    off_dst = safe_rel_dest(run_dir, "real/r13/scripts/offline_r13_prepare.py")
    off_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(off_src, off_dst)
    staged["offline_replacements"] += 1

    # Hard assertion: ZERO cached intermediates, network scripts, or pre-existing outputs exist!
    forbidden_relpaths = [
        "audit/factorial.csv",
        "audit/menu_bound.csv",
        "audit/ecg_control.csv",
        "real/r08/results",
        "real/r02/data/mitdb/mitdb_manifest.json",
        "real/r02/results",
        "real/r12/results",
        "real/r13/data/extracted",
        "real/r13/data/blocks_int16.npz",
        "real/r13/data/blocks_index.csv",
        "real/r13/data/data_audit.json",
        "real/r13/data/download_manifest.json",
        "real/r13/scripts/stage1_download_and_audit.py",
        "real/r13/results",
        "real/r14/bin",
        "real/r14/results",
        "real/r14/scripts/fetch_sprintz.py",
        "real/r15/results",
    ]
    leaked = [rp for rp in forbidden_relpaths if (run_dir / rp).exists()]
    if leaked:
        raise RuntimeError(f"Clean-tree assertion failed; forbidden paths exist before execution: {leaked}")
    return staged


def pick_powershell() -> str:
    for cand in ("pwsh", "powershell"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("Neither pwsh nor powershell found on PATH for build_sprintz.ps1")


def build_stage_plan(run_dir: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    mitdb_proto_json = json.dumps(manifest["frozen_protocol"]["mitbih_ecg"])
    return [
        # ---- Group 1: r12_core (Huffman factorial from raw + FLAC + Rice-256 + audits) ----
        {
            "id": "r12_build_factorial_from_raw",
            "group": "r12_core",
            "kind": "python_bootstrap",
            "args": ["__BUILD_FACTORIAL_FROM_RAW__", str(run_dir)],
            "desc": "Generate audit/factorial.csv from raw MIT-BIH 200/203/205 + uci_287_raw.zip (3,348 bit-exact decodes)",
        },
        {
            "id": "audit_factorial_subjects",
            "group": "r12_core",
            "kind": "python_script",
            "script": "audit/factorial_subjects.py",
            "desc": "Run subject-level factorial bootstrap & LOO audit on freshly generated audit/factorial.csv",
        },
        {
            "id": "r12_part1_flac",
            "group": "r12_core",
            "kind": "python_script",
            "script": "real/r12/scripts/run_part1_flac.py",
            "desc": "Run R12 Part 1 real lossless FLAC (soundfile/libFLAC + local FFmpeg 7.1 cross-check)",
        },
        {
            "id": "r12_check_ffmpeg_bs4096",
            "group": "r12_core",
            "kind": "python_script",
            "script": "real/r12/scripts/check_ffmpeg_bs4096.py",
            "desc": "Run R12 Part 1 FFmpeg -frame_size 4096 check",
        },
        {
            "id": "r12_part2_rice_factorial",
            "group": "r12_core",
            "kind": "python_script",
            "script": "real/r12/scripts/run_part2_rice_factorial.py",
            "desc": "Run R12 Part 2 Rice-256 factorial & CA1/CA2 evaluation (36,828 bit-exact decodes)",
        },
        {
            "id": "r12_analyze",
            "group": "r12_core",
            "kind": "python_script",
            "script": "real/r12/scripts/analyze_r12.py",
            "desc": "Run R12 factorial interaction & mechanistic analysis",
        },
        {
            "id": "r12_inspect_diagnostics",
            "group": "r12_core",
            "kind": "python_script",
            "script": "real/r12/scripts/inspect_diagnostics.py",
            "desc": "Run R12 diagnostic summary check",
        },
        {
            "id": "audit_r12_backend_check",
            "group": "r12_core",
            "kind": "python_script",
            "script": "audit/backend_check.py",
            "desc": "Run audit/backend_check.py accounting & invariant audit on R12 outputs",
        },
        {
            "id": "audit_r12_flac_blocks",
            "group": "r12_core",
            "kind": "python_script",
            "script": "audit/flac_blocks.py",
            "desc": "Run audit/flac_blocks.py independent 558-block FLAC L8 re-encode verification",
        },
        # ---- Group 2: r13_core (UCI 235 offline prepare + factorial + baselines + Rice-256 + audits) ----
        {
            "id": "r13_stage1_offline_prepare",
            "group": "r13_core",
            "kind": "python_script",
            "script": "real/r13/scripts/offline_r13_prepare.py",
            "script_args": ["--root", str(run_dir)],
            "desc": "Offline extract & lossless int16 slice UCI 235 from frozen uci_235_raw.zip (replaces stage1_download_and_audit.py)",
        },
        {
            "id": "r13_stage2_main_factorial",
            "group": "r13_core",
            "kind": "python_script",
            "script": "real/r13/scripts/stage2_main_factorial.py",
            "desc": "Run R13 Stage 2 main 3x2 factorial evaluation on 462 UCI 235 blocks",
        },
        {
            "id": "r13_stage3_baselines",
            "group": "r13_core",
            "kind": "python_script",
            "script": "real/r13/scripts/stage3_baselines.py",
            "desc": "Run R13 Stage 3 baselines (raw/D1/D2/RLE/FLAC, 7,458 bit-exact assertions)",
        },
        {
            "id": "r13_stage4_rice256_crosscheck",
            "group": "r13_core",
            "kind": "python_script",
            "script": "real/r13/scripts/stage4_rice256_crosscheck.py",
            "desc": "Run R13 Stage 4 Rice-256 fixed-path cross-check on 462 UCI 235 blocks",
        },
        {
            "id": "r13_stage5_analyze",
            "group": "r13_core",
            "kind": "python_script",
            "script": "real/r13/scripts/stage5_analyze.py",
            "desc": "Run R13 Stage 5 descriptive analysis & counterexample extraction",
        },
        {
            "id": "r13_stage5b_diagnostics",
            "group": "r13_core",
            "kind": "python_script",
            "script": "real/r13/scripts/stage5b_diagnostics.py",
            "desc": "Run R13 Stage 5b history-window & seasonal diagnostics",
        },
        {
            "id": "audit_r13_household",
            "group": "r13_core",
            "kind": "python_script",
            "script": "audit/household.py",
            "desc": "Run audit/household.py independent UCI 235 raw-zip rebuild & matched-width check",
        },
        {
            "id": "audit_r13_power_base",
            "group": "r13_core",
            "kind": "python_script",
            "script": "audit/power_base.py",
            "desc": "Run audit/power_base.py independent UCI 235 Zstd & factorial cross-check",
        },
        {
            "id": "audit_menu_bound",
            "group": "r13_core",
            "kind": "python_bootstrap",
            "args": ["__RUN_MENU_BOUND_TO_CSV__", str(run_dir)],
            "desc": "Run audit/menu_bound.py on freshly generated R12+R13 outputs and write audit/menu_bound.csv",
        },
        # ---- Group 3: r14_sprintz (reuses run.py --sprintz build & execution from frozen C++ tree) ----
        {
            "id": "r14_prep_mitdb_manifest_offline",
            "group": "r14_sprintz",
            "kind": "python_bootstrap",
            "args": ["__BUILD_MITDB_MANIFEST__", str(run_dir), mitdb_proto_json],
            "desc": "Reconstruct real/r02/data/mitdb/mitdb_manifest.json offline from 6 raw MIT-BIH records",
        },
        {
            "id": "r14_prep_r02_task3_eval",
            "group": "r14_sprintz",
            "kind": "python_script",
            "script": "real/r02/scripts/task3_eval_mitbih.py",
            "desc": "Cleanly generate real/r02/results/task3_mitbih_results.json from raw MIT-BIH (R14 Zstd ref)",
        },
        {
            "id": "r14_build_sprintz",
            "group": "r14_sprintz",
            "kind": "powershell_script",
            "script": "real/r14/scripts/build_sprintz.ps1",
            "desc": "Compile frozen C++ Sprintz CLI with local g++ & run 81-case selftest (reuses run.py --sprintz path)",
        },
        {
            "id": "r14_stage1_collect_and_run_sprintz",
            "group": "r14_sprintz",
            "kind": "python_script",
            "script": "real/r14/scripts/stage1_collect_and_run_sprintz.py",
            "desc": "Run official C++ Sprintz on all 1,020 blocks and build unified per_block_master.csv",
        },
        {
            "id": "r14_stage2_menu_oracle_analysis",
            "group": "r14_sprintz",
            "kind": "python_script",
            "script": "real/r14/scripts/stage2_menu_oracle_analysis.py",
            "desc": "Run R14 Stage 2 ex-post menu oracle ladder & sensitivity analysis",
        },
        {
            "id": "r14_stage3_inspect_and_audit",
            "group": "r14_sprintz",
            "kind": "python_script",
            "script": "real/r14/scripts/stage3_inspect_and_audit.py",
            "desc": "Run R14 Stage 3 diagnostic & audit inspection",
        },
        # ---- Group 4: r15_timing (decoupled menu timing benchmark + stability audit) ----
        {
            "id": "r15_benchmark",
            "group": "r15_timing",
            "kind": "python_script",
            "script": "real/r15/scripts/run_r15_benchmark.py",
            # All 558 blocks are required for comparison. Disable time-based subsampling.
            "script_args": ["--rounds", "5", "--seed", "20261224", "--max-full-budget-sec", "86400"],
            "desc": "Run R15 5-round interleaved menu timing benchmark & 4,464 bit-exact decode checks",
        },
        {
            "id": "audit_r15_menu_time",
            "group": "r15_timing",
            "kind": "python_script",
            "script": "audit/menu_time.py",
            "desc": "Run audit/menu_time.py independent Strategy A/B re-encode & trial timing verification",
        },
        {
            "id": "r15_investigate_stability",
            "group": "r15_timing",
            "kind": "python_script",
            "script": "real/r15/scripts/investigate_stability.py",
            "desc": "Run R15 decode stability & preemption spike investigation",
        },
    ]


def execute_stage(stage: dict[str, Any], run_dir: Path, log_path: Path) -> dict[str, Any]:
    env = make_offline_env()
    t0 = time.perf_counter()
    if stage["kind"] == "python_bootstrap":
        cmd = [sys.executable, "-X", "utf8", "-c", OFFLINE_BOOTSTRAP, *stage["args"]]
    elif stage["kind"] == "python_script":
        script_full = str((run_dir / stage["script"]).resolve())
        extra_args = stage.get("script_args", [])
        cmd = [sys.executable, "-X", "utf8", "-c", OFFLINE_BOOTSTRAP, script_full, *extra_args]
    elif stage["kind"] == "powershell_script":
        ps_exe = pick_powershell()
        script_full = str((run_dir / stage["script"]).resolve())
        cmd = [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script_full]
    else:
        raise ValueError(f"Unknown stage kind: {stage['kind']}")

    proc = subprocess.run(
        cmd,
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed = round(time.perf_counter() - t0, 3)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_text = (
        f"=== STAGE: {stage['id']} ({stage['group']}) ===\n"
        f"DESC: {stage['desc']}\n"
        f"CWD: {run_dir}\n"
        f"RETURNCODE: {proc.returncode}\n"
        f"ELAPSED_SEC: {elapsed}\n"
        f"--- STDOUT ---\n{proc.stdout}\n"
        f"--- STDERR ---\n{proc.stderr}\n"
    )
    log_path.write_text(log_text, encoding="utf-8")

    return {
        "id": stage["id"],
        "group": stage["group"],
        "status": "ok" if proc.returncode == 0 else "failed",
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "log_relpath": str(log_path.relative_to(run_dir)).replace("\\", "/"),
        "stdout_tail": proc.stdout.strip().splitlines()[-3:] if proc.stdout.strip() else [],
        "stderr_tail": proc.stderr.strip().splitlines()[-5:] if proc.stderr.strip() else [],
    }


def quick_verify_outputs(
    run_dir: Path,
    checksums: dict[str, str],
    ref_root: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Quick deterministic SHA-256 verification summary for manifest-declared deterministic outputs."""
    det_checks = []
    matched = 0
    mismatched = []
    missing = []
    for entry in manifest.get("generated_outputs", []):
        if entry["determinism"] != "exact_sha256":
            continue
        rel = entry["path"]
        gen_p = run_dir / rel
        if not gen_p.is_file():
            missing.append(rel)
            continue
        got_sha = sha256_file(gen_p)
        ref_sha = None
        ref_source = None
        if rel in checksums:
            ref_sha = checksums[rel]
            ref_source = "checksums.json"
        elif entry.get("expected_bundle_relpath") and entry["expected_bundle_relpath"] in checksums:
            ref_sha = checksums[entry["expected_bundle_relpath"]]
            ref_source = f"checksums.json[{entry['expected_bundle_relpath']}]"
        elif (ref_root / rel).is_file():
            ref_sha = sha256_file(ref_root / rel)
            ref_source = "ref_root"

        ok = (ref_sha is not None) and (got_sha.lower() == ref_sha.lower())
        if ok:
            matched += 1
        else:
            mismatched.append({"path": rel, "got": got_sha, "expected": ref_sha, "ref_source": ref_source})
        det_checks.append({
            "path": rel,
            "group": entry["group"],
            "size_bytes": gen_p.stat().st_size,
            "sha256": got_sha,
            "expected_sha256": ref_sha,
            "ref_source": ref_source,
            "exact_match": ok,
        })

    return {
        "deterministic_checked": len(det_checks),
        "deterministic_exact_match": matched,
        "deterministic_mismatch": mismatched,
        "deterministic_missing_not_run": missing,
        "details": det_checks,
    }


def parse_groups(spec: str) -> list[str]:
    if spec in GROUP_PRESETS:
        return list(GROUP_PRESETS[spec])
    valid = {"r12_core", "r13_core", "r14_sprintz", "r15_timing"}
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok in GROUP_PRESETS:
            for g in GROUP_PRESETS[tok]:
                if g not in out:
                    out.append(g)
        elif tok in valid:
            if tok not in out:
                out.append(tok)
        else:
            raise ValueError(f"Unknown group/preset: {tok}")
    return out


def main():
    if sys.version_info[:2] != (3, 14) or not __debug__:
        raise SystemExit("Use CPython 3.14 with assertions enabled (do not pass -O).")

    script_dir, def_source_root, def_manifest, def_checksums, is_bundle_root = detect_layout()

    ap = argparse.ArgumentParser(description="Portable offline R12-R15 clean regeneration driver (VLDB2 R28).")
    ap.add_argument("--source-root", type=Path, default=def_source_root, help="Read-only source root for raw inputs & scripts.")
    ap.add_argument("--ref-root", type=Path, default=None, help="Read-only reference root for comparison-only outputs (default: source-root).")
    ap.add_argument("--manifest", type=Path, default=def_manifest, help="Path to r12_r15_manifest.json.")
    ap.add_argument("--checksums", type=Path, default=def_checksums, help="Path to reference checksums.json.")
    ap.add_argument("--out-parent", type=Path, default=None, help="Parent directory for brand-new run directories.")
    ap.add_argument("--resume-dir", type=Path, default=None, help="Resume an existing run directory in place without deleting prior outputs.")
    ap.add_argument("--groups", type=str, default="priority", help="Preset or comma-separated groups: priority, r12, r13, r14, r15, all.")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional path to write structured JSON run report.")
    ap.add_argument("--max-budget-sec", type=float, default=0.0, help="Optional soft wall-clock budget in seconds (0 = unlimited).")
    ap.add_argument("--self-test-offline", action="store_true", help="Run offline guard negative self-test and exit.")
    args = ap.parse_args()

    source_root = args.source_root.resolve()
    ref_root = args.ref_root.resolve() if args.ref_root else source_root

    if args.self_test_offline:
        res = run_offline_selftest(script_dir)
        print(json.dumps({"offline_selftest": res, "all_blocked": True}, indent=2))
        return

    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    checksums = json.loads(args.checksums.read_text(encoding="utf-8-sig")) if args.checksums.is_file() else {}
    target_groups = parse_groups(args.groups)

    # 1. Verify hard offline guard works before doing anything
    selftest = run_offline_selftest(script_dir)
    print(f"[OFFLINE GUARD] 3/3 negative network tests blocked (urllib/socket/dns).", flush=True)

    # 2. Create brand-new run directory OR resume existing run directory
    if args.resume_dir:
        run_dir = args.resume_dir.resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"--resume-dir does not exist: {run_dir}")
        state_path = run_dir / "r28_stage_state.json"
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing r28_stage_state.json inside {run_dir}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        print(f"[RESUME] Resuming run directory: {run_dir}", flush=True)
    else:
        out_parent = args.out_parent.resolve() if args.out_parent else (
            (script_dir / "r28_runs") if is_bundle_root else (script_dir / "runs")
        )
        out_parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
        run_dir = out_parent / f"r28-run-{stamp}-{secrets.token_hex(3)}"
        if run_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing directory: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)
        staged = stage_clean_tree(source_root, script_dir, manifest, run_dir)
        print(f"[FRESH TREE] Created {run_dir} | staged={staged}", flush=True)
        state_path = run_dir / "r28_stage_state.json"
        state = {
            "run_dir": str(run_dir),
            "created_local": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
            "source_root": str(source_root),
            "checksums_ref": str(args.checksums),
            "python": sys.version,
            "platform": platform.platform(),
            "offline_selftest": selftest,
            "staged_counts": staged,
            "completed_stages": {},
            "failed_stages": {},
        }
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # 3. Execute stages for requested groups
    plan = build_stage_plan(run_dir, manifest)
    selected = [s for s in plan if s["group"] in target_groups]
    t_run0 = time.perf_counter()
    budget_stopped_at = None
    failure_stage = None

    for st in selected:
        sid = st["id"]
        if sid in state["completed_stages"]:
            print(f"[SKIP] {sid} (already completed in {state['completed_stages'][sid]['elapsed_sec']}s)", flush=True)
            continue

        if args.max_budget_sec > 0 and (time.perf_counter() - t_run0) >= args.max_budget_sec:
            budget_stopped_at = sid
            print(f"[BUDGET] Soft budget {args.max_budget_sec}s reached before stage {sid}; stopping cleanly for resume.", flush=True)
            break

        print(f"[RUN ] {sid} ({st['group']}): {st['desc']}", flush=True)
        log_path = run_dir / "r28_logs" / f"{sid}.log"
        res = execute_stage(st, run_dir, log_path)
        if res["status"] == "ok":
            state["completed_stages"][sid] = res
            state["failed_stages"].pop(sid, None)
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(f"[ OK ] {sid} finished in {res['elapsed_sec']}s (log: {res['log_relpath']})", flush=True)
        else:
            state["failed_stages"][sid] = res
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            failure_stage = res
            print(f"[FAIL] {sid} rc={res['returncode']} in {res['elapsed_sec']}s (log: {res['log_relpath']})", flush=True)
            for ln in res["stderr_tail"]:
                print(f"       {ln}", flush=True)
            break

    # 4. Compute remaining stages & quick deterministic verification
    completed_ids = set(state["completed_stages"].keys())
    remaining_selected = [s["id"] for s in selected if s["id"] not in completed_ids]
    remaining_all = [s["id"] for s in plan if s["id"] not in completed_ids]
    ver = quick_verify_outputs(run_dir, checksums, ref_root, manifest)

    report = {
        "run_dir": str(run_dir),
        "target_groups": target_groups,
        "elapsed_this_invocation_sec": round(time.perf_counter() - t_run0, 3),
        "budget_stopped_at": budget_stopped_at,
        "failure_stage": failure_stage,
        "completed_stage_count": len(completed_ids),
        "selected_stage_count": len(selected),
        "remaining_in_selected": remaining_selected,
        "remaining_in_all_plan": remaining_all,
        "offline_selftest": selftest,
        "stages": state["completed_stages"],
        "failed_stages": state["failed_stages"],
        "quick_deterministic_verification": ver,
    }

    run_report_path = run_dir / "r28_run_report.json"
    run_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n[SUMMARY] run_dir={run_dir} | completed={len(completed_ids)}/{len(plan)} | "
        f"det_match={ver['deterministic_exact_match']}/{ver['deterministic_checked']} | "
        f"det_mismatch={len(ver['deterministic_mismatch'])} | remaining_selected={len(remaining_selected)}",
        flush=True,
    )
    if failure_stage is not None or ver["deterministic_mismatch"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

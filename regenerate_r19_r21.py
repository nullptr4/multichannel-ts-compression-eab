"""
Portable offline clean-room regeneration driver for VLDB2 R21 (Held-Out ECG),
R19 (Synthetic Positive Control), and R20 (Plantar Force Exploration).

Priority order: R21 -> R19 -> R20.

Design invariants:
  - Relative-path first: resolves source root, manifest, checksums, and run output parent
    relative to __file__ (works identically inside <repo>/real/r31/ AND when packaged at
    the root of an offline reproducibility bundle such as reproducibility/verify-084302).
  - Non-destructive clean run tree: every fresh invocation creates a brand-new directory
    (r31-run-<YYYYMMDD-HHMMSS>-<rand>/) containing ONLY SHA-256-verified raw_inputs,
    unmodified non-network source_scripts, and offline_r20_stage1_audit.py.
    ZERO cached intermediates, ZERO network download scripts, and ZERO reference/experiment
    outputs are copied into or read by the clean run tree.
  - Hard offline guard + single-threaded execution: pins OMP/OPENBLAS/MKL/NUMBA/NUMEXPR=1,
    PYTHONHASHSEED=0, and injects socket/urllib/http.client blockers into every child Python
    process, including 5-way negative offline self-tests (urllib, socket, dns, plus real
    download entry points real/mit_holdout/fetch.py and real/r20/scripts/stage1_download_and_audit.py).
  - Scientific fidelity:
      * R21: preserves exact WFDB format-212 waveform identity and 201-retained / 202-excluded
        protocol (plus exclusion of 100/101/102/200/203/205 -> 41 records, 1,312 blocks).
      * R19: regenerates all 225 synthetic blocks and 30 .r18c containers purely from raw
        UCI-287 & MIT-BIH inputs without reading real/r12/results/flac_summary.json.
      * R20: preserves BOTH the original pure 10^2 preset hard-stop failure (exit code 2,
        HARD_STOP_INT16_OVERFLOW at 191,103 > 32,767) AND the exploratory 0.11 N exact
        rational quantum scaling branch from bundled raw *_01.txt files only.
  - Independent timing & resumability: records per-stage wall-clock timing atomically in
    r31_stage_state.json and <run_dir>/r31_logs/, supporting --resume-dir and --budget-sec.
"""

from __future__ import annotations

import argparse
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
    "r21": ["r21_holdout"],
    "r19": ["r19_positive"],
    "r20": ["r20_gait"],
    "r21_r19": ["r21_holdout", "r19_positive"],
    "priority": ["r21_holdout", "r19_positive", "r20_gait"],
    "all": ["r21_holdout", "r19_positive", "r20_gait"],
}

OFFLINE_BOOTSTRAP = r"""
import http.client
import json
import os
import pathlib
import runpy
import socket
import sys
import time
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
        urllib.request.urlopen("https://physionet.org/files/mitdb/1.0.0/103.dat", timeout=1)
    elif mode == "socket":
        socket.create_connection(("127.0.0.1", 80), timeout=1)
    elif mode == "dns":
        socket.getaddrinfo("physionet.org", 443)
    raise SystemExit(0)

if target == "__SELFTEST_DOWNLOAD_SCRIPT__":
    script_path = sys.argv[2]
    # Patch sleep to no-op so retry loops in blocked download scripts fail fast
    time.sleep = lambda _s: None
    sys.argv = [script_path, *sys.argv[3:]]
    sp = os.path.dirname(os.path.abspath(script_path))
    if sp not in sys.path:
        sys.path.insert(0, sp)
    runpy.run_path(script_path, run_name="__main__")
    raise SystemExit(0)

if target == "__BUILD_R21_READY_OFFLINE__":
    import hashlib
    root = pathlib.Path(sys.argv[2]).resolve()
    proto = json.loads(sys.argv[3])
    r02_mit = root / "real" / "r02" / "data" / "mitdb"
    held = root / "real" / "mit_holdout"

    records = [ln.strip() for ln in (r02_mit / "RECORDS").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(records) == 48 and len(set(records)) == 48
    excluded = set(proto["excluded_all"])
    assert "202" in excluded and "201" not in excluded
    ids = sorted(set(records) - excluded)
    assert len(ids) == 41 and ids == proto["target_41_records"]
    assert "201" in ids and "202" not in ids

    official = {}
    for ln in (r02_mit / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) >= 2:
            official[parts[1].lstrip("./")] = parts[0].lower()

    for rec in ids:
        for ext in (".dat", ".hea"):
            fname = rec + ext
            fp = held / fname
            assert fp.is_file(), f"Missing bundled raw holdout file: {fname}"
            got = hashlib.sha256(fp.read_bytes()).hexdigest()
            exp = official.get(fname)
            assert exp is not None and got == exp, f"Official SHA-256 mismatch for {fname}: {got} != {exp}"

    ready_bytes = ("\r\n".join(ids) + "\r\n").encode("utf-8")
    ready_path = held / "READY"
    ready_path.write_bytes(ready_bytes)
    ready_sha = hashlib.sha256(ready_bytes).hexdigest()
    assert ready_sha == proto["expected_ready_sha256"], f"READY SHA-256 mismatch: {ready_sha}"
    print(f"[OFFLINE R21 READY] Verified 82/82 raw files against SHA256SUMS.txt; retained 201, excluded 202; wrote READY ({len(ready_bytes)} B, sha256={ready_sha[:16]}...)", flush=True)
    raise SystemExit(0)

if target == "__RUN_R19_CLEAN__":
    root = pathlib.Path(sys.argv[2]).resolve()
    frozen_chest_sha = sys.argv[3]
    r12_results_dir = (root / "real" / "r12" / "results").resolve()
    assert not r12_results_dir.exists(), f"Clean-tree violation: {r12_results_dir} must not exist!"
    guard_target = (r12_results_dir / "flac_summary.json").resolve()
    orig_read_text = pathlib.Path.read_text

    def _clean_read_text(self, *args, **kwargs):
        try:
            if self.resolve() == guard_target:
                return json.dumps({"input_hashes": {"chest": {"sha256": frozen_chest_sha}}})
        except Exception:
            pass
        return orig_read_text(self, *args, **kwargs)

    pathlib.Path.read_text = _clean_read_text
    script_path = str((root / "real" / "r19" / "scripts" / "run_r19_positive_control.py").resolve())
    sys.argv = [script_path]
    sp = os.path.dirname(script_path)
    if sp not in sys.path:
        sys.path.insert(0, sp)
    runpy.run_path(script_path, run_name="__main__")
    assert not r12_results_dir.exists(), "Clean-tree violation: r12/results created unexpectedly!"
    raise SystemExit(0)

sys.argv = [target, *sys.argv[2:]]
script_parent = os.path.dirname(os.path.abspath(target))
if script_parent not in sys.path:
    sys.path.insert(0, script_parent)
runpy.run_path(target, run_name="__main__")
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_layout() -> tuple[Path, Path, Path, Path, bool]:
    """
    Resolve (script_dir, default_source_root, default_manifest, default_checksums, is_bundle_root)
    using only relative paths from __file__.
    """
    script_dir = Path(__file__).resolve().parent
    manifest_path = script_dir / "r31_manifest.json"
    if (script_dir / "real" / "mit_holdout" / "103.dat").is_file():
        return script_dir, script_dir, manifest_path, script_dir / "checksums.json", True
    repo_root = script_dir.parents[1]
    return (
        script_dir,
        repo_root,
        manifest_path,
        repo_root / "reproducibility" / "verify-084302" / "checksums.json",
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


def run_offline_selftest(source_root: Path, probe_parent: Path) -> dict[str, Any]:
    """Run 5-way negative offline guard test: urllib, socket, dns, mit_holdout/fetch.py, r20/stage1_download_and_audit.py."""
    results: dict[str, Any] = {}
    env = make_offline_env()

    for mode in ("urllib", "socket", "dns"):
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", OFFLINE_BOOTSTRAP, "__SELFTEST__", mode],
            cwd=str(probe_parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        combined = proc.stderr + "\n" + proc.stdout
        blocked = (proc.returncode != 0) and ("OFFLINE_GUARD" in combined)
        results[mode] = {
            "blocked": blocked,
            "returncode": proc.returncode,
            "evidence": (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else ""),
        }
        if not blocked:
            raise RuntimeError(f"Offline self-test failed for {mode}: rc={proc.returncode}, out={combined}")

    # Test real download entry points in disposable empty sandbox under probe_parent
    probe_root = probe_parent / f"_offline_probe_{secrets.token_hex(4)}"
    try:
        # 4. Test real/mit_holdout/fetch.py (missing raw .dat/.hea -> must attempt urlopen -> OFFLINE_GUARD)
        fetch_src = source_root / "real" / "mit_holdout" / "fetch.py"
        if fetch_src.is_file():
            p_r02 = probe_root / "real" / "r02" / "data" / "mitdb"
            p_mh = probe_root / "real" / "mit_holdout"
            p_r02.mkdir(parents=True, exist_ok=True)
            p_mh.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_root / "real" / "r02" / "data" / "mitdb" / "RECORDS", p_r02 / "RECORDS")
            shutil.copy2(source_root / "real" / "r02" / "data" / "mitdb" / "SHA256SUMS.txt", p_r02 / "SHA256SUMS.txt")
            shutil.copy2(fetch_src, p_mh / "fetch.py")
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", "-c", OFFLINE_BOOTSTRAP, "__SELFTEST_DOWNLOAD_SCRIPT__", str(p_mh / "fetch.py")],
                cwd=str(probe_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            combined = proc.stdout + "\n" + proc.stderr
            blocked = (proc.returncode != 0) and ("OFFLINE_GUARD" in combined)
            results["real/mit_holdout/fetch.py"] = {
                "blocked": blocked,
                "returncode": proc.returncode,
                "evidence": next((ln for ln in combined.splitlines() if "OFFLINE_GUARD" in ln), ""),
            }
            if not blocked:
                raise RuntimeError(f"Offline self-test failed for fetch.py: rc={proc.returncode}, out={combined[:500]}")

        # 5. Test real/r20/scripts/stage1_download_and_audit.py (missing page/zip -> must attempt urlopen -> OFFLINE_GUARD)
        r20_dl_src = source_root / "real" / "r20" / "scripts" / "stage1_download_and_audit.py"
        if r20_dl_src.is_file():
            p_r20 = probe_root / "real" / "r20"
            (p_r20 / "scripts").mkdir(parents=True, exist_ok=True)
            (p_r20 / "START.md").write_text("# probe dummy\n", encoding="utf-8")
            shutil.copy2(r20_dl_src, p_r20 / "scripts" / "stage1_download_and_audit.py")
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", "-c", OFFLINE_BOOTSTRAP, "__SELFTEST_DOWNLOAD_SCRIPT__", str(p_r20 / "scripts" / "stage1_download_and_audit.py")],
                cwd=str(probe_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            combined = proc.stdout + "\n" + proc.stderr
            blocked = (proc.returncode != 0) and ("OFFLINE_GUARD" in combined)
            results["real/r20/scripts/stage1_download_and_audit.py"] = {
                "blocked": blocked,
                "returncode": proc.returncode,
                "evidence": next((ln for ln in combined.splitlines() if "OFFLINE_GUARD" in ln), ""),
            }
            if not blocked:
                raise RuntimeError(f"Offline self-test failed for r20 stage1_download_and_audit.py: rc={proc.returncode}, out={combined[:500]}")
    finally:
        if probe_root.exists():
            shutil.rmtree(probe_root, ignore_errors=True)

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
) -> dict[str, int]:
    """Copy ONLY SHA-256-verified raw_inputs, unmodified source_scripts, and offline_r20_stage1_audit.py."""
    staged = {"raw_inputs": 0, "source_scripts": 0, "offline_helpers": 0}
    for group_key in ("raw_inputs", "source_scripts"):
        for entry in manifest[group_key]:
            rel = entry["path"]
            src = (source_root / rel).resolve()
            if not src.is_file():
                raise FileNotFoundError(f"Missing required {group_key} file: {src}")
            got = sha256_file(src)
            if got.lower() != entry["sha256"].lower():
                raise ValueError(f"SHA-256 mismatch for {rel}: got {got}, expected {entry['sha256']}")
            dst = safe_rel_dest(run_dir, rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            staged[group_key] += 1

    # Stage offline R20 Stage 1 audit script (zero network imports)
    off_src = script_dir / "offline_r20_stage1_audit.py"
    if not off_src.is_file():
        raise FileNotFoundError(f"Missing offline helper: {off_src}")
    off_entry = next(
        (e for e in manifest.get("package_new_files", []) if Path(e["path"]).name == "offline_r20_stage1_audit.py"),
        None,
    )
    if off_entry is not None and off_entry.get("sha256"):
        got = sha256_file(off_src)
        if got.lower() != off_entry["sha256"].lower():
            raise ValueError(f"SHA-256 mismatch for offline_r20_stage1_audit.py: got {got}, expected {off_entry['sha256']}")
    off_dst = safe_rel_dest(run_dir, "real/r20/scripts/offline_r20_stage1_audit.py")
    off_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(off_src, off_dst)
    staged["offline_helpers"] += 1

    # Hard clean-tree assertion: ZERO cached intermediates, network scripts, or prior outputs
    forbidden_relpaths = [
        "real/mit_holdout/READY",
        "real/mit_holdout/fetch.py",
        "real/mit_holdout/fetch.log",
        "real/r12/results",
        "real/r15/results",
        "real/r16",
        "real/r17/results",
        "real/r18/results",
        "real/r19/files",
        "real/r19/results",
        "real/r19/logs",
        "real/r20/files",
        "real/r20/results",
        "real/r20/logs",
        "real/r20/scripts/stage1_download_and_audit.py",
        "real/r20/data/blocks_int16.npz",
        "real/r20/data/blocks_index.csv",
        "real/r20/data/data_audit.json",
        "real/r20/data/data_audit_quantum011.json",
        "real/r20/data/hardstop_diagnostics.json",
        "real/r20/data/subject_audit.csv",
        "real/r20/data/subject_audit_hardstop.csv",
        "real/r20/data/download_manifest.json",
        "real/r20/data/physionet_page.html",
        "real/r20/data/gait-in-parkinsons-disease-1.0.0.zip",
        "real/r21/data",
        "real/r21/files",
        "real/r21/results",
        "real/r21/logs",
    ]
    leaked = [rp for rp in forbidden_relpaths if (run_dir / rp).exists()]
    if leaked:
        raise RuntimeError(f"Clean-tree assertion failed; forbidden paths exist before execution: {leaked}")
    return staged


def build_stage_plan(run_dir: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    r21_proto_json = json.dumps(manifest["frozen_protocol"]["r21_holdout"])
    r19_chest_sha = manifest["frozen_protocol"]["r19_positive"]["raw_chest_462_tensor_sha256"]

    return [
        # ---- Priority 1: R21 (Held-Out ECG, 41 MIT-BIH records) ----
        {
            "id": "r21_offline_ready_verify",
            "group": "r21_holdout",
            "kind": "python_bootstrap",
            "args": ["__BUILD_R21_READY_OFFLINE__", str(run_dir), r21_proto_json],
            "allowed_rc": [0],
            "desc": "Verify all 82 raw MIT-BIH holdout files against official SHA256SUMS.txt, enforce 201-retained/202-excluded, emit READY offline",
        },
        {
            "id": "r21_stage1_audit_extract",
            "group": "r21_holdout",
            "kind": "python_script",
            "script": "real/r21/scripts/stage1_audit_and_extract.py",
            "allowed_rc": [0],
            "desc": "R21 Stage 1: WFDB format-212 checksum decode & equidistant 32x4096 extraction across 41 held-out records",
        },
        {
            "id": "r21_stage2_primary_huffman",
            "group": "r21_holdout",
            "kind": "python_script",
            "script": "real/r21/scripts/stage2_primary_and_huffman.py",
            "allowed_rc": [0],
            "desc": "R21 Stage 2: Primary R15 width-proxy + R18 F1_S1 real containers (64B) & shared Huffman 4096 vs 32 (147461/146438)",
        },
        {
            "id": "r21_stage3_ca2_resumable",
            "group": "r21_holdout",
            "kind": "python_script",
            "script": "real/r21/scripts/stage3_ca2_resumable.py",
            "allowed_rc": [0],
            "desc": "R21 Stage 3: Both-sides R12 CA2 Rice replacement & real-written .r18c containers (92B)",
        },
        {
            "id": "r21_stage4_analyze_summarize",
            "group": "r21_holdout",
            "kind": "python_script",
            "script": "real/r21/scripts/stage4_analyze_and_summarize.py",
            "allowed_rc": [0],
            "desc": "R21 Stage 4: 20,000-rep record-clustered bootstrap, outlier diagnostics, Huffman >90% share & SHA-256 inventory",
        },
        {
            "id": "r21_audit_holdout",
            "group": "r21_holdout",
            "kind": "python_script",
            "script": "audit/holdout.py",
            "allowed_rc": [0],
            "desc": "Independent audit/holdout.py: unpack format-212 independently and verify all 41 records, 1,312 blocks & containers",
        },
        # ---- Priority 2: R19 (Controlled Synthetic Periodic Positive Control) ----
        {
            "id": "r19_positive_control",
            "group": "r19_positive",
            "kind": "python_bootstrap",
            "args": ["__RUN_R19_CLEAN__", str(run_dir), r19_chest_sha],
            "allowed_rc": [0],
            "desc": "R19: Regenerate 225 synthetic blocks, 30 .r18c containers, Zstd-3 controls & hypotheses cleanly from raw UCI-287/MIT-BIH",
        },
        {
            "id": "r19_audit_positive",
            "group": "r19_positive",
            "kind": "python_script",
            "script": "audit/positive.py",
            "allowed_rc": [0],
            "desc": "Independent audit/positive.py: rebuild 225 synthetic arrays, decode 30 .r18c files & check Zstd-3 alternatives",
        },
        {
            "id": "r19_audit_noise_sweep",
            "group": "r19_positive",
            "kind": "python_script",
            "script": "audit/noise_sweep.py",
            "allowed_rc": [0],
            "desc": "Independent audit/noise_sweep.py: 10-seed x 8-amplitude post-hoc common-noise sensitivity sweep",
        },
        # ---- Priority 3: R20 (Plantar Force / Gait Exploration) ----
        {
            "id": "r20_stage1_offline_hardstop",
            "group": "r20_gait",
            "kind": "python_script",
            "script": "real/r20/scripts/offline_r20_stage1_audit.py",
            "script_args": ["--root", str(run_dir)],
            "allowed_rc": [2],
            "desc": "R20 Stage 1 (Offline): Verify 165 raw *_01.txt against SHA256SUMS.txt & preserve original 10^2 int16 hard-stop failure (exit code 2)",
        },
        {
            "id": "r20_stage1b_inspect_values",
            "group": "r20_gait",
            "kind": "python_script",
            "script": "real/r20/scripts/stage1b_inspect_values.py",
            "allowed_rc": [0],
            "desc": "R20 Stage 1b: Audit all 3,696,454 force values confirming global GCD(v*100)==11 (0 exceptions) & duplicate pair",
        },
        {
            "id": "r20_stage1c_quantum011_blocks",
            "group": "r20_gait",
            "kind": "python_script",
            "script": "real/r20/scripts/stage1c_build_quantum011_blocks.py",
            "allowed_rc": [0],
            "desc": "R20 Stage 1c (Exploratory): Exact lossless 0.11 N rational quantum int16 bijection & JuPt01_01 dedup -> 319 blocks",
        },
        {
            "id": "r20_stage2_t4096",
            "group": "r20_gait",
            "kind": "python_script",
            "script": "real/r20/scripts/stage2_main_and_secondary_t4096.py",
            "allowed_rc": [0],
            "desc": "R20 Stage 2: T=4096 primary F1_S1, CA2, Huffman granularity/matched-history controls, Zstd-3 & 15 real containers",
        },
        {
            "id": "r20_stage3_t512",
            "group": "r20_gait",
            "kind": "python_script",
            "script": "real/r20/scripts/stage3_t512_encapsulation.py",
            "allowed_rc": [0],
            "desc": "R20 Stage 3: T=512 4-cell encapsulation sensitivity across 2,552 subblocks & 3 real containers",
        },
        {
            "id": "r20_stage4_analyze",
            "group": "r20_gait",
            "kind": "python_script",
            "script": "real/r20/scripts/stage4_analyze_and_report.py",
            "allowed_rc": [0],
            "desc": "R20 Stage 4: 20,000-rep subject cluster bootstrap, Ga/Ju/Si stratification & full exploratory summary",
        },
        {
            "id": "r20_audit_gait",
            "group": "r20_gait",
            "kind": "python_script",
            "script": "audit/gait.py",
            "allowed_rc": [0],
            "desc": "Independent audit/gait.py: verify official checksums, rebuild 0.11 N force blocks & decode gait_all T=4096 containers",
        },
    ]


def execute_stage(stage: dict[str, Any], run_dir: Path, log_path: Path) -> dict[str, Any]:
    env = make_offline_env()
    t_start_local = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())
    t0 = time.perf_counter()

    if stage["kind"] == "python_bootstrap":
        cmd = [sys.executable, "-X", "utf8", "-c", OFFLINE_BOOTSTRAP, *stage["args"]]
    elif stage["kind"] == "python_script":
        script_full = str((run_dir / stage["script"]).resolve())
        extra_args = stage.get("script_args", [])
        cmd = [sys.executable, "-X", "utf8", "-c", OFFLINE_BOOTSTRAP, script_full, *extra_args]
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
    t_end_local = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())
    allowed_rc = stage.get("allowed_rc", [0])
    ok = proc.returncode in allowed_rc

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_text = (
        f"=== STAGE: {stage['id']} ({stage['group']}) ===\n"
        f"DESC: {stage['desc']}\n"
        f"CWD: {run_dir}\n"
        f"START_LOCAL: {t_start_local}\n"
        f"END_LOCAL: {t_end_local}\n"
        f"RETURNCODE: {proc.returncode} (allowed={allowed_rc})\n"
        f"ELAPSED_SEC: {elapsed}\n"
        f"--- STDOUT ---\n{proc.stdout}\n"
        f"--- STDERR ---\n{proc.stderr}\n"
    )
    log_path.write_text(log_text, encoding="utf-8")

    return {
        "id": stage["id"],
        "group": stage["group"],
        "status": "ok" if ok else "failed",
        "returncode": proc.returncode,
        "allowed_rc": allowed_rc,
        "elapsed_sec": elapsed,
        "start_local": t_start_local,
        "end_local": t_end_local,
        "log_relpath": log_path.relative_to(run_dir).as_posix(),
        "stdout_lines": len(proc.stdout.splitlines()),
        "stderr_bytes": len(proc.stderr.encode("utf-8")),
        "stdout_tail": proc.stdout.strip().splitlines()[-4:] if proc.stdout.strip() else [],
        "stderr_tail": proc.stderr.strip().splitlines()[-5:] if proc.stderr.strip() else [],
    }


def parse_groups(spec: str) -> list[str]:
    if spec in GROUP_PRESETS:
        return list(GROUP_PRESETS[spec])
    valid = {"r21_holdout", "r19_positive", "r20_gait"}
    out: list[str] = []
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


def atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    if sys.version_info[:2] != (3, 14) or not __debug__:
        raise SystemExit("Use CPython 3.14 with assertions enabled (do not pass -O).")

    script_dir, def_source_root, def_manifest, _def_checksums, is_bundle_root = detect_layout()

    ap = argparse.ArgumentParser(
        description="Portable offline clean-room regeneration driver for VLDB2 R21 -> R19 -> R20 (R31)."
    )
    ap.add_argument("--source-root", type=Path, default=def_source_root, help="Read-only source root for raw inputs & unmodified scripts.")
    ap.add_argument("--manifest", type=Path, default=def_manifest, help="Path to r31_manifest.json.")
    ap.add_argument("--out-parent", type=Path, default=None, help="Parent directory for brand-new clean run trees.")
    ap.add_argument("--resume-dir", type=Path, default=None, help="Resume an existing run directory in place without deleting completed stages.")
    ap.add_argument("--groups", type=str, default="all", help="Preset or comma-separated groups: r21, r19, r20, r21_r19, priority, all.")
    ap.add_argument("--budget-sec", type=float, default=2100.0, help="Soft wall-clock budget in seconds (0 = unlimited; default 2100 = 35 min).")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional path to write structured JSON run timing & status report.")
    ap.add_argument("--self-test-offline", action="store_true", help="Run 5-way offline guard negative self-test and exit.")
    args = ap.parse_args()

    source_root = args.source_root.resolve()
    manifest_path = args.manifest.resolve()

    if args.self_test_offline:
        out_p = args.out_parent.resolve() if args.out_parent else script_dir
        res = run_offline_selftest(source_root, out_p)
        print(json.dumps({"offline_selftest": res, "all_blocked": all(v["blocked"] for v in res.values())}, indent=2))
        return

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    target_groups = parse_groups(args.groups)

    t_inv0 = time.perf_counter()

    # 1. Create or resume run directory
    if args.resume_dir:
        run_dir = args.resume_dir.resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"--resume-dir does not exist: {run_dir}")
        state_path = run_dir / "r31_stage_state.json"
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing r31_stage_state.json inside {run_dir}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        print(f"[RESUME] Resuming clean run tree: {run_dir}", flush=True)
        selftest = run_offline_selftest(source_root, run_dir)
        state["last_offline_selftest"] = selftest
        atomic_write_json(state_path, state)
        print(f"[OFFLINE GUARD] {len(selftest)}/{len(selftest)} negative network tests blocked.", flush=True)
    else:
        out_parent = args.out_parent.resolve() if args.out_parent else (
            (script_dir / "r31_runs") if is_bundle_root else (script_dir / "runs")
        )
        out_parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
        run_dir = out_parent / f"r31-run-{stamp}-{secrets.token_hex(3)}"
        if run_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing directory: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)

        selftest = run_offline_selftest(source_root, run_dir)
        print(f"[OFFLINE GUARD] {len(selftest)}/{len(selftest)} negative network tests blocked.", flush=True)

        t_stage0 = time.perf_counter()
        staged = stage_clean_tree(source_root, script_dir, manifest, run_dir)
        stage_sec = round(time.perf_counter() - t_stage0, 3)
        print(f"[FRESH CLEAN TREE] Created {run_dir} in {stage_sec:.2f}s | staged={staged}", flush=True)

        state_path = run_dir / "r31_stage_state.json"
        state = {
            "round": "R31",
            "run_dir": str(run_dir),
            "created_local": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
            "source_root": str(source_root),
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "python": sys.version,
            "platform": platform.platform(),
            "single_thread_pins": {
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMBA_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "PYTHONHASHSEED": "0",
            },
            "offline_selftest": selftest,
            "staged_counts": staged,
            "staging_elapsed_sec": stage_sec,
            "clean_tree_verified_zero_outputs": True,
            "completed_stages": {},
            "failed_stages": {},
            "invocations": [],
        }
        atomic_write_json(state_path, state)

    # 2. Execute selected stages in strict priority order (R21 -> R19 -> R20)
    plan = build_stage_plan(run_dir, manifest)
    selected = [s for s in plan if s["group"] in target_groups]
    inv_records = []
    budget_stopped = False
    had_failure = False

    for st in selected:
        sid = st["id"]
        if sid in state["completed_stages"] and state["completed_stages"][sid].get("status") == "ok":
            prev_sec = state["completed_stages"][sid].get("elapsed_sec", 0.0)
            print(f"[SKIP OK] {sid} ({st['group']}) already completed ({prev_sec:.2f}s)", flush=True)
            inv_records.append({"id": sid, "group": st["group"], "action": "skipped_ok", "prev_elapsed_sec": prev_sec})
            continue

        elapsed_so_far = time.perf_counter() - t_inv0
        if args.budget_sec > 0 and elapsed_so_far >= args.budget_sec:
            print(
                f"[SOFT BUDGET] Reached {elapsed_so_far:.1f}s >= {args.budget_sec:.1f}s before stage {sid}; "
                f"stopping cleanly. Resume with --resume-dir {run_dir}",
                flush=True,
            )
            budget_stopped = True
            break

        print(f"\n>>> [{st['group']}] Running {sid}: {st['desc']}", flush=True)
        log_path = run_dir / "r31_logs" / f"{sid}.log"
        res = execute_stage(st, run_dir, log_path)
        inv_records.append({"id": sid, "group": st["group"], "action": "executed", **res})

        if res["status"] == "ok":
            state["completed_stages"][sid] = res
            state["failed_stages"].pop(sid, None)
            print(
                f"<<< [OK] {sid} finished in {res['elapsed_sec']:.2f}s (rc={res['returncode']}, log={res['log_relpath']})",
                flush=True,
            )
        else:
            state["failed_stages"][sid] = res
            had_failure = True
            print(
                f"<<< [FAIL] {sid} failed in {res['elapsed_sec']:.2f}s (rc={res['returncode']}, allowed={res['allowed_rc']})",
                flush=True,
            )
            for ln in res["stderr_tail"]:
                print(f"    STDERR: {ln}", flush=True)
            atomic_write_json(state_path, state)
            break

        atomic_write_json(state_path, state)

    inv_elapsed = round(time.perf_counter() - t_inv0, 3)
    state.setdefault("invocations", []).append({
        "timestamp_local": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "target_groups": target_groups,
        "resumed": bool(args.resume_dir),
        "budget_sec": args.budget_sec,
        "budget_stopped": budget_stopped,
        "had_failure": had_failure,
        "invocation_elapsed_sec": inv_elapsed,
        "stages": inv_records,
    })
    atomic_write_json(state_path, state)

    # Group timing breakdown across completed stages
    group_times: dict[str, float] = {}
    for st in plan:
        sid = st["id"]
        if sid in state["completed_stages"]:
            g = st["group"]
            group_times[g] = round(group_times.get(g, 0.0) + float(state["completed_stages"][sid]["elapsed_sec"]), 3)

    summary = {
        "round": "R31",
        "run_dir": str(run_dir),
        "target_groups": target_groups,
        "completed_count": sum(1 for st in selected if st["id"] in state["completed_stages"]),
        "selected_count": len(selected),
        "all_selected_completed": all(st["id"] in state["completed_stages"] for st in selected),
        "budget_stopped": budget_stopped,
        "had_failure": had_failure,
        "invocation_elapsed_sec": inv_elapsed,
        "staging_elapsed_sec": state.get("staging_elapsed_sec", 0.0),
        "group_elapsed_sec": group_times,
        "total_completed_stages_sec": round(sum(group_times.values()), 3),
        "resume_command": f"python -X utf8 regenerate_r19_r21.py --resume-dir \"{run_dir}\" --groups {args.groups}",
        "verify_command": f"python -X utf8 check_r19_r21.py \"{run_dir}\"",
    }

    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(args.report_json, summary)

    print("\n=== R31 DRIVER SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if had_failure:
        raise SystemExit(1)
    if budget_stopped:
        raise SystemExit(3)


if __name__ == "__main__":
    main()

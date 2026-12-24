"""
R20 One-Shot Relative-Path Reproduction Driver (from already-downloaded official zip or fresh download).

Usage (from repo root <repo_root>):
  python real/r20/scripts/run_all_r20.py
"""

import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
R20_DIR = SCRIPT_DIR.parent
REPO_ROOT = R20_DIR.parents[1]


def run_step(rel_script: str, allowed_rc=(0,)):
    cmd = [sys.executable, rel_script]
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if res.returncode not in allowed_rc:
        raise SystemExit(f"Step {rel_script} failed with exit code {res.returncode}")
    print(f"<<< Finished {rel_script} (rc={res.returncode})", flush=True)


def main():
    # Stage 1 exits with code 2 on pure 10^2 int16 overflow (expected hard-stop record in data_audit.json)
    run_step("real/r20/scripts/stage1_download_and_audit.py", allowed_rc=(0, 2))
    run_step("real/r20/scripts/stage1b_inspect_values.py", allowed_rc=(0,))
    run_step("real/r20/scripts/stage1c_build_quantum011_blocks.py", allowed_rc=(0,))
    run_step("real/r20/scripts/stage2_main_and_secondary_t4096.py", allowed_rc=(0,))
    run_step("real/r20/scripts/stage3_t512_encapsulation.py", allowed_rc=(0,))
    run_step("real/r20/scripts/stage4_analyze_and_report.py", allowed_rc=(0,))
    print("\n=== R20 Full Reproduction Complete ===", flush=True)


if __name__ == "__main__":
    main()

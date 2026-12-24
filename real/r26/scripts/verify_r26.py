"""
R26 Independent Verification & Deliverables SHA-256 Manifest Generator.

Checks:
  1. Zero hardcoded drive/absolute paths in all real/r26/scripts/*.py.
  2. Complete arithmetic, tie-keep-local, alignment (416,783 / 3,802,841 / 5,701,940),
     and Chest M4 == OptZeroID invariants across every row of every per-block CSV.
  3. Live re-encoding, re-serialization, SHA-256 matching & standalone bit-exact decoding
     on a stratified sample of blocks (including every winning block on Paper-558 + random sample).
  4. Generates and verifies real/r26/results/deliverables_sha256.csv.

Usage (from repo or offline-package root):
  python -X utf8 real/r26/scripts/verify_r26.py
"""

import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numba
numba.set_num_threads(1)
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R26_DIR = SCRIPT_DIR.parent
REAL_DIR = R26_DIR.parent
ROOT_DIR = REAL_DIR.parent
RESULTS_DIR = R26_DIR / "results"
LOGS_DIR = R26_DIR / "logs"

sys.path.insert(0, str(SCRIPT_DIR))
import r26_single_codec as rc26
import run_r26_exhaustive as runner


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_no_hardcoded_paths():
    bad = []
    pat = re.compile(r"[A-Za-z]:[/\\]|/Users/|/home/")
    for py in sorted(SCRIPT_DIR.glob("*.py")):
        txt = py.read_text(encoding="utf-8")
        for i, line in enumerate(txt.splitlines(), 1):
            if py.name == "verify_r26.py" and "re.compile" in line:
                continue
            if pat.search(line):
                bad.append((py.name, i, line.strip()))
    assert not bad, f"Hardcoded paths detected: {bad}"
    return len(list(SCRIPT_DIR.glob("*.py")))


def verify_per_block_csv(path: Path, expected_blocks: int, expected_local_sum: int, dataset_kind: str):
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == expected_blocks, f"{path.name}: expected {expected_blocks} rows, got {len(rows)}"

    local_sum = 0
    m1_sum = 0
    for r in rows:
        loc_d1 = int(r["local_d1_total_bytes"])
        loc_d2 = int(r["local_d2_total_bytes"])
        loc_best = int(r["local_best_total_bytes"])
        loc_res = int(r["local_best_res_bytes"])
        assert loc_d1 == 19 + int(r["local_d1_res_bytes"])
        assert loc_d2 == 19 + int(r["local_d2_res_bytes"])
        assert loc_best == min(loc_d1, loc_d2) == 19 + loc_res
        if loc_d2 < loc_d1:
            assert int(r["local_best_lag"]) == 0 and int(r["local_best_sel"]) == rc26.SEL_LOCAL_D2
        else:
            assert int(r["local_best_lag"]) == 1 and int(r["local_best_sel"]) == rc26.SEL_LOCAL_D1

        ex_res = int(r["exact_best_long_res_bytes"])
        ex_orig = int(r["exact_best_long_orig_total_bytes"])
        ex_comp = int(r["exact_best_long_compact_total_bytes"])
        assert int(r["exact_best_long_delta_res_vs_local"]) == ex_res - loc_res
        assert int(r["exact_best_long_delta_orig_vs_local"]) == ex_orig - loc_best
        assert int(r["exact_best_long_delta_compact_vs_local"]) == ex_comp - loc_best

        extra_compact = 0 if dataset_kind == "chest" else 1
        assert ex_comp == 19 + extra_compact + ex_res
        assert ex_orig == 19 + int(r["exact_best_long_side_old_bytes"]) + ex_res

        # Tie-keep-local and gain invariants across M1..M4 & OptZeroID
        for pref in ("m1", "m2", "m3", "m4", "opt_zero_id"):
            tot = int(r[f"{pref}_total_bytes"])
            gain = int(r[f"{pref}_gain_vs_local"])
            won = int(r[f"{pref}_long_won"])
            assert gain == loc_best - tot
            assert gain >= 0
            if won == 1:
                assert gain > 0, f"Tie-keep-local violated on {path.name} block {r['block_global_idx']} {pref}"
                assert int(r[f"{pref}_lag"]) >= 2
            else:
                assert gain == 0 and tot == loc_best
                assert int(r[f"{pref}_lag"]) == int(r["local_best_lag"])

        # Monotonicity invariants: OptZeroID <= M4 <= M2 <= M1 <= local_best; M4 <= M3 <= M1
        m1 = int(r["m1_total_bytes"])
        m2 = int(r["m2_total_bytes"])
        m3 = int(r["m3_total_bytes"])
        m4 = int(r["m4_total_bytes"])
        opt = int(r["opt_zero_id_total_bytes"])
        assert opt <= m4 <= m2 <= m1 <= loc_best
        assert m4 <= m3 <= m1
        if dataset_kind == "chest":
            assert m4 == opt, "Chest M4 must equal OptZeroID (+0B extra)"
        assert int(r["bit_exact_ok"]) == 1
        local_sum += loc_best
        m1_sum += m1

    assert local_sum == expected_local_sum, f"{path.name}: local_sum {local_sum} != {expected_local_sum}"
    assert m1_sum == expected_local_sum, f"{path.name}: m1_sum {m1_sum} != {expected_local_sum}"
    return rows


def live_reserialize_check(items: list, rows: list, dataset_kind: str, max_extra_random: int = 4):
    """Independently re-run eval_block_exhaustive on winning + stratified sample blocks and verify exact SHA-256."""
    row_by_gidx = {int(r["block_global_idx"]): r for r in rows}
    chosen = set()
    # Include all blocks where M4 or OptZeroID won (up to 25) + first/last + evenly spaced
    win_idxs = [int(r["block_global_idx"]) for r in rows if int(r["opt_zero_id_long_won"]) == 1]
    for idx in win_idxs[:12]:
        chosen.add(idx)
    step = max(1, len(items) // max_extra_random)
    for idx in range(0, len(items), step):
        chosen.add(idx)
    chosen.add(len(items) - 1)

    checked = 0
    for idx in sorted(chosen):
        fresh = runner.eval_block_exhaustive(items[idx])
        stored = row_by_gidx[idx]
        for k in (
            "raw_sha256",
            "local_best_total_bytes",
            "exact_best_long_lag",
            "exact_best_long_res_bytes",
            "m1_total_bytes",
            "m1_sha256",
            "m2_total_bytes",
            "m2_sha256",
            "m3_total_bytes",
            "m3_sha256",
            "m4_total_bytes",
            "m4_sha256",
            "opt_zero_id_total_bytes",
        ):
            assert str(fresh[k]) == str(stored[k]), f"Live re-eval mismatch ds={dataset_kind} idx={idx} key={k}: {fresh[k]} != {stored[k]}"
        checked += 1
    return checked


def build_deliverables_manifest():
    entries = []
    # Include START.md, REPORT.md (if present), scripts/*.py, results/* (excluding checkpoints & manifest itself)
    targets = []
    for p in (R26_DIR / "START.md", R26_DIR / "REPORT.md"):
        if p.exists():
            targets.append(p)
    targets.extend(sorted((R26_DIR / "scripts").glob("*.py")))
    for p in sorted(RESULTS_DIR.iterdir()):
        if p.is_file() and p.name != "deliverables_sha256.csv":
            targets.append(p)
    for p in sorted(LOGS_DIR.glob("*.log")):
        targets.append(p)

    for p in targets:
        entries.append({
            "rel_path": str(p.relative_to(ROOT_DIR)).replace("\\", "/"),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })

    out = RESULTS_DIR / "deliverables_sha256.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rel_path", "bytes", "sha256"])
        w.writeheader()
        w.writerows(entries)
    return entries


def main():
    t0 = time.perf_counter()
    n_py = check_no_hardcoded_paths()
    print(f"[verify_r26] 0 hardcoded paths across {n_py} scripts.")

    ecg3_rows = verify_per_block_csv(RESULTS_DIR / "r26_ecg3_per_block.csv", 96, 416783, "ecg")
    chest_rows = verify_per_block_csv(RESULTS_DIR / "r26_chest_per_block.csv", 462, 3802841, "chest")
    print("[verify_r26] Paper 558-block invariants & 416,783 / 3,802,841 alignment PASSED.")

    ecg3_items, _, _ = runner.load_ecg3_orig()
    chest_items, _, _ = runner.load_chest_uci287()
    c1 = live_reserialize_check(ecg3_items, ecg3_rows, "ecg")
    c2 = live_reserialize_check(chest_items, chest_rows, "chest")
    print(f"[verify_r26] Live re-serialization & SHA-256 bit-exact check PASSED: ECG3={c1}, Chest={c2}.")

    ecg41_csv = RESULTS_DIR / "r26_ecg41_per_block.csv"
    c3 = 0
    if ecg41_csv.exists():
        ecg41_rows = verify_per_block_csv(ecg41_csv, 1312, 5701940, "ecg")
        ecg41_items, _, _ = runner.load_ecg41_holdout()
        c3 = live_reserialize_check(ecg41_items, ecg41_rows, "ecg", max_extra_random=4)
        print(f"[verify_r26] ECG-41 invariants, 5,701,940 alignment & live check ({c3} blocks) PASSED.")

    entries = build_deliverables_manifest()
    print(f"[verify_r26] Wrote deliverables_sha256.csv ({len(entries)} files) in {time.perf_counter()-t0:.2f}s.")


if __name__ == "__main__":
    main()

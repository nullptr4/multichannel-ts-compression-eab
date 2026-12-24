"""
Deep verification & offline-guard auditor for VLDB2 R28 (R12, R13, R14, R15).

Verifies every generated artifact in an isolated R28 run directory against:
  - reproducibility/verify-074516/checksums.json
  - reproducibility/verify-074516/expected/per_block_master.csv
  - read-only reference repo outputs (comparison-only, NEVER used as inputs)

Separates:
  1. Purely deterministic outputs -> strict SHA-256 byte-for-byte equality
     (and for blocks_int16.npz, BOTH file SHA-256 AND raw tensor bytes SHA-256).
  2. Timing-bearing / path-bearing outputs -> strips ONLY explicitly whitelisted
     timing/timestamp/path fields and asserts 100% exact equality on all remaining
     deterministic byte counts, headers, hashes, assertions, and mode counts.
  3. Negative offline-guard tests against the original repo's network scripts:
     - real/r13/scripts/stage1_download_and_audit.py::fetch_bytes
     - real/r14/scripts/fetch_sprintz.py::fetch_bytes
     - real/r02/scripts/task3_download_mitbih.py::download_url
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_CHECKSUMS = REPO_ROOT / "reproducibility" / "verify-074516" / "checksums.json"
DEFAULT_MANIFEST = SCRIPT_DIR / "r12_r15_manifest.json"
DEFAULT_OUT_DIR = SCRIPT_DIR / "results"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Exact whitelist of nondeterministic timing/path/environment keys stripped ONLY for timing-bearing JSONs
STRIP_JSON_KEYS = {
    # wall / CPU elapsed times
    "elapsed_sec",
    "elapsed_seconds",
    "total_script_sec",
    "warmup_sec_excluded",
    "timestamp_local",
    "timestamp_utc",
    "source_txt",
    # R12 FLAC timing fields inside flac_summary.json & flac_timing.json
    "enc_wall_ms_median",
    "dec_wall_ms_median",
    "enc_mb_s_median",
    "dec_mb_s_median",
    "enc_wall_ms_runs",
    "enc_wall_ms_mean",
    "enc_wall_ms_std",
    "enc_cpu_ms_median",
    "enc_throughput_mb_s_median",
    "dec_wall_ms_runs",
    "dec_wall_ms_mean",
    "dec_wall_ms_std",
    "dec_cpu_ms_median",
    "dec_throughput_mb_s_median",
    "wall_ms_including_spawn_and_verify",
    # R12 Rice timing inside assertions_summary.json
    "rice_timing",
    # R13 baselines_summary.json & analysis_summary.json timing
    "total_enc_s",
    "total_dec_s",
    "total_enc_prim_s",
    "total_enc_total_s",
    "total_dec_post_fb_s",
    # R14 sprintz_audit.json timing
    "total_enc_ms",
    "total_dec_ms",
    # R15 timing_summary.json timing sections
    "ops_timing",
    "cost_per_kib",
    "component_breakdown",
    "probe_ms_per_block",
    "probe_est_full_5rounds_sec",
    "interleaved_timing_elapsed_sec",
    "hardware_env",
}


def strip_json_nondet(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: strip_json_nondet(v) for k, v in obj.items() if k not in STRIP_JSON_KEYS}
    if isinstance(obj, list):
        return [strip_json_nondet(v) for v in obj]
    return obj


def stable_menu_summary(data):
    """Compare the full population, charges and verification, allowing runtime variation."""
    if data["timing_scope"] != "full_all_558_blocks":
        raise ValueError("Subsampled R15 timings cannot validate the paper")
    data["args"].pop("max_full_budget_sec")
    data.pop("stability")
    for ds, n in (("ECG", 96), ("chest", 462)):
        part=data["datasets"][ds]
        if part["n_blocks_timed"] != n:
            raise ValueError("Missing timed blocks")
        for op, values in part["ops"].items():
            for key in ("rounds_total_wall_ms", "rounds_total_cpu_ms"):
                times=values[key]
                if len(times)!=data["args"]["rounds"] or not all(math.isfinite(t) and (t>0 or (t==0 and key=="rounds_total_cpu_ms")) for t in times):
                    raise ValueError(f"Invalid times for {ds} {op}")
            part["ops"][op]={k:values[k] for k in ("n_blocks_timed","raw_bytes_timed")}
        savings=part["encoding_cost_per_kib_saved"]
        for key, values in savings.items():
            savings[key]={k:values[k] for k in ("saved_bytes","saved_kib")}
    return data


def diff_json_first(a: Any, b: Any, path: str = "$", max_diffs: int = 10) -> list[str]:
    diffs: list[str] = []

    def _walk(x: Any, y: Any, p: str):
        if len(diffs) >= max_diffs:
            return
        if type(x) is not type(y):
            if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) and not isinstance(y, bool):
                if abs(float(x) - float(y)) <= 1e-12:
                    return
            diffs.append(f"{p}: type {type(x).__name__}({x!r}) != {type(y).__name__}({y!r})")
            return
        if isinstance(x, dict):
            kx, ky = set(x.keys()), set(y.keys())
            for k in sorted(kx - ky):
                if len(diffs) < max_diffs:
                    diffs.append(f"{p}.{k}: extra key in generated")
            for k in sorted(ky - kx):
                if len(diffs) < max_diffs:
                    diffs.append(f"{p}.{k}: missing key in generated")
            for k in sorted(kx & ky):
                _walk(x[k], y[k], f"{p}.{k}")
        elif isinstance(x, list):
            if len(x) != len(y):
                diffs.append(f"{p}: len {len(x)} != {len(y)}")
                return
            for i, (xi, yi) in enumerate(zip(x, y)):
                _walk(xi, yi, f"{p}[{i}]")
        elif isinstance(x, float):
            if math.isnan(x) and math.isnan(y):
                return
            if abs(x - y) > 1e-12:
                diffs.append(f"{p}: {x!r} != {y!r}")
        else:
            if x != y:
                diffs.append(f"{p}: {x!r} != {y!r}")

    _walk(a, b, path)
    return diffs


def compare_csv_stripped(gen_p: Path, ref_p: Path, strip_cols: set[str]) -> dict[str, Any]:
    with gen_p.open("r", encoding="utf-8-sig", newline="") as fg:
        rg = list(csv.DictReader(fg))
        hg = list(rg[0].keys()) if rg else []
    with ref_p.open("r", encoding="utf-8-sig", newline="") as fr:
        rr = list(csv.DictReader(fr))
        hr = list(rr[0].keys()) if rr else []

    if hg != hr:
        return {"stable_exact_match": False, "reason": f"header mismatch: {hg} != {hr}"}
    if len(rg) != len(rr):
        return {"stable_exact_match": False, "reason": f"row count mismatch: {len(rg)} != {len(rr)}"}

    keep_cols = [c for c in hg if c not in strip_cols]
    mismatches = []
    timing_positive_ok = True
    for idx, (row_g, row_r) in enumerate(zip(rg, rr)):
        for c in keep_cols:
            if row_g[c] != row_r[c]:
                mismatches.append(f"row {idx} col {c}: gen={row_g[c]!r} != ref={row_r[c]!r}")
                if len(mismatches) >= 10:
                    break
        if len(mismatches) >= 10:
            break
        for c in strip_cols:
            if c in row_g:
                try:
                    # The producer uses INF exactly when no bytes were saved.
                    denominator = {"cost_ms_per_kib_b_vs_a": "saved_b_vs_a_bytes",
                                   "cost_ms_per_kib_a_vs_flac": "saved_a_vs_flac_bytes"}.get(c)
                    if denominator and int(row_g[denominator]) <= 0:
                        if row_g[c] != "INF" or row_r[c] != "INF":
                            timing_positive_ok = False
                        continue
                    val = float(row_g[c])
                    if not math.isfinite(val) or val < 0:
                        timing_positive_ok = False
                except ValueError:
                    timing_positive_ok = False

    return {
        "stable_exact_match": (len(mismatches) == 0),
        "n_rows": len(rg),
        "kept_columns_count": len(keep_cols),
        "stripped_timing_columns": sorted(strip_cols & set(hg)),
        "timing_values_finite_nonneg": timing_positive_ok,
        "first_mismatches": mismatches,
    }


def run_negative_network_script_tests(repo_root: Path) -> dict[str, Any]:
    """Import real repo network functions under hard offline guard and prove every call is blocked."""
    from regenerate_r12_r15 import OFFLINE_BOOTSTRAP, make_offline_env

    probes = {
        "r13_stage1_fetch_bytes": (
            "import sys; sys.path.insert(0, r'real/r13/scripts'); "
            "import stage1_download_and_audit as m; "
            "m.fetch_bytes('https://archive.ics.uci.edu/dataset/235/', timeout=2, retries=1)"
        ),
        "r14_fetch_sprintz_fetch_bytes": (
            "import sys; sys.path.insert(0, r'real/r14/scripts'); "
            "import fetch_sprintz as m; "
            "m.fetch_bytes('https://api.github.com/repos/dblalock/sprintz', timeout=2)"
        ),
        "r02_task3_download_url": (
            "import sys; sys.path.insert(0, r'real/r02/scripts'); "
            "import task3_download_mitbih as m; "
            "m.download_url('https://physionet.org/files/mitdb/1.0.0/RECORDS', r'real/r28/runs/_never_created.tmp')"
        ),
    }

    # Inject __EXEC__ handler right after target = sys.argv[1]
    assert 'target = sys.argv[1]' in OFFLINE_BOOTSTRAP
    wrapper = OFFLINE_BOOTSTRAP.replace(
        'target = sys.argv[1]',
        'target = sys.argv[1]\nif target == "__EXEC__":\n    exec(sys.argv[2], {})\n    raise SystemExit(0)',
        1,
    )
    env = make_offline_env()
    out = {}
    for name, code in probes.items():
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", wrapper, "__EXEC__", code],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        combined = proc.stderr + "\n" + proc.stdout
        blocked = (proc.returncode != 0) and ("OFFLINE_GUARD" in combined)
        out[name] = {
            "blocked": blocked,
            "returncode": proc.returncode,
            "error_line": combined.strip().splitlines()[-1] if combined.strip() else "",
        }
    return out


def main():
    ap = argparse.ArgumentParser(description="Deep audit & verification for VLDB2 R28.")
    ap.add_argument("--run-dir", type=Path, required=True, help="Isolated R28 run directory to audit.")
    ap.add_argument("--ref-root", type=Path, default=REPO_ROOT, help="Read-only reference repository root.")
    ap.add_argument("--checksums", type=Path, default=DEFAULT_CHECKSUMS, help="Reference checksums.json.")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to r12_r15_manifest.json.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory inside real/r28/results.")
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    ref_root = args.ref_root.resolve()
    checksums = json.loads(args.checksums.read_text(encoding="utf-8-sig"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    details = []
    n_present = 0
    n_missing = 0
    n_det_exact = 0
    n_det_fail = 0
    n_stable_exact = 0
    n_stable_fail = 0
    n_schema_ok = 0
    n_schema_fail = 0

    for entry in manifest["generated_outputs"]:
        rel = entry["path"]
        grp = entry["group"]
        det_mode = entry["determinism"]
        strip_cols = set(entry.get("strip_columns", []))
        gen_p = run_dir / rel
        ref_p = ref_root / rel
        in_cs = rel in checksums
        exp_cs_key = entry.get("expected_bundle_relpath")
        cs_sha = checksums.get(rel) or (checksums.get(exp_cs_key) if exp_cs_key else None)

        rec: dict[str, Any] = {
            "path": rel,
            "group": grp,
            "determinism": det_mode,
            "in_verify_checksums": in_cs or bool(exp_cs_key and exp_cs_key in checksums),
            "present": gen_p.is_file(),
            "size_bytes": gen_p.stat().st_size if gen_p.is_file() else 0,
            "gen_sha256": sha256_file(gen_p) if gen_p.is_file() else "",
            "ref_sha256": cs_sha or (sha256_file(ref_p) if ref_p.is_file() else ""),
            "raw_sha256_match": False,
            "stable_check_passed": False,
            "status": "MISSING",
            "note": "",
        }

        if not gen_p.is_file():
            n_missing += 1
            rows.append(rec)
            details.append(rec)
            continue

        n_present += 1
        rec["raw_sha256_match"] = bool(rec["ref_sha256"]) and (rec["gen_sha256"].lower() == rec["ref_sha256"].lower())

        # Special tensor byte check for blocks_int16.npz
        if rel.endswith(".npz"):
            g_arr = np.load(gen_p)["blocks"]
            r_arr = np.load(ref_p)["blocks"]
            tensor_eq = (g_arr.shape == r_arr.shape and g_arr.dtype == r_arr.dtype and g_arr.tobytes() == r_arr.tobytes())
            rec["tensor_sha256"] = hashlib.sha256(g_arr.tobytes()).hexdigest()
            rec["tensor_exact_match"] = tensor_eq
            if rec["raw_sha256_match"] and tensor_eq:
                rec["stable_check_passed"] = True
                rec["status"] = "EXACT_SHA256_AND_TENSOR"
                n_det_exact += 1
            elif tensor_eq:
                rec["stable_check_passed"] = True
                rec["status"] = "TENSOR_EXACT_NPZ_CONTAINER_DIFF"
                rec["note"] = "blocks.tobytes() 100% identical; npz zip header differs"
                n_det_fail += 1
            else:
                rec["status"] = "MISMATCH"
                rec["note"] = "blocks tensor mismatch"
                n_det_fail += 1
        elif det_mode == "exact_sha256":
            if rec["raw_sha256_match"]:
                rec["stable_check_passed"] = True
                rec["status"] = "EXACT_SHA256"
                n_det_exact += 1
            else:
                # Check if only CRLF vs LF difference
                g_lf = gen_p.read_bytes().replace(b"\r\n", b"\n")
                r_lf = ref_p.read_bytes().replace(b"\r\n", b"\n") if ref_p.is_file() else b""
                if r_lf and g_lf == r_lf:
                    rec["stable_check_passed"] = True
                    rec["status"] = "LF_ONLY_DIFF"
                    rec["note"] = "Identical after LF normalization; raw line endings differ"
                else:
                    rec["status"] = "MISMATCH"
                    rec["note"] = "Deterministic byte mismatch"
                n_det_fail += 1
        elif det_mode == "timing_stripped_csv":
            cmp = compare_csv_stripped(gen_p, ref_p, strip_cols)
            rec["stable_details"] = cmp
            if cmp["stable_exact_match"] and cmp.get("timing_values_finite_nonneg", True):
                rec["stable_check_passed"] = True
                rec["status"] = "STABLE_EXACT"
                rec["note"] = f"Stripped {len(cmp['stripped_timing_columns'])} timing cols; {cmp['kept_columns_count']} stable cols x {cmp['n_rows']} rows 100% exact"
                n_stable_exact += 1
            else:
                rec["status"] = "STABLE_MISMATCH"
                rec["note"] = str(cmp.get("reason") or cmp.get("first_mismatches", [])[:3])
                n_stable_fail += 1
        elif det_mode == "timing_stripped_json":
            gj = strip_json_nondet(json.loads(gen_p.read_text(encoding="utf-8")))
            rj = strip_json_nondet(json.loads(ref_p.read_text(encoding="utf-8")))
            if rel == "real/r15/results/timing_summary.json":
                gj, rj = stable_menu_summary(gj), stable_menu_summary(rj)
            diffs = diff_json_first(gj, rj)
            rec["stable_details"] = {"diffs": diffs}
            if not diffs:
                rec["stable_check_passed"] = True
                rec["status"] = "STABLE_EXACT"
                rec["note"] = "100% exact after stripping whitelisted timing/path keys"
                n_stable_exact += 1
            else:
                rec["status"] = "STABLE_MISMATCH"
                rec["note"] = "; ".join(diffs[:3])
                n_stable_fail += 1
        elif det_mode == "timing_schema_only":
            # Pure timing telemetry file (e.g., flac_timing.json, stability_investigation.json)
            gj = json.loads(gen_p.read_text(encoding="utf-8"))
            rj = json.loads(ref_p.read_text(encoding="utf-8"))
            same_top = (set(gj.keys()) == set(rj.keys()))
            rec["stable_check_passed"] = same_top
            rec["status"] = "TIMING_SCHEMA_OK" if same_top else "SCHEMA_MISMATCH"
            rec["note"] = f"Top keys match ({len(gj)} keys); pure timing telemetry"
            if same_top:
                n_schema_ok += 1
            else:
                n_schema_fail += 1
        else:
            rec["status"] = "UNKNOWN_MODE"

        rows.append(rec)
        details.append(rec)

    # Collect key bit-exact decode assertion counts & paper metrics snapshot
    metrics_snapshot: dict[str, Any] = {}
    if (run_dir / "real/r12/results/flac_summary.json").is_file():
        fs = json.loads((run_dir / "real/r12/results/flac_summary.json").read_text(encoding="utf-8"))
        metrics_snapshot["r12_flac_bitexact"] = fs["bitexact_assertions"]
        metrics_snapshot["r12_flac_l8_block_bytes"] = {
            "ECG": fs["soundfile"]["ECG"]["per_4096_block_stream"]["sf_max_L8"]["total_bytes"],
            "chest": fs["soundfile"]["chest"]["per_4096_block_stream"]["sf_max_L8"]["total_bytes"],
        }
    if (run_dir / "real/r12/results/assertions_summary.json").is_file():
        asum = json.loads((run_dir / "real/r12/results/assertions_summary.json").read_text(encoding="utf-8"))
        metrics_snapshot["r12_rice_bitexact"] = {
            "unit": asum["unit_edge_case_assertions"],
            "r02_gold_matches": asum["r02_gold_factorial_matches"],
            "r02_bitexact": asum["r02_bitexact_assertions"],
            "rice_bitexact": asum["rice_bitexact_assertions"],
            "total": asum["total_bitexact_assertions"],
            "failures": asum["failures"],
        }
    if (run_dir / "real/r12/results/rice_interaction_analysis.json").is_file():
        ria = json.loads((run_dir / "real/r12/results/rice_interaction_analysis.json").read_text(encoding="utf-8"))
        metrics_snapshot["r12_interactions_post_fb"] = {
            ds: {
                m: {
                    "totals": ria["factorial_interactions"][ds][m]["post_fb"]["totals_bytes"],
                    "interaction_4096_to_32_bytes": ria["factorial_interactions"][ds][m]["post_fb"]["interaction_4096_to_32_bytes"],
                }
                for m in ("r02", "rice_r02path_warm", "rice_r02path_nowarm")
            }
            for ds in ("ECG", "chest")
        }
    if (run_dir / "real/r13/results/factorial_summary.json").is_file():
        f13 = json.loads((run_dir / "real/r13/results/factorial_summary.json").read_text(encoding="utf-8"))
        metrics_snapshot["r13_factorial"] = {
            "intervals": f13["intervals"],
            "did_post": f13["did_post_32_vs_4096_bytes"],
            "assertions": f13["assertions"],
        }
    if (run_dir / "real/r13/results/baselines_summary.json").is_file():
        b13 = json.loads((run_dir / "real/r13/results/baselines_summary.json").read_text(encoding="utf-8"))
        metrics_snapshot["r13_baselines"] = {
            "assertions_passed": b13["assertions_passed"],
            "raw_zstd3": b13["block_baselines"]["raw_zstd3"]["total_bytes"],
            "d1_zstd3": b13["block_baselines"]["d1_zstd3"]["total_bytes"],
            "flac_blk_3ch_lvl8": b13["block_baselines"]["flac_blk_3ch_lvl8"]["total_bytes"],
        }
    if (run_dir / "real/r13/results/rice256_summary.json").is_file():
        r13r = json.loads((run_dir / "real/r13/results/rice256_summary.json").read_text(encoding="utf-8"))
        metrics_snapshot["r13_rice256"] = {
            "assertions_passed": r13r["assertions_passed"],
            "intervals": r13r["intervals"],
            "did_post": r13r["did_post_32_vs_4096_bytes"],
        }
    if (run_dir / "real/r14/results/sprintz_audit.json").is_file():
        s14 = json.loads((run_dir / "real/r14/results/sprintz_audit.json").read_text(encoding="utf-8"))
        metrics_snapshot["r14_sprintz_audit"] = {
            "zstd_bit_exact_assertions": s14["zstd_bit_exact_assertions"],
            "ecg_raw_zstd3_r02_verified": s14["ecg_raw_zstd3_r02_verified"],
        }
    if (run_dir / "real/r14/results/menu_oracle_summary.json").is_file():
        m14 = json.loads((run_dir / "real/r14/results/menu_oracle_summary.json").read_text(encoding="utf-8"))
        metrics_snapshot["r14_menu_oracle_combined"] = {
            ds: {
                "tier0_B": m14["main_ladders"][ds]["combined_huff_rice"]["tier0_B"]["total_bytes"],
                "tier1_B_local": m14["main_ladders"][ds]["combined_huff_rice"]["tier1_B_plus_local"]["total_bytes"],
                "tier2_B_local_long": m14["main_ladders"][ds]["combined_huff_rice"]["tier2_B_plus_local_plus_longlag"]["total_bytes"],
                "longlag_gain": m14["main_ladders"][ds]["combined_huff_rice"]["marginal_longlag_over_B_local"]["gain_bytes"],
            }
            for ds in ("ECG", "UCI287", "UCI235")
        }
    if (run_dir / "real/r15/results/timing_summary.json").is_file():
        t15 = json.loads((run_dir / "real/r15/results/timing_summary.json").read_text(encoding="utf-8"))
        metrics_snapshot["r15_verification_and_billing"] = {
            "verification": t15["verification"],
            "ECG_billing": t15["datasets"]["ECG"]["billing_full"],
            "chest_billing": t15["datasets"]["chest"]["billing_full"],
            "ECG_timing_med_ms": {op: v["total_wall_ms_median"] for op, v in t15["datasets"]["ECG"]["ops"].items()},
            "chest_timing_med_ms": {op: v["total_wall_ms_median"] for op, v in t15["datasets"]["chest"]["ops"].items()},
        }

    # Negative offline guard tests on real network scripts
    neg_tests = run_negative_network_script_tests(ref_root)
    all_neg_blocked = all(v["blocked"] for v in neg_tests.values())

    # Write CSV table
    csv_cols = [
        "path", "group", "determinism", "in_verify_checksums", "present",
        "size_bytes", "gen_sha256", "ref_sha256", "raw_sha256_match",
        "stable_check_passed", "status", "note",
    ]
    csv_out = args.out_dir / "r28_artifact_verification.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in csv_cols})

    audit_obj = {
        "run_dir": str(run_dir),
        "ref_root": str(ref_root),
        "checksums_ref": str(args.checksums),
        "counts": {
            "total_declared": len(manifest["generated_outputs"]),
            "present": n_present,
            "missing": n_missing,
            "deterministic_exact": n_det_exact,
            "deterministic_fail": n_det_fail,
            "timing_stripped_exact": n_stable_exact,
            "timing_stripped_fail": n_stable_fail,
            "timing_schema_ok": n_schema_ok,
            "timing_schema_fail": n_schema_fail,
            "total_failures": n_det_fail + n_stable_fail + n_schema_fail,
        },
        "negative_network_script_tests": neg_tests,
        "all_negative_network_tests_blocked": all_neg_blocked,
        "metrics_snapshot": metrics_snapshot,
        "artifacts": details,
    }
    json_out = args.out_dir / "r28_deep_audit.json"
    json_out.write_text(json.dumps(audit_obj, indent=2), encoding="utf-8")

    print(
        f"[R28 AUDIT] present={n_present}/{len(manifest['generated_outputs'])} | "
        f"det_exact={n_det_exact} (fail={n_det_fail}) | "
        f"stable_exact={n_stable_exact} (fail={n_stable_fail}) | "
        f"schema_ok={n_schema_ok} (fail={n_schema_fail}) | "
        f"neg_net_blocked={all_neg_blocked}",
        flush=True,
    )
    if (n_det_fail + n_stable_fail + n_schema_fail) > 0 or not all_neg_blocked:
        print("[R28 AUDIT] FAILURES DETECTED:", flush=True)
        for d in details:
            if d["present"] and not d["stable_check_passed"]:
                print(f"  - {d['path']}: {d['status']} | {d['note']}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

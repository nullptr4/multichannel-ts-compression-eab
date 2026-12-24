"""
Independent post-hoc validator for VLDB2 R31 clean-room regeneration of R21, R19, and R20.

Portable relative-path design: works identically inside <repo>/real/r31/ AND when packaged
at the root of an offline reproducibility bundle (e.g. reproducibility/verify-084302).

Strictly post-hoc: compares a completed clean run directory (<run_dir>) against
r31_manifest.json (and optional read-only --ref-root / --checksums) WITHOUT ever feeding
reference outputs back into generation.

Checks performed:
  1. Stage completion & clean-tree isolation (all 16 stages ok, R20 Stage 1 exit code == 2,
     no download scripts staged, real/r12/results absent, 5-way offline guard re-verified).
  2. Independent raw-input unpacking & waveform/force identity:
     - R21: 82 raw .dat/.hea files against official SHA256SUMS.txt, independent format-212
       unpacking, init_val & 16-bit checksum, 201 retained / 202 excluded, 1,312 unique
       blocks, raw tensor SHA-256 exact.
     - R19: raw UCI-287 462-block chest SHA-256 + 225 synthetic arrays independently rebuilt
       and matched against r19_per_block_results.csv.
     - R20: 165 raw *_01.txt + format.txt against official SHA256SUMS.txt, original 10^2
       preset failure preserved (HARD_STOP_INT16_OVERFLOW, 191103 > 32767), GCD=11 audit,
       exploratory 0.11 N exact Decimal rebuild of 319 unique blocks & JuPt01_01 dedup.
  3. Independent bit-exact disk decoding of ALL 54 physical containers (18,849 decodes):
     - 6 R21 containers (7,872 block decodes)
     - 30 R19 containers (450 block decodes)
     - 18 R20 containers (2,871 T=4096 + 7,656 T=512 = 10,527 decodes)
  4. Full-file SHA-256 exact match on all 54 containers + all deterministic CSVs/NPZs/JSONs.
  5. Exact stable-field match on all timestamp/elapsed-bearing JSONs & deliverables inventory.
  6. Key paper & exploratory invariants: R21 147461/146438, 64B, 92B; R19 H1/H2/H3 & Zstd-3;
     R20 preset hard stop, 0.11N exploratory flag, 41B (T=4096 width & CA2), 1B (T=512),
     Huffman [2448839, 2448541, 2448500].
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import struct
import sys
import time
import zipfile
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_defaults() -> tuple[Path, Path, Path | None]:
    manifest_p = SCRIPT_DIR / "r31_manifest.json"
    if (SCRIPT_DIR / "real" / "mit_holdout" / "103.dat").is_file():
        return SCRIPT_DIR, manifest_p, (SCRIPT_DIR / "checksums.json" if (SCRIPT_DIR / "checksums.json").is_file() else None)
    repo_root = SCRIPT_DIR.parents[1]
    ck = repo_root / "reproducibility" / "verify-084302" / "checksums.json"
    return repo_root, manifest_p, (ck if ck.is_file() else None)


def decode_r17_container_all(path: Path) -> tuple[dict[str, Any], list[np.ndarray]]:
    data = path.read_bytes()
    magic, ver, mid, ch, sr, nt, width, n_par, k, h, flags, start, d, z, end = struct.unpack_from("<8s10I4Q", data)
    assert magic == b"R17SHF01" and ver == 1 and h == 42 and flags == 0
    assert start == 80 and d == 122 and z == 130 + 8 * k and end == len(data)
    common_hdr = data[start:d]
    assert common_hdr[:4] == b"fLaC"
    offsets = struct.unpack_from(f"<{k + 1}Q", data, d)
    assert offsets[0] == z and offsets[-1] == end
    arrays = []
    for lo, hi in zip(offsets, offsets[1:]):
        y_tc, _ = sf.read(io.BytesIO(common_hdr + data[lo:hi]), dtype="int16", always_2d=True)
        arrays.append(np.ascontiguousarray(y_tc.T, dtype=np.int16))
    meta = {
        "format": "R17SHF01",
        "channels": ch,
        "sample_rate": sr,
        "parent_T": nt,
        "sub_T": width,
        "n_parent_blocks": n_par,
        "n_units": k,
        "header_overhead_bytes": z,
        "file_bytes": end,
    }
    return meta, arrays


def decode_r18_container_all(path: Path, r15_mod: Any) -> tuple[dict[str, Any], list[np.ndarray]]:
    data = path.read_bytes()
    magic, ver, idx, fmode, compact, ch, sr, parent, width, n_par, k, h, g, s, q, d, z, end = struct.unpack_from(
        "<8s12I5Q", data
    )
    assert magic == b"R18SYM01" and ver == 1 and compact == 1
    assert h == 42 * fmode and g == 12
    assert s == 96 and q == 96 + h and d == 108 + h and z == 116 + h + 8 * k and end == len(data)
    common = data[s:q]
    cfg = data[q:d]
    cfg_magic, cfg_ch, cfg_t, cfg_seg = struct.unpack("<4sHIH", cfg)
    assert cfg_ch == ch and cfg_t == width
    offsets = struct.unpack_from(f"<{k + 1}Q", data, d)
    assert offsets[0] == z and offsets[-1] == end

    arrays = []
    for lo, hi in zip(offsets, offsets[1:]):
        blob = data[lo:hi]
        if blob[0] == 3:
            if fmode == 1:
                y = r15_mod.decode_flac_l8_block(common + blob[1:])
            else:
                y = r15_mod.decode_flac_l8_block(blob[1:])
        else:
            mode, fb = divmod(blob[0], 4)
            assert mode in (1, 2, 4, 5) and fb < 3
            ent = r15_mod.r02.ENT_BITLEN_HUFF if mode in (1, 4) else r15_mod.rc.ENT_RICE_256
            method = [r15_mod.r02.INT_M_SHARED_VAR, r15_mod.r02.INT_M_DELTA1, r15_mod.r02.INT_M_DELTA2][fb]
            side_len = int.from_bytes(blob[1:3], "little")
            prefix = struct.pack("<BB4sBBHIHI", mode, 224 + fb, cfg_magic, method, ent, cfg_ch, cfg_t, cfg_seg, side_len)
            y = r15_mod.decode_strategy_block(prefix + blob[3:])
        arrays.append(np.ascontiguousarray(y, dtype=np.int16))

    meta = {
        "format": "R18SYM01",
        "flac_mode": fmode,
        "sli2_mode": compact,
        "channels": ch,
        "sample_rate": sr,
        "parent_T": parent,
        "sub_T": width,
        "n_parent_blocks": n_par,
        "n_units": k,
        "header_overhead_bytes": z,
        "file_bytes": end,
    }
    return meta, arrays


def strip_json_keys(obj: Any, strip_keys: set[str]) -> Any:
    if isinstance(obj, dict):
        return {k: strip_json_keys(v, strip_keys) for k, v in obj.items() if k not in strip_keys}
    if isinstance(obj, list):
        return [strip_json_keys(v, strip_keys) for v in obj]
    return obj


def diff_json(a: Any, b: Any, path: str = "$", max_diffs: int = 10) -> list[str]:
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
                    diffs.append(f"{p}.{k}: extra in generated")
            for k in sorted(ky - kx):
                if len(diffs) < max_diffs:
                    diffs.append(f"{p}.{k}: missing in generated")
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


def unpack_r21_raw_signals(run_dir: Path, proto_r21: dict[str, Any]) -> tuple[list[tuple[str, int, int, np.ndarray]], dict[str, Any]]:
    """Independently unpack all 41 MIT-BIH format-212 records from raw .dat/.hea in run_dir."""
    r02_mit = run_dir / "real" / "r02" / "data" / "mitdb"
    held = run_dir / "real" / "mit_holdout"
    all_recs = [ln.strip() for ln in (r02_mit / "RECORDS").read_text(encoding="utf-8").splitlines() if ln.strip()]
    excluded = set(proto_r21["excluded_all"])
    ids = sorted(set(all_recs) - excluded)
    assert len(all_recs) == 48 and len(ids) == 41
    assert "201" in ids and "202" not in ids
    assert ids == (held / "READY").read_text(encoding="utf-8").split()
    assert sha256_file(held / "READY") == proto_r21["expected_ready_sha256"]

    official = {
        ln.split()[1].lstrip("./"): ln.split()[0].lower()
        for ln in (r02_mit / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }

    blocks: list[tuple[str, int, int, np.ndarray]] = []
    for rec in ids:
        hea_raw = (held / f"{rec}.hea").read_bytes()
        dat_raw = (held / f"{rec}.dat").read_bytes()
        assert sha256_bytes(hea_raw) == official[f"{rec}.hea"]
        assert sha256_bytes(dat_raw) == official[f"{rec}.dat"]
        h_lines = hea_raw.decode("ascii").splitlines()
        assert h_lines[0].split()[:4] == [rec, "2", "360", "650000"]
        assert all(line.split()[1] == "212" for line in h_lines[1:3])
        a, b, d = np.frombuffer(dat_raw, dtype=np.uint8).reshape(-1, 3).T.astype(np.int16)
        x = np.stack((a + 256 * (b % 16), d + 256 * (b // 16)))
        x[x >= 2048] -= 4096
        assert x.shape == (2, 650000)
        for j, line in enumerate(h_lines[1:3]):
            assert int(x[j, 0]) == int(line.split()[5])
            assert (int(x[j].sum()) - int(line.split()[6])) % 65536 == 0
        for j in range(32):
            pos = j * ((650000 - 4096) // 31)
            blocks.append((rec, j, pos, np.ascontiguousarray(x[:, pos : pos + 4096], dtype=np.int16)))

    assert len(blocks) == 1312
    unique_hashes = {sha256_bytes(blk.tobytes()) for _, _, _, blk in blocks}
    assert len(unique_hashes) == 1312
    X_raw = np.ascontiguousarray(np.stack([blk for _, _, _, blk in blocks], axis=0), dtype=np.int16)
    tensor_sha = sha256_bytes(X_raw.tobytes())
    assert tensor_sha == proto_r21["expected_tensor_sha256"]

    # Also verify blocks_int16.npz tensor equality
    npz = np.load(run_dir / "real" / "r21" / "data" / "blocks_int16.npz", allow_pickle=False)
    assert np.array_equal(npz["X"], X_raw)

    return blocks, {
        "n_records": len(ids),
        "n_blocks": len(blocks),
        "unique_block_hashes": len(unique_hashes),
        "record_201_retained": "201" in ids,
        "record_202_excluded": "202" not in ids,
        "excluded_overlap": len(set(ids) & excluded),
        "tensor_sha256": tensor_sha,
    }


def rebuild_r19_synthetic_arrays(run_dir: Path, proto_r19: dict[str, Any]) -> tuple[dict[tuple[str, float, int], np.ndarray], dict[str, Any]]:
    """Independently rebuild all 225 R19 synthetic blocks directly from raw uci_287_raw.zip."""
    uci_zip = run_dir / "real" / "r08" / "data" / "uci_287_raw.zip"
    h_chest = hashlib.sha256()
    templates: dict[int, np.ndarray] = {}
    n_chest_blocks = 0
    with zipfile.ZipFile(uci_zip) as z:
        for sid in range(1, 16):
            p, = [n for n in z.namelist() if Path(n).name == f"{sid}.csv"]
            with z.open(p) as f:
                arr = np.loadtxt(f, dtype=np.int16, delimiter=",", usecols=(1, 2, 3)).T
            nb = arr.shape[1] // 4096
            for j in range(nb):
                blk = np.ascontiguousarray(arr[:, 4096 * j : 4096 * (j + 1)], dtype=np.int16)
                h_chest.update(blk.tobytes())
                n_chest_blocks += 1
                if j == 0:
                    templates[sid] = blk[:, :48].copy()
    assert n_chest_blocks == 462 and len(templates) == 15
    got_chest_sha = h_chest.hexdigest()
    assert got_chest_sha == proto_r19["raw_chest_462_tensor_sha256"]

    seed = int(proto_r19["master_seed"])
    ts = np.arange(4096)
    arrays: dict[tuple[str, float, int], np.ndarray] = {}
    for group in ("periodic_replay", "fixed_indep_phase", "random_cycle_shift"):
        for idx, s in enumerate([0.0, 0.05, 0.25, 1.0, 4.0]):
            for sid in range(1, 16):
                m = templates[sid]
                phase: Any = 0
                if group == "fixed_indep_phase":
                    phase = np.random.default_rng(seed + 200000 + sid).integers(48, size=(3, 1))
                elif group == "random_cycle_shift":
                    phase = np.random.default_rng(seed + 100000 + sid).integers(48, size=86)[ts // 48]
                noise = np.random.default_rng(seed + 100 * sid + idx).standard_normal((3, 4096))
                x = m[np.arange(3)[:, None], (ts + phase) % 48] + np.rint(noise * (m.std(axis=1)[:, None] * s))
                assert x.min() >= -32768 and x.max() <= 32767
                arrays[(group, s, sid)] = np.ascontiguousarray(x, dtype=np.int16)

    # Cross-check input_sha256 in regenerated r19_per_block_results.csv
    with (run_dir / "real" / "r19" / "results" / "r19_per_block_results.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 225
    for r in rows:
        key = (r["group"], float(r["noise_scale"]), int(r["subject"]))
        assert sha256_bytes(arrays[key].tobytes()) == r["input_sha256"]

    return arrays, {
        "raw_chest_462_blocks": n_chest_blocks,
        "raw_chest_462_tensor_sha256": got_chest_sha,
        "synthetic_blocks_rebuilt": len(arrays),
        "input_sha256_matched": 225,
    }


def rebuild_r20_raw_forces(run_dir: Path, proto_r20: dict[str, Any]) -> tuple[np.ndarray, list[str], list[str], dict[str, Any]]:
    """Independently verify official SHA256SUMS and rebuild all 319 0.11 N blocks from raw *_01.txt."""
    raw_dir = run_dir / "real" / "r20" / "data" / "raw"
    official = {
        ln.split()[1].lstrip("./"): ln.split()[0].lower()
        for ln in (raw_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    files = sorted(p for p in raw_dir.glob("*_01.txt") if p.name[:2] in ("Ga", "Ju", "Si"))
    assert len(files) == 165
    assert {p.name for p in files} == {k for k in official if k.endswith("_01.txt") and k[:2] in ("Ga", "Ju", "Si")}

    seen_hashes: dict[str, str] = {}
    dup_excluded = []
    blocks = []
    sources = []
    subjects = []

    for p in files:
        h = sha256_file(p)
        assert h == official[p.name]
        if h in seen_hashes:
            dup_excluded.append((p.name, seen_hashes[h]))
            continue
        seen_hashes[h] = p.name
        sid = p.stem[:-3]
        src = sid[:2]
        prev = None
        buf = []
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            toks = line.split()
            assert len(toks) == 19
            t, l, r = Decimal(toks[0]), Decimal(toks[17]), Decimal(toks[18])
            if prev is None or not (Decimal("0.009") <= t - prev <= Decimal("0.011")):
                buf = []
            prev = t
            lq = int(l * 100) // 11
            rq = int(r * 100) // 11
            assert Decimal(lq) * Decimal("0.11") == l and Decimal(rq) * Decimal("0.11") == r
            assert -32768 <= lq <= 32767 and -32768 <= rq <= 32767
            buf.append((lq, rq))
            if len(buf) == 4096:
                blocks.append(np.ascontiguousarray(np.array(buf, dtype="<i2").T, dtype=np.int16))
                sources.append(src)
                subjects.append(sid)
                buf = []

    X = np.ascontiguousarray(np.stack(blocks, axis=0), dtype=np.int16)
    assert X.shape == (319, 2, 4096)
    assert len(dup_excluded) == 1 and dup_excluded[0] == ("JuPt01_01.txt", "JuCo26_01.txt")
    raw_payload_sha = sha256_bytes(X.tobytes())
    assert raw_payload_sha == proto_r20["expected_blocks_raw_payload_sha256"]

    npz = np.load(run_dir / "real" / "r20" / "data" / "blocks_int16.npz", allow_pickle=False)
    assert np.array_equal(npz["X"], X)
    assert int(npz["quantum_num"]) == 11 and int(npz["quantum_den"]) == 100

    return X, sources, subjects, {
        "raw_01_files_verified": len(files),
        "unique_files": len(seen_hashes),
        "duplicate_excluded": dup_excluded,
        "blocks_rebuilt": int(X.shape[0]),
        "active_subjects": len(set(subjects)),
        "quantum_ratio": "11/100 N (0.11 N exploratory)",
        "blocks_raw_payload_sha256": raw_payload_sha,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t0 = time.perf_counter()
    def_root, def_manifest, def_ck = detect_defaults()

    ap = argparse.ArgumentParser(description="Independent post-hoc validator for VLDB2 R31 (R21, R19, R20).")
    ap.add_argument("run_dir", type=Path, help="Path to regenerated clean-room run directory (r31-run-*).")
    ap.add_argument("--manifest", type=Path, default=def_manifest, help="Path to r31_manifest.json.")
    ap.add_argument("--ref-root", type=Path, default=def_root, help="Read-only reference root for comparison-only checks.")
    ap.add_argument("--checksums", type=Path, default=def_ck, help="Optional reference checksums.json (e.g. verify-084302/checksums.json).")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for audit JSON/CSVs (default: <run_dir>/independent_checks).")
    ap.add_argument("--skip-offline-retest", action="store_true", help="Skip re-running the 5-way offline negative test (not recommended).")
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    ref_root = args.ref_root.resolve()
    manifest_path = args.manifest.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else (run_dir / "independent_checks")
    out_dir.mkdir(parents=True, exist_ok=True)

    state_path = run_dir / "r31_stage_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing r31_stage_state.json in {run_dir}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    checksums = json.loads(args.checksums.read_text(encoding="utf-8-sig")) if (args.checksums and args.checksums.is_file()) else {}

    failures: list[str] = []
    invariants: list[dict[str, Any]] = []

    def check_inv(group: str, name: str, got: Any, expected: Any, ok: bool, detail: str = ""):
        invariants.append({
            "group": group,
            "invariant": name,
            "got": str(got),
            "expected": str(expected),
            "passed": bool(ok),
            "detail": detail,
        })
        if not ok:
            failures.append(f"[{group}] {name}: got={got!r}, expected={expected!r} ({detail})")

    # ------------------------------------------------------------------
    # 1. Stage completion, clean-tree isolation & offline guard verification
    # ------------------------------------------------------------------
    expected_stage_ids = manifest["frozen_protocol"]["expected_stage_ids"]
    completed_stages = state.get("completed_stages", {})
    for sid in expected_stage_ids:
        st_rec = completed_stages.get(sid)
        ok = (st_rec is not None) and (st_rec.get("status") == "ok")
        check_inv("pipeline", f"stage_ok:{sid}", st_rec.get("status") if st_rec else "MISSING", "ok", ok)

    # Confirm R20 Stage 1 specifically returned exit code 2 (original preset hard stop)
    r20_s1 = completed_stages.get("r20_stage1_offline_hardstop", {})
    check_inv(
        "r20_gait",
        "r20_stage1_original_preset_exit_code_2",
        r20_s1.get("returncode"),
        2,
        r20_s1.get("returncode") == 2,
        "Original 10^2 decimal fixed-point int16 gate MUST fail with exit code 2",
    )

    # Clean-tree absence assertions
    for must_not_exist in (
        "real/mit_holdout/fetch.py",
        "real/r20/scripts/stage1_download_and_audit.py",
        "real/r12/results",
        "real/r15/results",
        "real/r16",
    ):
        absent = not (run_dir / must_not_exist).exists()
        check_inv("clean_tree", f"absent:{must_not_exist}", not absent, False, absent, "Must never exist in clean run tree")

    # Re-verify 5-way offline guard
    offline_retest = {}
    if not args.skip_offline_retest:
        sys.path.insert(0, str(SCRIPT_DIR))
        import regenerate_r19_r21 as drv
        offline_retest = drv.run_offline_selftest(ref_root, out_dir)
        all_blk = bool(offline_retest) and all(v.get("blocked") for v in offline_retest.values())
        check_inv("offline_guard", "negative_network_tests_all_blocked", len(offline_retest), ">=5 blocked", all_blk and len(offline_retest) >= 5, str(list(offline_retest.keys())))
    else:
        st_off = state.get("offline_selftest", {})
        all_blk = bool(st_off) and all(v.get("blocked") for v in st_off.values())
        check_inv("offline_guard", "recorded_offline_selftest_all_blocked", len(st_off), ">=5 blocked", all_blk and len(st_off) >= 5)

    # ------------------------------------------------------------------
    # 2. Load read-only R15 decoder module from clean run tree for container decoding
    # ------------------------------------------------------------------
    for rel_mod_dir in (
        "real/r15/scripts",
        "real/r12/scripts",
        "real/r02/scripts",
        "real/scripts",
    ):
        p = str((run_dir / rel_mod_dir).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)
    import r15_codecs as r15_mod

    # ------------------------------------------------------------------
    # 3. Independent raw rebuilds (R21, R19, R20)
    # ------------------------------------------------------------------
    print("[CHECK] Independently unpacking R21 raw MIT-BIH format-212 signals...", flush=True)
    r21_blocks, r21_raw_info = unpack_r21_raw_signals(run_dir, manifest["frozen_protocol"]["r21_holdout"])
    r21_arrays = [blk for _, _, _, blk in r21_blocks]
    check_inv("r21_holdout", "waveform_identity_tensor_sha256", r21_raw_info["tensor_sha256"], manifest["frozen_protocol"]["r21_holdout"]["expected_tensor_sha256"], True)
    check_inv("r21_holdout", "record_201_retained_202_excluded", (r21_raw_info["record_201_retained"], r21_raw_info["record_202_excluded"], r21_raw_info["n_records"]), "(True, True, 41)", True)

    print("[CHECK] Independently rebuilding R19 raw UCI-287 & 225 synthetic arrays...", flush=True)
    r19_arrays, r19_raw_info = rebuild_r19_synthetic_arrays(run_dir, manifest["frozen_protocol"]["r19_positive"])
    check_inv("r19_positive", "synthetic_225_input_sha256_exact", r19_raw_info["input_sha256_matched"], 225, True)

    print("[CHECK] Independently rebuilding R20 raw 0.11 N plantar force arrays...", flush=True)
    r20_X, r20_sources, _r20_subjects, r20_raw_info = rebuild_r20_raw_forces(run_dir, manifest["frozen_protocol"]["r20_gait"])
    check_inv("r20_gait", "raw_011N_319_blocks_exact", r20_raw_info["blocks_raw_payload_sha256"], manifest["frozen_protocol"]["r20_gait"]["expected_blocks_raw_payload_sha256"], True)

    # ------------------------------------------------------------------
    # 4. Independent bit-exact decoding & SHA-256 verification of ALL 54 containers
    # ------------------------------------------------------------------
    print("[CHECK] Independently decoding & hashing all 54 physical containers...", flush=True)
    container_rows = []
    total_disk_decodes = 0
    total_decode_failures = 0

    noise_tag_to_float = {"0": 0.0, "0p05": 0.05, "0p25": 0.25, "1": 1.0, "4": 4.0}

    for entry in manifest["reference_outputs"]["containers"]:
        rel = entry["path"]
        grp = entry["group"]
        gen_p = run_dir / rel
        if not gen_p.is_file():
            failures.append(f"Missing container: {rel}")
            container_rows.append({"group": grp, "path": rel, "exists": False, "sha256_match": False, "decoded_units": 0, "decode_failures": -1})
            continue

        got_sha = sha256_file(gen_p)
        got_bytes = gen_p.stat().st_size
        exp_sha = entry["sha256"]
        exp_bytes = int(entry["bytes"])
        sha_ok = (got_sha.lower() == exp_sha.lower()) and (got_bytes == exp_bytes)
        ck_sha = checksums.get(rel)
        ck_ok = (ck_sha is None) or (got_sha.lower() == ck_sha.lower())

        # Independent container decode
        if gen_p.suffix == ".r17c":
            meta, decoded = decode_r17_container_all(gen_p)
        elif gen_p.suffix == ".r18c":
            meta, decoded = decode_r18_container_all(gen_p, r15_mod)
        else:
            raise ValueError(f"Unsupported container suffix: {rel}")

        # Match decoded arrays against independently unpacked raw arrays
        if grp == "r21_holdout":
            expected_list = r21_arrays
        elif grp == "r19_positive":
            # Parse <group>_n<tag>_f1_s1_strategy_<a|b>.r18c
            stem = gen_p.stem
            parts = stem.split("_n")
            gname = parts[0]
            ntag = parts[1].split("_f1_")[0]
            nval = noise_tag_to_float[ntag]
            expected_list = [r19_arrays[(gname, nval, sid)] for sid in range(1, 16)]
        elif grp == "r20_gait":
            fname = gen_p.name
            if "_T4096_" in fname:
                if fname.startswith("gait_all_"):
                    expected_list = [r20_X[i] for i in range(len(r20_X))]
                else:
                    src_tag = fname.split("_")[1]
                    expected_list = [r20_X[i] for i in range(len(r20_X)) if r20_sources[i] == src_tag]
            elif "_T512_" in fname:
                expected_list = [
                    np.ascontiguousarray(r20_X[p_i, :, s_i * 512 : (s_i + 1) * 512], dtype=np.int16)
                    for p_i in range(len(r20_X))
                    for s_i in range(8)
                ]
            else:
                raise ValueError(f"Unrecognized R20 container: {fname}")
        else:
            raise ValueError(f"Unknown group: {grp}")

        c_fail = 0
        if len(decoded) != len(expected_list):
            c_fail = abs(len(decoded) - len(expected_list)) + 1
        else:
            for dec_arr, exp_arr in zip(decoded, expected_list):
                if dec_arr.shape != exp_arr.shape or dec_arr.dtype != exp_arr.dtype or dec_arr.tobytes() != exp_arr.tobytes():
                    c_fail += 1

        total_disk_decodes += len(decoded)
        total_decode_failures += c_fail
        if not sha_ok:
            failures.append(f"Container SHA-256/size mismatch for {rel}: got {got_sha} ({got_bytes}B) != exp {exp_sha} ({exp_bytes}B)")
        if not ck_ok:
            failures.append(f"Container checksums.json mismatch for {rel}: got {got_sha} != {ck_sha}")
        if c_fail > 0:
            failures.append(f"Container bit-exact decode failure for {rel}: {c_fail} failed units")

        container_rows.append({
            "group": grp,
            "path": rel,
            "format": meta["format"],
            "file_bytes": got_bytes,
            "expected_bytes": exp_bytes,
            "sha256": got_sha,
            "expected_sha256": exp_sha,
            "sha256_match": sha_ok,
            "in_verify_checksums": ck_sha is not None,
            "verify_checksums_match": ck_ok,
            "decoded_units": len(decoded),
            "decode_failures": c_fail,
        })

    expected_disk_decodes = (6 * 1312) + (30 * 15) + (9 * 319) + (3 * 2552)  # 7872 + 450 + 2871 + 7656 = 18849
    check_inv("containers", "all_54_containers_sha256_exact", sum(1 for r in container_rows if r["sha256_match"]), 54, sum(1 for r in container_rows if r["sha256_match"]) == 54)
    check_inv("containers", "all_18849_disk_decodes_bit_exact", f"{total_disk_decodes - total_decode_failures}/{total_disk_decodes}", f"{expected_disk_decodes}/{expected_disk_decodes}", total_disk_decodes == expected_disk_decodes and total_decode_failures == 0)

    # ------------------------------------------------------------------
    # 5. Deterministic & stable-field comparison of all declared outputs
    # ------------------------------------------------------------------
    print("[CHECK] Verifying deterministic SHA-256 & stable fields across all outputs...", flush=True)
    output_rows = []
    for entry in manifest["reference_outputs"]["deterministic_files"]:
        rel = entry["path"]
        grp = entry["group"]
        gen_p = run_dir / rel
        if not gen_p.is_file():
            failures.append(f"Missing deterministic output: {rel}")
            output_rows.append({"group": grp, "path": rel, "mode": "exact_sha256", "exists": False, "passed": False, "detail": "missing"})
            continue
        got_sha = sha256_file(gen_p)
        got_bytes = gen_p.stat().st_size
        sha_ok = (got_sha.lower() == entry["sha256"].lower()) and (got_bytes == int(entry["bytes"]))
        ck_sha = checksums.get(rel)
        ck_ok = (ck_sha is None) or (got_sha.lower() == ck_sha.lower())
        ok = sha_ok and ck_ok
        if not ok:
            failures.append(f"Deterministic output mismatch {rel}: got {got_sha} ({got_bytes}B) != exp {entry['sha256']} ({entry['bytes']}B)")
        output_rows.append({
            "group": grp,
            "path": rel,
            "mode": "exact_sha256",
            "exists": True,
            "file_bytes": got_bytes,
            "expected_bytes": int(entry["bytes"]),
            "sha256": got_sha,
            "expected_sha256": entry["sha256"],
            "passed": ok,
            "detail": "exact_sha256" if ok else "mismatch",
        })

    for entry in manifest["reference_outputs"]["stable_field_files"]:
        rel = entry["path"]
        grp = entry["group"]
        gen_p = run_dir / rel
        ref_p = ref_root / rel
        if not gen_p.is_file():
            failures.append(f"Missing stable-field output: {rel}")
            output_rows.append({"group": grp, "path": rel, "mode": entry["mode"], "exists": False, "passed": False, "detail": "missing"})
            continue

        if entry["mode"] == "json_strip_nondet":
            strip_keys = set(entry["strip_keys"])
            gen_obj = json.loads(gen_p.read_text(encoding="utf-8"))
            if ref_p.is_file():
                ref_obj = json.loads(ref_p.read_text(encoding="utf-8"))
                diffs = diff_json(strip_json_keys(gen_obj, strip_keys), strip_json_keys(ref_obj, strip_keys))
                ok = len(diffs) == 0
                detail = f"stripped={sorted(strip_keys)}, diffs={len(diffs)}" if ok else "; ".join(diffs[:3])
            else:
                # Fallback when reference JSON is not bundled in verify-084302: compare stripped canonical SHA-256 stored in manifest!
                canon = json.dumps(strip_json_keys(gen_obj, strip_keys), sort_keys=True, ensure_ascii=False).encode("utf-8")
                got_canon_sha = sha256_bytes(canon)
                exp_canon_sha = entry["stripped_canonical_sha256"]
                ok = got_canon_sha == exp_canon_sha
                detail = f"canonical_stripped_sha256={'match' if ok else 'MISMATCH'}"
            # Also verify canonical stripped SHA-256 ALWAYS matches manifest
            canon = json.dumps(strip_json_keys(gen_obj, strip_keys), sort_keys=True, ensure_ascii=False).encode("utf-8")
            got_canon_sha = sha256_bytes(canon)
            canon_ok = got_canon_sha == entry["stripped_canonical_sha256"]
            ok = ok and canon_ok
            if not ok:
                failures.append(f"Stable JSON mismatch {rel}: {detail} (canon_ok={canon_ok})")
            output_rows.append({
                "group": grp,
                "path": rel,
                "mode": entry["mode"],
                "exists": True,
                "file_bytes": gen_p.stat().st_size,
                "expected_bytes": int(entry["bytes"]),
                "sha256": sha256_file(gen_p),
                "expected_sha256": entry["stripped_canonical_sha256"],
                "passed": ok,
                "detail": detail,
            })

        elif entry["mode"] == "r21_deliverables_inventory":
            with gen_p.open("r", encoding="utf-8", newline="") as f:
                gen_map = {r["rel_path"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(f)}
            mismatches = []
            for rp, (eb, esha) in entry["expected_deterministic_entries"].items():
                if rp not in gen_map:
                    mismatches.append(f"missing:{rp}")
                elif gen_map[rp] != (eb, esha):
                    mismatches.append(f"diff:{rp}")
            ok = len(mismatches) == 0
            detail = f"checked {len(entry['expected_deterministic_entries'])} deterministic entries, mismatches={len(mismatches)}"
            if not ok:
                failures.append(f"R21 deliverables_sha256 mismatch: {mismatches[:5]}")
            output_rows.append({
                "group": grp,
                "path": rel,
                "mode": entry["mode"],
                "exists": True,
                "file_bytes": gen_p.stat().st_size,
                "expected_bytes": int(entry["bytes"]),
                "sha256": sha256_file(gen_p),
                "expected_sha256": entry["sha256"],
                "passed": ok,
                "detail": detail,
            })
        else:
            raise ValueError(f"Unknown stable_field mode: {entry['mode']}")

    # ------------------------------------------------------------------
    # 6. Explicit domain-specific headline invariants (R21, R19, R20)
    # ------------------------------------------------------------------
    # R21 headline invariants directly from physical files & summary JSON
    r21_fa = (run_dir / "real/r21/files/mit41_T4096_f1_s1_strategy_a.r18c").stat().st_size
    r21_fb = (run_dir / "real/r21/files/mit41_T4096_f1_s1_strategy_b.r18c").stat().st_size
    r21_ca2_a = (run_dir / "real/r21/files/mit41_T4096_f1_s1_ca2_strategy_a.r18c").stat().st_size
    r21_ca2_b = (run_dir / "real/r21/files/mit41_T4096_f1_s1_ca2_strategy_b.r18c").stat().st_size
    r21_sum = json.loads((run_dir / "real/r21/results/r21_summary.json").read_text(encoding="utf-8"))
    huff_sec = r21_sum["secondary1_huffman_granularity"]

    check_inv("r21_holdout", "width_proxy_F1_S1_64B_physical_gain", f"{r21_fa}-{r21_fb}={r21_fa-r21_fb}", "5394791-5394727=64", r21_fa == 5394791 and r21_fb == 5394727 and (r21_fa - r21_fb) == 64)
    check_inv("r21_holdout", "ca2_both_sides_F1_S1_92B_physical_gain", f"{r21_ca2_a}-{r21_ca2_b}={r21_ca2_a-r21_ca2_b}", "5391917-5391825=92", r21_ca2_a == 5391917 and r21_ca2_b == 5391825 and (r21_ca2_a - r21_ca2_b) == 92)
    check_inv("r21_holdout", "huffman_granularity_147461_over_146438", f"{huff_sec['num_granularity_4096_to_32_bytes']}/{huff_sec['den_total_4096_to_exp32_bytes']}", "147461/146438", huff_sec["num_granularity_4096_to_32_bytes"] == 147461 and huff_sec["den_total_4096_to_exp32_bytes"] == 146438)
    check_inv("r21_holdout", "huffman_totals_5701940_5554479_5555502", (huff_sec["huff_bin_4096_post_bytes"], huff_sec["huff_bin_32_post_bytes"], huff_sec["huff_exp_32_post_bytes"]), "(5701940, 5554479, 5555502)", (huff_sec["huff_bin_4096_post_bytes"], huff_sec["huff_bin_32_post_bytes"], huff_sec["huff_exp_32_post_bytes"]) == (5701940, 5554479, 5555502))

    # R19 headline invariants
    r19_sum = json.loads((run_dir / "real/r19/results/r19_summary.json").read_text(encoding="utf-8"))
    hv = r19_sum["hypotheses_verdict"]
    check_inv("r19_positive", "H1_H2_H3_all_CONFIRMED", (hv["H1_periodic_0p05_gt_1pct_and_gt_rand_shift"]["verdict"], hv["H2_noise_4x_lt_1pct"]["verdict"], hv["H3_zero_noise_zstd3_overshadows_search"]["verdict"]), "('CONFIRMED', 'CONFIRMED', 'CONFIRMED')", all(v["verdict"] == "CONFIRMED" for v in hv.values()))
    check_inv("r19_positive", "periodic_0p05_67586B_vs_randshift_25345B", (hv["H1_periodic_0p05_gt_1pct_and_gt_rand_shift"]["periodic_0p05_r18_gain_bytes"], hv["H1_periodic_0p05_gt_1pct_and_gt_rand_shift"]["rand_shift_0p05_r18_gain_bytes"]), "(67586, 25345)", hv["H1_periodic_0p05_gt_1pct_and_gt_rand_shift"]["periodic_0p05_r18_gain_bytes"] == 67586 and hv["H1_periodic_0p05_gt_1pct_and_gt_rand_shift"]["rand_shift_0p05_r18_gain_bytes"] == 25345)
    check_inv("r19_positive", "zero_noise_zstd3_3573B_beats_r18B_25279B", (hv["H3_zero_noise_zstd3_overshadows_search"]["periodic_0_best_zstd3_ct"], hv["H3_zero_noise_zstd3_overshadows_search"]["periodic_0_r18_b_payload"]), "(3573, 25279)", hv["H3_zero_noise_zstd3_overshadows_search"]["periodic_0_best_zstd3_ct"] == 3573 and hv["H3_zero_noise_zstd3_overshadows_search"]["periodic_0_r18_b_payload"] == 25279)

    # Check audit/noise_sweep.py produced 80 data rows (10 seeds x 8 amplitudes)
    ns_log = (run_dir / "r31_logs" / "r19_audit_noise_sweep.log").read_text(encoding="utf-8")
    ns_stdout = ns_log.split("--- STDOUT ---\n", 1)[1].split("\n--- STDERR ---", 1)[0].strip().splitlines()
    check_inv("r19_positive", "audit_noise_sweep_80_rows", len(ns_stdout) - 1, 80, len(ns_stdout) == 81 and ns_stdout[0].startswith("seed,amplitude,"))

    # R20 headline invariants (preserving original preset failure AND exploratory 0.11 N nature)
    r20_fail = json.loads((run_dir / "real/r20/data/data_audit.json").read_text(encoding="utf-8"))
    r20_gcd = json.loads((run_dir / "real/r20/data/hardstop_diagnostics.json").read_text(encoding="utf-8"))
    r20_q011 = json.loads((run_dir / "real/r20/data/data_audit_quantum011.json").read_text(encoding="utf-8"))
    r20_fa = (run_dir / "real/r20/files/gait_all_T4096_f1_s1_strategy_a.r18c").stat().st_size
    r20_fb = (run_dir / "real/r20/files/gait_all_T4096_f1_s1_strategy_b.r18c").stat().st_size
    r20_ca2_a = (run_dir / "real/r20/files/gait_all_T4096_f1_s1_ca2_strategy_a.r18c").stat().st_size
    r20_ca2_b = (run_dir / "real/r20/files/gait_all_T4096_f1_s1_ca2_strategy_b.r18c").stat().st_size
    r20_t512_a = (run_dir / "real/r20/files/gait_all_T512_f1_s1_strategy_a.r18c").stat().st_size
    r20_t512_b = (run_dir / "real/r20/files/gait_all_T512_f1_s1_strategy_b.r18c").stat().st_size

    check_inv("r20_gait", "original_preset_hardstop_preserved", (r20_fail["status"], r20_fail["fixed_point_gate"]["scaled_max_int"], r20_fail["fixed_point_gate"]["overflow_subject_count"], r20_fail["fixed_point_gate"]["overflow_row_count"]), "('HARD_STOP_INT16_OVERFLOW', 191103, 165, 1847751)", r20_fail["status"] == "HARD_STOP_INT16_OVERFLOW" and r20_fail["fixed_point_gate"]["scaled_max_int"] == 191103 and r20_fail["fixed_point_gate"]["overflow_subject_count"] == 165 and r20_fail["fixed_point_gate"]["overflow_row_count"] == 1847751)
    check_inv("r20_gait", "exploratory_gcd11_zero_exceptions", (r20_gcd["global_gcd_of_val_x100"], r20_gcd["values_not_divisible_by_11"]), "(11, 0)", r20_gcd["global_gcd_of_val_x100"] == 11 and r20_gcd["values_not_divisible_by_11"] == 0)
    check_inv("r20_gait", "exploratory_011N_scaling_preserved", (r20_q011["status"], r20_q011["representation"]["quantum_num"], r20_q011["representation"]["quantum_den"], r20_q011["pure_power_of_10_gate_status"]), "('PASS_EXACT_LOSSLESS_QUANTUM_0.11N_INT16', 11, 100, 'FAILED_INT16_OVERFLOW_191103_SEE_data_audit.json')", r20_q011["status"] == "PASS_EXACT_LOSSLESS_QUANTUM_0.11N_INT16" and r20_q011["representation"]["quantum_num"] == 11 and r20_q011["representation"]["quantum_den"] == 100)
    check_inv("r20_gait", "t4096_F1_S1_41B_width_and_ca2", (r20_fa - r20_fb, r20_ca2_a - r20_ca2_b, r20_fa, r20_fb), "(41, 41, 2446147, 2446106)", (r20_fa, r20_fb, r20_ca2_a, r20_ca2_b) == (2446147, 2446106, 2446147, 2446106))
    check_inv("r20_gait", "t512_F1_S1_1B", (r20_t512_a - r20_t512_b, r20_t512_a, r20_t512_b), "(1, 2525451, 2525450)", (r20_t512_a, r20_t512_b) == (2525451, 2525450))

    # ------------------------------------------------------------------
    # 7. Independent timing summary
    # ------------------------------------------------------------------
    timing_rows = []
    for sid in expected_stage_ids:
        rec = completed_stages.get(sid, {})
        timing_rows.append({
            "stage_id": sid,
            "group": rec.get("group", ""),
            "status": rec.get("status", "missing"),
            "returncode": rec.get("returncode", -1),
            "elapsed_sec": rec.get("elapsed_sec", 0.0),
            "start_local": rec.get("start_local", ""),
            "end_local": rec.get("end_local", ""),
            "log_relpath": rec.get("log_relpath", ""),
        })

    validator_elapsed = round(time.perf_counter() - t0, 3)

    write_csv(out_dir / "r31_container_audit_54.csv", container_rows)
    write_csv(out_dir / "r31_outputs_audit.csv", output_rows)
    write_csv(out_dir / "r31_invariants_audit.csv", invariants)
    write_csv(out_dir / "r31_stage_timings.csv", timing_rows)

    all_passed = (len(failures) == 0)
    report = {
        "round": "R31",
        "timestamp_local": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "run_dir": str(run_dir),
        "ref_root": str(ref_root),
        "manifest_path": str(manifest_path),
        "all_passed": all_passed,
        "validator_elapsed_sec": validator_elapsed,
        "staging_elapsed_sec": state.get("staging_elapsed_sec", 0.0),
        "total_pipeline_stages_sec": round(sum(float(r["elapsed_sec"]) for r in timing_rows), 3),
        "counts": {
            "stages_expected": len(expected_stage_ids),
            "stages_passed": sum(1 for r in timing_rows if r["status"] == "ok"),
            "containers_total": len(container_rows),
            "containers_sha256_exact": sum(1 for r in container_rows if r["sha256_match"]),
            "containers_disk_decodes": total_disk_decodes,
            "containers_decode_failures": total_decode_failures,
            "outputs_total": len(output_rows),
            "outputs_passed": sum(1 for r in output_rows if r["passed"]),
            "invariants_total": len(invariants),
            "invariants_passed": sum(1 for r in invariants if r["passed"]),
            "total_failures": len(failures),
        },
        "raw_rebuilds": {
            "r21_holdout": r21_raw_info,
            "r19_positive": r19_raw_info,
            "r20_gait": r20_raw_info,
        },
        "offline_retest": offline_retest,
        "failures": failures,
    }
    (out_dir / "r31_verification_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== R31 POST-HOC VALIDATION SUMMARY ===", flush=True)
    print(json.dumps(report["counts"], indent=2), flush=True)
    print(f"all_passed={all_passed} | validator_elapsed={validator_elapsed:.2f}s | report={out_dir / 'r31_verification_report.json'}", flush=True)
    if not all_passed:
        print("FAILURES:", flush=True)
        for f in failures:
            print("  -", f, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

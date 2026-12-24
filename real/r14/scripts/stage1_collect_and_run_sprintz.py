"""
R14 Stage 1: Load ECG (96), UCI287 (462), UCI235 (462) in exact audit/factorial.py &
audit/household.py order; verify dataset SHA-256 hashes; run official C++ dblalock/sprintz
16-bit variants (delta_rle, xff_rle, delta_norle) with 100% dual-tail-poison bit-exact
round-trip verification; compute missing raw_zstd3 and d1_zstd3 for ECG & UCI287 with
100% bit-exact assertions; read & cross-verify all reusable per-block CSVs from R12/R13/audit;
and write the unified 1,020-block master billing table.
"""

import csv
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np
from compression import zstd as std_zstd

R14_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R14_DIR.parent
ROOT_DIR = REAL_DIR.parent
BIN_DIR = R14_DIR / "bin"
TMP_DIR = BIN_DIR / "tmp"
RESULTS_DIR = R14_DIR / "results"
LOGS_DIR = R14_DIR / "logs"
for d in (TMP_DIR, RESULTS_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
import task3_eval_mitbih as r02


def load_ecg_blocks():
    """Exact order of audit/factorial.py: records 200, 203, 205 x 32 blocks."""
    out = []
    for b in r02.load_blocks_from_records([{"record": str(i)} for i in [200, 203, 205]], 4096, 32):
        out.append({
            "dataset": "ECG",
            "subject": str(int(b["subject"])),
            "block_idx": int(b["block_idx"]),
            "season": "NA",
            "x": np.ascontiguousarray(b["x"], dtype=np.int16),
        })
    assert len(out) == 96
    return out


def load_uci287_blocks():
    """Exact order of audit/factorial.py: subjects 1..15."""
    out = []
    zpath = REAL_DIR / "r08" / "data" / "uci_287_raw.zip"
    with zipfile.ZipFile(zpath) as z:
        for sid in range(1, 16):
            p, = [n for n in z.namelist() if Path(n).name == f"{sid}.csv"]
            with z.open(p) as f:
                x = np.loadtxt(f, dtype=np.int16, delimiter=",", usecols=(1, 2, 3)).T
            for j in range(x.shape[1] // 4096):
                out.append({
                    "dataset": "UCI287",
                    "subject": str(sid),
                    "block_idx": j,
                    "season": "NA",
                    "x": np.ascontiguousarray(x[:, 4096 * j : 4096 * (j + 1)], dtype=np.int16),
                })
    assert len(out) == 462
    return out


def load_uci235_blocks():
    """Exact order of audit/household.py, cross-checked against R13 blocks_int16.npz & blocks_index.csv."""
    zpath = REAL_DIR / "r13" / "data" / "uci_235_raw.zip"
    zsha = hashlib.sha256(zpath.read_bytes()).hexdigest()
    assert zsha == "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff", f"UCI235 zip hash mismatch: {zsha}"

    npz_blocks = np.load(REAL_DIR / "r13" / "data" / "blocks_int16.npz")["blocks"]
    with open(REAL_DIR / "r13" / "data" / "blocks_index.csv", "r", encoding="utf-8") as f:
        meta_rows = list(csv.DictReader(f))
    assert len(meta_rows) == 462 and npz_blocks.shape == (462, 3, 4096)

    out = []
    with zipfile.ZipFile(zpath) as z, z.open("household_power_consumption.txt") as f:
        hdr = f.readline().strip().split(b";")
        assert hdr[-3:] == [b"Sub_metering_1", b"Sub_metering_2", b"Sub_metering_3"]
        rows = []
        prev = -2
        dates = {}
        idx = 0
        for lineno, line in enumerate(f, 2):
            day, tm, *fields = line.rstrip().split(b";")
            if day not in dates:
                dates[day] = datetime.date(*map(int, day.split(b"/")[::-1])).toordinal() * 1440
            tick = dates[day] + int(tm[:2]) * 60 + int(tm[3:5])
            assert tm[6:] == b"00"
            if tick != prev + 1:
                rows.clear()
            prev = tick
            if any(v in (b"", b"?") for v in fields[-3:]):
                rows.clear()
                continue
            rows.append(tuple(map(float, fields[-3:])))
            if len(rows) == 4096:
                a = np.array(rows)
                x = np.ascontiguousarray(a.T, dtype=np.int16)
                assert np.array_equal(a, x.T)
                assert x.tobytes() == npz_blocks[idx].tobytes(), f"UCI235 block {idx} mismatch vs blocks_int16.npz"
                assert int(meta_rows[idx]["start_line"]) == lineno - 4095
                out.append({
                    "dataset": "UCI235",
                    "subject": "H1",
                    "block_idx": idx,
                    "season": meta_rows[idx]["season"],
                    "x": x,
                })
                idx += 1
                rows.clear()
    assert len(out) == 462
    return out


def run_sprintz_on_dataset(ds_name: str, blocks: list[dict]) -> dict:
    """Export row-major (T, C) int16 blocks, run official C++ sprintz_cli.exe, verify 0 failures."""
    C, T = blocks[0]["x"].shape
    n_blocks = len(blocks)
    bin_path = TMP_DIR / f"{ds_name.lower()}_rowmajor_i16.bin"
    csv_path = RESULTS_DIR / f"sprintz_raw_{ds_name.lower()}.csv"

    with open(bin_path, "wb") as f:
        for b in blocks:
            x_tc = np.ascontiguousarray(b["x"].T, dtype=np.int16)
            assert x_tc.shape == (T, C)
            f.write(x_tc.tobytes())

    exe = BIN_DIR / "sprintz_cli.exe"
    cmd = [str(exe), "eval", str(bin_path), str(C), str(T), str(n_blocks), str(csv_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(proc.stdout.strip(), flush=True)
    if proc.stderr.strip():
        print("[STDERR]", proc.stderr.strip(), flush=True)

    # Remove temporary binary to keep workspace light (can always be regenerated from read-only sources)
    bin_path.unlink(missing_ok=True)

    parsed = {}
    stats = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bi = int(r["block_idx"])
            codec = r["codec"]
            repr_name = r["repr"]
            ok_exact = int(r["ok_exact_bytes"])
            ok_api = int(r["ok_api_bytes"])
            api_b = int(r["api_bytes"])
            exact_b = int(r["exact_bytes"])
            assert ok_exact == 1, f"Bit-exact verification failed on {ds_name} blk={bi} {codec} {repr_name}"
            parsed[(bi, codec, repr_name)] = {
                "header_bytes": int(r["header_bytes"]),
                "api_bytes": api_b,
                "exact_bytes": exact_b,
                "ok_api_bytes": ok_api,
                "enc_ms": float(r["enc_ms"]),
                "dec_ms": float(r["dec_ms"]),
            }
            sk = f"{codec}__{repr_name}"
            st = stats.setdefault(sk, {
                "n_blocks": 0,
                "n_ok_exact": 0,
                "n_ok_api": 0,
                "n_odd_trunc": 0,
                "total_api_bytes": 0,
                "total_exact_bytes": 0,
                "total_enc_ms": 0.0,
                "total_dec_ms": 0.0,
            })
            st["n_blocks"] += 1
            st["n_ok_exact"] += ok_exact
            st["n_ok_api"] += ok_api
            st["n_odd_trunc"] += int(exact_b != api_b)
            st["total_api_bytes"] += api_b
            st["total_exact_bytes"] += exact_b
            st["total_enc_ms"] += float(r["enc_ms"])
            st["total_dec_ms"] += float(r["dec_ms"])

    for st in stats.values():
        st["total_enc_ms"] = round(st["total_enc_ms"], 3)
        st["total_dec_ms"] = round(st["total_dec_ms"], 3)
    return {"per_block": parsed, "stats": stats}


def main():
    t0 = time.perf_counter()
    print("=== R14 Stage 1: Load Blocks, Audit Reusable CSVs, Compute Zstd & Official Sprintz ===", flush=True)

    ecg_blocks = load_ecg_blocks()
    uci287_blocks = load_uci287_blocks()
    uci235_blocks = load_uci235_blocks()

    # Cross-check input hashes against R12 flac_summary.json
    r12_flac_sum = json.loads((REAL_DIR / "r12" / "results" / "flac_summary.json").read_text(encoding="utf-8"))
    input_hashes = {}
    for ds_key, r12_key, blks in [("ECG", "ECG", ecg_blocks), ("UCI287", "chest", uci287_blocks), ("UCI235", None, uci235_blocks)]:
        h = hashlib.sha256()
        for b in blks:
            h.update(b["x"].tobytes())
        digest = h.hexdigest()
        if r12_key is not None:
            expected = r12_flac_sum["input_hashes"][r12_key]["sha256"]
            assert digest == expected, f"Hash mismatch on {ds_key}: {digest} != {expected}"
        input_hashes[ds_key] = {
            "n_blocks": len(blks),
            "C": int(blks[0]["x"].shape[0]),
            "T": int(blks[0]["x"].shape[1]),
            "raw_bytes_per_block": int(blks[0]["x"].nbytes),
            "total_raw_bytes": int(sum(b["x"].nbytes for b in blks)),
            "sha256": digest,
        }
    print("[HASH] Verified all 3 datasets (ECG=96, UCI287=462, UCI235=462; total=1020 blocks).", flush=True)

    # ------------------------------------------------------------------
    # 1. Run official C++ Sprintz on all 3 datasets
    # ------------------------------------------------------------------
    sprintz_results = {}
    sprintz_summary = {}
    for ds_key, blks in [("ECG", ecg_blocks), ("UCI287", uci287_blocks), ("UCI235", uci235_blocks)]:
        res = run_sprintz_on_dataset(ds_key, blks)
        sprintz_results[ds_key] = res["per_block"]
        sprintz_summary[ds_key] = res["stats"]

    # ------------------------------------------------------------------
    # 2. Load & Cross-Verify Reusable Per-Block Data (DO NOT RE-RUN!)
    # ------------------------------------------------------------------
    # 2a. audit/factorial.csv (ECG + chest, interval=32)
    audit_fact = {}
    with open(ROOT_DIR / "audit" / "factorial.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["interval"]) == 32:
                ds_key = "ECG" if r["dataset"] == "ECG" else "UCI287"
                audit_fact[(ds_key, str(int(r["subject"])), int(r["block"]))] = {
                    "huff_bin_32": int(r["binary"]),
                    "huff_exp_32": int(r["expanded"]),
                }
    assert len(audit_fact) == 558

    # 2b. R12 rice_per_block.csv (ECG + chest, interval=32)
    r12_rice = {}
    with open(REAL_DIR / "r12" / "results" / "rice_per_block.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["interval"]) != 32:
                continue
            ds_key = "ECG" if r["dataset"] == "ECG" else "UCI287"
            k = (ds_key, str(int(r["subject"])), int(r["block"]))
            rec = r12_rice.setdefault(k, {})
            cs = r["cand_set"]
            assert cs in ("binary", "expanded")
            tag = "bin" if cs == "binary" else "exp"
            rec[f"huff_{tag}_32"] = int(r["r02_post_fb_bytes"])
            rec[f"huff_{tag}_32_fb"] = int(r["r02_fell_back"])
            rec[f"huff_{tag}_32_pre"] = int(r["r02_pre_fb_bytes"])
            rec[f"rice_{tag}_32"] = int(r["rice_r02path_warm_post_fb_bytes"])
            rec[f"rice_{tag}_32_fb"] = int(r["rice_r02path_warm_fell_back"])
            rec[f"rice_{tag}_32_pre"] = int(r["rice_r02path_warm_pre_fb_bytes"])
    assert len(r12_rice) == 558
    for k, v in audit_fact.items():
        assert r12_rice[k]["huff_bin_32"] == v["huff_bin_32"]
        assert r12_rice[k]["huff_exp_32"] == v["huff_exp_32"]
    print("[REUSE] Cross-checked 558 ECG+UCI287 blocks: audit/factorial.csv == r12/rice_per_block.csv (100%).", flush=True)

    # 2c. R12 flac_per_block.csv (ECG + chest, sf_max_L8)
    r12_flac = {}
    with open(REAL_DIR / "r12" / "results" / "flac_per_block.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["encoder"] != "sf_max_L8":
                continue
            ds_key = "ECG" if r["dataset"] == "ECG" else "UCI287"
            k = (ds_key, str(int(r["subject"])), int(r["block"]))
            r12_flac[k] = {
                "flac_l8_bytes": int(r["total_bytes"]),
                "flac_l8_hdr_bytes": int(r["header_bytes"]),
            }
    assert len(r12_flac) == 558
    print("[REUSE] Loaded 558 ECG+UCI287 FLAC L8 per-block byte counts from r12/results/flac_per_block.csv.", flush=True)

    # 2d. R13 baselines_per_block.csv, factorial_per_block_wide.csv, rice256_per_block_wide.csv (UCI235, 462 blocks)
    r13_base = {}
    with open(REAL_DIR / "r13" / "results" / "baselines_per_block.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r13_base[int(r["block_idx"])] = r
    r13_fact = {}
    with open(REAL_DIR / "r13" / "results" / "factorial_per_block_wide.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r13_fact[int(r["block_idx"])] = r
    r13_rice = {}
    with open(REAL_DIR / "r13" / "results" / "rice256_per_block_wide.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r13_rice[int(r["block_idx"])] = r
    assert len(r13_base) == len(r13_fact) == len(r13_rice) == 462
    print("[REUSE] Loaded 462 UCI235 blocks from r13/results/{baselines,factorial,rice256}.", flush=True)

    # ------------------------------------------------------------------
    # 3. Compute Missing raw_zstd3 & d1_zstd3 for ECG & UCI287 (and spot-check UCI235)
    #    Plus diagnostic raw_zstd3_nohdr & raw_zstd3_rowmajor across all 1,020 blocks.
    # ------------------------------------------------------------------
    zstd_assertions = 0
    master_rows = []

    all_datasets = [
        ("ECG", ecg_blocks),
        ("UCI287", uci287_blocks),
        ("UCI235", uci235_blocks),
    ]

    # Cross-check ECG raw_zstd3 and d1_zstd3 sums against R02 task3_mitbih_results.json
    r02_json = json.loads((REAL_DIR / "r02" / "results" / "task3_mitbih_results.json").read_text(encoding="utf-8"))
    ecg_r02_raw_zstd3_ref = r02_json["splits"]["test_heldout"]["summary"]["raw_zstd3"]["total_bytes"]
    ecg_r02_d1_zstd3_ref = r02_json["splits"]["test_heldout"]["summary"]["delta1_zstd3"]["total_bytes"]

    ecg_raw_zstd3_sum = 0
    ecg_d1_zstd3_sum = 0

    for ds_key, blks in all_datasets:
        for global_i, b in enumerate(blks):
            x = b["x"]
            sid = b["subject"]
            bi = b["block_idx"]

            if ds_key == "UCI235":
                # Reuse verified R13 baselines_per_block.csv for raw_zstd3 & d1_zstd3
                rb = r13_base[bi]
                raw_zstd3_bytes = int(rb["raw_zstd3_bytes"])
                d1_zstd3_bytes = int(rb["d1_zstd3_bytes"])
                flac_l8_bytes = int(rb["flac_blk_3ch_lvl8_bytes"])
                flac_l8_hdr_bytes = int(rb["flac_blk_3ch_lvl8_hdr_bytes"])

                # Verify exact formula match on first 5 blocks + every 50th block (and 100% nohdr/rowmajor diagnostic)
                if bi < 5 or bi % 50 == 0:
                    b_rz, _ = r02.encode_int_block(x, r02.INT_M_RAW, r02.ENT_ZSTD)
                    assert len(b_rz) == raw_zstd3_bytes and r02.verify_int_exact(x, r02.decode_int_block(b_rz))
                    b_dz, _ = r02.encode_int_block(x, r02.INT_M_DELTA1, r02.ENT_ZSTD)
                    assert len(b_dz) == d1_zstd3_bytes and r02.verify_int_exact(x, r02.decode_int_block(b_dz))
                    zstd_assertions += 2

                rf = r13_fact[bi]
                rr = r13_rice[bi]
                huff_bin_32 = int(rf["bin_32_post_bytes"])
                huff_bin_32_fb = int(rf["bin_32_fb"])
                huff_bin_32_pre = int(rf["bin_32_pre_bytes"])
                huff_exp_32 = int(rf["exp_32_post_bytes"])
                huff_exp_32_fb = int(rf["exp_32_fb"])
                huff_exp_32_pre = int(rf["exp_32_pre_bytes"])
                rice_bin_32 = int(rr["bin_32_post_bytes"])
                rice_bin_32_fb = int(rr["bin_32_fb"])
                rice_bin_32_pre = int(rr["bin_32_pre_bytes"])
                rice_exp_32 = int(rr["exp_32_post_bytes"])
                rice_exp_32_fb = int(rr["exp_32_fb"])
                rice_exp_32_pre = int(rr["exp_32_pre_bytes"])
            else:
                # Compute missing raw_zstd3 & d1_zstd3 for ECG and UCI287 with 100% bit-exact assertions
                b_rz, _ = r02.encode_int_block(x, r02.INT_M_RAW, r02.ENT_ZSTD)
                assert r02.verify_int_exact(x, r02.decode_int_block(b_rz)), f"raw_zstd3 mismatch {ds_key} {sid} {bi}"
                raw_zstd3_bytes = len(b_rz)
                zstd_assertions += 1

                b_dz, _ = r02.encode_int_block(x, r02.INT_M_DELTA1, r02.ENT_ZSTD)
                assert r02.verify_int_exact(x, r02.decode_int_block(b_dz)), f"d1_zstd3 mismatch {ds_key} {sid} {bi}"
                d1_zstd3_bytes = len(b_dz)
                zstd_assertions += 1

                if ds_key == "ECG":
                    ecg_raw_zstd3_sum += raw_zstd3_bytes
                    ecg_d1_zstd3_sum += d1_zstd3_bytes

                k = (ds_key, sid, bi)
                flac_l8_bytes = r12_flac[k]["flac_l8_bytes"]
                flac_l8_hdr_bytes = r12_flac[k]["flac_l8_hdr_bytes"]
                rec = r12_rice[k]
                huff_bin_32 = rec["huff_bin_32"]
                huff_bin_32_fb = rec["huff_bin_32_fb"]
                huff_bin_32_pre = rec["huff_bin_32_pre"]
                huff_exp_32 = rec["huff_exp_32"]
                huff_exp_32_fb = rec["huff_exp_32_fb"]
                huff_exp_32_pre = rec["huff_exp_32_pre"]
                rice_bin_32 = rec["rice_bin_32"]
                rice_bin_32_fb = rec["rice_bin_32_fb"]
                rice_bin_32_pre = rec["rice_bin_32_pre"]
                rice_exp_32 = rec["rice_exp_32"]
                rice_exp_32_fb = rec["rice_exp_32_fb"]
                rice_exp_32_pre = rec["rice_exp_32_pre"]

            # Diagnostic: raw zstd(3) frame alone without 18B SLI2 header (both col-major and row-major)
            # Note: raw_zstd3_bytes - 18 == len(std_zstd.compress(x.tobytes(), level=3))
            raw_zstd3_nohdr_bytes = raw_zstd3_bytes - 18
            d1_zstd3_nohdr_bytes = d1_zstd3_bytes - 18
            # Also check row-major raw int16 Zstd3 (+18B SLI2 equivalent) as a diagnostic
            x_rm = np.ascontiguousarray(x.T, dtype=np.int16)
            z_rm = std_zstd.compress(x_rm.tobytes(), level=3)
            assert std_zstd.decompress(z_rm) == x_rm.tobytes()
            raw_zstd3_rowmajor_nohdr_bytes = len(z_rm)

            # Sprintz results (global_i is index within dataset: 0..n_blocks-1)
            sp = sprintz_results[ds_key]
            sp_delta_twos = sp[(global_i, "sprintz_delta_16b", "twos_comp")]["exact_bytes"]
            sp_xff_twos = sp[(global_i, "sprintz_xff_16b", "twos_comp")]["exact_bytes"]
            sp_dnorle_twos = sp[(global_i, "sprintz_delta_norle_16b", "twos_comp")]["exact_bytes"]
            sp_delta_off = sp[(global_i, "sprintz_delta_16b", "offset_u16")]["exact_bytes"]
            sp_xff_off = sp[(global_i, "sprintz_xff_16b", "offset_u16")]["exact_bytes"]
            sp_dnorle_off = sp[(global_i, "sprintz_delta_norle_16b", "offset_u16")]["exact_bytes"]

            master_rows.append({
                "dataset": ds_key,
                "subject": sid,
                "block_idx": bi,
                "ds_seq_idx": global_i,
                "season": b["season"],
                "C": int(x.shape[0]),
                "T": int(x.shape[1]),
                "raw_bytes": int(x.nbytes),
                # Baselines (all self-describing with own headers, 0B menu tag)
                "raw_zstd3_bytes": raw_zstd3_bytes,
                "d1_zstd3_bytes": d1_zstd3_bytes,
                "raw_zstd3_nohdr_bytes": raw_zstd3_nohdr_bytes,
                "d1_zstd3_nohdr_bytes": d1_zstd3_nohdr_bytes,
                "raw_zstd3_rowmajor_nohdr_bytes": raw_zstd3_rowmajor_nohdr_bytes,
                "flac_l8_bytes": flac_l8_bytes,
                "flac_l8_hdr_bytes": flac_l8_hdr_bytes,
                "sprintz_delta_16b_bytes": sp_delta_twos,
                "sprintz_xff_16b_bytes": sp_xff_twos,
                "sprintz_delta_norle_16b_bytes": sp_dnorle_twos,
                "sprintz_delta_16b_offset_bytes": sp_delta_off,
                "sprintz_xff_16b_offset_bytes": sp_xff_off,
                "sprintz_delta_norle_16b_offset_bytes": sp_dnorle_off,
                "sprintz_best_16b_bytes": min(sp_delta_twos, sp_xff_twos),
                # R02 Huffman shared-path (interval 32, includes 18B header + 1B internal fallback selector)
                "huff_bin_32_bytes": huff_bin_32,
                "huff_bin_32_fb": huff_bin_32_fb,
                "huff_bin_32_pre_bytes": huff_bin_32_pre,
                "huff_exp_32_bytes": huff_exp_32,
                "huff_exp_32_fb": huff_exp_32_fb,
                "huff_exp_32_pre_bytes": huff_exp_32_pre,
                # R12 Rice-256 warm shared-path (interval 32, includes 18B+subhdr+warmup + 1B internal fallback selector)
                "rice_bin_32_bytes": rice_bin_32,
                "rice_bin_32_fb": rice_bin_32_fb,
                "rice_bin_32_pre_bytes": rice_bin_32_pre,
                "rice_exp_32_bytes": rice_exp_32,
                "rice_exp_32_fb": rice_exp_32_fb,
                "rice_exp_32_pre_bytes": rice_exp_32_pre,
            })

    assert ecg_raw_zstd3_sum == ecg_r02_raw_zstd3_ref, (
        f"ECG raw_zstd3 sum mismatch vs R02: {ecg_raw_zstd3_sum} != {ecg_r02_raw_zstd3_ref}"
    )
    assert ecg_d1_zstd3_sum == ecg_r02_d1_zstd3_ref, (
        f"ECG d1_zstd3 sum mismatch vs R02: {ecg_d1_zstd3_sum} != {ecg_r02_d1_zstd3_ref}"
    )
    print(
        f"[CHECK] ECG raw_zstd3 ({ecg_raw_zstd3_sum} B) and d1_zstd3 ({ecg_d1_zstd3_sum} B) "
        f"== R02 task3_mitbih_results.json exact match!",
        flush=True,
    )
    assert len(master_rows) == 1020

    master_csv = RESULTS_DIR / "per_block_master.csv"
    with open(master_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(master_rows[0].keys()))
        w.writeheader()
        w.writerows(master_rows)

    audit_obj = {
        "input_hashes": input_hashes,
        "zstd_bit_exact_assertions": zstd_assertions,
        "ecg_raw_zstd3_r02_verified": ecg_raw_zstd3_sum,
        "sprintz_summary": sprintz_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    audit_json = RESULTS_DIR / "sprintz_audit.json"
    audit_json.write_text(json.dumps(audit_obj, indent=2), encoding="utf-8")

    print(f"[DONE] Wrote {master_csv} (1020 rows) and {audit_json} in {audit_obj['elapsed_sec']}s.", flush=True)
    print("\n--- Quick Summary: Total Bytes by Dataset (0B menu tag) ---")
    for ds_key in ("ECG", "UCI287", "UCI235"):
        sub = [r for r in master_rows if r["dataset"] == ds_key]
        cols = [
            "raw_bytes", "raw_zstd3_bytes", "d1_zstd3_bytes", "flac_l8_bytes",
            "sprintz_delta_16b_bytes", "sprintz_xff_16b_bytes", "sprintz_delta_norle_16b_bytes",
            "huff_bin_32_bytes", "huff_exp_32_bytes", "rice_bin_32_bytes", "rice_exp_32_bytes",
        ]
        print(f"\n[{ds_key}] (N={len(sub)} blocks)")
        for col in cols:
            tot = sum(r[col] for r in sub)
            bpv = 8.0 * tot / (sum(r["raw_bytes"] for r in sub) // 2)
            print(f"  {col:30s}: {tot:10d} B  ({bpv:.4f} b/v)")


if __name__ == "__main__":
    main()

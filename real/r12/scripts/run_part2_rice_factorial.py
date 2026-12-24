"""
R12 Part 2: Independent Rice-256 Residual Backend Factorial Evaluation & Cost-Aware Exploration.

Runs exact 4096/128/32 decision intervals x {binary, expanded} shared-path grid on:
  - MIT-BIH 200/203/205 (96 blocks, C=2, T=4096, int16; expanded lags=[140, 460])
  - UCI287 all 15 subjects (462 blocks, C=3, T=4096, int16; expanded lags=[20, 67])

Evaluations (ALL 100% bit-exact decoded & verified on both pre-fallback and post-fallback bitstreams):
  1. R02 bitlen_huff reference (verified byte-for-byte against audit/factorial.csv)
  2. Primary Rice-256 (separate_warmup=True, fixed R02 path, Rice fallback +1B selector)
  3. Sensitivity Rice-256 no_warmup (separate_warmup=False, fixed R02 path, Rice fallback)
  4. Secondary Exploration CA1_local_rice (zero test tuning, local min-k Rice cost + frozen dp=(6,15))
  5. Secondary Exploration CA2_partk_cd   (zero test tuning, partition-k coordinate descent + frozen dp=(6,15))
"""

import csv
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

R12_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R12_DIR.parent
ROOT_DIR = REAL_DIR.parent
RESULTS_DIR = R12_DIR / "results"
LOGS_DIR = R12_DIR / "logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(R12_DIR / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))

import rice_codec as rc
import task3_eval_mitbih as r02


def verify_edge_cases():
    """Unit test Rice-256 encoder/decoder on extreme int16 values, zeros, and random arrays."""
    rng = np.random.default_rng(12345)
    cases = [
        np.zeros((2, 4096), dtype=np.int16),
        np.full((3, 4096), -32768, dtype=np.int16),
        np.full((2, 4096), 32767, dtype=np.int16),
        rng.integers(-32768, 32768, size=(3, 4096), dtype=np.int16),
        rng.integers(-10, 11, size=(2, 4096), dtype=np.int16),
    ]
    # Also include alternating min/max int16
    alt = np.empty((2, 4096), dtype=np.int16)
    alt[:, 0::2] = -32768
    alt[:, 1::2] = 32767
    cases.append(alt)

    n_tests = 0
    for arr in cases:
        for warm in (True, False):
            buf, info = rc.encode_int_residuals_rice(arr, part_log2=8, separate_warmup=warm)
            rec = rc.decode_int_residuals_rice(buf, arr.shape[0], arr.shape[1])
            assert rec.dtype == np.int16 and rec.shape == arr.shape and rec.tobytes() == arr.tobytes()
            assert info["res_total_bytes"] == len(buf)
            assert info["res_total_bytes"] == (
                info["res_subhdr_bytes"] + info["res_warmup_bytes"] + info["res_k_bytes"] + info["res_bitstream_bytes"]
            )
            n_tests += 1

    # Verify CA1 exactness at seg_len=4096 against actual Rice encoding bits
    x_test = rng.integers(-2000, 2000, size=(3, 4096), dtype=np.int16)
    cand = np.array([0, 1, 20, 35], dtype=np.int32)
    ca1_costs = rc._rice_segment_costs_local(x_test, cand, 4096, 256, True)
    for m_idx, L in enumerate(cand):
        lt = np.full((3, 1), int(L), dtype=np.int32)
        d = r02._apply_int_lag_predictor(x_test, lt, 4096)
        _, rinfo = rc.encode_int_residuals_rice(d, part_log2=8, separate_warmup=True)
        assert int(ca1_costs[0, :, m_idx].sum()) == rinfo["rice_total_bits"], (
            f"CA1 mismatch for L={L}: {ca1_costs[0,:,m_idx].sum()} vs {rinfo['rice_total_bits']}"
        )
        n_tests += 1
    return n_tests


def load_inputs():
    """Exact same 96 ECG + 462 Chest blocks as audit/factorial.py."""
    items = []
    for b in r02.load_blocks_from_records([{"record": str(i)} for i in [200, 203, 205]], 4096, 32):
        items.append(("ECG", int(b["subject"]), int(b["block_idx"]), np.ascontiguousarray(b["x"], dtype=np.int16), 140, 460))
    with zipfile.ZipFile(REAL_DIR / "r08" / "data" / "uci_287_raw.zip") as z:
        for sid in range(1, 16):
            p, = [n for n in z.namelist() if Path(n).name == f"{sid}.csv"]
            with z.open(p) as f:
                x = np.loadtxt(f, dtype=np.int16, delimiter=",", usecols=(1, 2, 3)).T
            for j in range(x.shape[1] // 4096):
                items.append(("chest", sid, j, np.ascontiguousarray(x[:, 4096 * j : 4096 * (j + 1)], dtype=np.int16), 20, 67))
    assert sum(1 for r in items if r[0] == "ECG") == 96
    assert sum(1 for r in items if r[0] == "chest") == 462
    return items


def load_gold_factorial():
    gold = {}
    with open(ROOT_DIR / "audit" / "factorial.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ds = r["dataset"]
            sid = int(r["subject"])
            blk = int(r["block"])
            iv = int(r["interval"])
            gold[(ds, sid, blk, iv, "binary")] = int(r["binary"])
            gold[(ds, sid, blk, iv, "expanded")] = int(r["expanded"])
    return gold


def main():
    t0 = time.perf_counter()
    print("=== R12 Part 2: Independent Rice-256 Factorial & Cost-Aware Evaluation ===", flush=True)

    # 1. Edge-case unit tests + JIT warmup
    n_unit = verify_edge_cases()
    print(f"[UNIT] Passed {n_unit} Rice edge-case & CA1 exactness assertions ({time.perf_counter()-t0:.2f}s).", flush=True)

    items = load_inputs()
    gold = load_gold_factorial()

    # Cross-check input hashes against Part 1
    hashes = {}
    for ds in ["ECG", "chest"]:
        h = hashlib.sha256()
        for r in items:
            if r[0] == ds:
                h.update(r[3].tobytes())
        hashes[ds] = h.hexdigest()
    flac_sum_path = RESULTS_DIR / "flac_summary.json"
    if flac_sum_path.exists():
        flac_sum = json.loads(flac_sum_path.read_text(encoding="utf-8"))
        for ds in ["ECG", "chest"]:
            assert hashes[ds] == flac_sum["input_hashes"][ds]["sha256"], f"Input hash mismatch on {ds}!"
        print("[HASH] Input block tensors 100% identical to Part 1 FLAC (SHA-256 verified).", flush=True)

    # Warmup remaining Numba kernels on first ECG and Chest block
    _x_ecg = items[0][3]
    _ = rc.encode_shared_rice_with_fb(_x_ecg, 32, 140, 460, selector_mode="ca2_partk_cd", separate_warmup=True)
    _ = r02.encode_int_block_fb(_x_ecg, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, "d1_d2", seg_len=32, lag_min=140, lag_max=460)
    print(f"[JIT] Warmup complete ({time.perf_counter()-t0:.2f}s).", flush=True)

    INTERVALS = [4096, 128, 32]
    MODES = [
        ("rice_r02path_warm", "r02", True),
        ("rice_r02path_nowarm", "r02", False),
        ("rice_ca1_local", "ca1_local_rice", True),
        ("rice_ca2_partk_cd", "ca2_partk_cd", True),
    ]

    rows = []
    n_bitexact_r02 = 0
    n_bitexact_rice = 0
    n_gold_matches = 0

    t_eval0 = time.perf_counter()
    for idx_blk, (ds, sid, blk, x, lo, hi) in enumerate(items):
        # Precompute d1 and d2 under R02 bitlen_huff and under Rice (warm & nowarm)
        b_r02_d1, _ = r02.encode_int_block(x, r02.INT_M_DELTA1, r02.ENT_BITLEN_HUFF)
        b_r02_d2, _ = r02.encode_int_block(x, r02.INT_M_DELTA2, r02.ENT_BITLEN_HUFF)
        assert r02.verify_int_exact(x, r02.decode_int_block(b_r02_d1))
        assert r02.verify_int_exact(x, r02.decode_int_block(b_r02_d2))
        n_bitexact_r02 += 2

        d1_arr = r02._encode_delta1_i16(x)
        d2_arr = r02._encode_delta2_i16(x)
        precomp = {}
        for warm in (True, False):
            bd1_blob, bd1_info = rc.encode_int_block_rice_from_residuals(d1_arr, r02.INT_M_DELTA1, 32, b"", separate_warmup=warm)
            bd2_blob, bd2_info = rc.encode_int_block_rice_from_residuals(d2_arr, r02.INT_M_DELTA2, 32, b"", separate_warmup=warm)
            y1 = rc.decode_int_block_r12(bd1_blob)
            y2 = rc.decode_int_block_r12(bd2_blob)
            assert r02.verify_int_exact(x, y1) and r02.verify_int_exact(x, y2)
            n_bitexact_rice += 2
            precomp[warm] = ((bd1_blob, bd1_info), (bd2_blob, bd2_info))

        for iv in INTERVALS:
            for cset, lmin, lmax in [("binary", 0, 1), ("expanded", lo, hi)]:
                # --- 1. Exact R02 bitlen_huff (pre-fb and post-fb) ---
                b_r02_prim, bd_r02_prim = r02.encode_int_block(
                    x, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, seg_len=iv, lag_min=lmin, lag_max=lmax
                )
                b_r02_fb, bd_r02_fb = r02.encode_int_block_fb(
                    x, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, "d1_d2", seg_len=iv, lag_min=lmin, lag_max=lmax
                )
                assert r02.verify_int_exact(x, r02.decode_int_block(b_r02_prim))
                assert r02.verify_int_exact(x, r02.decode_int_block(b_r02_fb))
                n_bitexact_r02 += 2
                assert len(b_r02_fb) == gold[(ds, sid, blk, iv, cset)], (
                    f"R02 gold mismatch on {(ds, sid, blk, iv, cset)}: {len(b_r02_fb)} vs {gold[(ds, sid, blk, iv, cset)]}"
                )
                n_gold_matches += 1

                row = {
                    "dataset": ds,
                    "subject": sid,
                    "block": blk,
                    "interval": iv,
                    "cand_set": cset,
                    "C": int(x.shape[0]),
                    "T": int(x.shape[1]),
                    "raw_bytes": int(x.nbytes),
                    "r02_d1_bytes": len(b_r02_d1),
                    "r02_d2_bytes": len(b_r02_d2),
                    "r02_pre_fb_bytes": len(b_r02_prim),
                    "r02_pre_fb_side_bytes": bd_r02_prim["side_bytes"],
                    "r02_pre_fb_res_bytes": bd_r02_prim["residual_bytes"],
                    "r02_post_fb_bytes": len(b_r02_fb),
                    "r02_fell_back": bd_r02_fb["fell_back"],
                    "r02_post_fb_side_bytes": bd_r02_fb["side_bytes"],
                    "r02_post_fb_res_bytes": bd_r02_fb["residual_bytes"],
                }

                # --- 2..5. Rice Modes ---
                for mname, sel_mode, warm in MODES:
                    p_d1, p_d2 = precomp[warm]
                    res = rc.encode_shared_rice_with_fb(
                        x, seg_len=iv, lag_min=lmin, lag_max=lmax,
                        selector_mode=sel_mode, separate_warmup=warm,
                        precomputed_d1=p_d1, precomputed_d2=p_d2,
                    )
                    # Bit-exact verification on BOTH pre-fallback and post-fallback bitstreams
                    y_prim = rc.decode_int_block_r12(res["blob_prim"])
                    y_fin = rc.decode_int_block_r12(res["blob_final"])
                    assert r02.verify_int_exact(x, y_prim), f"Bit-exact FAILED pre-fb {mname} {(ds, sid, blk, iv, cset)}"
                    assert r02.verify_int_exact(x, y_fin), f"Bit-exact FAILED post-fb {mname} {(ds, sid, blk, iv, cset)}"
                    n_bitexact_rice += 2

                    bp = res["bd_prim"]
                    bf = res["bd_final"]
                    ps = res["path_stats"]

                    # Verify exact byte sum invariant
                    assert len(res["blob_prim"]) == bp["header_bytes"] + bp["side_bytes"] + bp["residual_bytes"]
                    assert len(res["blob_final"]) == 1 + bf["header_bytes"] + bf["side_bytes"] + bf["residual_bytes"]

                    row[f"{mname}_d1_bytes"] = bf["d1_bytes"]
                    row[f"{mname}_d2_bytes"] = bf["d2_bytes"]
                    row[f"{mname}_pre_fb_bytes"] = bp["total_bytes"]
                    row[f"{mname}_pre_fb_side_bytes"] = bp["side_bytes"]
                    row[f"{mname}_pre_fb_res_bytes"] = bp["residual_bytes"]
                    row[f"{mname}_pre_fb_k_bytes"] = bp["res_k_bytes"]
                    row[f"{mname}_pre_fb_bs_bytes"] = bp["res_bitstream_bytes"]
                    row[f"{mname}_pre_fb_unary_bits"] = bp["rice_unary_bits"]
                    row[f"{mname}_pre_fb_rem_bits"] = bp["rice_rem_bits"]
                    row[f"{mname}_pre_fb_pad_bits"] = bp["rice_pad_bits"]
                    row[f"{mname}_pre_fb_k_mean"] = round(bp["k_mean"], 4)
                    row[f"{mname}_post_fb_bytes"] = bf["total_bytes"]
                    row[f"{mname}_fell_back"] = bf["fell_back"]
                    row[f"{mname}_post_fb_side_bytes"] = bf["side_bytes"]
                    row[f"{mname}_post_fb_res_bytes"] = bf["residual_bytes"]
                    row[f"{mname}_n_seg_lag0"] = ps["n_seg_lag0"]
                    row[f"{mname}_n_seg_lag1"] = ps["n_seg_lag1"]
                    row[f"{mname}_n_seg_long"] = ps["n_seg_long"]
                    row[f"{mname}_n_switches"] = ps["n_switches"]

                rows.append(row)

        if (idx_blk + 1) % 96 == 0 or (idx_blk + 1) == len(items):
            print(
                f"  Progress: {idx_blk+1}/{len(items)} blocks ({time.perf_counter()-t_eval0:.1f}s) | "
                f"R02 gold={n_gold_matches}, R02 bit-exact={n_bitexact_r02}, Rice bit-exact={n_bitexact_rice}",
                flush=True,
            )

    # Write per-block CSV
    csv_path = RESULTS_DIR / "rice_per_block.csv"
    keys = list(rows[0].keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # --- Quick Repeated Timing Benchmark for Rice-256 Backend (seg_len=32, expanded & binary) ---
    print("\n--- Repeated CPU Timing (3 reps, Rice-256 fixed R02 path, seg_len=32, expanded) ---", flush=True)
    rice_timing = {}
    for ds in ["ECG", "chest"]:
        ds_items = [r for r in items if r[0] == ds]
        raw_mb = sum(r[3].nbytes for r in ds_items) / (1024 * 1024)
        # Precompute blobs once for decode timing
        enc_blobs_exp = []
        enc_blobs_bin = []
        for _, _, _, x, lo, hi in ds_items:
            enc_blobs_exp.append(rc.encode_shared_rice_with_fb(x, 32, lo, hi, "r02", True)["blob_final"])
            enc_blobs_bin.append(rc.encode_shared_rice_with_fb(x, 32, 0, 1, "r02", True)["blob_final"])

        rice_timing[ds] = {}
        for label, lmin_fn, lmax_fn, blobs in [
            ("binary_S32_rice", lambda lo, hi: 0, lambda lo, hi: 1, enc_blobs_bin),
            ("expanded_S32_rice", lambda lo, hi: lo, lambda lo, hi: hi, enc_blobs_exp),
        ]:
            enc_ms = []
            dec_ms = []
            for _ in range(3):
                w0 = time.perf_counter_ns()
                for _, _, _, x, lo, hi in ds_items:
                    _ = rc.encode_shared_rice_with_fb(x, 32, lmin_fn(lo, hi), lmax_fn(lo, hi), "r02", True)
                enc_ms.append((time.perf_counter_ns() - w0) / 1e6)

                w0 = time.perf_counter_ns()
                for b in blobs:
                    _ = rc.decode_int_block_r12(b)
                dec_ms.append((time.perf_counter_ns() - w0) / 1e6)
            rice_timing[ds][label] = {
                "n_reps": 3,
                "enc_wall_ms_runs": [round(v, 2) for v in enc_ms],
                "enc_wall_ms_median": round(float(np.median(enc_ms)), 2),
                "enc_mb_s_median": round(raw_mb / (float(np.median(enc_ms)) / 1000.0), 3),
                "dec_wall_ms_runs": [round(v, 2) for v in dec_ms],
                "dec_wall_ms_median": round(float(np.median(dec_ms)), 2),
                "dec_mb_s_median": round(raw_mb / (float(np.median(dec_ms)) / 1000.0), 3),
            }
            print(
                f"  [RICE TIME] {ds:5s} {label:18s}: enc={rice_timing[ds][label]['enc_wall_ms_median']:7.1f}ms "
                f"({rice_timing[ds][label]['enc_mb_s_median']:6.2f} MB/s) | "
                f"dec={rice_timing[ds][label]['dec_wall_ms_median']:6.1f}ms "
                f"({rice_timing[ds][label]['dec_mb_s_median']:6.2f} MB/s)",
                flush=True,
            )

    # Save assertions & timing summary
    assertions = {
        "input_hashes": hashes,
        "unit_edge_case_assertions": n_unit,
        "r02_gold_factorial_matches": n_gold_matches,
        "r02_bitexact_assertions": n_bitexact_r02,
        "rice_bitexact_assertions": n_bitexact_rice,
        "total_bitexact_assertions": n_bitexact_r02 + n_bitexact_rice,
        "failures": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rice_timing": rice_timing,
    }
    (RESULTS_DIR / "assertions_summary.json").write_text(json.dumps(assertions, indent=2), encoding="utf-8")

    # Quick console summary table of factorial totals
    print("\n=== Quick Factorial Totals (Bytes, Post-Fallback & Pre-Fallback) ===", flush=True)
    for ds in ["ECG", "chest"]:
        print(f"\nDataset: {ds}", flush=True)
        for prefix, label in [
            ("r02", "R02 bitlen_huff"),
            ("rice_r02path_warm", "Rice-256 (fixed R02 path, warmup)"),
            ("rice_r02path_nowarm", "Rice-256 (fixed R02 path, no_warmup)"),
            ("rice_ca1_local", "Rice-256 (CA1 local min-k)"),
            ("rice_ca2_partk_cd", "Rice-256 (CA2 partition-k CD)"),
        ]:
            print(f"  [{label}]", flush=True)
            for stage in ["post_fb", "pre_fb"]:
                col = f"{prefix}_{stage}_bytes"
                vals = {}
                for iv in INTERVALS:
                    for cs in ["binary", "expanded"]:
                        vals[(iv, cs)] = sum(r[col] for r in rows if r["dataset"] == ds and r["interval"] == iv and r["cand_set"] == cs)
                b4, e4 = vals[(4096, "binary")], vals[(4096, "expanded")]
                b128, e128 = vals[(128, "binary")], vals[(128, "expanded")]
                b32, e32 = vals[(32, "binary")], vals[(32, "expanded")]
                inter = (b32 - e32) - (b4 - e4)
                tot_gain = b4 - e32
                share = (inter / tot_gain) if tot_gain != 0 else float("nan")
                print(
                    f"    {stage:7s} | 4096: B={b4:9,d} E={e4:9,d} (B-E={b4-e4:+7,d}) | "
                    f"128: B={b128:9,d} E={e128:9,d} (B-E={b128-e128:+7,d}) | "
                    f"32: B={b32:9,d} E={e32:9,d} (B-E={b32-e32:+7,d}) | "
                    f"inter={inter:+7,d}B ({100*inter/b4:+.4f}% of B4096, share={share:.3f})",
                    flush=True,
                )

    print(f"\nDone Part 2 in {assertions['elapsed_sec']:.2f}s. Zero assertion failures.", flush=True)


if __name__ == "__main__":
    main()

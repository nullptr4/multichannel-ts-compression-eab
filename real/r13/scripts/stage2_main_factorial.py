"""
R13 Stage 2: Main 3x2 Controlled Factorial Evaluation (R02 INT_M_SHARED_VAR + ENT_BITLEN_HUFF).
Follows audit/factorial.py exactly:
  - Fixed 4096-sample blocks, 3 columns (Sub_metering_1/2/3), native lossless int16
  - Shared path (INT_M_SHARED_VAR), dp_c=6.0, dp_j=15.0, include_delta2_in_cand=True
  - Decision intervals: 4096, 128, 32
  - Candidate sets:
      * binary   = {D1, D2}               (lag_min=0, lag_max=1)
      * expanded = {D1, D2, 1416..1464}   (lag_min=1416, lag_max=1464)
  - Per-block fallback to {D1, D2} (+1B explicit selector), full billing of header/path/residual/selector
  - 100% bit-exact decode assertions on EVERY pre-fallback and post-fallback stream,
    plus exact byte-for-byte parity verification against r02.encode_int_block_fb.
"""

import csv
import json
import os
import struct
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

R13_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R13_DIR.parent
DATA_DIR = R13_DIR / "data"
RESULTS_DIR = R13_DIR / "results"
LOGS_DIR = R13_DIR / "logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "scripts"))
import task3_eval_mitbih as r02

INTERVALS = [4096, 128, 32]
CAND_SPECS = [
    ("binary", 0, 1),
    ("expanded", 1416, 1464),
]
DP_C = 6.0
DP_J = 15.0


def decode_and_verify_path(blob_prim: bytes, T: int, seg_len: int, lag_min: int, lag_max: int) -> dict:
    magic, method_id, ent_id, C, T_dec, seg_dec, side_len = struct.unpack("<4sBBHIHI", blob_prim[:18])
    assert magic == r02.MAGIC_INT
    assert method_id == r02.INT_M_SHARED_VAR
    assert ent_id == r02.ENT_BITLEN_HUFF
    assert T_dec == T and seg_dec == seg_len
    side_bytes = blob_prim[18 : 18 + side_len]
    K = (T + seg_len - 1) // seg_len
    sh = r02.decode_paths_u16_smart(side_bytes, 1, K, joint=False)[0]
    assert sh.shape == (K,)
    # Assert strict candidate membership
    if lag_max <= 1:
        assert np.all((sh == 0) | (sh == 1)), f"Binary path has illegal lag: {np.unique(sh)}"
    else:
        assert np.all((sh == 0) | (sh == 1) | ((sh >= lag_min) & (sh <= lag_max))), (
            f"Expanded path has illegal lag: {np.unique(sh)}"
        )
    n_lag0 = int(np.sum(sh == 0))
    n_lag1 = int(np.sum(sh == 1))
    n_long = int(np.sum(sh > 1))
    n_switches = int(np.sum(sh[1:] != sh[:-1])) if K > 1 else 0
    return {
        "n_seg_total": int(K),
        "n_seg_lag0": n_lag0,
        "n_seg_lag1": n_lag1,
        "n_seg_long": n_long,
        "long_lag_seg_ratio": round(n_long / K, 6),
        "n_switches": n_switches,
        "path_mode": int(side_bytes[0]) if len(side_bytes) > 0 else -1,
    }


def main():
    t0 = time.perf_counter()
    print("=== R13 Stage 2: Main 3x2 Factorial Evaluation (R02 bitlen_huff) ===", flush=True)

    npz = np.load(DATA_DIR / "blocks_int16.npz")
    blocks = npz["blocks"]
    n_blocks, C, T = blocks.shape
    assert C == 3 and T == 4096 and blocks.dtype == np.int16

    with open(DATA_DIR / "blocks_index.csv", "r", encoding="utf-8") as f:
        meta_rows = list(csv.DictReader(f))
    assert len(meta_rows) == n_blocks

    # Warm up Numba JIT on block 0 (not timed)
    x0 = np.ascontiguousarray(blocks[0], dtype=np.int16)
    for length in INTERVALS:
        for _, lmin, lmax in CAND_SPECS:
            b_ref, _ = r02.encode_int_block_fb(
                x0, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, "d1_d2",
                seg_len=length, lag_min=lmin, lag_max=lmax, dp_c=DP_C, dp_j=DP_J,
                include_delta2_in_cand=True,
            )
            y_ref = r02.decode_int_block(b_ref)
            assert r02.verify_int_exact(x0, y_ref)
    print(f"[INFO] Loaded {n_blocks} blocks ({C}x{T} int16); Numba warmup passed ({time.perf_counter()-t0:.2f}s).", flush=True)

    long_rows = []
    wide_rows = []
    assertions = {
        "n_blocks": n_blocks,
        "pre_fb_bit_exact_passed": 0,
        "post_fb_bit_exact_passed": 0,
        "d1_bit_exact_passed": 0,
        "d2_bit_exact_passed": 0,
        "fb_parity_checks_passed": 0,
        "path_membership_passed": 0,
    }

    parity_check_indices = {0, 1, 2, n_blocks // 2, n_blocks - 1}

    for bi in range(n_blocks):
        x = np.ascontiguousarray(blocks[bi], dtype=np.int16)
        m = meta_rows[bi]

        # Encode D1 and D2 once per block (identical to r02.encode_int_block_fb)
        td1_0 = time.perf_counter_ns()
        b_d1, bd_d1 = r02.encode_int_block(x, r02.INT_M_DELTA1, r02.ENT_BITLEN_HUFF)
        td1_1 = time.perf_counter_ns()
        y_d1 = r02.decode_int_block(b_d1)
        assert r02.verify_int_exact(x, y_d1), f"D1 decode mismatch at block {bi}"
        assertions["d1_bit_exact_passed"] += 1

        td2_0 = time.perf_counter_ns()
        b_d2, bd_d2 = r02.encode_int_block(x, r02.INT_M_DELTA2, r02.ENT_BITLEN_HUFF)
        td2_1 = time.perf_counter_ns()
        y_d2 = r02.decode_int_block(b_d2)
        assert r02.verify_int_exact(x, y_d2), f"D2 decode mismatch at block {bi}"
        assertions["d2_bit_exact_passed"] += 1

        d1_ms = (td1_1 - td1_0) / 1e6
        d2_ms = (td2_1 - td2_0) / 1e6

        wrow = {
            "block_idx": bi,
            "segment_id": int(m["segment_id"]),
            "season": m["season"],
            "year": int(m["year"]),
            "start_time": m["start_time"],
            "end_time": m["end_time"],
            "start_line": int(m["start_line"]),
            "end_line": int(m["end_line"]),
            "zero_ratio": float(m["zero_ratio"]),
            "all_zero_row_ratio": float(m["all_zero_row_ratio"]),
            "const_ratio": float(m["const_ratio"]),
            "all_const_step_ratio": float(m["all_const_step_ratio"]),
            "lag1440_eq_ratio": float(m["lag1440_eq_ratio"]),
            "d1_bytes": len(b_d1),
            "d2_bytes": len(b_d2),
        }

        for length in INTERVALS:
            for cand_name, lmin, lmax in CAND_SPECS:
                tp0 = time.perf_counter_ns()
                b_prim, bd_prim = r02.encode_int_block(
                    x, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF,
                    seg_len=length, lag_min=lmin, lag_max=lmax,
                    dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True,
                )
                tp1 = time.perf_counter_ns()
                enc_prim_ms = (tp1 - tp0) / 1e6
                enc_total_ms = enc_prim_ms + d1_ms + d2_ms

                # Verify pre-fallback stream bit-exactness & path membership
                y_prim = r02.decode_int_block(b_prim)
                assert r02.verify_int_exact(x, y_prim), f"Pre-fb mismatch blk={bi} I={length} {cand_name}"
                assertions["pre_fb_bit_exact_passed"] += 1

                pstats = decode_and_verify_path(b_prim, T, length, lmin, lmax)
                assertions["path_membership_passed"] += 1

                # Identical R02 fallback comparison rule
                best_code = 0xE0
                best_blob = b_prim
                best_bd = bd_prim
                fell_back = 0

                if len(b_d1) < len(best_blob):
                    best_code = 0xE1
                    best_blob = b_d1
                    best_bd = bd_d1
                    fell_back = 1

                if len(b_d2) < len(best_blob):
                    best_code = 0xE2
                    best_blob = b_d2
                    best_bd = bd_d2
                    fell_back = 2

                final_blob = bytes([best_code]) + best_blob

                # Direct byte-for-byte parity check against r02.encode_int_block_fb on sentinel blocks
                if bi in parity_check_indices:
                    ref_blob, ref_bd = r02.encode_int_block_fb(
                        x, r02.INT_M_SHARED_VAR, r02.ENT_BITLEN_HUFF, "d1_d2",
                        seg_len=length, lag_min=lmin, lag_max=lmax,
                        dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True,
                    )
                    assert final_blob == ref_blob, f"Parity mismatch vs r02.encode_int_block_fb blk={bi} I={length} {cand_name}"
                    assert len(final_blob) == ref_bd["total_bytes"]
                    assertions["fb_parity_checks_passed"] += 1

                # Decode post-fallback stream and time it
                td0 = time.perf_counter_ns()
                y_final = r02.decode_int_block(final_blob)
                td1 = time.perf_counter_ns()
                dec_ms = (td1 - td0) / 1e6
                assert r02.verify_int_exact(x, y_final), f"Post-fb mismatch blk={bi} I={length} {cand_name}"
                assertions["post_fb_bit_exact_passed"] += 1

                # Verify accounting identity
                assert bd_prim["header_bytes"] + bd_prim["side_bytes"] + bd_prim["residual_bytes"] == bd_prim["total_bytes"]
                assert 1 + best_bd["header_bytes"] + best_bd["side_bytes"] + best_bd["residual_bytes"] == len(final_blob)

                long_rows.append({
                    "block_idx": bi,
                    "segment_id": int(m["segment_id"]),
                    "season": m["season"],
                    "year": int(m["year"]),
                    "start_time": m["start_time"],
                    "end_time": m["end_time"],
                    "start_line": int(m["start_line"]),
                    "end_line": int(m["end_line"]),
                    "zero_ratio": float(m["zero_ratio"]),
                    "all_zero_row_ratio": float(m["all_zero_row_ratio"]),
                    "const_ratio": float(m["const_ratio"]),
                    "all_const_step_ratio": float(m["all_const_step_ratio"]),
                    "lag1440_eq_ratio": float(m["lag1440_eq_ratio"]),
                    "interval": length,
                    "cand_set": cand_name,
                    "n_seg_total": pstats["n_seg_total"],
                    "n_seg_lag0": pstats["n_seg_lag0"],
                    "n_seg_lag1": pstats["n_seg_lag1"],
                    "n_seg_long": pstats["n_seg_long"],
                    "long_lag_seg_ratio": pstats["long_lag_seg_ratio"],
                    "n_switches": pstats["n_switches"],
                    "path_mode": pstats["path_mode"],
                    "pre_fb_total_bytes": int(bd_prim["total_bytes"]),
                    "pre_fb_header_bytes": int(bd_prim["header_bytes"]),
                    "pre_fb_side_bytes": int(bd_prim["side_bytes"]),
                    "pre_fb_residual_bytes": int(bd_prim["residual_bytes"]),
                    "post_fb_total_bytes": int(len(final_blob)),
                    "post_fb_selector_bytes": 1,
                    "post_fb_header_bytes": int(best_bd["header_bytes"]),
                    "post_fb_side_bytes": int(best_bd["side_bytes"]),
                    "post_fb_residual_bytes": int(best_bd["residual_bytes"]),
                    "fell_back": fell_back,
                    "d1_bytes": len(b_d1),
                    "d2_bytes": len(b_d2),
                    "enc_prim_ms": round(enc_prim_ms, 4),
                    "enc_total_ms": round(enc_total_ms, 4),
                    "dec_post_fb_ms": round(dec_ms, 4),
                })

                prefix = f"{'bin' if cand_name == 'binary' else 'exp'}_{length}"
                wrow[f"{prefix}_pre_bytes"] = int(bd_prim["total_bytes"])
                wrow[f"{prefix}_pre_side"] = int(bd_prim["side_bytes"])
                wrow[f"{prefix}_pre_res"] = int(bd_prim["residual_bytes"])
                wrow[f"{prefix}_post_bytes"] = int(len(final_blob))
                wrow[f"{prefix}_post_side"] = int(best_bd["side_bytes"])
                wrow[f"{prefix}_post_res"] = int(best_bd["residual_bytes"])
                wrow[f"{prefix}_fb"] = fell_back
                wrow[f"{prefix}_long_ratio"] = pstats["long_lag_seg_ratio"]
                wrow[f"{prefix}_n_long"] = pstats["n_seg_long"]
                wrow[f"{prefix}_enc_ms"] = round(enc_total_ms, 4)
                wrow[f"{prefix}_dec_ms"] = round(dec_ms, 4)

        # Compute per-block net contributions & DiD (positive = expanded smaller / better)
        for length in INTERVALS:
            wrow[f"delta_exp_post_{length}"] = wrow[f"bin_{length}_post_bytes"] - wrow[f"exp_{length}_post_bytes"]
            wrow[f"delta_exp_pre_{length}"] = wrow[f"bin_{length}_pre_bytes"] - wrow[f"exp_{length}_pre_bytes"]
        wrow["did_post_32_vs_4096"] = wrow["delta_exp_post_32"] - wrow["delta_exp_post_4096"]
        wrow["did_pre_32_vs_4096"] = wrow["delta_exp_pre_32"] - wrow["delta_exp_pre_4096"]
        wide_rows.append(wrow)

        if (bi + 1) % 100 == 0 or (bi + 1) == n_blocks:
            print(f"  [PROGRESS] {bi + 1}/{n_blocks} blocks done ({time.perf_counter() - t0:.2f}s)", flush=True)

    # Write CSV outputs
    long_csv = RESULTS_DIR / "factorial_per_block_long.csv"
    with open(long_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(long_rows[0].keys()))
        w.writeheader()
        w.writerows(long_rows)

    wide_csv = RESULTS_DIR / "factorial_per_block_wide.csv"
    with open(wide_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(wide_rows[0].keys()))
        w.writeheader()
        w.writerows(wide_rows)

    # Quick summary print & JSON
    summary = {"n_blocks": n_blocks, "raw_bytes_total": int(blocks.nbytes), "intervals": {}, "assertions": assertions}
    for length in INTERVALS:
        bin_post = sum(r[f"bin_{length}_post_bytes"] for r in wide_rows)
        exp_post = sum(r[f"exp_{length}_post_bytes"] for r in wide_rows)
        bin_pre = sum(r[f"bin_{length}_pre_bytes"] for r in wide_rows)
        exp_pre = sum(r[f"exp_{length}_pre_bytes"] for r in wide_rows)
        exp_wins = sum(1 for r in wide_rows if r[f"exp_{length}_post_bytes"] < r[f"bin_{length}_post_bytes"])
        exp_ties = sum(1 for r in wide_rows if r[f"exp_{length}_post_bytes"] == r[f"bin_{length}_post_bytes"])
        exp_losses = sum(1 for r in wide_rows if r[f"exp_{length}_post_bytes"] > r[f"bin_{length}_post_bytes"])
        summary["intervals"][str(length)] = {
            "bin_post_bytes": bin_post,
            "exp_post_bytes": exp_post,
            "delta_exp_post_bytes": bin_post - exp_post,
            "delta_exp_post_pct": round(100.0 * (bin_post - exp_post) / bin_post, 6),
            "bin_pre_bytes": bin_pre,
            "exp_pre_bytes": exp_pre,
            "delta_exp_pre_bytes": bin_pre - exp_pre,
            "delta_exp_pre_pct": round(100.0 * (bin_pre - exp_pre) / bin_pre, 6),
            "exp_wins": exp_wins,
            "exp_ties": exp_ties,
            "exp_losses": exp_losses,
        }
        print(
            f"[SUMMARY] I={length:4d} | post: bin={bin_post:,} exp={exp_post:,} "
            f"delta={bin_post - exp_post:+,} B ({100.0*(bin_post-exp_post)/bin_post:+.4f}%) "
            f"[W/T/L={exp_wins}/{exp_ties}/{exp_losses}] | "
            f"pre: delta={bin_pre - exp_pre:+,} B",
            flush=True,
        )

    did_post = summary["intervals"]["32"]["delta_exp_post_bytes"] - summary["intervals"]["4096"]["delta_exp_post_bytes"]
    did_pre = summary["intervals"]["32"]["delta_exp_pre_bytes"] - summary["intervals"]["4096"]["delta_exp_pre_bytes"]
    summary["did_post_32_vs_4096_bytes"] = did_post
    summary["did_pre_32_vs_4096_bytes"] = did_pre
    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    (RESULTS_DIR / "factorial_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Stage 2 finished in {summary['elapsed_seconds']}s. DiD(32-4096) post={did_post:+,} B, pre={did_pre:+,} B.", flush=True)


if __name__ == "__main__":
    main()

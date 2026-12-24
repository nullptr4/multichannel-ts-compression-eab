"""
R13 Stage 4 (Supplementary Cross-Check): R12 Rice-256 Fixed-Path Cross-Validation.
Reuses R12's independent Golomb-Rice-256 residual backend (`ENT_RICE_256`, separate warmup,
16 fixed 256-sample partitions per column) with R02's exact fixed shared paths (`selector_mode='r02'`,
dp_c=6.0, dp_j=15.0) across all 3 intervals (4096, 128, 32) x 2 candidate sets (binary, expanded),
with full billing, Rice-based fallback to {D1, D2} (+1B selector), and 100% bit-exact decode assertions.
"""

import csv
import json
import os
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
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r12" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "scripts"))
import task3_eval_mitbih as r02
import rice_codec as rc

INTERVALS = [4096, 128, 32]
CAND_SPECS = [
    ("binary", 0, 1),
    ("expanded", 1416, 1464),
]


def main():
    t0 = time.perf_counter()
    print("=== R13 Stage 4: R12 Rice-256 Fixed-Path Cross-Validation ===", flush=True)

    npz = np.load(DATA_DIR / "blocks_int16.npz")
    blocks = npz["blocks"]
    n_blocks, C, T = blocks.shape
    assert C == 3 and T == 4096 and blocks.dtype == np.int16

    with open(DATA_DIR / "blocks_index.csv", "r", encoding="utf-8") as f:
        meta_rows = list(csv.DictReader(f))
    assert len(meta_rows) == n_blocks

    # Warmup JIT
    x0 = np.ascontiguousarray(blocks[0], dtype=np.int16)
    res0 = rc.encode_shared_rice_with_fb(x0, seg_len=32, lag_min=1416, lag_max=1464, selector_mode="r02", separate_warmup=True)
    assert r02.verify_int_exact(x0, rc.decode_int_block_r12(res0["blob_prim"]))
    assert r02.verify_int_exact(x0, rc.decode_int_block_r12(res0["blob_final"]))
    print(f"[INFO] Rice-256 warmup passed ({time.perf_counter()-t0:.2f}s).", flush=True)

    long_rows = []
    wide_rows = []
    assertions_passed = 0

    for bi in range(n_blocks):
        x = np.ascontiguousarray(blocks[bi], dtype=np.int16)
        m = meta_rows[bi]

        # Precompute Rice D1 & D2 once per block
        d1 = r02._encode_delta1_i16(x)
        b_d1, bd_d1 = rc.encode_int_block_rice_from_residuals(d1, r02.INT_M_DELTA1, 32, b"", separate_warmup=True)
        assert r02.verify_int_exact(x, rc.decode_int_block_r12(b_d1))
        assertions_passed += 1

        d2 = r02._encode_delta2_i16(x)
        b_d2, bd_d2 = rc.encode_int_block_rice_from_residuals(d2, r02.INT_M_DELTA2, 32, b"", separate_warmup=True)
        assert r02.verify_int_exact(x, rc.decode_int_block_r12(b_d2))
        assertions_passed += 1

        wrow = {
            "block_idx": bi,
            "segment_id": int(m["segment_id"]),
            "season": m["season"],
            "year": int(m["year"]),
            "start_time": m["start_time"],
            "rice_d1_bytes": len(b_d1),
            "rice_d2_bytes": len(b_d2),
        }

        for length in INTERVALS:
            for cand_name, lmin, lmax in CAND_SPECS:
                te0 = time.perf_counter_ns()
                out = rc.encode_shared_rice_with_fb(
                    x, seg_len=length, lag_min=lmin, lag_max=lmax,
                    selector_mode="r02", separate_warmup=True,
                    precomputed_d1=(b_d1, bd_d1), precomputed_d2=(b_d2, bd_d2),
                )
                te1 = time.perf_counter_ns()

                assert r02.verify_int_exact(x, rc.decode_int_block_r12(out["blob_prim"]))
                assertions_passed += 1

                td0 = time.perf_counter_ns()
                y_fin = rc.decode_int_block_r12(out["blob_final"])
                td1 = time.perf_counter_ns()
                assert r02.verify_int_exact(x, y_fin)
                assertions_passed += 1

                bd_p = out["bd_prim"]
                bd_f = out["bd_final"]
                ps = out["path_stats"]

                long_rows.append({
                    "block_idx": bi,
                    "season": m["season"],
                    "year": int(m["year"]),
                    "interval": length,
                    "cand_set": cand_name,
                    "n_seg_long": ps["n_seg_long"],
                    "long_lag_seg_ratio": round(ps["n_seg_long"] / ps["n_seg_total"], 6),
                    "pre_fb_total_bytes": int(bd_p["total_bytes"]),
                    "pre_fb_header_bytes": int(bd_p["header_bytes"]),
                    "pre_fb_side_bytes": int(bd_p["side_bytes"]),
                    "pre_fb_residual_bytes": int(bd_p["residual_bytes"]),
                    "post_fb_total_bytes": int(bd_f["total_bytes"]),
                    "post_fb_selector_bytes": int(bd_f["selector_bytes"]),
                    "post_fb_header_bytes": int(bd_f["header_bytes"]),
                    "post_fb_side_bytes": int(bd_f["side_bytes"]),
                    "post_fb_residual_bytes": int(bd_f["residual_bytes"]),
                    "fell_back": int(bd_f["fell_back"]),
                    "rice_d1_bytes": len(b_d1),
                    "rice_d2_bytes": len(b_d2),
                    "enc_ms": round((te1 - te0) / 1e6, 4),
                    "dec_ms": round((td1 - td0) / 1e6, 4),
                })

                prefix = f"{'bin' if cand_name == 'binary' else 'exp'}_{length}"
                wrow[f"{prefix}_pre_bytes"] = int(bd_p["total_bytes"])
                wrow[f"{prefix}_post_bytes"] = int(bd_f["total_bytes"])
                wrow[f"{prefix}_fb"] = int(bd_f["fell_back"])

        for length in INTERVALS:
            wrow[f"delta_exp_post_{length}"] = wrow[f"bin_{length}_post_bytes"] - wrow[f"exp_{length}_post_bytes"]
            wrow[f"delta_exp_pre_{length}"] = wrow[f"bin_{length}_pre_bytes"] - wrow[f"exp_{length}_pre_bytes"]
        wrow["did_post_32_vs_4096"] = wrow["delta_exp_post_32"] - wrow["delta_exp_post_4096"]
        wrow["did_pre_32_vs_4096"] = wrow["delta_exp_pre_32"] - wrow["delta_exp_pre_4096"]
        wide_rows.append(wrow)

        if (bi + 1) % 100 == 0 or (bi + 1) == n_blocks:
            print(f"  [PROGRESS] Rice-256 {bi + 1}/{n_blocks} blocks done ({time.perf_counter()-t0:.2f}s)", flush=True)

    with open(RESULTS_DIR / "rice256_per_block_long.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(long_rows[0].keys()))
        w.writeheader()
        w.writerows(long_rows)

    with open(RESULTS_DIR / "rice256_per_block_wide.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(wide_rows[0].keys()))
        w.writeheader()
        w.writerows(wide_rows)

    summary = {
        "n_blocks": n_blocks,
        "raw_bytes_total": int(blocks.nbytes),
        "assertions_passed": assertions_passed,
        "rice_d1_total_bytes": sum(r["rice_d1_bytes"] for r in wide_rows),
        "rice_d2_total_bytes": sum(r["rice_d2_bytes"] for r in wide_rows),
        "intervals": {},
    }
    for length in INTERVALS:
        bp = sum(r[f"bin_{length}_post_bytes"] for r in wide_rows)
        ep = sum(r[f"exp_{length}_post_bytes"] for r in wide_rows)
        bpre = sum(r[f"bin_{length}_pre_bytes"] for r in wide_rows)
        epre = sum(r[f"exp_{length}_pre_bytes"] for r in wide_rows)
        ew = sum(1 for r in wide_rows if r[f"exp_{length}_post_bytes"] < r[f"bin_{length}_post_bytes"])
        et = sum(1 for r in wide_rows if r[f"exp_{length}_post_bytes"] == r[f"bin_{length}_post_bytes"])
        el = sum(1 for r in wide_rows if r[f"exp_{length}_post_bytes"] > r[f"bin_{length}_post_bytes"])
        summary["intervals"][str(length)] = {
            "bin_post_bytes": bp,
            "exp_post_bytes": ep,
            "delta_exp_post_bytes": bp - ep,
            "delta_exp_post_pct": round(100.0 * (bp - ep) / bp, 6),
            "bin_pre_bytes": bpre,
            "exp_pre_bytes": epre,
            "delta_exp_pre_bytes": bpre - epre,
            "delta_exp_pre_pct": round(100.0 * (bpre - epre) / bpre, 6),
            "exp_wins": ew,
            "exp_ties": et,
            "exp_losses": el,
        }
        print(
            f"[RICE-256] I={length:4d} | post: bin={bp:,} exp={ep:,} delta={bp-ep:+,} B "
            f"({100.0*(bp-ep)/bp:+.4f}%) [W/T/L={ew}/{et}/{el}] | pre: delta={bpre-epre:+,} B",
            flush=True,
        )

    did_post = summary["intervals"]["32"]["delta_exp_post_bytes"] - summary["intervals"]["4096"]["delta_exp_post_bytes"]
    did_pre = summary["intervals"]["32"]["delta_exp_pre_bytes"] - summary["intervals"]["4096"]["delta_exp_pre_bytes"]
    summary["did_post_32_vs_4096_bytes"] = did_post
    summary["did_pre_32_vs_4096_bytes"] = did_pre
    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    (RESULTS_DIR / "rice256_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Stage 4 finished in {summary['elapsed_seconds']}s. Rice DiD(32-4096) post={did_post:+,} B, pre={did_pre:+,} B.", flush=True)


if __name__ == "__main__":
    main()

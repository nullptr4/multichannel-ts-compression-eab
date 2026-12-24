"""
R30 Stage 1: Chest 462-Block Equal-Width Shifted-Window Control (Shared S=32, Width Proxy, Huffman).

- Local single-threaded CPU only.
- Evaluates:
    * local_bin: [0, 1] (identical under fair_skip192 & natural; asserted)
    * 3 equal-width 48-lag windows (retaining both local orders {0, 1}, M=50):
        - W1_20_67   ([0, 1] U [20..67])
        - W2_68_115  ([0, 1] U [68..115])
        - W3_116_163 ([0, 1] U [116..163])
    * 2 history regimes:
        - fair_skip192 (primary): first 192 rows (6 segments k=0..5) restricted to local {0, 1} ONLY;
          remaining 3,904 rows (k=6..127) open to all 50 candidates; decoding semantics & transition
          costs strictly unchanged.
        - natural (auxiliary): unmodified original history-insufficient rule (t<L falls back to t-1).
- Performs full 462x3 masked-Viterbi parity check against independent explicit-mask Viterbi.
- Verifies 100% bit-exact decoding on EVERY pre-fallback and post-fallback blob (0 failures).
- Verifies 100% block-by-block alignment of W1_20_67 (natural) with 7,903 B (3,797,773 vs 3,789,870 B;
  optional 8,423 B) against real/r22/results/r22_chest_per_block_all10.csv.
- Saves locked Viterbi paths to results/r30_stage1_paths.npz for Stage 3 exact-path reuse.

Usage (from repo root):
  python real/r30/scripts/run_r30_stage1_huff.py
"""

import csv
import json
import os
import platform
import struct
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R30_DIR = SCRIPT_DIR.parent
REAL_DIR = R30_DIR.parent
RESULTS_DIR = R30_DIR / "results"
LOGS_DIR = R30_DIR / "logs"

for d in (RESULTS_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import r30_codec as r30
import r15_codecs as r15
import task3_eval_mitbih as r02


def append_log(log_path: Path, msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_r22_s32_reference():
    """Load read-only R22 chest S=32 reference for exact block-by-block alignment verification."""
    ref_path = REAL_DIR / "r22" / "results" / "r22_chest_per_block_all10.csv"
    ref = {}
    with ref_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["seg_len"]) == r30.SEG_LEN:
                key = (int(row["unit_id"]), int(row["unit_block_idx"]))
                ref[key] = row
    assert len(ref) == 462, f"Expected 462 R22 chest S=32 rows, got {len(ref)}"
    return ref


def main():
    t0 = time.perf_counter()
    log_path = LOGS_DIR / "stage1_huff.log"
    if log_path.exists():
        log_path.unlink()

    append_log(log_path, "=== R30 Stage 1: Chest 462-Block Shifted-Window Huffman Sweep (Single-Threaded) ===")
    items, total_sha = r30.load_chest_462()
    append_log(log_path, f"Loaded 462 chest blocks (15 subjects); input tensor SHA-256 = {total_sha}")

    r22_ref = load_r22_s32_reference()
    append_log(log_path, "Loaded read-only R22 S=32 reference (462 blocks) for exact 7,903 B alignment check.")

    # Pre-allocate locked path arrays for Stage 3 exact reuse
    paths_local = np.empty((462, r30.N_SEGS), dtype=np.int32)
    paths_arms = {
        f"{regime}__{wname}": np.empty((462, r30.N_SEGS), dtype=np.int32)
        for regime in r30.REGIMES
        for wname, _, _ in r30.WINDOWS
    }

    local_rows = []
    arm_rows = []
    n_decodes_total = 0
    parity_checks_passed = 0
    r22_exact_matches = 0

    for item in items:
        gidx = item["block_global_idx"]
        sid = item["subject"]
        sbidx = item["subject_block_idx"]
        x = item["x"]
        C, T = x.shape

        # Shared d1 / d2 fallback blobs for this block
        d1 = r02._encode_delta1_i16(x)
        d2 = r02._encode_delta2_i16(x)
        huff_d1_blob = r15._pack_sli2_huff_block(d1, r02.INT_M_DELTA1, r30.SEG_LEN, b"")
        huff_d2_blob = r15._pack_sli2_huff_block(d2, r02.INT_M_DELTA2, r30.SEG_LEN, b"")
        r30.assert_bit_exact(x, r02.decode_int_block(huff_d1_blob), f"blk{gidx}:huff_d1")
        r30.assert_bit_exact(x, r02.decode_int_block(huff_d2_blob), f"blk{gidx}:huff_d2")
        n_decodes_total += 2

        # Compute local [0, 1] costs and path once; verify fair_skip192 == natural for local_bin
        costs_bin = r02._int_segment_costs(x, r30.CAND_BIN, r30.SEG_LEN).sum(axis=1)  # (128, 2)
        sh_bin_nat = r30.solve_shared_viterbi_path(costs_bin, r30.CAND_BIN, skip_segs=0)
        sh_bin_fair = r30._viterbi_lag_path_masked_explicit(
            costs_bin.astype(np.float64), r30.CAND_BIN, r30.DP_C, r30.DP_J, r30.FAIR_SKIP_SEGS
        )
        assert np.array_equal(sh_bin_nat, sh_bin_fair), f"local_bin mismatch between fair & natural at blk {gidx}"
        paths_local[gidx] = sh_bin_nat

        enc_bin = r30.encode_huff_from_path(x, sh_bin_nat, huff_d1_blob, huff_d2_blob)
        r30.assert_bit_exact(x, r02.decode_int_block(enc_bin["blob_pre"]), f"blk{gidx}:local_pre")
        r30.assert_bit_exact(x, r02.decode_int_block(enc_bin["blob_post"]), f"blk{gidx}:local_post")
        n_decodes_total += 2

        bin_pre_sha = r30.sha256_bytes(enc_bin["blob_pre"])
        bin_post_sha = r30.sha256_bytes(enc_bin["blob_post"])
        local_rows.append({
            "subject": sid,
            "block_global_idx": gidx,
            "subject_block_idx": sbidx,
            "start_sample": item["start_sample"],
            "raw_bytes": int(x.nbytes),
            "raw_sha256": item["raw_sha256"],
            "huff_d1_bytes": len(huff_d1_blob),
            "huff_d2_bytes": len(huff_d2_blob),
            "bin_pre_total_bytes": enc_bin["pre_total_bytes"],
            "bin_pre_side_bytes": enc_bin["pre_side_bytes"],
            "bin_pre_res_bytes": enc_bin["pre_res_bytes"],
            "bin_side_mode": enc_bin["side_mode"],
            "bin_post_total_bytes": enc_bin["post_total_bytes"],
            "bin_post_side_bytes": enc_bin["post_side_bytes"],
            "bin_post_res_bytes": enc_bin["post_res_bytes"],
            "bin_fb_code": enc_bin["fb_code"],
            "bin_n_switches": int((sh_bin_nat[1:] != sh_bin_nat[:-1]).sum()),
            "bin_n_seg_d2": int((sh_bin_nat == 0).sum()),
            "bin_n_seg_d1": int((sh_bin_nat == 1).sum()),
            "bin_pre_sha256": bin_pre_sha,
            "bin_post_sha256": bin_post_sha,
            "bit_exact_ok": 1,
        })

        # Evaluate each of the 3 equal-width windows under both regimes
        for wname, lo, hi in r30.WINDOWS:
            cand_w = r30.WINDOW_CANDS[wname]
            costs_w = r02._int_segment_costs(x, cand_w, r30.SEG_LEN).sum(axis=1)  # (128, 50)
            # Confirm costs_w[:, :2] is identical to costs_bin
            assert np.array_equal(costs_w[:, :2], costs_bin), f"Local cost mismatch in {wname} blk {gidx}"

            for regime in r30.REGIMES:
                skip_segs = r30.FAIR_SKIP_SEGS if regime == "fair_skip192" else 0
                sh_exp = r30.solve_shared_viterbi_path(costs_w, cand_w, skip_segs=skip_segs)

                if regime == "fair_skip192":
                    # Parity check against independent explicit-mask Viterbi
                    sh_exp_ref = r30._viterbi_lag_path_masked_explicit(
                        costs_w.astype(np.float64), cand_w, r30.DP_C, r30.DP_J, r30.FAIR_SKIP_SEGS
                    )
                    assert np.array_equal(sh_exp, sh_exp_ref), (
                        f"Masked Viterbi parity FAILED on blk={gidx}, window={wname}"
                    )
                    assert bool((sh_exp[:r30.FAIR_SKIP_SEGS] < 2).all()), (
                        f"First 6 segments non-local on blk={gidx}, window={wname}"
                    )
                    parity_checks_passed += 1

                paths_arms[f"{regime}__{wname}"][gidx] = sh_exp

                enc_exp = r30.encode_huff_from_path(x, sh_exp, huff_d1_blob, huff_d2_blob)
                r30.assert_bit_exact(
                    x, r02.decode_int_block(enc_exp["blob_pre"]), f"blk{gidx}:{regime}:{wname}:pre"
                )
                r30.assert_bit_exact(
                    x, r02.decode_int_block(enc_exp["blob_post"]), f"blk{gidx}:{regime}:{wname}:post"
                )
                n_decodes_total += 2

                # Verify bit-exact match with R22 S=32 reference on W1_20_67 (natural)
                if regime == "natural" and wname == "W1_20_67":
                    ref = r22_ref[(sid, sbidx)]
                    assert enc_bin["pre_total_bytes"] == int(ref["bin_pre_total_bytes"])
                    assert enc_bin["post_total_bytes"] == int(ref["bin_post_total_bytes"])
                    assert enc_exp["pre_total_bytes"] == int(ref["exp_pre_total_bytes"])
                    assert enc_exp["post_total_bytes"] == int(ref["exp_post_total_bytes"])
                    assert enc_exp["fb_code"] == int(ref["exp_fb_code"])
                    r22_exact_matches += 1

                usage = r30.summarize_path_usage(sh_exp, lo, hi, enc_exp["fb_code"])
                if regime == "fair_skip192":
                    assert usage["n_seg_long_first6"] == 0

                same_path = int(np.array_equal(sh_exp, sh_bin_nat))
                diff_pre = enc_bin["pre_total_bytes"] - enc_exp["pre_total_bytes"]
                diff_post = enc_bin["post_total_bytes"] - enc_exp["post_total_bytes"]
                opt_post = max(0, diff_post)

                arm_rows.append({
                    "subject": sid,
                    "block_global_idx": gidx,
                    "subject_block_idx": sbidx,
                    "regime": regime,
                    "window": wname,
                    "lag_min": lo,
                    "lag_max": hi,
                    "skip_rows": r30.FAIR_SKIP_ROWS if regime == "fair_skip192" else 0,
                    "skip_segs": skip_segs,
                    "raw_sha256": item["raw_sha256"],
                    "bin_pre_total_bytes": enc_bin["pre_total_bytes"],
                    "bin_post_total_bytes": enc_bin["post_total_bytes"],
                    "bin_fb_code": enc_bin["fb_code"],
                    "exp_pre_total_bytes": enc_exp["pre_total_bytes"],
                    "exp_pre_side_bytes": enc_exp["pre_side_bytes"],
                    "exp_pre_res_bytes": enc_exp["pre_res_bytes"],
                    "exp_side_mode": enc_exp["side_mode"],
                    "exp_post_total_bytes": enc_exp["post_total_bytes"],
                    "exp_post_side_bytes": enc_exp["post_side_bytes"],
                    "exp_post_res_bytes": enc_exp["post_res_bytes"],
                    "exp_fb_code": enc_exp["fb_code"],
                    "same_path_as_bin": same_path,
                    "n_switches": usage["n_switches"],
                    "n_seg_d2": usage["n_seg_d2"],
                    "n_seg_d1": usage["n_seg_d1"],
                    "n_seg_long_pre": usage["n_seg_long_pre"],
                    "n_seg_long_first6": usage["n_seg_long_first6"],
                    "n_seg_long_after6": usage["n_seg_long_after6"],
                    "n_seg_long_post": usage["n_seg_long_post"],
                    "used_long_pre": usage["used_long_pre"],
                    "used_long_post": usage["used_long_post"],
                    "n_distinct_long_pre": usage["n_distinct_long_pre"],
                    "top_long_lag_pre": usage["top_long_lag_pre"],
                    "min_long_lag_pre": usage["min_long_lag_pre"],
                    "med_long_lag_pre": usage["med_long_lag_pre"],
                    "max_long_lag_pre": usage["max_long_lag_pre"],
                    "diff_pre_bin_minus_exp": diff_pre,
                    "diff_post_bin_minus_exp": diff_post,
                    "opt_post_saving": opt_post,
                    "exp_pre_sha256": r30.sha256_bytes(enc_exp["blob_pre"]),
                    "exp_post_sha256": r30.sha256_bytes(enc_exp["blob_post"]),
                    "bit_exact_ok": 1,
                })

        if (gidx + 1) % 100 == 0 or (gidx + 1) == 462:
            append_log(log_path, f"  Processed {gidx + 1}/462 blocks (decodes={n_decodes_total}, elapsed={time.perf_counter()-t0:.1f}s)")

    assert parity_checks_passed == 462 * 3
    assert r22_exact_matches == 462

    # Save local baseline CSV
    local_csv = RESULTS_DIR / "r30_stage1_local_per_block.csv"
    with local_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(local_rows[0].keys()))
        w.writeheader()
        w.writerows(local_rows)

    # Save full arm CSV (462 * 6 = 2,772 rows)
    arm_csv = RESULTS_DIR / "r30_stage1_huff_per_block.csv"
    with arm_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(arm_rows[0].keys()))
        w.writeheader()
        w.writerows(arm_rows)

    # Save locked paths NPZ for Stage 3 exact-path reuse
    npz_path = RESULTS_DIR / "r30_stage1_paths.npz"
    npz_payload = {"local_bin": paths_local}
    npz_payload.update(paths_arms)
    np.savez_compressed(npz_path, **npz_payload)

    # Build concise Stage 1 summary & verify 7,903 B / 8,423 B exact alignment
    summary_arms = {}
    for regime in r30.REGIMES:
        for wname, lo, hi in r30.WINDOWS:
            sub = [r for r in arm_rows if r["regime"] == regime and r["window"] == wname]
            assert len(sub) == 462
            bin_pre = sum(r["bin_pre_total_bytes"] for r in sub)
            exp_pre = sum(r["exp_pre_total_bytes"] for r in sub)
            bin_post = sum(r["bin_post_total_bytes"] for r in sub)
            exp_post = sum(r["exp_post_total_bytes"] for r in sub)
            net_pre = bin_pre - exp_pre
            net_post = bin_post - exp_post
            opt_post = sum(r["opt_post_saving"] for r in sub)
            win_blks = sum(1 for r in sub if r["diff_post_bin_minus_exp"] > 0)
            loss_blks = sum(1 for r in sub if r["diff_post_bin_minus_exp"] < 0)
            tie_blks = sum(1 for r in sub if r["diff_post_bin_minus_exp"] == 0)
            used_pre_blks = sum(r["used_long_pre"] for r in sub)
            used_post_blks = sum(r["used_long_post"] for r in sub)
            tot_seg_long_pre = sum(r["n_seg_long_pre"] for r in sub)
            tot_seg_long_post = sum(r["n_seg_long_post"] for r in sub)
            fb_counts = {
                "primary_0": sum(1 for r in sub if r["exp_fb_code"] == 0),
                "d1_1": sum(1 for r in sub if r["exp_fb_code"] == 1),
                "d2_2": sum(1 for r in sub if r["exp_fb_code"] == 2),
            }
            summary_arms[f"{regime}__{wname}"] = {
                "regime": regime,
                "window": wname,
                "lag_range": [lo, hi],
                "n_blocks": 462,
                "bin_pre_bytes": bin_pre,
                "exp_pre_bytes": exp_pre,
                "net_pre_saving_bytes": net_pre,
                "bin_post_bytes": bin_post,
                "exp_post_bytes": exp_post,
                "net_post_saving_bytes": net_post,
                "net_post_saving_pct": round(100.0 * net_post / bin_post, 6),
                "opt_post_saving_bytes": opt_post,
                "opt_post_saving_pct": round(100.0 * opt_post / bin_post, 6),
                "post_win_blocks": win_blks,
                "post_loss_blocks": loss_blks,
                "post_tie_blocks": tie_blks,
                "blocks_using_long_pre": used_pre_blks,
                "blocks_using_long_post": used_post_blks,
                "total_segs_long_pre": tot_seg_long_pre,
                "total_segs_long_post": tot_seg_long_post,
                "frac_segs_long_pre": round(tot_seg_long_pre / (462 * r30.N_SEGS), 6),
                "frac_segs_long_post": round(tot_seg_long_post / (462 * r30.N_SEGS), 6),
                "fb_counts": fb_counts,
            }

    # Exact 7,903 B / 8,423 B assertion on W1_20_67 (natural)
    w1_nat = summary_arms["natural__W1_20_67"]
    assert w1_nat["bin_post_bytes"] == 3797773, f"Unexpected bin_post: {w1_nat['bin_post_bytes']}"
    assert w1_nat["exp_post_bytes"] == 3789870, f"Unexpected exp_post: {w1_nat['exp_post_bytes']}"
    assert w1_nat["net_post_saving_bytes"] == 7903, f"Unexpected net_post: {w1_nat['net_post_saving_bytes']}"
    assert w1_nat["opt_post_saving_bytes"] == 8423, f"Unexpected opt_post: {w1_nat['opt_post_saving_bytes']}"

    summary = {
        "stage": "stage1_huffman",
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "input_tensor_sha256": total_sha,
        "n_blocks": 462,
        "n_subjects": 15,
        "seg_len": r30.SEG_LEN,
        "fair_skip_rows": r30.FAIR_SKIP_ROWS,
        "fair_skip_segs": r30.FAIR_SKIP_SEGS,
        "dp_c": r30.DP_C,
        "dp_j": r30.DP_J,
        "masked_viterbi_parity_checks_passed": parity_checks_passed,
        "r22_s32_exact_block_matches": r22_exact_matches,
        "total_bit_exact_decodes": n_decodes_total,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "arms": summary_arms,
    }
    summary_path = RESULTS_DIR / "r30_stage1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    append_log(log_path, "=== Stage 1 Alignment & Summary ===")
    append_log(log_path, f"W1_20_67 (natural) EXACT MATCH: bin={w1_nat['bin_post_bytes']} exp={w1_nat['exp_post_bytes']} net={w1_nat['net_post_saving_bytes']} B (opt={w1_nat['opt_post_saving_bytes']} B)")
    for k, v in summary_arms.items():
        append_log(
            log_path,
            f"  {k:26s} | pre_net={v['net_pre_saving_bytes']:+7d} B | post_net={v['net_post_saving_bytes']:+7d} B ({v['net_post_saving_pct']:+.4f}%) | "
            f"opt={v['opt_post_saving_bytes']:6d} B | W/L/T={v['post_win_blocks']:3d}/{v['post_loss_blocks']:3d}/{v['post_tie_blocks']:3d} | "
            f"long_pre={v['blocks_using_long_pre']:3d} long_post={v['blocks_using_long_post']:3d}"
        )
    append_log(log_path, f"Stage 1 COMPLETE in {summary['elapsed_sec']:.2f}s ({n_decodes_total} bit-exact decodes, 0 failures).")


if __name__ == "__main__":
    main()

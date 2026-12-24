"""
R30 Stage 3 (Budget-Permitting Extension): Same-Path Original Rice + Huffman + FLAC Menus (522 B Alignment).

- Local single-threaded CPU only.
- Reuses the EXACT same Stage 1 Viterbi paths (results/r30_stage1_paths.npz) across all 6 arms
  (fair_skip192 & natural x W1_20_67 / W2_68_115 / W3_116_163) plus local_bin.
- Strictly segregated from Stage 2's Huffman+FLAC-only menus (different files, tables, and tags 0x01..0x05).
- Verifies exact 462-block alignment of W1_20_67 (natural) with paper's R15 Strategy A/B:
    * Strategy A (3-way + 1B tag) == 3,642,491 B
    * Strategy B (5-way + 1B tag) == 3,641,969 B
    * Saved (B vs A) == 522 B (14/462 winning blocks, 8/15 winning subjects, max 155 B)
    * Before-FLAC optional saving (Rice+Huffman) == 8,695 B
- Verifies 100% bit-exact decoding on EVERY Rice blob, Strategy A blob, and Strategy B blob (0 failures).

Usage (from repo root):
  python real/r30/scripts/run_r30_stage3_rice_flac.py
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

SCRIPT_DIR = Path(__file__).resolve().parent
R30_DIR = SCRIPT_DIR.parent
REAL_DIR = R30_DIR.parent
RESULTS_DIR = R30_DIR / "results"
LOGS_DIR = R30_DIR / "logs"

sys.path.insert(0, str(SCRIPT_DIR))
import r30_codec as r30
import r15_codecs as r15
import rice_codec as rc
import task3_eval_mitbih as r02


def append_log(log_path: Path, msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_r15_chest_reference():
    ref_path = REAL_DIR / "r15" / "results" / "per_block_billing.csv"
    ref = {}
    with ref_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == "chest":
                ref[(int(row["subject"]), int(row["block"]))] = row
    assert len(ref) == 462
    return ref


def main():
    t0 = time.perf_counter()
    log_path = LOGS_DIR / "stage3_rice_flac.log"
    if log_path.exists():
        log_path.unlink()

    append_log(log_path, "=== R30 Stage 3: Same-Path Original Rice + Huffman + FLAC Menus (522 B Alignment) ===")
    items, total_sha = r30.load_chest_462()
    r15_ref = load_r15_chest_reference()
    paths_npz = np.load(RESULTS_DIR / "r30_stage1_paths.npz", allow_pickle=False)
    paths_local = paths_npz["local_bin"]

    rows = []
    n_decodes_total = 0
    r15_exact_matches = 0
    strat_a_total = 0
    strat_a_mode_counts = {"flac_l8": 0, "rice_bin_32": 0, "huff_bin_32": 0}

    for item in items:
        gidx = item["block_global_idx"]
        sid = item["subject"]
        sbidx = item["subject_block_idx"]
        x = item["x"]

        # Shared d1/d2 fallback blobs (Huffman & Rice) + standalone FLAC L8
        d1 = r02._encode_delta1_i16(x)
        d2 = r02._encode_delta2_i16(x)
        huff_d1 = r15._pack_sli2_huff_block(d1, r02.INT_M_DELTA1, r30.SEG_LEN, b"")
        huff_d2 = r15._pack_sli2_huff_block(d2, r02.INT_M_DELTA2, r30.SEG_LEN, b"")
        rice_d1 = r15._pack_sli2_rice_block(d1, r02.INT_M_DELTA1, r30.SEG_LEN, b"")
        rice_d2 = r15._pack_sli2_rice_block(d2, r02.INT_M_DELTA2, r30.SEG_LEN, b"")
        r30.assert_bit_exact(x, rc.decode_int_block_r12(rice_d1), f"blk{gidx}:rice_d1")
        r30.assert_bit_exact(x, rc.decode_int_block_r12(rice_d2), f"blk{gidx}:rice_d2")
        n_decodes_total += 2

        blob_flac = r30.encode_flac_l8(x, sr=r30.CHEST_SR)

        # Local Huffman & Rice on locked local_bin path
        sh_bin = paths_local[gidx]
        enc_huff_bin = r30.encode_huff_from_path(x, sh_bin, huff_d1, huff_d2)
        enc_rice_bin = r30.encode_rice_from_path(x, sh_bin, rice_d1, rice_d2)
        blob_huff_bin = enc_huff_bin["blob_post"]
        blob_rice_bin = enc_rice_bin["blob_post"]
        r30.assert_bit_exact(x, rc.decode_int_block_r12(enc_rice_bin["blob_pre"]), f"blk{gidx}:rice_bin_pre")
        r30.assert_bit_exact(x, rc.decode_int_block_r12(blob_rice_bin), f"blk{gidx}:rice_bin_post")
        n_decodes_total += 2

        # Strategy A (3-way local + 1B tag)
        blob_a, a_mode = r30.select_r15_strategy_a(blob_huff_bin, blob_rice_bin, blob_flac)
        r30.assert_bit_exact(x, r30.decode_r15_menu_block(blob_a), f"blk{gidx}:strat_a")
        n_decodes_total += 1
        strat_a_total += len(blob_a)
        strat_a_mode_counts[r30.RICE_HUFF_FLAC_MODE_TABLE[a_mode]] += 1

        # All 6 arms on the EXACT same Stage 1 locked paths
        for regime in r30.REGIMES:
            for wname, lo, hi in r30.WINDOWS:
                sh_exp = paths_npz[f"{regime}__{wname}"][gidx]
                enc_huff_exp = r30.encode_huff_from_path(x, sh_exp, huff_d1, huff_d2)
                enc_rice_exp = r30.encode_rice_from_path(x, sh_exp, rice_d1, rice_d2)
                blob_huff_exp = enc_huff_exp["blob_post"]
                blob_rice_exp = enc_rice_exp["blob_post"]
                r30.assert_bit_exact(
                    x, rc.decode_int_block_r12(enc_rice_exp["blob_pre"]), f"blk{gidx}:{regime}:{wname}:rice_exp_pre"
                )
                r30.assert_bit_exact(
                    x, rc.decode_int_block_r12(blob_rice_exp), f"blk{gidx}:{regime}:{wname}:rice_exp_post"
                )
                n_decodes_total += 2

                blob_b, b_mode = r30.select_r15_strategy_b(
                    blob_huff_bin, blob_rice_bin, blob_flac, blob_huff_exp, blob_rice_exp
                )
                r30.assert_bit_exact(
                    x, r30.decode_r15_menu_block(blob_b), f"blk{gidx}:{regime}:{wname}:strat_b"
                )
                n_decodes_total += 1

                # Exact block-by-block alignment assertion on W1_20_67 (natural) vs R15
                if regime == "natural" and wname == "W1_20_67":
                    ref = r15_ref[(sid, sbidx)]
                    assert len(blob_huff_bin) == int(ref["huff_bin_bytes"])
                    assert len(blob_rice_bin) == int(ref["rice_bin_bytes"])
                    assert len(blob_flac) == int(ref["flac_l8_bytes"])
                    assert len(blob_huff_exp) == int(ref["huff_exp_bytes"])
                    assert len(blob_rice_exp) == int(ref["rice_exp_bytes"])
                    assert len(blob_a) == int(ref["strategy_a_bytes"])
                    assert len(blob_b) == int(ref["strategy_b_bytes"])
                    r15_exact_matches += 1

                local_no_flac = min(len(blob_huff_bin), len(blob_rice_bin))
                exp_no_flac = min(len(blob_huff_exp), len(blob_rice_exp))
                opt_before_flac = max(0, local_no_flac - exp_no_flac)
                opt_with_flac = len(blob_a) - len(blob_b)
                rice_net_post = len(blob_rice_bin) - len(blob_rice_exp)
                rice_opt_post = max(0, rice_net_post)

                rows.append({
                    "subject": sid,
                    "block_global_idx": gidx,
                    "subject_block_idx": sbidx,
                    "regime": regime,
                    "window": wname,
                    "lag_min": lo,
                    "lag_max": hi,
                    "flac_l8_bytes": len(blob_flac),
                    "huff_bin_bytes": len(blob_huff_bin),
                    "rice_bin_bytes": len(blob_rice_bin),
                    "huff_exp_bytes": len(blob_huff_exp),
                    "rice_exp_bytes": len(blob_rice_exp),
                    "rice_bin_pre_bytes": enc_rice_bin["pre_total_bytes"],
                    "rice_exp_pre_bytes": enc_rice_exp["pre_total_bytes"],
                    "rice_bin_fb": enc_rice_bin["fb_code"],
                    "rice_exp_fb": enc_rice_exp["fb_code"],
                    "rice_net_post_bytes": rice_net_post,
                    "rice_opt_post_bytes": rice_opt_post,
                    "strategy_a_bytes": len(blob_a),
                    "strategy_a_mode": r30.RICE_HUFF_FLAC_MODE_TABLE[a_mode],
                    "strategy_b_bytes": len(blob_b),
                    "strategy_b_mode_hex": f"0x{b_mode:02x}",
                    "strategy_b_mode": r30.RICE_HUFF_FLAC_MODE_TABLE[b_mode],
                    "opt_before_flac_bytes": opt_before_flac,
                    "opt_with_flac_bytes": opt_with_flac,
                    "strategy_a_sha256": r30.sha256_bytes(blob_a),
                    "strategy_b_sha256": r30.sha256_bytes(blob_b),
                    "bit_exact_ok": 1,
                })

        if (gidx + 1) % 100 == 0 or (gidx + 1) == 462:
            append_log(log_path, f"  Processed {gidx + 1}/462 blocks (decodes={n_decodes_total}, elapsed={time.perf_counter()-t0:.1f}s)")

    assert r15_exact_matches == 462
    assert strat_a_total == 3642491, f"Expected Strategy A total 3,642,491 B, got {strat_a_total}"

    out_csv = RESULTS_DIR / "r30_stage3_rice_flac_per_block.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    arms_summary = {}
    for regime in r30.REGIMES:
        for wname, lo, hi in r30.WINDOWS:
            sub = [r for r in rows if r["regime"] == regime and r["window"] == wname]
            b_tot = sum(r["strategy_b_bytes"] for r in sub)
            opt_before = sum(r["opt_before_flac_bytes"] for r in sub)
            opt_with = sum(r["opt_with_flac_bytes"] for r in sub)
            rice_bin_tot = sum(r["rice_bin_bytes"] for r in sub)
            rice_exp_tot = sum(r["rice_exp_bytes"] for r in sub)
            rice_net = rice_bin_tot - rice_exp_tot
            rice_opt = sum(r["rice_opt_post_bytes"] for r in sub)
            win_blks = sum(1 for r in sub if r["opt_with_flac_bytes"] > 0)
            win_subjs = len({r["subject"] for r in sub if r["opt_with_flac_bytes"] > 0})
            max_blk = max(r["opt_with_flac_bytes"] for r in sub)
            mode_counts = {
                m: sum(1 for r in sub if r["strategy_b_mode"] == m)
                for m in ("flac_l8", "rice_bin_32", "huff_bin_32", "rice_exp_32", "huff_exp_32")
            }
            arms_summary[f"{regime}__{wname}"] = {
                "regime": regime,
                "window": wname,
                "lag_range": [lo, hi],
                "rice_bin_post_bytes": rice_bin_tot,
                "rice_exp_post_bytes": rice_exp_tot,
                "rice_net_post_bytes": rice_net,
                "rice_opt_post_bytes": rice_opt,
                "strategy_a_bytes": strat_a_total,
                "strategy_b_bytes": b_tot,
                "opt_before_flac_bytes": opt_before,
                "opt_with_flac_bytes": opt_with,
                "opt_with_flac_pct": round(100.0 * opt_with / strat_a_total, 6),
                "flac_absorption_pct": round(100.0 * (1.0 - opt_with / opt_before), 4) if opt_before > 0 else 0.0,
                "opt_win_blocks": win_blks,
                "opt_win_subjects": win_subjs,
                "opt_max_single_block_bytes": max_blk,
                "strategy_b_mode_counts": mode_counts,
            }

    w1_nat = arms_summary["natural__W1_20_67"]
    assert w1_nat["strategy_b_bytes"] == 3641969
    assert w1_nat["opt_with_flac_bytes"] == 522
    assert w1_nat["opt_before_flac_bytes"] == 8695
    assert w1_nat["opt_win_blocks"] == 14
    assert w1_nat["opt_win_subjects"] == 8
    assert w1_nat["opt_max_single_block_bytes"] == 155

    summary = {
        "stage": "stage3_rice_huff_flac_extension",
        "menu_family": "Original R15 Rice+Huffman+FLAC (tags 0x01..0x05; strictly segregated from Stage 2)",
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_tensor_sha256": total_sha,
        "r15_exact_block_matches": r15_exact_matches,
        "strategy_a_bytes": strat_a_total,
        "strategy_a_mode_counts": strat_a_mode_counts,
        "total_bit_exact_decodes": n_decodes_total,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "arms": arms_summary,
    }
    (RESULTS_DIR / "r30_stage3_rice_flac_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    append_log(log_path, f"W1_20_67 (natural) EXACT R15 MATCH: A={strat_a_total} B={w1_nat['strategy_b_bytes']} saved={w1_nat['opt_with_flac_bytes']} B (beforeFLAC={w1_nat['opt_before_flac_bytes']} B, 14/462 blks, 8/15 subjs, max=155 B)")
    for k, v in arms_summary.items():
        append_log(
            log_path,
            f"  {k:26s} | rice_net={v['rice_net_post_bytes']:+6d} B | beforeFLAC={v['opt_before_flac_bytes']:5d} B -> "
            f"withFLAC={v['opt_with_flac_bytes']:4d} B ({v['opt_with_flac_pct']:.4f}%, {v['opt_win_blocks']:2d}/462 blks, "
            f"{v['opt_win_subjects']:2d}/15 subjs, max={v['opt_max_single_block_bytes']} B)"
        )
    append_log(log_path, f"Stage 3 COMPLETE in {summary['elapsed_sec']:.2f}s ({n_decodes_total} bit-exact decodes, 0 failures).")


if __name__ == "__main__":
    main()

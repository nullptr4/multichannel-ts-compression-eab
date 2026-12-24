"""
R30 Stage 2: Strictly Isolated Huffman + FLAC Competition (Two Menus, Full Headers, Dedicated Tags).

- Local single-threaded CPU only.
- Uses ONLY Huffman (S=32, original path format & fallback) + standalone FLAC L8 (full 86B header).
- Dedicated outer 1B menu tag table (0x11=huff_bin_32, 0x12=flac_l8, 0x13=huff_exp_32),
  STRICTLY SEPARATE from the paper's Rice-including 5-option menu (0x01..0x05).
- Verifies:
    * Standalone FLAC L8 total == 3,649,633 B and block-by-block match against R15 chest reference.
    * Huffman blobs rebuilt from Stage 1 locked paths match Stage 1 SHA-256 bit-for-bit.
    * 100% bit-exact decode on standalone FLAC, Menu H-Local, Menu H-Exp-Optional, and Menu H-Exp-Replace.
    * Menu isolation guard: decode_huff_flac_menu_block rejects Rice tags (0x01..0x05).

Usage (from repo root):
  python real/r30/scripts/run_r30_stage2_flac.py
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
    log_path = LOGS_DIR / "stage2_huff_flac.log"
    if log_path.exists():
        log_path.unlink()

    append_log(log_path, "=== R30 Stage 2: Strictly Isolated Huffman + FLAC Competition ===")
    items, total_sha = r30.load_chest_462()
    r15_ref = load_r15_chest_reference()

    # Load Stage 1 locked paths and SHA references
    paths_npz = np.load(RESULTS_DIR / "r30_stage1_paths.npz", allow_pickle=False)
    paths_local = paths_npz["local_bin"]

    s1_local_sha = {}
    with (RESULTS_DIR / "r30_stage1_local_per_block.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s1_local_sha[int(row["block_global_idx"])] = (
                int(row["bin_post_total_bytes"]),
                row["bin_post_sha256"],
            )

    s1_arm_sha = {}
    with (RESULTS_DIR / "r30_stage1_huff_per_block.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (int(row["block_global_idx"]), row["regime"], row["window"])
            s1_arm_sha[key] = (
                int(row["exp_post_total_bytes"]),
                row["exp_post_sha256"],
            )

    # Guard test: Huffman+FLAC menu decoder MUST reject R15 Rice tags (0x01..0x05)
    for bad_tag in (0x01, 0x02, 0x03, 0x04, 0x05):
        rejected = False
        try:
            r30.decode_huff_flac_menu_block(bytes([bad_tag, 0x00, 0x00]))
        except ValueError:
            rejected = True
        assert rejected, f"Huffman+FLAC menu decoder failed to reject R15 tag 0x{bad_tag:02x}"
    append_log(log_path, "Menu isolation guard PASSED: Huffman+FLAC decoder rejects all R15 tags 0x01..0x05.")

    flac_rows = []
    menu_rows = []
    n_decodes_total = 0

    for item in items:
        gidx = item["block_global_idx"]
        sid = item["subject"]
        sbidx = item["subject_block_idx"]
        x = item["x"]

        # 1. Standalone FLAC L8 with full 86B header
        blob_flac = r30.encode_flac_l8(x, sr=r30.CHEST_SR)
        r30.assert_bit_exact(x, r30.decode_flac_l8(blob_flac), f"blk{gidx}:flac_l8")
        n_decodes_total += 1
        assert len(blob_flac) == int(r15_ref[(sid, sbidx)]["flac_l8_bytes"]), (
            f"FLAC size mismatch vs R15 at blk {gidx}"
        )

        # 2. Reconstruct local Huffman post-fallback blob and assert exact SHA match with Stage 1
        d1 = r02._encode_delta1_i16(x)
        d2 = r02._encode_delta2_i16(x)
        huff_d1_blob = r15._pack_sli2_huff_block(d1, r02.INT_M_DELTA1, r30.SEG_LEN, b"")
        huff_d2_blob = r15._pack_sli2_huff_block(d2, r02.INT_M_DELTA2, r30.SEG_LEN, b"")

        enc_bin = r30.encode_huff_from_path(x, paths_local[gidx], huff_d1_blob, huff_d2_blob)
        blob_huff_bin = enc_bin["blob_post"]
        exp_len, exp_sha = s1_local_sha[gidx]
        assert len(blob_huff_bin) == exp_len and r30.sha256_bytes(blob_huff_bin) == exp_sha

        # 3. Menu H-Local: 2-way {huff_bin_32, flac_l8} + 1B tag (0x11 / 0x12)
        blob_h_local, h_local_mode, h_local_tied = r30.select_huff_flac_local_menu(blob_huff_bin, blob_flac)
        r30.assert_bit_exact(x, r30.decode_huff_flac_menu_block(blob_h_local), f"blk{gidx}:h_local")
        n_decodes_total += 1

        flac_rows.append({
            "subject": sid,
            "block_global_idx": gidx,
            "subject_block_idx": sbidx,
            "raw_sha256": item["raw_sha256"],
            "flac_l8_bytes": len(blob_flac),
            "flac_l8_sha256": r30.sha256_bytes(blob_flac),
            "huff_bin_post_bytes": len(blob_huff_bin),
            "menu_h_local_bytes": len(blob_h_local),
            "menu_h_local_mode_hex": f"0x{h_local_mode:02x}",
            "menu_h_local_mode": r30.HUFF_FLAC_MODE_TABLE[h_local_mode],
            "menu_h_local_tied": h_local_tied,
            "menu_h_local_sha256": r30.sha256_bytes(blob_h_local),
            "bit_exact_ok": 1,
        })

        # 4. All 6 arms (2 regimes x 3 windows)
        for regime in r30.REGIMES:
            for wname, lo, hi in r30.WINDOWS:
                sh_exp = paths_npz[f"{regime}__{wname}"][gidx]
                enc_exp = r30.encode_huff_from_path(x, sh_exp, huff_d1_blob, huff_d2_blob)
                blob_huff_exp = enc_exp["blob_post"]
                ref_len, ref_sha = s1_arm_sha[(gidx, regime, wname)]
                assert len(blob_huff_exp) == ref_len and r30.sha256_bytes(blob_huff_exp) == ref_sha

                # 3-way optional menu: {huff_bin_32, flac_l8, huff_exp_32} + 1B tag
                blob_h_opt, h_opt_mode, h_opt_tied = r30.select_huff_flac_exp_optional_menu(
                    blob_huff_bin, blob_flac, blob_huff_exp
                )
                r30.assert_bit_exact(
                    x, r30.decode_huff_flac_menu_block(blob_h_opt), f"blk{gidx}:{regime}:{wname}:h_opt"
                )
                n_decodes_total += 1

                # 2-way replacement menu: {huff_exp_32, flac_l8} + 1B tag
                blob_h_rep, h_rep_mode = r30.select_huff_flac_exp_replace_menu(blob_flac, blob_huff_exp)
                r30.assert_bit_exact(
                    x, r30.decode_huff_flac_menu_block(blob_h_rep), f"blk{gidx}:{regime}:{wname}:h_rep"
                )
                n_decodes_total += 1

                opt_saved_no_flac = max(0, len(blob_huff_bin) - len(blob_huff_exp))
                opt_saved_with_flac = len(blob_h_local) - len(blob_h_opt)
                rep_net_with_flac = len(blob_h_local) - len(blob_h_rep)
                assert opt_saved_with_flac == max(0, min(len(blob_huff_bin), len(blob_flac)) - len(blob_huff_exp))

                menu_rows.append({
                    "subject": sid,
                    "block_global_idx": gidx,
                    "subject_block_idx": sbidx,
                    "regime": regime,
                    "window": wname,
                    "lag_min": lo,
                    "lag_max": hi,
                    "flac_l8_bytes": len(blob_flac),
                    "huff_bin_post_bytes": len(blob_huff_bin),
                    "huff_exp_post_bytes": len(blob_huff_exp),
                    "menu_h_local_bytes": len(blob_h_local),
                    "menu_h_local_mode": r30.HUFF_FLAC_MODE_TABLE[h_local_mode],
                    "menu_h_opt_bytes": len(blob_h_opt),
                    "menu_h_opt_mode_hex": f"0x{h_opt_mode:02x}",
                    "menu_h_opt_mode": r30.HUFF_FLAC_MODE_TABLE[h_opt_mode],
                    "menu_h_opt_tied": h_opt_tied,
                    "menu_h_rep_bytes": len(blob_h_rep),
                    "menu_h_rep_mode_hex": f"0x{h_rep_mode:02x}",
                    "menu_h_rep_mode": r30.HUFF_FLAC_MODE_TABLE[h_rep_mode],
                    "opt_saved_no_flac_bytes": opt_saved_no_flac,
                    "opt_saved_with_flac_bytes": opt_saved_with_flac,
                    "rep_net_with_flac_bytes": rep_net_with_flac,
                    "exp_beats_flac": int(len(blob_huff_exp) < len(blob_flac)),
                    "exp_selected_in_opt": int(h_opt_mode == r30.HF_MODE_HUFF_EXP),
                    "menu_h_opt_sha256": r30.sha256_bytes(blob_h_opt),
                    "menu_h_rep_sha256": r30.sha256_bytes(blob_h_rep),
                    "bit_exact_ok": 1,
                })

        if (gidx + 1) % 100 == 0 or (gidx + 1) == 462:
            append_log(log_path, f"  Processed {gidx + 1}/462 blocks (decodes={n_decodes_total}, elapsed={time.perf_counter()-t0:.1f}s)")

    flac_total = sum(r["flac_l8_bytes"] for r in flac_rows)
    assert flac_total == 3649633, f"Expected standalone FLAC total 3,649,633 B, got {flac_total}"
    menu_h_local_total = sum(r["menu_h_local_bytes"] for r in flac_rows)

    # Save CSVs
    flac_csv = RESULTS_DIR / "r30_stage2_flac_standalone.csv"
    with flac_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flac_rows[0].keys()))
        w.writeheader()
        w.writerows(flac_rows)

    menu_csv = RESULTS_DIR / "r30_stage2_huff_flac_per_block.csv"
    with menu_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(menu_rows[0].keys()))
        w.writeheader()
        w.writerows(menu_rows)

    # Summary JSON
    local_mode_counts = {
        m: sum(1 for r in flac_rows if r["menu_h_local_mode"] == m)
        for m in ("flac_l8", "huff_bin_32")
    }
    arms_summary = {}
    for regime in r30.REGIMES:
        for wname, lo, hi in r30.WINDOWS:
            sub = [r for r in menu_rows if r["regime"] == regime and r["window"] == wname]
            opt_tot = sum(r["menu_h_opt_bytes"] for r in sub)
            rep_tot = sum(r["menu_h_rep_bytes"] for r in sub)
            opt_saved = sum(r["opt_saved_with_flac_bytes"] for r in sub)
            rep_net = sum(r["rep_net_with_flac_bytes"] for r in sub)
            opt_before = sum(r["opt_saved_no_flac_bytes"] for r in sub)
            win_blks = sum(1 for r in sub if r["opt_saved_with_flac_bytes"] > 0)
            win_subjs = len({r["subject"] for r in sub if r["opt_saved_with_flac_bytes"] > 0})
            max_blk = max(r["opt_saved_with_flac_bytes"] for r in sub)
            mode_counts = {
                m: sum(1 for r in sub if r["menu_h_opt_mode"] == m)
                for m in ("flac_l8", "huff_bin_32", "huff_exp_32")
            }
            arms_summary[f"{regime}__{wname}"] = {
                "regime": regime,
                "window": wname,
                "lag_range": [lo, hi],
                "menu_h_local_bytes": menu_h_local_total,
                "menu_h_opt_bytes": opt_tot,
                "menu_h_rep_bytes": rep_tot,
                "opt_saved_before_flac_bytes": opt_before,
                "opt_saved_with_flac_bytes": opt_saved,
                "opt_saved_with_flac_pct": round(100.0 * opt_saved / menu_h_local_total, 6),
                "flac_absorption_pct": round(100.0 * (1.0 - opt_saved / opt_before), 4) if opt_before > 0 else 0.0,
                "rep_net_with_flac_bytes": rep_net,
                "rep_net_with_flac_pct": round(100.0 * rep_net / menu_h_local_total, 6),
                "opt_win_blocks": win_blks,
                "opt_win_subjects": win_subjs,
                "opt_max_single_block_bytes": max_blk,
                "menu_h_opt_mode_counts": mode_counts,
            }

    summary = {
        "stage": "stage2_huff_flac_only",
        "menu_family": "Huffman+FLAC ONLY (NO Rice; dedicated tags 0x11/0x12/0x13)",
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_tensor_sha256": total_sha,
        "standalone_flac_l8_bytes": flac_total,
        "menu_h_local_bytes": menu_h_local_total,
        "menu_h_local_mode_counts": local_mode_counts,
        "total_bit_exact_decodes": n_decodes_total,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "arms": arms_summary,
    }
    (RESULTS_DIR / "r30_stage2_huff_flac_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    append_log(log_path, f"Standalone FLAC L8 = {flac_total} B | Menu H-Local = {menu_h_local_total} B ({local_mode_counts})")
    for k, v in arms_summary.items():
        append_log(
            log_path,
            f"  {k:26s} | beforeFLAC={v['opt_saved_before_flac_bytes']:5d} B -> withFLAC_opt={v['opt_saved_with_flac_bytes']:5d} B "
            f"({v['opt_saved_with_flac_pct']:.4f}%, {v['opt_win_blocks']:2d}/462 blks, {v['opt_win_subjects']:2d}/15 subjs, max={v['opt_max_single_block_bytes']} B) | "
            f"rep_net={v['rep_net_with_flac_bytes']:+5d} B"
        )
    append_log(log_path, f"Stage 2 COMPLETE in {summary['elapsed_sec']:.2f}s ({n_decodes_total} bit-exact decodes, 0 failures).")


if __name__ == "__main__":
    main()

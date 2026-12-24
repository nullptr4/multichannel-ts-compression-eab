"""
R10 Stage 1: Build self-describing random-access R10P files for all 15 UCI 287 subjects
(462 blocks) across all 6 layouts (A, B, C, D1_col_indep, D1D2_blk_split, D1D2_col_indep),
verify 100% parity with R08 S_binary predictor path & fallback decisions, and write
complete per-block and per-subject exact byte accounting tables.
"""

from __future__ import annotations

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

R10_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R10_DIR.parent
R08_DIR = REAL_DIR / "r08"
SCRIPTS_DIR = R10_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import r10_container as r10

CSV_DIR = R08_DIR / "data" / "extracted" / "Activity Recognition from Single Chest-Mounted Accelerometer"
R08_MANIFEST_PATH = R08_DIR / "results" / "blocks_manifest.json"
R08_PER_BLOCK_CSV = R08_DIR / "results" / "per_block_metrics.csv"

FILES_DIR = R10_DIR / "files"
RESULTS_DIR = R10_DIR / "results"
LOGS_DIR = R10_DIR / "logs"
FILES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

BLOCK_LEN = 4096


def load_subject_blocks(sid: int, expected_nb: int) -> list[np.ndarray]:
    xs, ys, zs = [], [], []
    with open(CSV_DIR / f"{sid}.csv", "r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if not r:
                continue
            xs.append(int(r[1]))
            ys.append(int(r[2]))
            zs.append(int(r[3]))
    sig = np.vstack([
        np.array(xs, dtype=np.int16),
        np.array(ys, dtype=np.int16),
        np.array(zs, dtype=np.int16),
    ])
    nb = sig.shape[1] // BLOCK_LEN
    assert nb == expected_nb, f"Subj {sid}: expected {expected_nb} blocks, got {nb}"
    return [
        np.ascontiguousarray(sig[:, bi * BLOCK_LEN:(bi + 1) * BLOCK_LEN], dtype=np.int16)
        for bi in range(nb)
    ]


def load_r08_reference() -> dict[tuple[int, int], dict[str, int]]:
    ref = {}
    with open(R08_PER_BLOCK_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (int(row["subject"]), int(row["block_idx"]))
            ref[key] = {
                "S_binary_total_bytes": int(row["S_binary_total_bytes"]),
                "S_binary_side_bytes": int(row["S_binary_side_bytes"]),
                "S_binary_residual_bytes": int(row["S_binary_residual_bytes"]),
                "S_binary_sel_code": int(row["S_binary_sel_code"]),
                "S_binary_path_mode": int(row["S_binary_path_mode"]),
                "d1_bytes": int(row["d1_bytes"]),
                "d2_bytes": int(row["d2_bytes"]),
                "base_bytes": int(row["base_bytes"]),
                "base_winner": row["base_winner"],
            }
    assert len(ref) == 462
    return ref


def main() -> None:
    t0 = time.time()
    manifest = json.loads(R08_MANIFEST_PATH.read_text(encoding="utf-8"))
    per_subj_expected = {int(k): int(v) for k, v in manifest["per_subject_block_counts"].items()}
    r08_ref = load_r08_reference()

    # Numba JIT warmup on synthetic (3, 4096) block
    _dummy = np.zeros((3, BLOCK_LEN), dtype=np.int16)
    _sb = r10.compute_fixed_r08_s_binary_block(_dummy)
    for lname in r10.ALL_LAYOUT_NAMES:
        _blob, _ = r10.serialize_subject_file([_dummy], lname, precomputed_s_binary=[_sb])
        _rec = r10.decode_r10_file(r10.io.BytesIO(_blob))
        assert _rec.tobytes() == _dummy.tobytes()
    print(f"[INFO] JIT warmup & synthetic sanity passed ({time.time() - t0:.2f}s)", flush=True)

    for lname in r10.ALL_LAYOUT_NAMES:
        (FILES_DIR / lname).mkdir(parents=True, exist_ok=True)

    per_block_rows = []
    per_subject_rows = []
    r08_parity_checked = 0
    s_binary_mode_counts = {r10.MODE_BINARY_PATH: 0, r10.MODE_D1: 0, r10.MODE_D2: 0}
    c_col_mode_counts = {r10.MODE_BINARY_PATH: 0, r10.MODE_D1: 0, r10.MODE_D2: 0}
    d1d2_blk_mode_counts = {r10.MODE_D1: 0, r10.MODE_D2: 0}
    d1d2_col_mode_counts = {r10.MODE_D1: 0, r10.MODE_D2: 0}
    d1d2_blk_agree_with_r08_B = 0

    for sid in range(1, 16):
        ts = time.time()
        nb = per_subj_expected[sid]
        blocks = load_subject_blocks(sid, nb)

        # Compute fixed R08 S_binary predictor path & fallback ONCE per block, assert 100% R08 parity
        precomp_sb = []
        for bi, x in enumerate(blocks):
            sb = r10.compute_fixed_r08_s_binary_block(x)
            ref = r08_ref[(sid, bi)]
            assert sb["block_mode"] == ref["S_binary_sel_code"], (
                f"R08 S_binary sel_code mismatch on subj={sid} blk={bi}: {sb['block_mode']} vs {ref['S_binary_sel_code']}"
            )
            assert len(sb["path_bytes"]) == ref["S_binary_side_bytes"], (
                f"R08 S_binary side_bytes mismatch on subj={sid} blk={bi}"
            )
            assert len(sb["joint_res_bytes"]) == ref["S_binary_residual_bytes"], (
                f"R08 S_binary residual_bytes mismatch on subj={sid} blk={bi}"
            )
            assert sb["r08_equiv_total_bytes"] == ref["S_binary_total_bytes"], (
                f"R08 S_binary total_bytes mismatch on subj={sid} blk={bi}"
            )
            if sb["block_mode"] == r10.MODE_BINARY_PATH:
                assert int(sb["path_bytes"][0]) == ref["S_binary_path_mode"]
            s_binary_mode_counts[sb["block_mode"]] += 1
            r08_parity_checked += 1
            precomp_sb.append(sb)

        subj_sizes = {}
        for lname in r10.ALL_LAYOUT_NAMES:
            blob, audit = r10.serialize_subject_file(blocks, lname, precomputed_s_binary=precomp_sb)
            fpath = FILES_DIR / lname / f"subj_{sid:02d}.r10p"
            fpath.write_bytes(blob)
            disk_sz = fpath.stat().st_size
            assert disk_sz == audit["file_size_bytes"] == len(blob)

            # Quick immediate readback check on full file
            with open(fpath, "rb") as fh:
                rec_full = r10.decode_r10_file(fh)
            orig_full = np.concatenate(blocks, axis=1)
            assert rec_full.dtype == np.int16 and rec_full.shape == orig_full.shape
            assert rec_full.tobytes() == orig_full.tobytes(), f"Readback mismatch on {lname} subj={sid}"

            subj_sizes[lname] = disk_sz
            per_subject_rows.append({
                "subject": sid,
                "layout": lname,
                "n_blocks": audit["n_blocks"],
                "total_rows": audit["total_rows"],
                "raw_int16_bytes": audit["total_rows"] * 3 * 2,
                "file_size_bytes": audit["file_size_bytes"],
                "bits_per_val": round(8.0 * audit["file_size_bytes"] / (audit["total_rows"] * 3), 5),
                "global_header_bytes": audit["global_header_bytes"],
                "schema_bytes": audit["schema_bytes"],
                "global_desc_bytes": audit["global_desc_bytes"],
                "dir_bytes": audit["dir_bytes"],
                "dir_offset_len_bytes": audit["dir_offset_len_bytes"],
                "dir_mode_flag_bytes": audit["dir_mode_flag_bytes"],
                "block_data_bytes": audit["block_data_bytes"],
                "path_bytes": audit["path_bytes"],
                "total_res_bytes": audit["total_res_bytes"],
                "huff_len_field_bytes": audit["huff_len_field_bytes"],
                "huff_table_bytes": audit["huff_table_bytes"],
                "huff_bitstream_bytes": audit["huff_bitstream_bytes"],
                "payload_bytes": audit["payload_bytes"],
                "col0_res_bytes": sum(b["col0_res_bytes"] for b in audit["per_block"]) if lname != "A_shared_joint" else -1,
                "col1_res_bytes": sum(b["col1_res_bytes"] for b in audit["per_block"]) if lname != "A_shared_joint" else -1,
                "col2_res_bytes": sum(b["col2_res_bytes"] for b in audit["per_block"]) if lname != "A_shared_joint" else -1,
            })

            for b in audit["per_block"]:
                row_b = {"subject": sid, "layout": lname}
                row_b.update(b)
                per_block_rows.append(row_b)
                if lname == "C_indep_binary":
                    for cm in map(int, b["col_modes"].split(",")):
                        c_col_mode_counts[cm] += 1
                elif lname == "D1D2_blk_split":
                    d1d2_blk_mode_counts[b["block_mode"]] += 1
                    r08_win = r08_ref[(sid, b["block_idx"])]["base_winner"]
                    our_win = "d1" if b["block_mode"] == r10.MODE_D1 else "d2"
                    if r08_win == our_win:
                        d1d2_blk_agree_with_r08_B += 1
                elif lname == "D1D2_col_indep":
                    for cm in map(int, b["col_modes"].split(",")):
                        d1d2_col_mode_counts[cm] += 1

        print(
            f"[DONE] Subj {sid:2d} ({nb:2d} blks) | "
            f"A={subj_sizes['A_shared_joint']:7d} B={subj_sizes['B_shared_split']:7d} (B-A={subj_sizes['B_shared_split']-subj_sizes['A_shared_joint']:+5d}) | "
            f"C={subj_sizes['C_indep_binary']:7d} D1={subj_sizes['D1_col_indep']:7d} "
            f"D1D2b={subj_sizes['D1D2_blk_split']:7d} D1D2c={subj_sizes['D1D2_col_indep']:7d} ({time.time()-ts:.2f}s)",
            flush=True,
        )

    # Write per_block_bytes.csv
    pb_fields = list(per_block_rows[0].keys())
    with open(RESULTS_DIR / "per_block_bytes.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pb_fields)
        w.writeheader()
        w.writerows(per_block_rows)

    # Write per_subject_bytes.csv
    ps_fields = list(per_subject_rows[0].keys())
    with open(RESULTS_DIR / "per_subject_bytes.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ps_fields)
        w.writeheader()
        w.writerows(per_subject_rows)

    # Aggregate summary across all 15 subjects
    summary_rows = []
    for lname in r10.ALL_LAYOUT_NAMES:
        srows = [r for r in per_subject_rows if r["layout"] == lname]
        tot_file = sum(r["file_size_bytes"] for r in srows)
        tot_rows = sum(r["total_rows"] for r in srows)
        tot_raw = sum(r["raw_int16_bytes"] for r in srows)
        n_vals = tot_rows * 3
        rec = {
            "layout": lname,
            "n_files": len(srows),
            "n_blocks": sum(r["n_blocks"] for r in srows),
            "total_rows": tot_rows,
            "n_vals": n_vals,
            "raw_int16_bytes": tot_raw,
            "file_size_bytes": tot_file,
            "bits_per_val": round(8.0 * tot_file / n_vals, 5),
            "ratio_vs_int16": round(tot_raw / tot_file, 4),
            "global_header_bytes": sum(r["global_header_bytes"] for r in srows),
            "schema_bytes": sum(r["schema_bytes"] for r in srows),
            "global_desc_bytes": sum(r["global_desc_bytes"] for r in srows),
            "dir_bytes": sum(r["dir_bytes"] for r in srows),
            "dir_offset_len_bytes": sum(r["dir_offset_len_bytes"] for r in srows),
            "dir_mode_flag_bytes": sum(r["dir_mode_flag_bytes"] for r in srows),
            "block_data_bytes": sum(r["block_data_bytes"] for r in srows),
            "path_bytes": sum(r["path_bytes"] for r in srows),
            "total_res_bytes": sum(r["total_res_bytes"] for r in srows),
            "huff_len_field_bytes": sum(r["huff_len_field_bytes"] for r in srows),
            "huff_table_bytes": sum(r["huff_table_bytes"] for r in srows),
            "huff_bitstream_bytes": sum(r["huff_bitstream_bytes"] for r in srows),
            "payload_bytes": sum(r["payload_bytes"] for r in srows),
            "col0_res_bytes": sum(r["col0_res_bytes"] for r in srows) if lname != "A_shared_joint" else -1,
            "col1_res_bytes": sum(r["col1_res_bytes"] for r in srows) if lname != "A_shared_joint" else -1,
            "col2_res_bytes": sum(r["col2_res_bytes"] for r in srows) if lname != "A_shared_joint" else -1,
        }
        assert rec["file_size_bytes"] == (
            rec["global_desc_bytes"]
            + rec["dir_offset_len_bytes"]
            + rec["dir_mode_flag_bytes"]
            + rec["path_bytes"]
            + rec["huff_len_field_bytes"]
            + rec["huff_table_bytes"]
            + rec["huff_bitstream_bytes"]
            + rec["payload_bytes"]
        )
        summary_rows.append(rec)

    with open(RESULTS_DIR / "summary_bytes.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    by_name = {r["layout"]: r for r in summary_rows}
    meta = {
        "r08_s_binary_blocks_parity_verified": r08_parity_checked,
        "s_binary_block_modes": {
            "0xE0_binary_path": s_binary_mode_counts[r10.MODE_BINARY_PATH],
            "0xE1_d1_fallback": s_binary_mode_counts[r10.MODE_D1],
            "0xE2_d2_fallback": s_binary_mode_counts[r10.MODE_D2],
        },
        "c_indep_col_modes_out_of_1386": {
            "0xE0_binary_path": c_col_mode_counts[r10.MODE_BINARY_PATH],
            "0xE1_d1_fallback": c_col_mode_counts[r10.MODE_D1],
            "0xE2_d2_fallback": c_col_mode_counts[r10.MODE_D2],
        },
        "d1d2_blk_modes_out_of_462": {
            "0xE1_d1": d1d2_blk_mode_counts[r10.MODE_D1],
            "0xE2_d2": d1d2_blk_mode_counts[r10.MODE_D2],
            "agreement_with_r08_B_winner": d1d2_blk_agree_with_r08_B,
        },
        "d1d2_col_modes_out_of_1386": {
            "0xE1_d1": d1d2_col_mode_counts[r10.MODE_D1],
            "0xE2_d2": d1d2_col_mode_counts[r10.MODE_D2],
        },
        "B_minus_A_file_bytes": by_name["B_shared_split"]["file_size_bytes"] - by_name["A_shared_joint"]["file_size_bytes"],
        "B_minus_A_pct": round(
            100.0 * (by_name["B_shared_split"]["file_size_bytes"] - by_name["A_shared_joint"]["file_size_bytes"])
            / by_name["A_shared_joint"]["file_size_bytes"],
            4,
        ),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (RESULTS_DIR / "stage1_build_audit.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== STAGE 1 SUMMARY (15 files, 462 blocks, 11,354,112 raw int16 B) ===", flush=True)
    for r in summary_rows:
        print(
            f"  {r['layout']:16s} | file={r['file_size_bytes']:9,d} B ({r['bits_per_val']:.5f} b/v) | "
            f"gdesc={r['global_desc_bytes']:5d} dir={r['dir_bytes']:5d} (flags={r['dir_mode_flag_bytes']:4d}) "
            f"path={r['path_bytes']:5d} hlen={r['huff_len_field_bytes']:5d} htbl={r['huff_table_bytes']:6d} "
            f"hbit={r['huff_bitstream_bytes']:7d} pay={r['payload_bytes']:9d}",
            flush=True,
        )
    print(f"\nR08 S_binary 100% parity verified on {r08_parity_checked}/462 blocks.", flush=True)
    print(f"B - A file size diff = {meta['B_minus_A_file_bytes']:+,d} B ({meta['B_minus_A_pct']:+.4f}%)", flush=True)


if __name__ == "__main__":
    main()

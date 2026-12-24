"""
R21 Stage 3: Resumable R12 CA2 Both-Sides Rice Replacement & Menu Recomputation.

Replaces Rice path objective on BOTH Strategy A (CAND_BIN={0,1}) and Strategy B (CAND_EXP={0,1}U[140..460])
with R12 CA2 (`selector_mode="ca2_partk_cd"`, `separate_warmup=True`, `dp_c=6.0`, `dp_j=15.0`).
Checkpoints atomically after EVERY record under `real/r21/results/ca2_checkpoints/` so execution can be
paused and resumed without recomputing finished records.
When all valid records finish, merges `results/r21_ca2_per_block.csv`, real-writes `mit41_T4096_f1_s1_ca2_strategy_{a,b}.r18c`,
and performs 100% read-back bit-exact verification from disk. No timing benchmarks.

Usage (from repo root <repo_root>):
  python real/r21/scripts/stage3_ca2_resumable.py
  python real/r21/scripts/stage3_ca2_resumable.py --max-records 5
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R21_DIR = SCRIPT_DIR.parent
REAL_DIR = R21_DIR.parent
DATA_DIR = R21_DIR / "data"
FILES_DIR = R21_DIR / "files"
RESULTS_DIR = R21_DIR / "results"
CKPT_DIR = RESULTS_DIR / "ca2_checkpoints"
LOGS_DIR = R21_DIR / "logs"

for d in (FILES_DIR, RESULTS_DIR, CKPT_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REAL_DIR / "r18" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r17" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r15" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r12" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "scripts"))

import r15_codecs as r15
import r17_container as r17c
import r18_container as r18c
import rice_codec as rc
import task3_eval_mitbih as r02
from stage2_primary_and_huffman import (
    BLOCK_T,
    DP_C,
    DP_J,
    EXCLUDED_ALL,
    LAG_MAX,
    LAG_MIN,
    N_CHANNELS,
    SAMPLE_RATE,
    SEG_LEN,
    assert_bit_exact,
    pack_blob_list,
    select_best_menu,
    write_and_verify_r18_file,
)


def unpack_blob(buf: np.ndarray, off: np.ndarray, i: int) -> bytes:
    return buf[int(off[i]) : int(off[i + 1])].tobytes()


def load_verified_checkpoint(rec: str, expected_indices: list):
    meta_p = CKPT_DIR / f"rec_{rec}.json"
    blob_p = CKPT_DIR / f"rec_{rec}_blobs.npz"
    if not (meta_p.exists() and blob_p.exists()):
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("record") != rec or meta.get("block_global_indices") != expected_indices:
            return None
        bsha = hashlib.sha256(blob_p.read_bytes()).hexdigest()
        if meta.get("blobs_npz_sha256") != bsha:
            return None
        npz = np.load(blob_p, allow_pickle=False)
        a_blobs = [unpack_blob(npz["a_buf"], npz["a_off"], k) for k in range(len(expected_indices))]
        b_blobs = [unpack_blob(npz["b_buf"], npz["b_off"], k) for k in range(len(expected_indices))]
        return meta["rows"], a_blobs, b_blobs
    except Exception:
        return None


def save_checkpoint_atomic(rec: str, expected_indices: list, rows: list, a_blobs: list, b_blobs: list):
    meta_p = CKPT_DIR / f"rec_{rec}.json"
    blob_p = CKPT_DIR / f"rec_{rec}_blobs.npz"
    tmp_blob = CKPT_DIR / f"rec_{rec}_blobs.tmp.npz"
    tmp_meta = CKPT_DIR / f"rec_{rec}.tmp.json"

    a_buf, a_off = pack_blob_list(a_blobs)
    b_buf, b_off = pack_blob_list(b_blobs)
    np.savez(tmp_blob, a_buf=a_buf, a_off=a_off, b_buf=b_buf, b_off=b_off)
    os.replace(tmp_blob, blob_p)
    bsha = hashlib.sha256(blob_p.read_bytes()).hexdigest()

    meta = {
        "record": rec,
        "block_global_indices": expected_indices,
        "n_blocks": len(expected_indices),
        "blobs_npz_sha256": bsha,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": rows,
    }
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_meta, meta_p)


def main():
    parser = argparse.ArgumentParser(description="R21 Stage 3 Resumable R12 CA2 Runner")
    parser.add_argument("--no-resume", action="store_true", help="Recompute all records ignoring checkpoints")
    parser.add_argument("--max-records", type=int, default=0, help="Stop cleanly after computing at most N new records (0=all)")
    args = parser.parse_args()

    t0_all = time.perf_counter()
    log_lines = []

    def log(msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== R21 Stage 3: Resumable R12 CA2 Both-Sides Rice Replacement ===")

    npz = np.load(DATA_DIR / "blocks_int16.npz", allow_pickle=False)
    X = np.ascontiguousarray(npz["X"], dtype=np.int16)
    records = [str(r) for r in npz["record"]]
    rec_blk_idxs = [int(i) for i in npz["record_block_idx"]]
    n_blocks = int(X.shape[0])

    s2_cache = np.load(RESULTS_DIR / "stage2_non_rice_compact_blobs.npz", allow_pickle=False)
    fl_buf, fl_off = s2_cache["flac_sel_buf"], s2_cache["flac_sel_off"]
    hb_buf, hb_off = s2_cache["huff_bin_buf"], s2_cache["huff_bin_off"]
    he_buf, he_off = s2_cache["huff_exp_buf"], s2_cache["huff_exp_off"]
    assert len(fl_off) - 1 == n_blocks

    # Group block indices by record in original order
    rec_order = []
    rec_to_idxs = {}
    for idx, rec in enumerate(records):
        if rec not in rec_to_idxs:
            rec_order.append(rec)
            rec_to_idxs[rec] = []
        rec_to_idxs[rec].append(idx)
    assert len(set(rec_order) & EXCLUDED_ALL) == 0

    common_flac_hdr = r17c.build_common_flac_header(BLOCK_T, BLOCK_T, SAMPLE_RATE, N_CHANNELS, 16, BLOCK_T)
    sli2_cfg = r18c.build_sli2_file_config(channels=N_CHANNELS, sub_T=BLOCK_T, seg_len=SEG_LEN)

    # Warm up CA2 Numba kernels on block 0
    _ = rc._rice_segment_costs_local(X[0], np.array([0, 1], dtype=np.int32), SEG_LEN, 256, True)
    _ = rc._rice_segment_costs_given_k(X[0], np.array([0, 1], dtype=np.int32), SEG_LEN, np.zeros((2, 16), dtype=np.uint8), 256, True)

    all_rows_by_idx = {}
    all_a_blobs = [None] * n_blocks
    all_b_blobs = [None] * n_blocks

    newly_computed = 0
    resumed_count = 0
    decode_assertions = 0

    for r_i, rec in enumerate(rec_order):
        idxs = rec_to_idxs[rec]
        if not args.no_resume:
            ckpt = load_verified_checkpoint(rec, idxs)
            if ckpt is not None:
                c_rows, c_a, c_b = ckpt
                for row, ab, bb in zip(c_rows, c_a, c_b):
                    gidx = int(row["block_global_idx"])
                    all_rows_by_idx[gidx] = row
                    all_a_blobs[gidx] = ab
                    all_b_blobs[gidx] = bb
                resumed_count += 1
                continue

        if args.max_records > 0 and newly_computed >= args.max_records:
            log(f"[PAUSE] Reached --max-records={args.max_records}; stopping cleanly with checkpoints saved.")
            break

        t_r0 = time.perf_counter()
        rec_rows = []
        rec_a_blobs = []
        rec_b_blobs = []

        for gidx in idxs:
            x = X[gidx]
            rbi = rec_blk_idxs[gidx]
            flac_sel_f1 = unpack_blob(fl_buf, fl_off, gidx)
            cblob_huff_bin = unpack_blob(hb_buf, hb_off, gidx)
            cblob_huff_exp = unpack_blob(he_buf, he_off, gidx)

            d1 = r02._encode_delta1_i16(x)
            d2 = r02._encode_delta2_i16(x)
            rice_d1 = r15._pack_sli2_rice_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
            rice_d2 = r15._pack_sli2_rice_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")
            pre_d1_pair = (rice_d1, {"total_bytes": len(rice_d1)})
            pre_d2_pair = (rice_d2, {"total_bytes": len(rice_d2)})

            ca2_bin_out = rc.encode_shared_rice_with_fb(
                x,
                seg_len=SEG_LEN,
                lag_min=0,
                lag_max=1,
                selector_mode="ca2_partk_cd",
                separate_warmup=True,
                precomputed_d1=pre_d1_pair,
                precomputed_d2=pre_d2_pair,
            )
            ca2_exp_out = rc.encode_shared_rice_with_fb(
                x,
                seg_len=SEG_LEN,
                lag_min=LAG_MIN,
                lag_max=LAG_MAX,
                selector_mode="ca2_partk_cd",
                separate_warmup=True,
                precomputed_d1=pre_d1_pair,
                precomputed_d2=pre_d2_pair,
            )

            rice_bin_ca2_pre = ca2_bin_out["blob_prim"]
            rice_bin_ca2_post = ca2_bin_out["blob_final"]
            rice_exp_ca2_pre = ca2_exp_out["blob_prim"]
            rice_exp_ca2_post = ca2_exp_out["blob_final"]

            for lbl, bl in (
                ("rice_bin_ca2_pre", rice_bin_ca2_pre),
                ("rice_bin_ca2_post", rice_bin_ca2_post),
                ("rice_exp_ca2_pre", rice_exp_ca2_pre),
                ("rice_exp_ca2_post", rice_exp_ca2_post),
            ):
                assert_bit_exact(rc.decode_int_block_r12(bl), x, f"blk{gidx}:{rec}[{rbi}]:{lbl}")
                decode_assertions += 1

            sel_cb, inner_cb, _ = r18c.pack_compact_non_flac_candidate(
                rice_bin_ca2_post, "rice_bin_32", expected_C=N_CHANNELS, expected_T=BLOCK_T, expected_seg_len=SEG_LEN
            )
            cblob_rice_bin_ca2 = bytes([sel_cb]) + inner_cb
            assert len(cblob_rice_bin_ca2) == 1 + len(rice_bin_ca2_post) - 17
            _m, rec_orig_b = r18c.reconstruct_original_non_flac_blob(cblob_rice_bin_ca2, sli2_cfg)
            assert rec_orig_b == rice_bin_ca2_post

            sel_ce, inner_ce, _ = r18c.pack_compact_non_flac_candidate(
                rice_exp_ca2_post, "rice_exp_32", expected_C=N_CHANNELS, expected_T=BLOCK_T, expected_seg_len=SEG_LEN
            )
            cblob_rice_exp_ca2 = bytes([sel_ce]) + inner_ce
            assert len(cblob_rice_exp_ca2) == 1 + len(rice_exp_ca2_post) - 17
            _m, rec_orig_e = r18c.reconstruct_original_non_flac_blob(cblob_rice_exp_ca2, sli2_cfg)
            assert rec_orig_e == rice_exp_ca2_post

            assert_bit_exact(
                r18c.decode_r18_subblock(cblob_rice_bin_ca2, r18c.FLAC_MODE_SHARED_42B, common_flac_hdr, sli2_cfg),
                x,
                f"blk{gidx}:{rec}[{rbi}]:compact:rice_bin_ca2",
            )
            assert_bit_exact(
                r18c.decode_r18_subblock(cblob_rice_exp_ca2, r18c.FLAC_MODE_SHARED_42B, common_flac_hdr, sli2_cfg),
                x,
                f"blk{gidx}:{rec}[{rbi}]:compact:rice_exp_ca2",
            )
            decode_assertions += 2

            ca2_a_win, ca2_a_blob = select_best_menu([
                ("flac_l8", flac_sel_f1),
                ("rice_bin_32_ca2", cblob_rice_bin_ca2),
                ("huff_bin_32", cblob_huff_bin),
            ])
            ca2_b_win, ca2_b_blob = select_best_menu([
                (ca2_a_win, ca2_a_blob),
                ("rice_exp_32_ca2", cblob_rice_exp_ca2),
                ("huff_exp_32", cblob_huff_exp),
            ])

            long_lags_ca2 = ca2_exp_out["sh_path"][ca2_exp_out["sh_path"] > 1]
            n_long_ca2 = int(len(long_lags_ca2))
            top_lag_ca2 = int(Counter(long_lags_ca2.tolist()).most_common(1)[0][0]) if n_long_ca2 > 0 else -1

            row = {
                "block_global_idx": gidx,
                "record": rec,
                "record_block_idx": rbi,
                "rice_bin_32_ca2_pre_bytes": len(rice_bin_ca2_pre),
                "rice_bin_32_ca2_post_bytes": len(rice_bin_ca2_post),
                "rice_exp_32_ca2_pre_bytes": len(rice_exp_ca2_pre),
                "rice_exp_32_ca2_post_bytes": len(rice_exp_ca2_post),
                "f1_s1_ca2_a_bytes": len(ca2_a_blob),
                "f1_s1_ca2_b_bytes": len(ca2_b_blob),
                "f1_s1_ca2_gain_bytes": len(ca2_a_blob) - len(ca2_b_blob),
                "f1_s1_ca2_a_winner": ca2_a_win,
                "f1_s1_ca2_b_winner": ca2_b_win,
                "fb_rice_bin_ca2": int(rice_bin_ca2_post[0] - 0xE0),
                "fb_rice_exp_ca2": int(rice_exp_ca2_post[0] - 0xE0),
                "n_seg_long_ca2": n_long_ca2,
                "top_long_lag_ca2": top_lag_ca2,
                "same_path_bin_exp_ca2": int(np.array_equal(ca2_bin_out["sh_path"], ca2_exp_out["sh_path"])),
            }
            rec_rows.append(row)
            rec_a_blobs.append(ca2_a_blob)
            rec_b_blobs.append(ca2_b_blob)

            all_rows_by_idx[gidx] = row
            all_a_blobs[gidx] = ca2_a_blob
            all_b_blobs[gidx] = ca2_b_blob

        save_checkpoint_atomic(rec, idxs, rec_rows, rec_a_blobs, rec_b_blobs)
        newly_computed += 1
        rec_gain = sum(r["f1_s1_ca2_gain_bytes"] for r in rec_rows)
        rec_a = sum(r["f1_s1_ca2_a_bytes"] for r in rec_rows)
        log(
            f"  [CA2 {r_i+1:2d}/{len(rec_order)}] rec={rec} ({len(idxs)} blks) done in {time.perf_counter()-t_r0:.1f}s | "
            f"A={rec_a:,} B, gain={rec_gain:,} B ({100.0*rec_gain/rec_a:.4f}%) | ckpt saved"
        )

    done_blocks = len(all_rows_by_idx)
    log(
        f"[PROGRESS] CA2 checkpoints complete: {done_blocks}/{n_blocks} blocks "
        f"(resumed={resumed_count} recs, computed={newly_computed} recs, decode_assertions={decode_assertions})"
    )

    if done_blocks == n_blocks:
        ordered_rows = [all_rows_by_idx[i] for i in range(n_blocks)]
        ca2_csv = RESULTS_DIR / "r21_ca2_per_block.csv"
        with ca2_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ordered_rows[0].keys()))
            w.writeheader()
            w.writerows(ordered_rows)
        log(f"[CSV] Wrote {ca2_csv} ({len(ordered_rows)} rows)")

        prefix = f"mit{len(rec_order)}_T4096"
        ca2_manifest = [
            write_and_verify_r18_file(
                FILES_DIR / f"{prefix}_f1_s1_ca2_strategy_a.r18c",
                "strategy_a",
                r18c.FLAC_MODE_SHARED_42B,
                n_blocks,
                common_flac_hdr,
                sli2_cfg,
                all_a_blobs,
                X,
            ),
            write_and_verify_r18_file(
                FILES_DIR / f"{prefix}_f1_s1_ca2_strategy_b.r18c",
                "strategy_b",
                r18c.FLAC_MODE_SHARED_42B,
                n_blocks,
                common_flac_hdr,
                sli2_cfg,
                all_b_blobs,
                X,
            ),
        ]
        manifest_csv = RESULTS_DIR / "r21_ca2_files_manifest.csv"
        with manifest_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ca2_manifest[0].keys()))
            w.writeheader()
            w.writerows(ca2_manifest)
        fa = ca2_manifest[0]["file_bytes"]
        fb = ca2_manifest[1]["file_bytes"]
        log(f"[CA2 F1_S1 FULL FILE] A={fa:,} B, B={fb:,} B, Gain={fa-fb:,} B ({100.0*(fa-fb)/fa:.4f}%) | read-back verified 100%")
    else:
        log("[INCOMPLETE] Re-run stage3_ca2_resumable.py to resume remaining records.")

    log(f"[DONE] Stage 3 run finished in {time.perf_counter()-t0_all:.1f}s")
    log_path = LOGS_DIR / "stage3_ca2_resumable.log"
    with log_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()

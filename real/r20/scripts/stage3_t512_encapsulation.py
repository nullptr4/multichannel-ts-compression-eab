"""
R20 Stage 3: T=512 (32-row decision) 4-Cell Encapsulation Sensitivity (F0_S0, F0_S1, F1_S0, F1_S1) vs T=4096.

Strictly writes ONLY inside real/r20/ (resolved via relative paths).
Genuinely encodes and 100% bit-exact decodes all 5 R15 candidates on every 512-row subblock
(8 non-overlapping subblocks per 4096-row parent block), real-writes & disk-read-back verifies
the symmetric F1_S1 .r18c files and R17SHF01 standalone shared-header FLAC file, and emits
the full per-subblock table for exact 2x2 encapsulation accounting across all 4 cells.

Usage (from repo root <repo_root>):
  python real/r20/scripts/stage3_t512_encapsulation.py
"""

import csv
import hashlib
import io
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
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
R20_DIR = SCRIPT_DIR.parent
REAL_DIR = R20_DIR.parent
DATA_DIR = R20_DIR / "data"
FILES_DIR = R20_DIR / "files"
RESULTS_DIR = R20_DIR / "results"

for d in (FILES_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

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
from slc_codecs import _viterbi_lag_path

PARENT_T = 4096
SUB_T = 512
SUBS_PER_PARENT = PARENT_T // SUB_T  # 8
N_CHANNELS = 2
SAMPLE_RATE = 100
SEG_LEN = 32
K_SEGS = SUB_T // SEG_LEN  # 16
DP_C = 6.0
DP_J = 15.0
LAG_MIN = 38
LAG_MAX = 129
CAND_BIN = np.array([0, 1], dtype=np.int32)
CAND_EXP = np.concatenate([CAND_BIN, np.arange(LAG_MIN, LAG_MAX + 1, dtype=np.int32)])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            c = f.read(1 << 20)
            if not c:
                break
            h.update(c)
    return h.hexdigest()


def assert_bit_exact(y: np.ndarray, x: np.ndarray, label: str):
    if y.shape != x.shape or y.dtype != x.dtype or y.tobytes() != x.tobytes():
        raise AssertionError(f"Bit-exact decode FAILED for {label}")


def select_best_menu(entries):
    best_name, best_blob = entries[0]
    for name, blob in entries[1:]:
        if len(blob) < len(best_blob):
            best_name, best_blob = name, blob
    return best_name, best_blob


def main():
    t0_all = time.perf_counter()
    print("=== R20 Stage 3: T=512 4-Cell Encapsulation Sensitivity ===", flush=True)

    audit = json.loads((DATA_DIR / "data_audit_quantum011.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS_EXACT_LOSSLESS_QUANTUM_0.11N_INT16"

    npz = np.load(DATA_DIR / "blocks_int16.npz", allow_pickle=False)
    X_parent = np.ascontiguousarray(npz["X"], dtype=np.int16)
    sources = [str(s) for s in npz["source"]]
    subjects = [str(s) for s in npz["subject_id"]]
    subj_block_idxs = [int(i) for i in npz["subject_block_idx"]]
    n_parents = X_parent.shape[0]
    n_subs = n_parents * SUBS_PER_PARENT
    print(f"[DATA] {n_parents} parent blocks -> {n_subs} subblocks of shape ({N_CHANNELS}, {SUB_T})", flush=True)

    # Probe block 0 subblock 0 FLAC header geometry
    probe_x = np.ascontiguousarray(X_parent[0, :, :SUB_T], dtype=np.int16)
    probe_flac = r15.encode_flac_l8_block(probe_x, SAMPLE_RATE)
    probe_info = r17c.parse_standalone_flac_block(probe_flac)
    common_min_bs = probe_info["min_blocksize"]
    common_max_bs = probe_info["max_blocksize"]
    common_flac_hdr = r17c.build_common_flac_header(
        min_blocksize=common_min_bs,
        max_blocksize=common_max_bs,
        sample_rate=SAMPLE_RATE,
        channels=N_CHANNELS,
        bits_per_sample=16,
        total_samples=SUB_T,
    )
    sli2_cfg = r18c.build_sli2_file_config(channels=N_CHANNELS, sub_T=SUB_T, seg_len=SEG_LEN)
    print(f"[FLAC T=512] probe hdr={probe_info['header_bytes']} B, min_bs={common_min_bs}, max_bs={common_max_bs}, single_frame={probe_info['single_frame_exact']}", flush=True)

    # Warm up Numba
    _ = r02._int_segment_costs(probe_x, CAND_BIN, SEG_LEN)
    _ = rc._rice_encode_numba(probe_x, 256, True)

    blobs_f1_s1_a = []
    blobs_f1_s1_b = []
    raw_flac_frames = []
    per_sub_rows = []
    decode_assertions = 0
    flac_hdr_hist = Counter()

    t_loop0 = time.perf_counter()
    for p_idx in range(n_parents):
        src = sources[p_idx]
        subj = subjects[p_idx]
        sb_idx = subj_block_idxs[p_idx]
        for s_idx in range(SUBS_PER_PARENT):
            x = np.ascontiguousarray(X_parent[p_idx, :, s_idx * SUB_T : (s_idx + 1) * SUB_T], dtype=np.int16)
            g_sub = p_idx * SUBS_PER_PARENT + s_idx

            d1 = r02._encode_delta1_i16(x)
            d2 = r02._encode_delta2_i16(x)
            huff_d1 = r15._pack_sli2_huff_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
            huff_d2 = r15._pack_sli2_huff_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")
            rice_d1 = r15._pack_sli2_rice_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
            rice_d2 = r15._pack_sli2_rice_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")

            costs_exp = r02._int_segment_costs(x, CAND_EXP, SEG_LEN)
            costs_exp_sum = costs_exp.sum(axis=1)
            costs_bin_sum = np.ascontiguousarray(costs_exp_sum[:, :2])

            sh_bin = _viterbi_lag_path(costs_bin_sum, CAND_BIN, DP_C, DP_J)
            sh_exp = _viterbi_lag_path(costs_exp_sum, CAND_EXP, DP_C, DP_J)
            side_bin = r02.encode_paths_u16_smart(sh_bin.reshape(1, K_SEGS), joint=False)
            side_exp = r02.encode_paths_u16_smart(sh_exp.reshape(1, K_SEGS), joint=False)

            d_bin = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_bin.reshape(1, K_SEGS), (N_CHANNELS, K_SEGS)).copy(), SEG_LEN)
            d_exp = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_exp.reshape(1, K_SEGS), (N_CHANNELS, K_SEGS)).copy(), SEG_LEN)

            huff_bin_post = r15._select_with_fb(r15._pack_sli2_huff_block(d_bin, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin), huff_d1, huff_d2)
            huff_exp_post = r15._select_with_fb(r15._pack_sli2_huff_block(d_exp, r02.INT_M_SHARED_VAR, SEG_LEN, side_exp), huff_d1, huff_d2)
            rice_bin_post = r15._select_with_fb(r15._pack_sli2_rice_block(d_bin, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin), rice_d1, rice_d2)
            rice_exp_post = r15._select_with_fb(r15._pack_sli2_rice_block(d_exp, r02.INT_M_SHARED_VAR, SEG_LEN, side_exp), rice_d1, rice_d2)

            # FLAC L8
            blob_flac_86 = r15.encode_flac_l8_block(x, SAMPLE_RATE)
            assert_bit_exact(r15.decode_flac_l8_block(blob_flac_86), x, f"sub{g_sub}:flac86")
            decode_assertions += 1

            finfo = r17c.parse_standalone_flac_block(blob_flac_86)
            flac_hdr_hist[finfo["header_bytes"]] += 1
            assert finfo["min_blocksize"] == common_min_bs and finfo["max_blocksize"] == common_max_bs
            assert finfo["sample_rate"] == SAMPLE_RATE and finfo["channels"] == N_CHANNELS
            assert finfo["bits_per_sample"] == 16 and finfo["total_samples"] == SUB_T
            assert finfo["single_frame_exact"] and finfo["crc16_ok"]
            flac_frame = finfo["frame_bytes"]
            raw_flac_frames.append(flac_frame)
            flac_sel_f1 = bytes([r18c.SEL_FLAC_L8]) + flac_frame
            assert_bit_exact(
                r18c.decode_r18_subblock(flac_sel_f1, r18c.FLAC_MODE_SHARED_42B, common_flac_hdr, sli2_cfg),
                x, f"sub{g_sub}:flac_f1",
            )
            decode_assertions += 1

            compact_blobs = {}
            for cname, orig_bl in (
                ("huff_bin_32", huff_bin_post),
                ("rice_bin_32", rice_bin_post),
                ("huff_exp_32", huff_exp_post),
                ("rice_exp_32", rice_exp_post),
            ):
                sel_b, inner_b, _ = r18c.pack_compact_non_flac_candidate(
                    orig_bl, cname, expected_C=N_CHANNELS, expected_T=SUB_T, expected_seg_len=SEG_LEN
                )
                cblob = bytes([sel_b]) + inner_b
                assert len(cblob) == 1 + len(orig_bl) - 17
                _m, rec_orig = r18c.reconstruct_original_non_flac_blob(cblob, sli2_cfg)
                assert rec_orig == orig_bl
                assert_bit_exact(
                    r18c.decode_r18_subblock(cblob, r18c.FLAC_MODE_SHARED_42B, common_flac_hdr, sli2_cfg),
                    x, f"sub{g_sub}:compact:{cname}",
                )
                decode_assertions += 1
                compact_blobs[cname] = cblob

            f1_s1_a_win, f1_s1_a_blob = select_best_menu([
                ("flac_l8", flac_sel_f1),
                ("rice_bin_32", compact_blobs["rice_bin_32"]),
                ("huff_bin_32", compact_blobs["huff_bin_32"]),
            ])
            f1_s1_b_win, f1_s1_b_blob = select_best_menu([
                (f1_s1_a_win, f1_s1_a_blob),
                ("rice_exp_32", compact_blobs["rice_exp_32"]),
                ("huff_exp_32", compact_blobs["huff_exp_32"]),
            ])
            blobs_f1_s1_a.append(f1_s1_a_blob)
            blobs_f1_s1_b.append(f1_s1_b_blob)

            per_sub_rows.append({
                "sub_global_idx": g_sub,
                "parent_idx": p_idx,
                "sub_idx": s_idx,
                "source": src,
                "subject_id": subj,
                "subject_block_idx": sb_idx,
                "huff_bin_32_post_bytes": len(huff_bin_post),
                "rice_bin_32_post_bytes": len(rice_bin_post),
                "huff_exp_32_post_bytes": len(huff_exp_post),
                "rice_exp_32_post_bytes": len(rice_exp_post),
                "flac_86_bytes": len(blob_flac_86),
                "flac_hdr_bytes": int(finfo["header_bytes"]),
                "flac_frame_bytes": len(flac_frame),
                "f1_s1_a_bytes": len(f1_s1_a_blob),
                "f1_s1_b_bytes": len(f1_s1_b_blob),
                "f1_s1_gain_bytes": len(f1_s1_a_blob) - len(f1_s1_b_blob),
                "f1_s1_a_winner": f1_s1_a_win,
                "f1_s1_b_winner": f1_s1_b_win,
                "n_seg_long_r02": int((sh_exp > 1).sum()),
            })

        if (p_idx + 1) % 50 == 0 or (p_idx + 1) == n_parents:
            print(f"  [T=512] {p_idx+1}/{n_parents} parent blocks ({(p_idx+1)*SUBS_PER_PARENT}/{n_subs} subblocks, {time.perf_counter()-t_loop0:.1f}s, {decode_assertions} asserts)", flush=True)

    assert list(flac_hdr_hist.keys()) == [86], f"Unexpected T=512 FLAC headers: {dict(flac_hdr_hist)}"

    sub_csv = RESULTS_DIR / "r20_t512_per_subblock.csv"
    with sub_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_sub_rows[0].keys()))
        w.writeheader()
        w.writerows(per_sub_rows)
    print(f"[CSV] Wrote {sub_csv} ({len(per_sub_rows)} rows)", flush=True)

    # Real-write & read-back verify T=512 F1_S1 .r18c files (A, B) and R17SHF01 standalone FLAC
    manifest = []
    for strat_name, blobs in (("strategy_a", blobs_f1_s1_a), ("strategy_b", blobs_f1_s1_b)):
        path = FILES_DIR / f"gait_all_T512_f1_s1_{strat_name}.r18c"
        info = r18c.write_r18_container_file(
            path=path,
            strategy_name=strat_name,
            flac_mode=r18c.FLAC_MODE_SHARED_42B,
            channels=N_CHANNELS,
            sample_rate=SAMPLE_RATE,
            parent_T=PARENT_T,
            sub_T=SUB_T,
            n_parent_blocks=n_parents,
            common_flac_hdr=common_flac_hdr,
            sli2_cfg=sli2_cfg,
            blobs=blobs,
            sli2_mode=r18c.SLI2_MODE_COMPACT_2B,
        )
        meta, disk_flac_hdr, disk_sli2_cfg, disk_offsets = r18c.read_r18_container_header_and_dir(path)
        assert meta["n_subblocks"] == n_subs and meta["total_file_bytes"] == path.stat().st_size
        with path.open("rb") as f:
            for g_sub in range(n_subs):
                p_idx, s_idx = divmod(g_sub, SUBS_PER_PARENT)
                f.seek(int(disk_offsets[g_sub]))
                blob = f.read(int(disk_offsets[g_sub + 1] - disk_offsets[g_sub]))
                y = r18c.decode_r18_subblock(blob, r18c.FLAC_MODE_SHARED_42B, disk_flac_hdr, disk_sli2_cfg)
                target = X_parent[p_idx, :, s_idx * SUB_T : (s_idx + 1) * SUB_T]
                assert_bit_exact(y, target, f"{path.name}[{g_sub}]")
        manifest.append({
            "filename": path.name,
            "rel_path": f"real/r20/files/{path.name}",
            "format": "R18SYM01",
            "strategy": strat_name,
            "flac_mode": 1,
            "sli2_mode": 1,
            "sub_T": SUB_T,
            "n_subblocks": n_subs,
            "file_bytes": int(path.stat().st_size),
            "payload_bytes": int(info["payload_bytes"]),
            "overhead_bytes": int(path.stat().st_size - info["payload_bytes"]),
            "decoded_subblocks_verified": n_subs,
            "sha256": sha256_file(path),
        })

    # R17SHF01 standalone shared-header FLAC for T=512
    flac_path = FILES_DIR / "gait_all_T512_f1_flac_l8.r17c"
    finfo_w = r17c.write_r17_container_file(
        path=flac_path,
        strategy_name="flac_l8",
        channels=N_CHANNELS,
        sample_rate=SAMPLE_RATE,
        parent_T=PARENT_T,
        sub_T=SUB_T,
        n_parent_blocks=n_parents,
        common_flac_hdr=common_flac_hdr,
        blobs=raw_flac_frames,
        flac_flags=0,
    )
    meta, disk_flac_hdr, disk_offsets = r17c.read_r17_container_header_and_dir(flac_path)
    assert meta["n_subblocks"] == n_subs and meta["total_file_bytes"] == flac_path.stat().st_size
    with flac_path.open("rb") as f:
        for g_sub in range(n_subs):
            p_idx, s_idx = divmod(g_sub, SUBS_PER_PARENT)
            f.seek(int(disk_offsets[g_sub]))
            frame = f.read(int(disk_offsets[g_sub + 1] - disk_offsets[g_sub]))
            y_tc, _ = sf.read(io.BytesIO(disk_flac_hdr + frame), dtype="int16", always_2d=True)
            y = np.ascontiguousarray(y_tc.T, dtype=np.int16)
            target = X_parent[p_idx, :, s_idx * SUB_T : (s_idx + 1) * SUB_T]
            assert_bit_exact(y, target, f"{flac_path.name}[{g_sub}]")
    manifest.append({
        "filename": flac_path.name,
        "rel_path": f"real/r20/files/{flac_path.name}",
        "format": "R17SHF01",
        "strategy": "flac_l8_standalone_0b_tag",
        "flac_mode": 1,
        "sli2_mode": 0,
        "sub_T": SUB_T,
        "n_subblocks": n_subs,
        "file_bytes": int(flac_path.stat().st_size),
        "payload_bytes": int(finfo_w["payload_bytes"]),
        "overhead_bytes": int(flac_path.stat().st_size - finfo_w["payload_bytes"]),
        "decoded_subblocks_verified": n_subs,
        "sha256": sha256_file(flac_path),
    })

    m_csv = RESULTS_DIR / "r20_t512_files_manifest.csv"
    with m_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)
    fa = manifest[0]["file_bytes"]
    fb = manifest[1]["file_bytes"]
    print(f"[T=512 F1_S1 REAL FILE] A={fa:,} B, B={fb:,} B, Gain={fa-fb:,} B ({100*(fa-fb)/fa:.4f}%)", flush=True)
    print(f"Total Stage 3 elapsed: {time.perf_counter()-t0_all:.1f}s, decode_assertions={decode_assertions}", flush=True)


if __name__ == "__main__":
    main()

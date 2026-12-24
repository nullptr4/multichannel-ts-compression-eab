"""
R20 Stage 2: T=4096 Primary R18 F1_S1 Benchmark & Secondary Comparisons (Huffman Granularity/Fallback/Controls, R12 CA2 Rice, Zstd-3).

Strictly writes ONLY inside real/r20/ (resolved via relative paths).
Read-only reuse of R02, R12, R15, R17, R18 modules (zero modifications to prior rounds).
100% bit-exact decoding verification on EVERY encoded candidate stream, EVERY real-written .r18c/.r17c file, and EVERY Zstd-3 stream.

Usage (from repo root <repo_root>):
  python real/r20/scripts/stage2_main_and_secondary_t4096.py
"""

import csv
import hashlib
import io
import json
import os
import struct
import sys
import time
from collections import Counter
from compression import zstd as std_zstd
from pathlib import Path

# Pin single-threaded numerical execution BEFORE importing numpy/numba
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numba
import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
R20_DIR = SCRIPT_DIR.parent
REAL_DIR = R20_DIR.parent
DATA_DIR = R20_DIR / "data"
FILES_DIR = R20_DIR / "files"
RESULTS_DIR = R20_DIR / "results"
LOGS_DIR = R20_DIR / "logs"

for d in (FILES_DIR, RESULTS_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Read-only imports from prior rounds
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

# Frozen R20 parameters (locked in real/r20/START.md)
BLOCK_T = 4096
N_CHANNELS = 2
SAMPLE_RATE = 100
SEG_LEN = 32
K_SEGS = BLOCK_T // SEG_LEN  # 128
DP_C = 6.0
DP_J = 15.0
LAG_MIN = 38
LAG_MAX = 129
CAND_BIN = np.array([0, 1], dtype=np.int32)
CAND_EXP = np.concatenate([CAND_BIN, np.arange(LAG_MIN, LAG_MAX + 1, dtype=np.int32)])  # 94 cands

# Equal-width (W=92) matched-history (cut at t=384, first 12 segments barred from long lags) controls
EQ_HIST_CUT_SEGS = 12  # 12 * 32 = 384 > 347
EQ_WINDOWS = [
    ("gait_38_129", 38, 129),
    ("mid_130_221", 130, 221),
    ("far_256_347", 256, 347),
]
EQ_CANDS = {
    name: np.concatenate([CAND_BIN, np.arange(lo, hi + 1, dtype=np.int32)])
    for name, lo, hi in EQ_WINDOWS
}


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
        raise AssertionError(f"Bit-exact decode FAILED for {label}: got {y.shape}/{y.dtype} vs {x.shape}/{x.dtype}")


def select_best_menu(entries):
    """
    Deterministic shortest selection matching R15/R18 strict `<` order.
    entries: list of (name, blob_bytes)
    Returns (best_name, best_blob)
    """
    best_name, best_blob = entries[0]
    for name, blob in entries[1:]:
        if len(blob) < len(best_blob):
            best_name, best_blob = name, blob
    return best_name, best_blob


def write_and_verify_r18_file(
    path: Path,
    strategy_name: str,
    flac_mode: int,
    n_blocks: int,
    common_flac_hdr: bytes,
    sli2_cfg: bytes,
    blobs: list,
    X_ref: np.ndarray,
) -> dict:
    """Write real .r18c file, read back from disk, and 100% bit-exact decode every block."""
    info = r18c.write_r18_container_file(
        path=path,
        strategy_name=strategy_name,
        flac_mode=flac_mode,
        channels=N_CHANNELS,
        sample_rate=SAMPLE_RATE,
        parent_T=BLOCK_T,
        sub_T=BLOCK_T,
        n_parent_blocks=n_blocks,
        common_flac_hdr=common_flac_hdr,
        sli2_cfg=sli2_cfg,
        blobs=blobs,
        sli2_mode=r18c.SLI2_MODE_COMPACT_2B,
    )
    meta, disk_flac_hdr, disk_sli2_cfg, disk_offsets = r18c.read_r18_container_header_and_dir(path)
    assert meta["n_subblocks"] == n_blocks
    assert meta["total_file_bytes"] == path.stat().st_size
    decoded_ok = 0
    with path.open("rb") as f:
        for i in range(n_blocks):
            lo = int(disk_offsets[i])
            hi = int(disk_offsets[i + 1])
            f.seek(lo)
            blob = f.read(hi - lo)
            y = r18c.decode_r18_subblock(blob, flac_mode, disk_flac_hdr, disk_sli2_cfg)
            assert_bit_exact(y, X_ref[i], f"{path.name}[{i}]")
            decoded_ok += 1
    assert decoded_ok == n_blocks
    return {
        "filename": path.name,
        "rel_path": f"real/r20/files/{path.name}",
        "format": "R18SYM01",
        "strategy": strategy_name,
        "flac_mode": flac_mode,
        "sli2_mode": r18c.SLI2_MODE_COMPACT_2B,
        "sub_T": BLOCK_T,
        "n_blocks": n_blocks,
        "file_bytes": int(path.stat().st_size),
        "payload_bytes": int(info["payload_bytes"]),
        "overhead_bytes": int(path.stat().st_size - info["payload_bytes"]),
        "decoded_blocks_verified": decoded_ok,
        "sha256": sha256_file(path),
    }


def write_and_verify_r17_flac_file(
    path: Path,
    n_blocks: int,
    common_flac_hdr: bytes,
    raw_frames: list,
    X_ref: np.ndarray,
) -> dict:
    """Write real R17SHF01 standalone shared-header FLAC file (0B outer mode tag), read back & decode every block."""
    info = r17c.write_r17_container_file(
        path=path,
        strategy_name="flac_l8",
        channels=N_CHANNELS,
        sample_rate=SAMPLE_RATE,
        parent_T=BLOCK_T,
        sub_T=BLOCK_T,
        n_parent_blocks=n_blocks,
        common_flac_hdr=common_flac_hdr,
        blobs=raw_frames,
        flac_flags=0,
    )
    meta, disk_flac_hdr, disk_offsets = r17c.read_r17_container_header_and_dir(path)
    assert meta["n_subblocks"] == n_blocks
    assert meta["total_file_bytes"] == path.stat().st_size
    decoded_ok = 0
    with path.open("rb") as f:
        for i in range(n_blocks):
            lo = int(disk_offsets[i])
            hi = int(disk_offsets[i + 1])
            f.seek(lo)
            frame = f.read(hi - lo)
            y_tc, _ = sf.read(io.BytesIO(disk_flac_hdr + frame), dtype="int16", always_2d=True)
            y = np.ascontiguousarray(y_tc.T, dtype=np.int16)
            assert_bit_exact(y, X_ref[i], f"{path.name}[{i}]")
            decoded_ok += 1
    return {
        "filename": path.name,
        "rel_path": f"real/r20/files/{path.name}",
        "format": "R17SHF01",
        "strategy": "flac_l8_standalone_0b_tag",
        "flac_mode": 1,
        "sli2_mode": 0,
        "sub_T": BLOCK_T,
        "n_blocks": n_blocks,
        "file_bytes": int(path.stat().st_size),
        "payload_bytes": int(info["payload_bytes"]),
        "overhead_bytes": int(path.stat().st_size - info["payload_bytes"]),
        "decoded_blocks_verified": decoded_ok,
        "sha256": sha256_file(path),
    }


def main():
    t0_all = time.perf_counter()
    print("=== R20 Stage 2: T=4096 Primary R18 F1_S1 & Secondary Comparisons ===", flush=True)
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, Numba {numba.__version__}, SoundFile {sf.__version__}", flush=True)

    audit_path = DATA_DIR / "data_audit_quantum011.json"
    assert audit_path.exists(), "Run stage1c_build_quantum011_blocks.py first!"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["status"] == "PASS_EXACT_LOSSLESS_QUANTUM_0.11N_INT16", f"Gate did not pass: {audit['status']}"

    npz = np.load(DATA_DIR / "blocks_int16.npz", allow_pickle=False)
    X = np.ascontiguousarray(npz["X"], dtype=np.int16)
    sources = [str(s) for s in npz["source"]]
    subjects = [str(s) for s in npz["subject_id"]]
    subj_block_idxs = [int(i) for i in npz["subject_block_idx"]]
    n_blocks = X.shape[0]
    assert X.shape == (n_blocks, N_CHANNELS, BLOCK_T)
    print(f"[DATA] Loaded {n_blocks} blocks of shape ({N_CHANNELS}, {BLOCK_T}) int16, {len(set(subjects))} active subjects", flush=True)

    # Warm up Numba JIT on block 0
    _ = r02._int_segment_costs(X[0], CAND_BIN, SEG_LEN)
    _ = rc._rice_segment_costs_local(X[0], CAND_BIN, SEG_LEN, 256, True)
    _ = rc._rice_encode_numba(X[0], 256, True)

    common_flac_hdr = r17c.build_common_flac_header(
        min_blocksize=BLOCK_T,
        max_blocksize=BLOCK_T,
        sample_rate=SAMPLE_RATE,
        channels=N_CHANNELS,
        bits_per_sample=16,
        total_samples=BLOCK_T,
    )
    sli2_cfg = r18c.build_sli2_file_config(channels=N_CHANNELS, sub_T=BLOCK_T, seg_len=SEG_LEN)

    # Containers for real-written .r18c / .r17c files (all blocks + per-source)
    blobs_f1_s1_a = []
    blobs_f1_s1_b = []
    blobs_f1_s1_ca2_a = []
    blobs_f1_s1_ca2_b = []
    blobs_f1_s1_flac_sel = []
    raw_flac_frames = []

    per_block_rows = []
    decode_assertions = 0
    flac_header_lens = Counter()

    t_loop0 = time.perf_counter()
    for idx in range(n_blocks):
        x = X[idx]
        src = sources[idx]
        subj = subjects[idx]
        sb_idx = subj_block_idxs[idx]

        # ------------------------------------------------------------------
        # 1. Shared d1 / d2 residuals & fallback blobs (Huffman + Rice-256)
        # ------------------------------------------------------------------
        d1 = r02._encode_delta1_i16(x)
        d2 = r02._encode_delta2_i16(x)

        huff_d1 = r15._pack_sli2_huff_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
        huff_d2 = r15._pack_sli2_huff_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")
        rice_d1 = r15._pack_sli2_rice_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
        rice_d2 = r15._pack_sli2_rice_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")

        # ------------------------------------------------------------------
        # 2. Primary R15/R18 width-proxy paths at SEG_LEN=32
        # ------------------------------------------------------------------
        costs_exp_32 = r02._int_segment_costs(x, CAND_EXP, SEG_LEN)
        costs_exp_32_sum = costs_exp_32.sum(axis=1)
        costs_bin_32_sum = np.ascontiguousarray(costs_exp_32_sum[:, :2])

        sh_bin_32 = _viterbi_lag_path(costs_bin_32_sum, CAND_BIN, DP_C, DP_J)
        sh_exp_32 = _viterbi_lag_path(costs_exp_32_sum, CAND_EXP, DP_C, DP_J)
        assert ((sh_bin_32 >= 0) & (sh_bin_32 <= 1)).all()
        assert ((sh_exp_32 <= 1) | ((sh_exp_32 >= LAG_MIN) & (sh_exp_32 <= LAG_MAX))).all()

        side_bin_32 = r02.encode_paths_u16_smart(sh_bin_32.reshape(1, K_SEGS), joint=False)
        side_exp_32 = r02.encode_paths_u16_smart(sh_exp_32.reshape(1, K_SEGS), joint=False)

        d_bin_32 = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_bin_32.reshape(1, K_SEGS), (N_CHANNELS, K_SEGS)).copy(), SEG_LEN)
        d_exp_32 = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_exp_32.reshape(1, K_SEGS), (N_CHANNELS, K_SEGS)).copy(), SEG_LEN)

        # Primary 4 non-FLAC candidates (pre_fb and post_fb)
        huff_bin_32_pre = r15._pack_sli2_huff_block(d_bin_32, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin_32)
        huff_exp_32_pre = r15._pack_sli2_huff_block(d_exp_32, r02.INT_M_SHARED_VAR, SEG_LEN, side_exp_32)
        huff_bin_32_post = r15._select_with_fb(huff_bin_32_pre, huff_d1, huff_d2)
        huff_exp_32_post = r15._select_with_fb(huff_exp_32_pre, huff_d1, huff_d2)

        rice_bin_32_pre = r15._pack_sli2_rice_block(d_bin_32, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin_32)
        rice_exp_32_pre = r15._pack_sli2_rice_block(d_exp_32, r02.INT_M_SHARED_VAR, SEG_LEN, side_exp_32)
        rice_bin_32_post = r15._select_with_fb(rice_bin_32_pre, rice_d1, rice_d2)
        rice_exp_32_post = r15._select_with_fb(rice_exp_32_pre, rice_d1, rice_d2)

        # Bit-exact decode all pre & post streams
        for lbl, bl in (
            ("huff_bin_32_pre", huff_bin_32_pre),
            ("huff_exp_32_pre", huff_exp_32_pre),
            ("huff_bin_32_post", huff_bin_32_post),
            ("huff_exp_32_post", huff_exp_32_post),
            ("rice_bin_32_pre", rice_bin_32_pre),
            ("rice_exp_32_pre", rice_exp_32_pre),
            ("rice_bin_32_post", rice_bin_32_post),
            ("rice_exp_32_post", rice_exp_32_post),
        ):
            assert_bit_exact(rc.decode_int_block_r12(bl), x, f"blk{idx}:{lbl}")
            decode_assertions += 1

        # ------------------------------------------------------------------
        # 3. FLAC L8 standalone (86B header) & raw frame (42B shared header)
        # ------------------------------------------------------------------
        blob_flac_86 = r15.encode_flac_l8_block(x, SAMPLE_RATE)
        assert_bit_exact(r15.decode_flac_l8_block(blob_flac_86), x, f"blk{idx}:flac_86")
        decode_assertions += 1

        finfo = r17c.parse_standalone_flac_block(blob_flac_86)
        flac_header_lens[finfo["header_bytes"]] += 1
        assert finfo["min_blocksize"] == BLOCK_T and finfo["max_blocksize"] == BLOCK_T
        assert finfo["sample_rate"] == SAMPLE_RATE and finfo["channels"] == N_CHANNELS
        assert finfo["bits_per_sample"] == 16 and finfo["total_samples"] == BLOCK_T
        assert finfo["single_frame_exact"] and finfo["crc16_ok"]
        flac_frame = finfo["frame_bytes"]
        raw_flac_frames.append(flac_frame)
        flac_sel_f1 = bytes([r18c.SEL_FLAC_L8]) + flac_frame
        blobs_f1_s1_flac_sel.append(flac_sel_f1)
        assert_bit_exact(
            r18c.decode_r18_subblock(flac_sel_f1, r18c.FLAC_MODE_SHARED_42B, common_flac_hdr, sli2_cfg),
            x, f"blk{idx}:flac_f1",
        )
        decode_assertions += 1

        # Compact R18 S1 packing for the 4 primary non-FLAC candidates (-17 B exact)
        compact_blobs = {}
        for cname, orig_bl in (
            ("huff_bin_32", huff_bin_32_post),
            ("rice_bin_32", rice_bin_32_post),
            ("huff_exp_32", huff_exp_32_post),
            ("rice_exp_32", rice_exp_32_post),
        ):
            sel_b, inner_b, _aud = r18c.pack_compact_non_flac_candidate(
                orig_bl, cname, expected_C=N_CHANNELS, expected_T=BLOCK_T, expected_seg_len=SEG_LEN
            )
            cblob = bytes([sel_b]) + inner_b
            assert len(cblob) == 1 + len(orig_bl) - 17
            _m, rec_orig = r18c.reconstruct_original_non_flac_blob(cblob, sli2_cfg)
            assert rec_orig == orig_bl, f"Compact reconstruction mismatch blk{idx}:{cname}"
            assert_bit_exact(
                r18c.decode_r18_subblock(cblob, r18c.FLAC_MODE_SHARED_42B, common_flac_hdr, sli2_cfg),
                x, f"blk{idx}:compact:{cname}",
            )
            decode_assertions += 1
            compact_blobs[cname] = cblob

        # Strategy A & B in R18 F1_S1 (strict `<` tie-breaking matching R15/R18)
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

        # ------------------------------------------------------------------
        # 4. Secondary 1a: Shared Huffman at SEG_LEN=4096 (binary vs expanded, pre/post fb)
        # ------------------------------------------------------------------
        costs_exp_4096 = r02._int_segment_costs(x, CAND_EXP, BLOCK_T)
        costs_exp_4096_sum = costs_exp_4096.sum(axis=1)
        costs_bin_4096_sum = np.ascontiguousarray(costs_exp_4096_sum[:, :2])

        sh_bin_4096 = _viterbi_lag_path(costs_bin_4096_sum, CAND_BIN, DP_C, DP_J)
        sh_exp_4096 = _viterbi_lag_path(costs_exp_4096_sum, CAND_EXP, DP_C, DP_J)
        side_bin_4096 = r02.encode_paths_u16_smart(sh_bin_4096.reshape(1, 1), joint=False)
        side_exp_4096 = r02.encode_paths_u16_smart(sh_exp_4096.reshape(1, 1), joint=False)
        d_bin_4096 = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_bin_4096.reshape(1, 1), (N_CHANNELS, 1)).copy(), BLOCK_T)
        d_exp_4096 = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_exp_4096.reshape(1, 1), (N_CHANNELS, 1)).copy(), BLOCK_T)

        huff_d1_4096 = r15._pack_sli2_huff_block(d1, r02.INT_M_DELTA1, BLOCK_T, b"")
        huff_d2_4096 = r15._pack_sli2_huff_block(d2, r02.INT_M_DELTA2, BLOCK_T, b"")
        huff_bin_4096_pre = r15._pack_sli2_huff_block(d_bin_4096, r02.INT_M_SHARED_VAR, BLOCK_T, side_bin_4096)
        huff_exp_4096_pre = r15._pack_sli2_huff_block(d_exp_4096, r02.INT_M_SHARED_VAR, BLOCK_T, side_exp_4096)
        huff_bin_4096_post = r15._select_with_fb(huff_bin_4096_pre, huff_d1_4096, huff_d2_4096)
        huff_exp_4096_post = r15._select_with_fb(huff_exp_4096_pre, huff_d1_4096, huff_d2_4096)

        for lbl, bl in (
            ("huff_bin_4096_pre", huff_bin_4096_pre),
            ("huff_exp_4096_pre", huff_exp_4096_pre),
            ("huff_bin_4096_post", huff_bin_4096_post),
            ("huff_exp_4096_post", huff_exp_4096_post),
        ):
            assert_bit_exact(rc.decode_int_block_r12(bl), x, f"blk{idx}:{lbl}")
            decode_assertions += 1

        # ------------------------------------------------------------------
        # 5. Secondary 1b: Equal-width (W=92) matched-history (t>=384) shifted-window controls
        # ------------------------------------------------------------------
        eq_res = {}
        for wname, wlo, whi in EQ_WINDOWS:
            wcand = EQ_CANDS[wname]
            if wname == "gait_38_129":
                wcost_sum = costs_exp_32_sum.copy()
            else:
                wcost_sum = r02._int_segment_costs(x, wcand, SEG_LEN).sum(axis=1)
            wcost_sum[:EQ_HIST_CUT_SEGS, 2:] = 10**9
            wpath = _viterbi_lag_path(wcost_sum, wcand, DP_C, DP_J)
            assert (wpath[:EQ_HIST_CUT_SEGS] <= 1).all()
            wside = r02.encode_paths_u16_smart(wpath.reshape(1, K_SEGS), joint=False)
            wd = r02._apply_int_lag_predictor(x, np.broadcast_to(wpath.reshape(1, K_SEGS), (N_CHANNELS, K_SEGS)).copy(), SEG_LEN)
            wpre = r15._pack_sli2_huff_block(wd, r02.INT_M_SHARED_VAR, SEG_LEN, wside)
            wpost = r15._select_with_fb(wpre, huff_d1, huff_d2)
            assert_bit_exact(rc.decode_int_block_r12(wpre), x, f"blk{idx}:eq_{wname}_pre")
            assert_bit_exact(rc.decode_int_block_r12(wpost), x, f"blk{idx}:eq_{wname}_post")
            decode_assertions += 2
            eq_res[wname] = (len(wpre), len(wpost), int((wpath > 1).sum()))

        # ------------------------------------------------------------------
        # 6. Secondary 2: Replace Rice path objective on BOTH sides with R12 CA2
        # ------------------------------------------------------------------
        pre_d1_pair = (rice_d1, {"total_bytes": len(rice_d1)})
        pre_d2_pair = (rice_d2, {"total_bytes": len(rice_d2)})
        ca2_bin_out = rc.encode_shared_rice_with_fb(
            x, seg_len=SEG_LEN, lag_min=0, lag_max=1,
            selector_mode="ca2_partk_cd", separate_warmup=True,
            precomputed_d1=pre_d1_pair, precomputed_d2=pre_d2_pair,
        )
        ca2_exp_out = rc.encode_shared_rice_with_fb(
            x, seg_len=SEG_LEN, lag_min=LAG_MIN, lag_max=LAG_MAX,
            selector_mode="ca2_partk_cd", separate_warmup=True,
            precomputed_d1=pre_d1_pair, precomputed_d2=pre_d2_pair,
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
            assert_bit_exact(rc.decode_int_block_r12(bl), x, f"blk{idx}:{lbl}")
            decode_assertions += 1

        sel_cb, inner_cb, _ = r18c.pack_compact_non_flac_candidate(
            rice_bin_ca2_post, "rice_bin_32", expected_C=N_CHANNELS, expected_T=BLOCK_T, expected_seg_len=SEG_LEN
        )
        cblob_rice_bin_ca2 = bytes([sel_cb]) + inner_cb
        sel_ce, inner_ce, _ = r18c.pack_compact_non_flac_candidate(
            rice_exp_ca2_post, "rice_exp_32", expected_C=N_CHANNELS, expected_T=BLOCK_T, expected_seg_len=SEG_LEN
        )
        cblob_rice_exp_ca2 = bytes([sel_ce]) + inner_ce
        assert_bit_exact(
            r18c.decode_r18_subblock(cblob_rice_bin_ca2, r18c.FLAC_MODE_SHARED_42B, common_flac_hdr, sli2_cfg),
            x, f"blk{idx}:compact:rice_bin_ca2",
        )
        assert_bit_exact(
            r18c.decode_r18_subblock(cblob_rice_exp_ca2, r18c.FLAC_MODE_SHARED_42B, common_flac_hdr, sli2_cfg),
            x, f"blk{idx}:compact:rice_exp_ca2",
        )
        decode_assertions += 2

        ca2_a_win, ca2_a_blob = select_best_menu([
            ("flac_l8", flac_sel_f1),
            ("rice_bin_32_ca2", cblob_rice_bin_ca2),
            ("huff_bin_32", compact_blobs["huff_bin_32"]),
        ])
        ca2_b_win, ca2_b_blob = select_best_menu([
            (ca2_a_win, ca2_a_blob),
            ("rice_exp_32_ca2", cblob_rice_exp_ca2),
            ("huff_exp_32", compact_blobs["huff_exp_32"]),
        ])
        blobs_f1_s1_ca2_a.append(ca2_a_blob)
        blobs_f1_s1_ca2_b.append(ca2_b_blob)

        # ------------------------------------------------------------------
        # 7. Secondary 3: Raw & Delta-1 Zstd-3 ((C,T) primary & (T,C) sensitivity)
        # ------------------------------------------------------------------
        raw_z3_ct = std_zstd.compress(np.ascontiguousarray(x, dtype="<i2").tobytes(), level=3)
        y_rz_ct = np.frombuffer(std_zstd.decompress(raw_z3_ct), dtype="<i2").reshape(N_CHANNELS, BLOCK_T).copy()
        assert_bit_exact(y_rz_ct, x, f"blk{idx}:raw_zstd3_ct")

        d1_z3_ct = std_zstd.compress(np.ascontiguousarray(d1, dtype="<i2").tobytes(), level=3)
        y_dz_ct = r02._decode_delta1_i16(np.frombuffer(std_zstd.decompress(d1_z3_ct), dtype="<i2").reshape(N_CHANNELS, BLOCK_T).copy())
        assert_bit_exact(y_dz_ct, x, f"blk{idx}:d1_zstd3_ct")

        raw_z3_tc = std_zstd.compress(np.ascontiguousarray(x.T, dtype="<i2").tobytes(), level=3)
        y_rz_tc = np.ascontiguousarray(np.frombuffer(std_zstd.decompress(raw_z3_tc), dtype="<i2").reshape(BLOCK_T, N_CHANNELS).T)
        assert_bit_exact(y_rz_tc, x, f"blk{idx}:raw_zstd3_tc")

        d1_z3_tc = std_zstd.compress(np.ascontiguousarray(d1.T, dtype="<i2").tobytes(), level=3)
        y_dz_tc = r02._decode_delta1_i16(np.ascontiguousarray(np.frombuffer(std_zstd.decompress(d1_z3_tc), dtype="<i2").reshape(BLOCK_T, N_CHANNELS).T))
        assert_bit_exact(y_dz_tc, x, f"blk{idx}:d1_zstd3_tc")
        decode_assertions += 4

        # Path stats
        long_lags = sh_exp_32[sh_exp_32 > 1]
        n_long_exp = int(len(long_lags))
        top_lag = int(Counter(long_lags.tolist()).most_common(1)[0][0]) if n_long_exp > 0 else -1
        long_lags_ca2 = ca2_exp_out["sh_path"][ca2_exp_out["sh_path"] > 1]
        n_long_ca2 = int(len(long_lags_ca2))

        per_block_rows.append({
            "block_global_idx": idx,
            "source": src,
            "subject_id": subj,
            "subject_block_idx": sb_idx,
            # Primary R15/R18 candidate byte lengths (raw candidate blobs before outer 1B selector)
            "huff_d1_bytes": len(huff_d1),
            "huff_d2_bytes": len(huff_d2),
            "huff_d1_d2_min_1b_bytes": 1 + min(len(huff_d1), len(huff_d2)),
            "rice_d1_bytes": len(rice_d1),
            "rice_d2_bytes": len(rice_d2),
            "huff_bin_32_pre_bytes": len(huff_bin_32_pre),
            "huff_bin_32_post_bytes": len(huff_bin_32_post),
            "huff_exp_32_pre_bytes": len(huff_exp_32_pre),
            "huff_exp_32_post_bytes": len(huff_exp_32_post),
            "rice_bin_32_pre_bytes": len(rice_bin_32_pre),
            "rice_bin_32_post_bytes": len(rice_bin_32_post),
            "rice_exp_32_pre_bytes": len(rice_exp_32_pre),
            "rice_exp_32_post_bytes": len(rice_exp_32_post),
            "flac_86_bytes": len(blob_flac_86),
            "flac_hdr_bytes": int(finfo["header_bytes"]),
            "flac_frame_bytes": len(flac_frame),
            # Primary R18 F1_S1 selected block bytes (including 1B outer selector)
            "f1_s1_a_bytes": len(f1_s1_a_blob),
            "f1_s1_b_bytes": len(f1_s1_b_blob),
            "f1_s1_gain_bytes": len(f1_s1_a_blob) - len(f1_s1_b_blob),
            "f1_s1_a_winner": f1_s1_a_win,
            "f1_s1_b_winner": f1_s1_b_win,
            # Secondary 1a: Huffman 4096 pre/post
            "huff_bin_4096_pre_bytes": len(huff_bin_4096_pre),
            "huff_bin_4096_post_bytes": len(huff_bin_4096_post),
            "huff_exp_4096_pre_bytes": len(huff_exp_4096_pre),
            "huff_exp_4096_post_bytes": len(huff_exp_4096_post),
            # Secondary 1b: Equal-width matched-history controls
            "eq_gait_38_129_pre_bytes": eq_res["gait_38_129"][0],
            "eq_gait_38_129_post_bytes": eq_res["gait_38_129"][1],
            "eq_gait_38_129_nlong": eq_res["gait_38_129"][2],
            "eq_mid_130_221_pre_bytes": eq_res["mid_130_221"][0],
            "eq_mid_130_221_post_bytes": eq_res["mid_130_221"][1],
            "eq_mid_130_221_nlong": eq_res["mid_130_221"][2],
            "eq_far_256_347_pre_bytes": eq_res["far_256_347"][0],
            "eq_far_256_347_post_bytes": eq_res["far_256_347"][1],
            "eq_far_256_347_nlong": eq_res["far_256_347"][2],
            # Secondary 2: R12 CA2 Rice on both sides
            "rice_bin_32_ca2_pre_bytes": len(rice_bin_ca2_pre),
            "rice_bin_32_ca2_post_bytes": len(rice_bin_ca2_post),
            "rice_exp_32_ca2_pre_bytes": len(rice_exp_ca2_pre),
            "rice_exp_32_ca2_post_bytes": len(rice_exp_ca2_post),
            "f1_s1_ca2_a_bytes": len(ca2_a_blob),
            "f1_s1_ca2_b_bytes": len(ca2_b_blob),
            "f1_s1_ca2_gain_bytes": len(ca2_a_blob) - len(ca2_b_blob),
            "f1_s1_ca2_a_winner": ca2_a_win,
            "f1_s1_ca2_b_winner": ca2_b_win,
            # Secondary 3: Zstd-3 raw payloads (without 1B outer selector)
            "raw_zstd3_ct_bytes": len(raw_z3_ct),
            "d1_zstd3_ct_bytes": len(d1_z3_ct),
            "raw_zstd3_tc_bytes": len(raw_z3_tc),
            "d1_zstd3_tc_bytes": len(d1_z3_tc),
            # Fallback & path diagnostics
            "fb_huff_bin_32": int(huff_bin_32_post[0] - 0xE0),
            "fb_huff_exp_32": int(huff_exp_32_post[0] - 0xE0),
            "fb_rice_bin_32": int(rice_bin_32_post[0] - 0xE0),
            "fb_rice_exp_32": int(rice_exp_32_post[0] - 0xE0),
            "fb_rice_bin_ca2": int(rice_bin_ca2_post[0] - 0xE0),
            "fb_rice_exp_ca2": int(rice_exp_ca2_post[0] - 0xE0),
            "side_bin_32_bytes": len(side_bin_32),
            "side_exp_32_bytes": len(side_exp_32),
            "n_seg_long_r02": n_long_exp,
            "n_seg_long_ca2": n_long_ca2,
            "top_long_lag_r02": top_lag,
            "same_path_bin_exp_r02": int(np.array_equal(sh_bin_32, sh_exp_32)),
            "n_switches_bin_r02": int((sh_bin_32[1:] != sh_bin_32[:-1]).sum()),
            "n_switches_exp_r02": int((sh_exp_32[1:] != sh_exp_32[:-1]).sum()),
        })

        if (idx + 1) % 50 == 0 or (idx + 1) == n_blocks:
            el = time.perf_counter() - t_loop0
            print(f"  [T=4096] {idx+1}/{n_blocks} blocks done ({el:.1f}s, {decode_assertions} bit-exact assertions)", flush=True)

    print(f"[FLAC] Header length histogram across {n_blocks} blocks: {dict(flac_header_lens)}", flush=True)
    assert list(flac_header_lens.keys()) == [86], f"Unexpected FLAC header lengths: {dict(flac_header_lens)}"

    # Write per-block CSV
    per_block_csv = RESULTS_DIR / "r20_t4096_per_block.csv"
    with per_block_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_block_rows[0].keys()))
        w.writeheader()
        w.writerows(per_block_rows)
    print(f"[CSV] Wrote {per_block_csv} ({len(per_block_rows)} rows)", flush=True)

    # Real-write & read-back verify .r18c and .r17c container files (overall + per-source)
    files_manifest = []
    # Overall primary R18 F1_S1 (width-proxy A, B, standalone FLAC 1B-tag, CA2 A, CA2 B, R17 standalone FLAC 0B-tag)
    files_manifest.append(write_and_verify_r18_file(
        FILES_DIR / "gait_all_T4096_f1_s1_strategy_a.r18c",
        "strategy_a", r18c.FLAC_MODE_SHARED_42B, n_blocks, common_flac_hdr, sli2_cfg, blobs_f1_s1_a, X
    ))
    files_manifest.append(write_and_verify_r18_file(
        FILES_DIR / "gait_all_T4096_f1_s1_strategy_b.r18c",
        "strategy_b", r18c.FLAC_MODE_SHARED_42B, n_blocks, common_flac_hdr, sli2_cfg, blobs_f1_s1_b, X
    ))
    files_manifest.append(write_and_verify_r18_file(
        FILES_DIR / "gait_all_T4096_f1_s1_flac_l8.r18c",
        "flac_l8", r18c.FLAC_MODE_SHARED_42B, n_blocks, common_flac_hdr, sli2_cfg, blobs_f1_s1_flac_sel, X
    ))
    files_manifest.append(write_and_verify_r17_flac_file(
        FILES_DIR / "gait_all_T4096_f1_flac_l8.r17c",
        n_blocks, common_flac_hdr, raw_flac_frames, X
    ))
    files_manifest.append(write_and_verify_r18_file(
        FILES_DIR / "gait_all_T4096_f1_s1_ca2_strategy_a.r18c",
        "strategy_a", r18c.FLAC_MODE_SHARED_42B, n_blocks, common_flac_hdr, sli2_cfg, blobs_f1_s1_ca2_a, X
    ))
    files_manifest.append(write_and_verify_r18_file(
        FILES_DIR / "gait_all_T4096_f1_s1_ca2_strategy_b.r18c",
        "strategy_b", r18c.FLAC_MODE_SHARED_42B, n_blocks, common_flac_hdr, sli2_cfg, blobs_f1_s1_ca2_b, X
    ))

    # Per-source real-written R18 F1_S1 files (Ga, Ju, Si)
    for src in ("Ga", "Ju", "Si"):
        idxs = [i for i, s in enumerate(sources) if s == src]
        if not idxs:
            continue
        X_s = np.ascontiguousarray(X[idxs], dtype=np.int16)
        files_manifest.append(write_and_verify_r18_file(
            FILES_DIR / f"gait_{src}_T4096_f1_s1_strategy_a.r18c",
            "strategy_a", r18c.FLAC_MODE_SHARED_42B, len(idxs), common_flac_hdr, sli2_cfg,
            [blobs_f1_s1_a[i] for i in idxs], X_s
        ))
        files_manifest.append(write_and_verify_r18_file(
            FILES_DIR / f"gait_{src}_T4096_f1_s1_strategy_b.r18c",
            "strategy_b", r18c.FLAC_MODE_SHARED_42B, len(idxs), common_flac_hdr, sli2_cfg,
            [blobs_f1_s1_b[i] for i in idxs], X_s
        ))
        files_manifest.append(write_and_verify_r17_flac_file(
            FILES_DIR / f"gait_{src}_T4096_f1_flac_l8.r17c",
            len(idxs), common_flac_hdr, [raw_flac_frames[i] for i in idxs], X_s
        ))

    manifest_csv = RESULTS_DIR / "r20_t4096_files_manifest.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(files_manifest[0].keys()))
        w.writeheader()
        w.writerows(files_manifest)
    print(f"[FILES] Real-wrote and read-back verified {len(files_manifest)} container files -> {manifest_csv}", flush=True)

    # Quick primary readout
    fa = next(m for m in files_manifest if m["filename"] == "gait_all_T4096_f1_s1_strategy_a.r18c")["file_bytes"]
    fb = next(m for m in files_manifest if m["filename"] == "gait_all_T4096_f1_s1_strategy_b.r18c")["file_bytes"]
    fca2a = next(m for m in files_manifest if m["filename"] == "gait_all_T4096_f1_s1_ca2_strategy_a.r18c")["file_bytes"]
    fca2b = next(m for m in files_manifest if m["filename"] == "gait_all_T4096_f1_s1_ca2_strategy_b.r18c")["file_bytes"]
    print(f"\n[PRIMARY T=4096 F1_S1 FULL FILE] A={fa:,} B, B={fb:,} B, Gain={fa-fb:,} B ({100*(fa-fb)/fa:.4f}%)", flush=True)
    print(f"[CA2 T=4096 F1_S1 FULL FILE]     A={fca2a:,} B, B={fca2b:,} B, Gain={fca2a-fca2b:,} B ({100*(fca2a-fca2b)/fca2a:.4f}%)", flush=True)
    print(f"Total Stage 2 elapsed: {time.perf_counter()-t0_all:.1f}s, decode_assertions={decode_assertions}", flush=True)


if __name__ == "__main__":
    main()

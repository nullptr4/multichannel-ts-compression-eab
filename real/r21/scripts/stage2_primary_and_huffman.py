"""
R21 Stage 2: Primary R15 Width-Proxy + R18 F1_S1 Benchmark & Secondary Test 1 (Shared Huffman 4096 vs 32).

Strictly writes ONLY inside real/r21/ (relative paths).
Read-only reuse of R02, R12, R15, R17, R18 modules (zero modifications to prior rounds).
Real-writes A, B, FLAC (.r18c and standalone .r17c) to disk and performs 100% read-back bit-exact verification.
Does NOT run timing benchmarks. Saves full primary results BEFORE Stage 3 (CA2).

Usage (from repo root <repo_root>):
  python real/r21/scripts/stage2_primary_and_huffman.py
"""

import csv
import hashlib
import io
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numba
import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
R21_DIR = SCRIPT_DIR.parent
REAL_DIR = R21_DIR.parent
DATA_DIR = R21_DIR / "data"
FILES_DIR = R21_DIR / "files"
RESULTS_DIR = R21_DIR / "results"
LOGS_DIR = R21_DIR / "logs"

for d in (FILES_DIR, RESULTS_DIR, LOGS_DIR):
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

BLOCK_T = 4096
N_CHANNELS = 2
SAMPLE_RATE = 360
SEG_LEN = 32
K_SEGS = BLOCK_T // SEG_LEN  # 128
DP_C = 6.0
DP_J = 15.0
LAG_MIN = 140
LAG_MAX = 460
CAND_BIN = np.array([0, 1], dtype=np.int32)
CAND_EXP = np.concatenate([CAND_BIN, np.arange(LAG_MIN, LAG_MAX + 1, dtype=np.int32)])  # 323 candidates

EXCLUDED_ALL = {"100", "101", "102", "200", "202", "203", "205"}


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
    """Deterministic shortest selection matching R15/R18 strict `<` order."""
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
        "rel_path": f"real/r21/files/{path.name}",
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
    assert decoded_ok == n_blocks
    return {
        "filename": path.name,
        "rel_path": f"real/r21/files/{path.name}",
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


def pack_blob_list(blobs: list):
    """Pack variable-length byte blobs into (concat_uint8, offsets_uint64) for compact NPZ storage."""
    offsets = np.empty(len(blobs) + 1, dtype=np.uint64)
    offsets[0] = 0
    pos = 0
    for i, b in enumerate(blobs):
        pos += len(b)
        offsets[i + 1] = pos
    buf = np.frombuffer(b"".join(blobs), dtype=np.uint8).copy()
    return buf, offsets


def main():
    t0_all = time.perf_counter()
    log_lines = []

    def log(msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log("=== R21 Stage 2: Primary R15 Width-Proxy + R18 F1_S1 & Shared Huffman Granularity ===")
    log(
        f"Env: Python={platform.python_version()}, NumPy={np.__version__}, "
        f"Numba={numba.__version__} (threads={numba.get_num_threads()}), "
        f"SoundFile={sf.__version__} ({sf.__libsndfile_version__})"
    )

    audit_path = DATA_DIR / "data_audit.json"
    assert audit_path.exists(), "Run stage1_audit_and_extract.py first!"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    npz = np.load(DATA_DIR / "blocks_int16.npz", allow_pickle=False)
    X = np.ascontiguousarray(npz["X"], dtype=np.int16)
    records = [str(r) for r in npz["record"]]
    rec_blk_idxs = [int(i) for i in npz["record_block_idx"]]
    start_samples = [int(i) for i in npz["start_sample"]]
    n_blocks = int(X.shape[0])
    unique_records = sorted(set(records))
    assert n_blocks > 0 and X.shape == (n_blocks, N_CHANNELS, BLOCK_T)
    assert len(set(unique_records) & EXCLUDED_ALL) == 0, "Excluded record found in blocks_int16.npz!"
    log(f"[DATA] Loaded {n_blocks} blocks from {len(unique_records)} valid unseen records (0 excluded overlap).")

    # Warm up Numba JIT once
    _ = r02._int_segment_costs(X[0], CAND_BIN, SEG_LEN)
    _ = rc._rice_encode_numba(X[0], 256, True)
    _ = _viterbi_lag_path(np.zeros((K_SEGS, 2), dtype=np.int64), CAND_BIN, DP_C, DP_J)

    common_flac_hdr = r17c.build_common_flac_header(
        min_blocksize=BLOCK_T,
        max_blocksize=BLOCK_T,
        sample_rate=SAMPLE_RATE,
        channels=N_CHANNELS,
        bits_per_sample=16,
        total_samples=BLOCK_T,
    )
    sli2_cfg = r18c.build_sli2_file_config(channels=N_CHANNELS, sub_T=BLOCK_T, seg_len=SEG_LEN)

    blobs_f1_s1_a = []
    blobs_f1_s1_b = []
    blobs_f1_s1_flac_sel = []
    raw_flac_frames = []
    compact_huff_bin_list = []
    compact_huff_exp_list = []

    per_block_rows = []
    decode_assertions = 0
    flac_header_lens = Counter()

    t_loop0 = time.perf_counter()
    for idx in range(n_blocks):
        x = X[idx]
        rec = records[idx]
        rbi = rec_blk_idxs[idx]
        st_samp = start_samples[idx]

        # 1. Shared d1 / d2 residuals & fallback blobs
        d1 = r02._encode_delta1_i16(x)
        d2 = r02._encode_delta2_i16(x)

        huff_d1 = r15._pack_sli2_huff_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
        huff_d2 = r15._pack_sli2_huff_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")
        rice_d1 = r15._pack_sli2_rice_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
        rice_d2 = r15._pack_sli2_rice_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")

        # 2. Primary R15 width objective at SEG_LEN=32
        costs_exp_32 = r02._int_segment_costs(x, CAND_EXP, SEG_LEN)
        costs_exp_32_sum = costs_exp_32.sum(axis=1)
        costs_bin_32_sum = np.ascontiguousarray(costs_exp_32_sum[:, :2])

        sh_bin_32 = _viterbi_lag_path(costs_bin_32_sum, CAND_BIN, DP_C, DP_J)
        sh_exp_32 = _viterbi_lag_path(costs_exp_32_sum, CAND_EXP, DP_C, DP_J)
        assert ((sh_bin_32 >= 0) & (sh_bin_32 <= 1)).all()
        assert ((sh_exp_32 <= 1) | ((sh_exp_32 >= LAG_MIN) & (sh_exp_32 <= LAG_MAX))).all()

        side_bin_32 = r02.encode_paths_u16_smart(sh_bin_32.reshape(1, K_SEGS), joint=False)
        side_exp_32 = r02.encode_paths_u16_smart(sh_exp_32.reshape(1, K_SEGS), joint=False)

        d_bin_32 = r02._apply_int_lag_predictor(
            x, np.broadcast_to(sh_bin_32.reshape(1, K_SEGS), (N_CHANNELS, K_SEGS)).copy(), SEG_LEN
        )
        d_exp_32 = r02._apply_int_lag_predictor(
            x, np.broadcast_to(sh_exp_32.reshape(1, K_SEGS), (N_CHANNELS, K_SEGS)).copy(), SEG_LEN
        )

        huff_bin_32_pre = r15._pack_sli2_huff_block(d_bin_32, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin_32)
        huff_exp_32_pre = r15._pack_sli2_huff_block(d_exp_32, r02.INT_M_SHARED_VAR, SEG_LEN, side_exp_32)
        huff_bin_32_post = r15._select_with_fb(huff_bin_32_pre, huff_d1, huff_d2)
        huff_exp_32_post = r15._select_with_fb(huff_exp_32_pre, huff_d1, huff_d2)

        rice_bin_32_pre = r15._pack_sli2_rice_block(d_bin_32, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin_32)
        rice_exp_32_pre = r15._pack_sli2_rice_block(d_exp_32, r02.INT_M_SHARED_VAR, SEG_LEN, side_exp_32)
        rice_bin_32_post = r15._select_with_fb(rice_bin_32_pre, rice_d1, rice_d2)
        rice_exp_32_post = r15._select_with_fb(rice_exp_32_pre, rice_d1, rice_d2)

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
            assert_bit_exact(rc.decode_int_block_r12(bl), x, f"blk{idx}:{rec}[{rbi}]:{lbl}")
            decode_assertions += 1

        # 3. FLAC L8 standalone (86B header) & raw frame (42B shared header)
        blob_flac_86 = r15.encode_flac_l8_block(x, SAMPLE_RATE)
        assert_bit_exact(r15.decode_flac_l8_block(blob_flac_86), x, f"blk{idx}:{rec}[{rbi}]:flac_86")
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
            x,
            f"blk{idx}:{rec}[{rbi}]:flac_f1",
        )
        decode_assertions += 1

        # 4. Compact R18 S1 packing (-17 B exact) for all 4 non-FLAC candidates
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
                x,
                f"blk{idx}:{rec}[{rbi}]:compact:{cname}",
            )
            decode_assertions += 1
            compact_blobs[cname] = cblob

        compact_huff_bin_list.append(compact_blobs["huff_bin_32"])
        compact_huff_exp_list.append(compact_blobs["huff_exp_32"])

        # Strategy A & B selection in R18 F1_S1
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

        # 5. Secondary Test 1: Shared Huffman with fallback at SEG_LEN=4096 (whole-block 2-order & expanded)
        costs_exp_4096 = r02._int_segment_costs(x, CAND_EXP, BLOCK_T)
        costs_exp_4096_sum = costs_exp_4096.sum(axis=1)
        costs_bin_4096_sum = np.ascontiguousarray(costs_exp_4096_sum[:, :2])

        sh_bin_4096 = _viterbi_lag_path(costs_bin_4096_sum, CAND_BIN, DP_C, DP_J)
        sh_exp_4096 = _viterbi_lag_path(costs_exp_4096_sum, CAND_EXP, DP_C, DP_J)
        side_bin_4096 = r02.encode_paths_u16_smart(sh_bin_4096.reshape(1, 1), joint=False)
        side_exp_4096 = r02.encode_paths_u16_smart(sh_exp_4096.reshape(1, 1), joint=False)
        d_bin_4096 = r02._apply_int_lag_predictor(
            x, np.broadcast_to(sh_bin_4096.reshape(1, 1), (N_CHANNELS, 1)).copy(), BLOCK_T
        )
        d_exp_4096 = r02._apply_int_lag_predictor(
            x, np.broadcast_to(sh_exp_4096.reshape(1, 1), (N_CHANNELS, 1)).copy(), BLOCK_T
        )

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
            assert_bit_exact(rc.decode_int_block_r12(bl), x, f"blk{idx}:{rec}[{rbi}]:{lbl}")
            decode_assertions += 1

        long_lags = sh_exp_32[sh_exp_32 > 1]
        n_long_exp = int(len(long_lags))
        top_lag = int(Counter(long_lags.tolist()).most_common(1)[0][0]) if n_long_exp > 0 else -1

        per_block_rows.append({
            "block_global_idx": idx,
            "record": rec,
            "record_block_idx": rbi,
            "start_sample": st_samp,
            "raw_bytes": int(x.nbytes),
            # Raw candidate byte lengths (pre-compact, before outer 1B selector)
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
            # Primary R18 F1_S1 selected block bytes (including uniform 1B outer selector)
            "f1_s1_a_bytes": len(f1_s1_a_blob),
            "f1_s1_b_bytes": len(f1_s1_b_blob),
            "f1_s1_gain_bytes": len(f1_s1_a_blob) - len(f1_s1_b_blob),
            "f1_s1_a_winner": f1_s1_a_win,
            "f1_s1_b_winner": f1_s1_b_win,
            # Secondary Test 1: Shared Huffman at 4096 vs 32
            "huff_bin_4096_pre_bytes": len(huff_bin_4096_pre),
            "huff_bin_4096_post_bytes": len(huff_bin_4096_post),
            "huff_exp_4096_pre_bytes": len(huff_exp_4096_pre),
            "huff_exp_4096_post_bytes": len(huff_exp_4096_post),
            # Fallback & path diagnostics
            "fb_huff_bin_4096": int(huff_bin_4096_post[0] - 0xE0),
            "fb_huff_exp_4096": int(huff_exp_4096_post[0] - 0xE0),
            "fb_huff_bin_32": int(huff_bin_32_post[0] - 0xE0),
            "fb_huff_exp_32": int(huff_exp_32_post[0] - 0xE0),
            "fb_rice_bin_32": int(rice_bin_32_post[0] - 0xE0),
            "fb_rice_exp_32": int(rice_exp_32_post[0] - 0xE0),
            "side_bin_32_bytes": len(side_bin_32),
            "side_exp_32_bytes": len(side_exp_32),
            "n_seg_long_r02": n_long_exp,
            "top_long_lag_r02": top_lag,
            "same_path_bin_exp_r02": int(np.array_equal(sh_bin_32, sh_exp_32)),
            "n_switches_bin_r02": int((sh_bin_32[1:] != sh_bin_32[:-1]).sum()),
            "n_switches_exp_r02": int((sh_exp_32[1:] != sh_exp_32[:-1]).sum()),
        })

        if (idx + 1) % 128 == 0 or (idx + 1) == n_blocks:
            el = time.perf_counter() - t_loop0
            log(f"  [Stage 2] {idx+1}/{n_blocks} blocks done ({el:.1f}s, {decode_assertions} bit-exact assertions)")

    log(f"[FLAC] Header length histogram across {n_blocks} blocks: {dict(flac_header_lens)}")
    assert list(flac_header_lens.keys()) == [86], f"Unexpected FLAC header lengths: {dict(flac_header_lens)}"

    # Save per-block CSV
    per_block_csv = RESULTS_DIR / "r21_primary_per_block.csv"
    with per_block_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_block_rows[0].keys()))
        w.writeheader()
        w.writerows(per_block_rows)
    log(f"[CSV] Wrote {per_block_csv} ({len(per_block_rows)} rows)")

    # Save non-Rice compact blobs for Stage 3 (CA2 menu reconstruction without re-running FLAC/Huffman)
    fl_buf, fl_off = pack_blob_list(blobs_f1_s1_flac_sel)
    hb_buf, hb_off = pack_blob_list(compact_huff_bin_list)
    he_buf, he_off = pack_blob_list(compact_huff_exp_list)
    np.savez(
        RESULTS_DIR / "stage2_non_rice_compact_blobs.npz",
        flac_sel_buf=fl_buf,
        flac_sel_off=fl_off,
        huff_bin_buf=hb_buf,
        huff_bin_off=hb_off,
        huff_exp_buf=he_buf,
        huff_exp_off=he_off,
    )
    log("[CACHE] Saved stage2_non_rice_compact_blobs.npz for Stage 3 CA2 container assembly.")

    # Real-write & disk read-back bit-exact verify primary files (A, B, FLAC)
    prefix = f"mit{len(unique_records)}_T4096"
    files_manifest = [
        write_and_verify_r18_file(
            FILES_DIR / f"{prefix}_f1_s1_strategy_a.r18c",
            "strategy_a",
            r18c.FLAC_MODE_SHARED_42B,
            n_blocks,
            common_flac_hdr,
            sli2_cfg,
            blobs_f1_s1_a,
            X,
        ),
        write_and_verify_r18_file(
            FILES_DIR / f"{prefix}_f1_s1_strategy_b.r18c",
            "strategy_b",
            r18c.FLAC_MODE_SHARED_42B,
            n_blocks,
            common_flac_hdr,
            sli2_cfg,
            blobs_f1_s1_b,
            X,
        ),
        write_and_verify_r18_file(
            FILES_DIR / f"{prefix}_f1_s1_flac_l8.r18c",
            "flac_l8",
            r18c.FLAC_MODE_SHARED_42B,
            n_blocks,
            common_flac_hdr,
            sli2_cfg,
            blobs_f1_s1_flac_sel,
            X,
        ),
        write_and_verify_r17_flac_file(
            FILES_DIR / f"{prefix}_f1_flac_l8.r17c",
            n_blocks,
            common_flac_hdr,
            raw_flac_frames,
            X,
        ),
    ]

    manifest_csv = RESULTS_DIR / "r21_primary_files_manifest.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(files_manifest[0].keys()))
        w.writeheader()
        w.writerows(files_manifest)
    log(f"[FILES] Real-wrote and read-back verified {len(files_manifest)} primary container files -> {manifest_csv}")

    fa = files_manifest[0]["file_bytes"]
    fb = files_manifest[1]["file_bytes"]
    ff18 = files_manifest[2]["file_bytes"]
    ff17 = files_manifest[3]["file_bytes"]
    log(
        f"\n[PRIMARY F1_S1 FULL FILE] A={fa:,} B, B={fb:,} B, Gain={fa-fb:,} B ({100.0*(fa-fb)/fa:.4f}%) | "
        f"FLAC(r18)={ff18:,} B, FLAC(r17 standalone)={ff17:,} B"
    )

    # Quick Huffman Secondary Test 1 readout
    h_b4096 = sum(r["huff_bin_4096_post_bytes"] for r in per_block_rows)
    h_b32 = sum(r["huff_bin_32_post_bytes"] for r in per_block_rows)
    h_e32 = sum(r["huff_exp_32_post_bytes"] for r in per_block_rows)
    num = h_b4096 - h_b32
    den = h_b4096 - h_e32
    share_str = f"{100.0*num/den:.2f}%" if den > 0 else "N/A (Den <= 0)"
    log(
        f"[SECONDARY 1 HUFFMAN POST-FB] bin_4096={h_b4096:,} B, bin_32={h_b32:,} B, exp_32={h_e32:,} B | "
        f"Num(4096->32)={num:,} B, Den(4096->exp32)={den:,} B, Share={share_str}"
    )
    log(f"[DONE] Stage 2 finished in {time.perf_counter()-t0_all:.1f}s | total decode_assertions={decode_assertions}")
    (LOGS_DIR / "stage2_primary_and_huffman.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

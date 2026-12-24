"""
R15 Executable, Bit-Exact Decodable Multi-Codec Strategies A & B.

All paths are resolved relative to this file; no absolute paths or external installs.
Read-only reuse of R02 (Huffman SLI2) and R12 (Rice-256 SLI2, FLAC L8 via soundfile/libFLAC).

Strategies (per 4096-row int16 block, decision interval seg_len=32):
  - Standalone FLAC L8:
      Single-block FLAC L8 stream (86B container header + frames), no outer 1B mode tag.
  - Strategy A (3-way shortest + 1B outer mode tag):
      1. huff_bin_32 : local 2-order {d2, d1} shared path + R02 bitlen_huff + {d1, d2} fallback (+1B internal selector)
      2. rice_bin_32 : SAME local 2-order shared path + R12 Rice-256 (warmup) + {d1, d2} fallback (+1B internal selector)
      3. flac_l8     : FLAC L8 (soundfile/libFLAC, native sr, 86B header)
      Shares one binary path calculation across huff_bin_32 & rice_bin_32; computes d1/d2 residuals once per block.
  - Strategy B (5-way shortest + 1B outer mode tag):
      Runs Strategy A + expanded shared path ({d2, d1} U [lag_min, lag_max]) under BOTH Huffman and Rice-256:
      4. huff_exp_32 : expanded shared path + R02 bitlen_huff + {d1, d2} fallback (reuses d1/d2 fallback blobs)
      5. rice_exp_32 : SAME expanded shared path + R12 Rice-256 + {d1, d2} fallback (reuses d1/d2 fallback blobs)
      Shares one expanded segment-cost pass (reusing costs[:, :, :2] for binary path), shares one path pass
      per candidate set across Huffman & Rice, and reuses the 4 fallback blobs across binary & expanded.
  - Strategy B path-dedup sensitivity (online exact equivalence):
      Identical to Strategy B except if runtime `np.array_equal(sh_path_exp, sh_path_bin)` holds (no long lag
      selected on the current block), skips redundant re-serialization of huff_exp_32 & rice_exp_32.

External mode definition (static table; decoder reads ONLY selected bytes + this table):
  0x01 -> huff_bin_32
  0x02 -> rice_bin_32
  0x03 -> flac_l8
  0x04 -> huff_exp_32
  0x05 -> rice_exp_32
"""

import io
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

R15_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R15_DIR.parent
ROOT_DIR = REAL_DIR.parent

sys.path.insert(0, str(REAL_DIR / "r12" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "scripts"))

import rice_codec as rc
import task3_eval_mitbih as r02
from slc_codecs import _viterbi_lag_path

# ---------------------------------------------------------------------------
# Static External Mode Table (Decoder depends ONLY on encoded bytes + this map)
# ---------------------------------------------------------------------------
MODE_HUFF_BIN = 0x01
MODE_RICE_BIN = 0x02
MODE_FLAC_L8 = 0x03
MODE_HUFF_EXP = 0x04
MODE_RICE_EXP = 0x05

EXTERNAL_MODE_TABLE = {
    MODE_HUFF_BIN: "huff_bin_32",
    MODE_RICE_BIN: "rice_bin_32",
    MODE_FLAC_L8: "flac_l8",
    MODE_HUFF_EXP: "huff_exp_32",
    MODE_RICE_EXP: "rice_exp_32",
}

SEG_LEN = 32
DP_C = 6.0
DP_J = 15.0
CAND_BIN = np.array([0, 1], dtype=np.int32)
CAND_ECG_EXP = np.concatenate([CAND_BIN, np.arange(140, 461, dtype=np.int32)])
CAND_CHEST_EXP = np.concatenate([CAND_BIN, np.arange(20, 68, dtype=np.int32)])


def get_expanded_cands(lag_min: int, lag_max: int, T: int = 4096) -> np.ndarray:
    if lag_min == 140 and lag_max == 460 and T == 4096:
        return CAND_ECG_EXP
    if lag_min == 20 and lag_max == 67 and T == 4096:
        return CAND_CHEST_EXP
    L_cap = min(lag_max, T - 1)
    per = np.arange(min(lag_min, L_cap), L_cap + 1, dtype=np.int32)
    return np.unique(np.concatenate([CAND_BIN, per]))


# ---------------------------------------------------------------------------
# Data Loading (Exact R12 / audit/factorial.py alignment)
# ---------------------------------------------------------------------------

def load_r12_workload():
    """
    Load exact R12 workload:
      - ECG (MIT-BIH 200, 203, 205): 96 blocks, shape (2, 4096) int16, sr=360, lags=[140, 460]
      - chest (UCI287 subjects 1..15): 462 blocks, shape (3, 4096) int16, sr=52, lags=[20, 67]
    Returns list of dicts with keys:
      dataset, subject, block, x (C-contiguous int16 (C, T)), sr, lag_min, lag_max, cand_exp
    """
    items = []
    for b in r02.load_blocks_from_records([{"record": str(i)} for i in [200, 203, 205]], 4096, 32):
        x = np.ascontiguousarray(b["x"], dtype=np.int16)
        assert x.shape == (2, 4096) and x.dtype == np.int16
        items.append({
            "dataset": "ECG",
            "subject": int(b["subject"]),
            "block": int(b["block_idx"]),
            "x": x,
            "sr": 360,
            "lag_min": 140,
            "lag_max": 460,
            "cand_exp": CAND_ECG_EXP,
        })

    uci_zip = REAL_DIR / "r08" / "data" / "uci_287_raw.zip"
    with zipfile.ZipFile(uci_zip) as z:
        for sid in range(1, 16):
            p, = [n for n in z.namelist() if Path(n).name == f"{sid}.csv"]
            with z.open(p) as f:
                arr = np.loadtxt(f, dtype=np.int16, delimiter=",", usecols=(1, 2, 3)).T
            nb = arr.shape[1] // 4096
            for j in range(nb):
                x = np.ascontiguousarray(arr[:, 4096 * j : 4096 * (j + 1)], dtype=np.int16)
                assert x.shape == (3, 4096) and x.dtype == np.int16
                items.append({
                    "dataset": "chest",
                    "subject": sid,
                    "block": j,
                    "x": x,
                    "sr": 52,
                    "lag_min": 20,
                    "lag_max": 67,
                    "cand_exp": CAND_CHEST_EXP,
                })

    assert sum(1 for r in items if r["dataset"] == "ECG") == 96
    assert sum(1 for r in items if r["dataset"] == "chest") == 462
    return items


# ---------------------------------------------------------------------------
# Low-Level Exact Bitstream Serializers (Zero Diagnostic Dict Overhead)
# ---------------------------------------------------------------------------

def _pack_sli2_huff_block(d_i16: np.ndarray, method_id: int, seg_len: int, side_bytes: bytes) -> bytes:
    """Bit-for-bit identical to r02.encode_int_block(..., ENT_BITLEN_HUFF)[0]."""
    C, T = d_i16.shape
    res_bytes = r02.encode_int_residuals(d_i16, r02.ENT_BITLEN_HUFF)
    header = struct.pack(
        "<4sBBHIHI",
        r02.MAGIC_INT,
        method_id,
        r02.ENT_BITLEN_HUFF,
        C,
        T,
        seg_len,
        len(side_bytes),
    )
    return header + side_bytes + res_bytes


def _pack_sli2_rice_block(d_i16: np.ndarray, method_id: int, seg_len: int, side_bytes: bytes) -> bytes:
    """Bit-for-bit identical to rc.encode_int_block_rice_from_residuals(..., separate_warmup=True)[0]."""
    C, T = d_i16.shape
    d_c = np.ascontiguousarray(d_i16, dtype=np.int16)
    ks, bitbuf, _, _, _, _ = rc._rice_encode_numba(d_c, 256, True)

    warmup_b = np.ascontiguousarray(d_c[:, 0], dtype="<i2").tobytes()
    k_flat = ks.reshape(-1)
    n_k = len(k_flat)
    n_k_bytes = (n_k + 1) // 2
    k_packed = bytearray(n_k_bytes)
    for i in range(0, n_k, 2):
        hi = int(k_flat[i]) & 0x0F
        lo = int(k_flat[i + 1]) & 0x0F if (i + 1 < n_k) else 0
        k_packed[i >> 1] = (hi << 4) | lo

    res_bytes = b"\x01\x08" + warmup_b + bytes(k_packed) + bitbuf.tobytes()
    header = struct.pack(
        "<4sBBHIHI",
        r02.MAGIC_INT,
        method_id,
        rc.ENT_RICE_256,
        C,
        T,
        seg_len,
        len(side_bytes),
    )
    return header + side_bytes + res_bytes


def _select_with_fb(blob_prim: bytes, blob_d1: bytes, blob_d2: bytes) -> bytes:
    """Identical R02/R12 fallback rule: strict `<` in order primary (0xE0) -> d1 (0xE1) -> d2 (0xE2)."""
    best_code = 0xE0
    best_blob = blob_prim
    if len(blob_d1) < len(best_blob):
        best_code = 0xE1
        best_blob = blob_d1
    if len(blob_d2) < len(best_blob):
        best_code = 0xE2
        best_blob = blob_d2
    return bytes([best_code]) + best_blob


def encode_flac_l8_block(x: np.ndarray, sr: int) -> bytes:
    """Standalone FLAC L8 encoder: (C, T) int16 -> FLAC bytes (86B header + frames)."""
    x_tc = np.ascontiguousarray(x.T, dtype=np.int16)
    buf = io.BytesIO()
    sf.write(buf, x_tc, sr, format="FLAC", subtype="PCM_16", compression_level=1.0)
    return buf.getvalue()


def decode_flac_l8_block(raw: bytes) -> np.ndarray:
    """Standalone FLAC L8 decoder: FLAC bytes -> C-contiguous (C, T) int16."""
    y_tc, _sr_out = sf.read(io.BytesIO(raw), dtype="int16", always_2d=True)
    return np.ascontiguousarray(y_tc.T, dtype=np.int16)


# ---------------------------------------------------------------------------
# Online Executable Strategy A, Strategy B, and Strategy B (Path-Dedup Sensitivity)
# ---------------------------------------------------------------------------

def encode_strategy_a(x: np.ndarray, sr: int) -> bytes:
    """
    Strategy A (3-way shortest + 1B outer mode tag):
      Candidates: {huff_bin_32, rice_bin_32, flac_l8}.
      - Shared binary path computation once for huff_bin_32 & rice_bin_32.
      - d1/d2 residuals and fallback blobs computed once per block.
      - Deterministic tie-breaking: strict `<` in order flac_l8 -> rice_bin_32 -> huff_bin_32.
    """
    C, T = x.shape
    K = (T + SEG_LEN - 1) // SEG_LEN

    # 1. Shared binary path computation
    costs_bin = r02._int_segment_costs(x, CAND_BIN, SEG_LEN)
    sh_path_bin = _viterbi_lag_path(costs_bin.sum(axis=1), CAND_BIN, DP_C, DP_J)
    lag_table_bin = np.broadcast_to(sh_path_bin.reshape(1, K), (C, K)).copy()
    side_bin = r02.encode_paths_u16_smart(sh_path_bin.reshape(1, K), joint=False)
    d_prim_bin = r02._apply_int_lag_predictor(x, lag_table_bin, SEG_LEN)

    # 2. Shared d1/d2 residuals
    d1 = r02._encode_delta1_i16(x)
    d2 = r02._encode_delta2_i16(x)

    # 3. Candidate 1: huff_bin_32 (with d1/d2 fallback + 1B internal selector)
    huff_d1 = _pack_sli2_huff_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
    huff_d2 = _pack_sli2_huff_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")
    huff_bin_prim = _pack_sli2_huff_block(d_prim_bin, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin)
    blob_huff_bin = _select_with_fb(huff_bin_prim, huff_d1, huff_d2)

    # 4. Candidate 2: rice_bin_32 (same path, with d1/d2 fallback + 1B internal selector)
    rice_d1 = _pack_sli2_rice_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
    rice_d2 = _pack_sli2_rice_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")
    rice_bin_prim = _pack_sli2_rice_block(d_prim_bin, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin)
    blob_rice_bin = _select_with_fb(rice_bin_prim, rice_d1, rice_d2)

    # 5. Candidate 3: flac_l8
    blob_flac = encode_flac_l8_block(x, sr)

    # 6. Compare and select shortest + 1B outer mode tag
    best_mode = MODE_FLAC_L8
    best_blob = blob_flac
    if len(blob_rice_bin) < len(best_blob):
        best_mode = MODE_RICE_BIN
        best_blob = blob_rice_bin
    if len(blob_huff_bin) < len(best_blob):
        best_mode = MODE_HUFF_BIN
        best_blob = blob_huff_bin

    return bytes([best_mode]) + best_blob


def encode_strategy_b(x: np.ndarray, sr: int, cand_exp: np.ndarray) -> bytes:
    """
    Strategy B (5-way shortest + 1B outer mode tag):
      Candidates: {huff_bin_32, rice_bin_32, flac_l8, huff_exp_32, rice_exp_32}.
      - Single expanded segment-cost pass; binary path reuses costs_exp_sum[:, :2].
      - Shared path calculation once per candidate set across Huffman & Rice.
      - Reuses the 4 fallback blobs (huff_d1, huff_d2, rice_d1, rice_d2) across binary & expanded.
      - Genuinely encodes all 5 candidates on every block (no precomputed shortcuts).
      - Deterministic tie-breaking: strict `<` starting from Strategy A's winner, then rice_exp -> huff_exp.
    """
    C, T = x.shape
    K = (T + SEG_LEN - 1) // SEG_LEN

    # 1. Single expanded segment-cost pass (cand_exp[:2] == [0, 1])
    costs_exp = r02._int_segment_costs(x, cand_exp, SEG_LEN)
    costs_exp_sum = costs_exp.sum(axis=1)
    costs_bin_sum = np.ascontiguousarray(costs_exp_sum[:, :2])

    # 2. Binary shared path
    sh_path_bin = _viterbi_lag_path(costs_bin_sum, CAND_BIN, DP_C, DP_J)
    lag_table_bin = np.broadcast_to(sh_path_bin.reshape(1, K), (C, K)).copy()
    side_bin = r02.encode_paths_u16_smart(sh_path_bin.reshape(1, K), joint=False)
    d_prim_bin = r02._apply_int_lag_predictor(x, lag_table_bin, SEG_LEN)

    # 3. Expanded shared path
    sh_path_exp = _viterbi_lag_path(costs_exp_sum, cand_exp, DP_C, DP_J)
    lag_table_exp = np.broadcast_to(sh_path_exp.reshape(1, K), (C, K)).copy()
    side_exp = r02.encode_paths_u16_smart(sh_path_exp.reshape(1, K), joint=False)
    d_prim_exp = r02._apply_int_lag_predictor(x, lag_table_exp, SEG_LEN)

    # 4. Shared d1/d2 residuals & reusable fallback blobs (computed ONCE, reused for bin & exp)
    d1 = r02._encode_delta1_i16(x)
    d2 = r02._encode_delta2_i16(x)
    huff_d1 = _pack_sli2_huff_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
    huff_d2 = _pack_sli2_huff_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")
    rice_d1 = _pack_sli2_rice_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
    rice_d2 = _pack_sli2_rice_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")

    # 5. Strategy A candidates
    huff_bin_prim = _pack_sli2_huff_block(d_prim_bin, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin)
    blob_huff_bin = _select_with_fb(huff_bin_prim, huff_d1, huff_d2)

    rice_bin_prim = _pack_sli2_rice_block(d_prim_bin, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin)
    blob_rice_bin = _select_with_fb(rice_bin_prim, rice_d1, rice_d2)

    blob_flac = encode_flac_l8_block(x, sr)

    # 6. Additional expanded candidates (reusing fallback blobs)
    huff_exp_prim = _pack_sli2_huff_block(d_prim_exp, r02.INT_M_SHARED_VAR, SEG_LEN, side_exp)
    blob_huff_exp = _select_with_fb(huff_exp_prim, huff_d1, huff_d2)

    rice_exp_prim = _pack_sli2_rice_block(d_prim_exp, r02.INT_M_SHARED_VAR, SEG_LEN, side_exp)
    blob_rice_exp = _select_with_fb(rice_exp_prim, rice_d1, rice_d2)

    # 7. Compare all 5 and select shortest + 1B outer mode tag
    best_mode = MODE_FLAC_L8
    best_blob = blob_flac
    if len(blob_rice_bin) < len(best_blob):
        best_mode = MODE_RICE_BIN
        best_blob = blob_rice_bin
    if len(blob_huff_bin) < len(best_blob):
        best_mode = MODE_HUFF_BIN
        best_blob = blob_huff_bin
    if len(blob_rice_exp) < len(best_blob):
        best_mode = MODE_RICE_EXP
        best_blob = blob_rice_exp
    if len(blob_huff_exp) < len(best_blob):
        best_mode = MODE_HUFF_EXP
        best_blob = blob_huff_exp

    return bytes([best_mode]) + best_blob


def encode_strategy_b_pathdedup(x: np.ndarray, sr: int, cand_exp: np.ndarray) -> bytes:
    """
    Sensitivity variant of Strategy B (exact online equivalence):
      Same as encode_strategy_b, except when runtime `np.array_equal(sh_path_exp, sh_path_bin)`
      holds (no long lag chosen by Viterbi on this block), skips redundant re-serialization of
      huff_exp_32 and rice_exp_32 since they are guaranteed byte-for-byte identical to binary.
    """
    C, T = x.shape
    K = (T + SEG_LEN - 1) // SEG_LEN

    costs_exp = r02._int_segment_costs(x, cand_exp, SEG_LEN)
    costs_exp_sum = costs_exp.sum(axis=1)
    costs_bin_sum = np.ascontiguousarray(costs_exp_sum[:, :2])

    sh_path_bin = _viterbi_lag_path(costs_bin_sum, CAND_BIN, DP_C, DP_J)
    lag_table_bin = np.broadcast_to(sh_path_bin.reshape(1, K), (C, K)).copy()
    side_bin = r02.encode_paths_u16_smart(sh_path_bin.reshape(1, K), joint=False)
    d_prim_bin = r02._apply_int_lag_predictor(x, lag_table_bin, SEG_LEN)

    sh_path_exp = _viterbi_lag_path(costs_exp_sum, cand_exp, DP_C, DP_J)
    same_path = bool(np.array_equal(sh_path_exp, sh_path_bin))

    d1 = r02._encode_delta1_i16(x)
    d2 = r02._encode_delta2_i16(x)
    huff_d1 = _pack_sli2_huff_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
    huff_d2 = _pack_sli2_huff_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")
    rice_d1 = _pack_sli2_rice_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
    rice_d2 = _pack_sli2_rice_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")

    huff_bin_prim = _pack_sli2_huff_block(d_prim_bin, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin)
    blob_huff_bin = _select_with_fb(huff_bin_prim, huff_d1, huff_d2)

    rice_bin_prim = _pack_sli2_rice_block(d_prim_bin, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin)
    blob_rice_bin = _select_with_fb(rice_bin_prim, rice_d1, rice_d2)

    blob_flac = encode_flac_l8_block(x, sr)

    best_mode = MODE_FLAC_L8
    best_blob = blob_flac
    if len(blob_rice_bin) < len(best_blob):
        best_mode = MODE_RICE_BIN
        best_blob = blob_rice_bin
    if len(blob_huff_bin) < len(best_blob):
        best_mode = MODE_HUFF_BIN
        best_blob = blob_huff_bin

    if not same_path:
        lag_table_exp = np.broadcast_to(sh_path_exp.reshape(1, K), (C, K)).copy()
        side_exp = r02.encode_paths_u16_smart(sh_path_exp.reshape(1, K), joint=False)
        d_prim_exp = r02._apply_int_lag_predictor(x, lag_table_exp, SEG_LEN)

        huff_exp_prim = _pack_sli2_huff_block(d_prim_exp, r02.INT_M_SHARED_VAR, SEG_LEN, side_exp)
        blob_huff_exp = _select_with_fb(huff_exp_prim, huff_d1, huff_d2)

        rice_exp_prim = _pack_sli2_rice_block(d_prim_exp, r02.INT_M_SHARED_VAR, SEG_LEN, side_exp)
        blob_rice_exp = _select_with_fb(rice_exp_prim, rice_d1, rice_d2)

        if len(blob_rice_exp) < len(best_blob):
            best_mode = MODE_RICE_EXP
            best_blob = blob_rice_exp
        if len(blob_huff_exp) < len(best_blob):
            best_mode = MODE_HUFF_EXP
            best_blob = blob_huff_exp

    return bytes([best_mode]) + best_blob


def encode_block_full_audit(x: np.ndarray, sr: int, cand_exp: np.ndarray) -> dict:
    """
    Non-timed full diagnostic pass returning all 5 candidate blobs, Strategy A & B blobs,
    path stats, tie counts, and fallback flags for billing & bit-exact auditing.
    """
    C, T = x.shape
    K = (T + SEG_LEN - 1) // SEG_LEN

    costs_exp = r02._int_segment_costs(x, cand_exp, SEG_LEN)
    costs_exp_sum = costs_exp.sum(axis=1)
    costs_bin_sum = np.ascontiguousarray(costs_exp_sum[:, :2])

    sh_path_bin = _viterbi_lag_path(costs_bin_sum, CAND_BIN, DP_C, DP_J)
    lag_table_bin = np.broadcast_to(sh_path_bin.reshape(1, K), (C, K)).copy()
    side_bin = r02.encode_paths_u16_smart(sh_path_bin.reshape(1, K), joint=False)
    d_prim_bin = r02._apply_int_lag_predictor(x, lag_table_bin, SEG_LEN)

    sh_path_exp = _viterbi_lag_path(costs_exp_sum, cand_exp, DP_C, DP_J)
    lag_table_exp = np.broadcast_to(sh_path_exp.reshape(1, K), (C, K)).copy()
    side_exp = r02.encode_paths_u16_smart(sh_path_exp.reshape(1, K), joint=False)
    d_prim_exp = r02._apply_int_lag_predictor(x, lag_table_exp, SEG_LEN)

    d1 = r02._encode_delta1_i16(x)
    d2 = r02._encode_delta2_i16(x)
    huff_d1 = _pack_sli2_huff_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
    huff_d2 = _pack_sli2_huff_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")
    rice_d1 = _pack_sli2_rice_block(d1, r02.INT_M_DELTA1, SEG_LEN, b"")
    rice_d2 = _pack_sli2_rice_block(d2, r02.INT_M_DELTA2, SEG_LEN, b"")

    huff_bin_prim = _pack_sli2_huff_block(d_prim_bin, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin)
    blob_huff_bin = _select_with_fb(huff_bin_prim, huff_d1, huff_d2)

    rice_bin_prim = _pack_sli2_rice_block(d_prim_bin, r02.INT_M_SHARED_VAR, SEG_LEN, side_bin)
    blob_rice_bin = _select_with_fb(rice_bin_prim, rice_d1, rice_d2)

    blob_flac = encode_flac_l8_block(x, sr)

    huff_exp_prim = _pack_sli2_huff_block(d_prim_exp, r02.INT_M_SHARED_VAR, SEG_LEN, side_exp)
    blob_huff_exp = _select_with_fb(huff_exp_prim, huff_d1, huff_d2)

    rice_exp_prim = _pack_sli2_rice_block(d_prim_exp, r02.INT_M_SHARED_VAR, SEG_LEN, side_exp)
    blob_rice_exp = _select_with_fb(rice_exp_prim, rice_d1, rice_d2)

    # Strategy A selection
    a_cands = [
        (MODE_FLAC_L8, blob_flac),
        (MODE_RICE_BIN, blob_rice_bin),
        (MODE_HUFF_BIN, blob_huff_bin),
    ]
    a_min_len = min(len(b) for _, b in a_cands)
    a_tied = [EXTERNAL_MODE_TABLE[m] for m, b in a_cands if len(b) == a_min_len]
    a_mode, a_sel = a_cands[0]
    for m, b in a_cands[1:]:
        if len(b) < len(a_sel):
            a_mode, a_sel = m, b
    blob_a = bytes([a_mode]) + a_sel

    # Strategy B selection
    b_cands = a_cands + [
        (MODE_RICE_EXP, blob_rice_exp),
        (MODE_HUFF_EXP, blob_huff_exp),
    ]
    b_min_len = min(len(b) for _, b in b_cands)
    b_tied = [EXTERNAL_MODE_TABLE[m] for m, b in b_cands if len(b) == b_min_len]
    b_mode, b_sel = a_mode, a_sel
    for m, b in b_cands[3:]:
        if len(b) < len(b_sel):
            b_mode, b_sel = m, b
    blob_b = bytes([b_mode]) + b_sel

    return {
        "blob_a": blob_a,
        "blob_b": blob_b,
        "blob_flac": blob_flac,
        "blob_huff_bin": blob_huff_bin,
        "blob_rice_bin": blob_rice_bin,
        "blob_huff_exp": blob_huff_exp,
        "blob_rice_exp": blob_rice_exp,
        "a_mode": a_mode,
        "b_mode": b_mode,
        "a_tied": a_tied,
        "b_tied": b_tied,
        "same_path_bin_exp": bool(np.array_equal(sh_path_exp, sh_path_bin)),
        "n_seg_long_exp": int((sh_path_exp > 1).sum()),
        "huff_bin_fb": int(blob_huff_bin[0] - 0xE0),
        "rice_bin_fb": int(blob_rice_bin[0] - 0xE0),
        "huff_exp_fb": int(blob_huff_exp[0] - 0xE0),
        "rice_exp_fb": int(blob_rice_exp[0] - 0xE0),
        "side_bin_bytes": len(side_bin),
        "side_exp_bytes": len(side_exp),
    }


# ---------------------------------------------------------------------------
# Standalone Strategy Decoder (Reads ONLY selected bytes + EXTERNAL_MODE_TABLE)
# ---------------------------------------------------------------------------

def decode_strategy_block(blob: bytes, mode_table=EXTERNAL_MODE_TABLE) -> np.ndarray:
    """
    Decode a Strategy A or Strategy B block purely from `blob` bytes and static `mode_table`.
    Returns C-contiguous (C, T) int16 array.
    """
    if len(blob) < 2:
        raise ValueError("Truncated strategy block")
    mode = blob[0]
    mode_name = mode_table.get(mode)
    if mode_name is None:
        raise ValueError(f"Unknown strategy mode byte: 0x{mode:02x}")
    payload = blob[1:]
    if mode_name in ("huff_bin_32", "huff_exp_32"):
        return r02.decode_int_block(payload)
    if mode_name in ("rice_bin_32", "rice_exp_32"):
        return rc.decode_int_block_r12(payload)
    if mode_name == "flac_l8":
        return decode_flac_l8_block(payload)
    raise ValueError(f"Unsupported mode_name: {mode_name}")


def verify_bit_exact(orig: np.ndarray, rec: np.ndarray) -> bool:
    return (
        rec.dtype == np.int16
        and rec.shape == orig.shape
        and rec.flags["C_CONTIGUOUS"]
        and orig.tobytes() == rec.tobytes()
    )


def warmup_all_kernels(ecg_x: np.ndarray, chest_x: np.ndarray):
    """Trigger all Numba JIT compilations and soundfile/libFLAC paths before any timed region."""
    for x, sr, cand_exp in [
        (ecg_x, 360, CAND_ECG_EXP),
        (chest_x, 52, CAND_CHEST_EXP),
    ]:
        ba = encode_strategy_a(x, sr)
        bb = encode_strategy_b(x, sr, cand_exp)
        bbd = encode_strategy_b_pathdedup(x, sr, cand_exp)
        bf = encode_flac_l8_block(x, sr)
        assert verify_bit_exact(x, decode_strategy_block(ba))
        assert verify_bit_exact(x, decode_strategy_block(bb))
        assert verify_bit_exact(x, decode_strategy_block(bbd))
        assert verify_bit_exact(x, decode_flac_l8_block(bf))
        # Also warm up all 3 decoder branches explicitly
        aud = encode_block_full_audit(x, sr, cand_exp)
        for mode_b, key in [
            (MODE_HUFF_BIN, "blob_huff_bin"),
            (MODE_RICE_BIN, "blob_rice_bin"),
            (MODE_FLAC_L8, "blob_flac"),
            (MODE_HUFF_EXP, "blob_huff_exp"),
            (MODE_RICE_EXP, "blob_rice_exp"),
        ]:
            assert verify_bit_exact(x, decode_strategy_block(bytes([mode_b]) + aud[key]))

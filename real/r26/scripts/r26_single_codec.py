"""
R26 Single-Decision (S=4096) Codec: Original Format & Compact Fixed Candidate Index Format.

Strictly preserves:
  - Block-start unavailable-history semantics (r02._apply_int_lag_predictor / _invert_int_lag_predictor):
      t == 0       -> x[c, 0]
      L == 0 (d2)  -> t==1: x[c,1]-x[c,0]; t>=2: x[c,t]-(2*x[c,t-1]-x[c,t-2])
      L == 1 (d1)  -> t>=1: x[c,t]-x[c,t-1]
      L >= 2       -> 1<=t<L: x[c,t]-x[c,t-1] (unavailable history fallback); t>=L: x[c,t]-x[c,t-L]
  - Residual coding: r02.encode_int_residuals(..., ENT_BITLEN_HUFF=0)
  - Original 18-byte SLI2 header (<4sBBHIHI) and 1-byte fallback selector byte.
  - Identical billing for local fixed candidates {delta1, delta2} across both binary and expanded sets:
      delta1: [0xE1] + 18B SLI2 (INT_M_DELTA1, side_len=0) + res_d1  -> 19 + len(res_d1)
      delta2: [0xE2] + 18B SLI2 (INT_M_DELTA2, side_len=0) + res_d2  -> 19 + len(res_d2)
  - Tie-breaking: ties ALWAYS keep local fixed fallback (strict `<` required for long lag to win).

Compact Fixed Candidate Index Format (reusing unused values in the 1-byte fallback selector):
  Original fallback byte uses only 3 of 256 values: 0xE0 (orig primary), 0xE1 (delta1), 0xE2 (delta2),
  leaving 253 unused values.
  - Chest (UCI 287): 48 long lags [20..67] <= 253 remaining values.
      All 48 long lags fit directly in unused selector bytes 0x00..0x2F (sel = L - 20),
      followed by 18B SLI2 header (method=INT_M_SHARED_VAR, seg_len=4096, side_len=0) + res_bytes(L).
      Total bytes: 19 + len(res_bytes(L))  (+0 extra bytes vs local).
  - ECG (MIT-BIH): 321 long lags [140..460] > 253 remaining values -> MUST bill 1 complete extra byte!
      Reuses 2 unused selector values 0xF0 (idx 0..255) and 0xF1 (idx 256..320) for high bit of 9-bit
      fixed index (idx = L - 140), plus 1 complete extra byte (idx & 0xFF) in side_bytes (side_len=1),
      followed by res_bytes(L).
      Total bytes: 20 + len(res_bytes(L))  (+1 extra byte vs local).

All selector ranges (0x00..0x2F, 0xE0, 0xE1, 0xE2, 0xF0..0xF1) are pairwise disjoint so a single
self-contained standalone decoder `decode_int_block_r26(blob)` reconstructs every block bit-for-bit.

All imports are resolved relative to this file (offline-package compatible, zero hardcoded paths).
"""

import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numba
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R26_DIR = SCRIPT_DIR.parent
REAL_DIR = R26_DIR.parent
ROOT_DIR = REAL_DIR.parent

for p in (
    str(REAL_DIR / "r02" / "scripts"),
    str(REAL_DIR / "scripts"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import task3_eval_mitbih as r02

# ---------------------------------------------------------------------------
# Frozen Candidate Tables & Disjoint 1-Byte Fallback Selector Space
# ---------------------------------------------------------------------------

BLOCK_T = 4096
SEG_LEN_SINGLE = 4096

CAND_BIN = np.array([0, 1], dtype=np.int32)
CAND_CHEST_LONG = np.arange(20, 68, dtype=np.int32)      # 48 long lags: [20..67]
CAND_ECG_LONG = np.arange(140, 461, dtype=np.int32)      # 321 long lags: [140..460]

CAND_CHEST_EXP = np.concatenate([CAND_BIN, CAND_CHEST_LONG])  # M = 50
CAND_ECG_EXP = np.concatenate([CAND_BIN, CAND_ECG_LONG])      # M = 323

SEL_ORIG_PRIM = 0xE0
SEL_LOCAL_D1 = 0xE1
SEL_LOCAL_D2 = 0xE2

# Chest compact: 0x00 .. 0x2F (48 values, L = 20 + sel, side_len = 0, +0B extra)
SEL_CHEST_COMPACT_MIN = 0x00
SEL_CHEST_COMPACT_MAX = 0x2F
CHEST_LAG_MIN = 20
CHEST_LAG_MAX = 67

# ECG compact: 0xF0 .. 0xF1 (high bit) + 1 complete extra byte in side_bytes (side_len = 1, +1B extra)
SEL_ECG_COMPACT_LO = 0xF0
SEL_ECG_COMPACT_HI = 0xF1
ECG_LAG_MIN = 140
ECG_LAG_MAX = 460
ECG_N_LONG = ECG_LAG_MAX - ECG_LAG_MIN + 1  # 321

assert len(CAND_CHEST_LONG) == 48 == (SEL_CHEST_COMPACT_MAX - SEL_CHEST_COMPACT_MIN + 1)
assert len(CAND_ECG_LONG) == 321 == ECG_N_LONG
assert SEL_CHEST_COMPACT_MAX < SEL_ORIG_PRIM < SEL_LOCAL_D1 < SEL_LOCAL_D2 < SEL_ECG_COMPACT_LO < SEL_ECG_COMPACT_HI


# ---------------------------------------------------------------------------
# Serialization Primitives (Original Format + Compact Fixed Candidate Index)
# ---------------------------------------------------------------------------

def encode_single_lag_residuals(x: np.ndarray, lag: int) -> bytes:
    """
    Compute exact int16 residuals for single block-wide shared lag `lag` (S=4096, K=1)
    preserving block-start unavailable-history semantics, and real-encode with Huffman.
    """
    C, T = x.shape
    lag_table = np.full((C, 1), int(lag), dtype=np.int32)
    d = r02._apply_int_lag_predictor(x, lag_table, T)
    return r02.encode_int_residuals(d, r02.ENT_BITLEN_HUFF)


def encode_orig_single_side(lag: int) -> bytes:
    """Original R02 K=1 shared path encoding (Mode 0x00 + Zstd(3) of uint16 lag = 12 bytes)."""
    return r02.encode_paths_u16_smart(np.array([[int(lag)]], dtype=np.int32), joint=False)


def pack_local_d1_blob(C: int, T: int, res_d1: bytes) -> bytes:
    """Exact byte-identical local delta1 fallback blob (0xE1 + 18B SLI2 + res_d1)."""
    # Matches r02.encode_int_block(x, INT_M_DELTA1, ENT_BITLEN_HUFF) default seg_len=32
    header = struct.pack(
        "<4sBBHIHI",
        r02.MAGIC_INT,
        r02.INT_M_DELTA1,
        r02.ENT_BITLEN_HUFF,
        C,
        T,
        32,
        0,
    )
    return bytes([SEL_LOCAL_D1]) + header + res_d1


def pack_local_d2_blob(C: int, T: int, res_d2: bytes) -> bytes:
    """Exact byte-identical local delta2 fallback blob (0xE2 + 18B SLI2 + res_d2)."""
    header = struct.pack(
        "<4sBBHIHI",
        r02.MAGIC_INT,
        r02.INT_M_DELTA2,
        r02.ENT_BITLEN_HUFF,
        C,
        T,
        32,
        0,
    )
    return bytes([SEL_LOCAL_D2]) + header + res_d2


def pack_orig_primary_blob(C: int, T: int, side_old: bytes, res_bytes: bytes, seg_len: int = SEG_LEN_SINGLE) -> bytes:
    """Exact byte-identical original primary blob (0xE0 + 18B SLI2 + side_old + res_bytes)."""
    header = struct.pack(
        "<4sBBHIHI",
        r02.MAGIC_INT,
        r02.INT_M_SHARED_VAR,
        r02.ENT_BITLEN_HUFF,
        C,
        T,
        seg_len,
        len(side_old),
    )
    return bytes([SEL_ORIG_PRIM]) + header + side_old + res_bytes


def pack_compact_long_blob(dataset_kind: str, lag: int, C: int, T: int, res_bytes: bytes) -> bytes:
    """
    Serialize a long-lag single-decision (S=T) block in Compact Fixed Candidate Index format:
      - dataset_kind == 'chest': lag in [20..67] -> sel = 0x00 + (lag - 20), side_len = 0 (+0B extra)
      - dataset_kind == 'ecg'  : lag in [140..460] -> idx = lag - 140 in [0..320],
                                 sel = 0xF0 (idx<256) or 0xF1 (idx>=256), side_bytes = [idx & 0xFF] (+1B extra)
    """
    if dataset_kind == "chest":
        if not (CHEST_LAG_MIN <= lag <= CHEST_LAG_MAX):
            raise ValueError(f"Chest compact lag out of range [20..67]: {lag}")
        sel = SEL_CHEST_COMPACT_MIN + (lag - CHEST_LAG_MIN)
        side_bytes = b""
    elif dataset_kind == "ecg":
        if not (ECG_LAG_MIN <= lag <= ECG_LAG_MAX):
            raise ValueError(f"ECG compact lag out of range [140..460]: {lag}")
        idx = lag - ECG_LAG_MIN
        sel = SEL_ECG_COMPACT_LO if idx < 256 else SEL_ECG_COMPACT_HI
        side_bytes = bytes([idx & 0xFF])
    else:
        raise ValueError(f"Unknown dataset_kind: {dataset_kind!r}")

    header = struct.pack(
        "<4sBBHIHI",
        r02.MAGIC_INT,
        r02.INT_M_SHARED_VAR,
        r02.ENT_BITLEN_HUFF,
        C,
        T,
        T,
        len(side_bytes),
    )
    return bytes([sel]) + header + side_bytes + res_bytes


# ---------------------------------------------------------------------------
# Standalone Bit-Exact Unified Decoder (Zero External Metadata Required)
# ---------------------------------------------------------------------------

def decode_int_block_r26(blob: bytes) -> np.ndarray:
    """
    Standalone bit-exact decoder for ALL R26 serialized blocks:
      - 0xE0: Original R02 primary (18B SLI2 + side_old + Huffman residuals)
      - 0xE1: Local fixed delta1 (18B SLI2 + Huffman residuals)
      - 0xE2: Local fixed delta2 (18B SLI2 + Huffman residuals)
      - 0x00..0x2F: Chest compact fixed candidate lag L = 20 + sel (side_len == 0)
      - 0xF0..0xF1: ECG compact fixed candidate lag L = 140 + (((sel-0xF0)<<8) | side_bytes[0]) (side_len == 1)
    """
    if len(blob) < 19:
        raise ValueError(f"Truncated R26 blob: {len(blob)} bytes")

    sel = blob[0]
    magic, method_id, ent_id, C, T, seg_len, side_len = struct.unpack("<4sBBHIHI", blob[1:19])
    if magic != r02.MAGIC_INT:
        raise ValueError(f"Invalid SLI2 magic: {magic!r}")
    if ent_id != r02.ENT_BITLEN_HUFF:
        raise ValueError(f"Unexpected ent_id={ent_id} (expected ENT_BITLEN_HUFF=0)")
    if 19 + side_len > len(blob):
        raise ValueError(f"side_len={side_len} exceeds blob length {len(blob)}")

    side_bytes = blob[19 : 19 + side_len]
    res_bytes = blob[19 + side_len :]

    if sel == SEL_LOCAL_D1:
        if method_id != r02.INT_M_DELTA1 or side_len != 0:
            raise ValueError(f"Invalid 0xE1 header: method={method_id}, side_len={side_len}")
        d = r02.decode_int_residuals(res_bytes, C, T, ent_id)
        return r02._decode_delta1_i16(d)

    if sel == SEL_LOCAL_D2:
        if method_id != r02.INT_M_DELTA2 or side_len != 0:
            raise ValueError(f"Invalid 0xE2 header: method={method_id}, side_len={side_len}")
        d = r02.decode_int_residuals(res_bytes, C, T, ent_id)
        return r02._decode_delta2_i16(d)

    if sel == SEL_ORIG_PRIM:
        if method_id != r02.INT_M_SHARED_VAR:
            raise ValueError(f"Invalid 0xE0 header: method={method_id}")
        K = (T + seg_len - 1) // seg_len
        sh = r02.decode_paths_u16_smart(side_bytes, 1, K, joint=False)
        lag_table = np.broadcast_to(sh, (C, K)).copy()
        d = r02.decode_int_residuals(res_bytes, C, T, ent_id)
        return r02._invert_int_lag_predictor(d, lag_table, seg_len)

    if SEL_CHEST_COMPACT_MIN <= sel <= SEL_CHEST_COMPACT_MAX:
        if method_id != r02.INT_M_SHARED_VAR or seg_len != T or side_len != 0:
            raise ValueError(
                f"Invalid Chest compact header (sel=0x{sel:02x}): method={method_id}, seg_len={seg_len}, side_len={side_len}"
            )
        lag = CHEST_LAG_MIN + sel
        lag_table = np.full((C, 1), lag, dtype=np.int32)
        d = r02.decode_int_residuals(res_bytes, C, T, ent_id)
        return r02._invert_int_lag_predictor(d, lag_table, seg_len)

    if sel in (SEL_ECG_COMPACT_LO, SEL_ECG_COMPACT_HI):
        if method_id != r02.INT_M_SHARED_VAR or seg_len != T or side_len != 1:
            raise ValueError(
                f"Invalid ECG compact header (sel=0x{sel:02x}): method={method_id}, seg_len={seg_len}, side_len={side_len}"
            )
        idx = ((sel - SEL_ECG_COMPACT_LO) << 8) | side_bytes[0]
        if not (0 <= idx < ECG_N_LONG):
            raise ValueError(f"Out-of-range ECG compact candidate index: {idx} (valid 0..{ECG_N_LONG - 1})")
        lag = ECG_LAG_MIN + idx
        lag_table = np.full((C, 1), lag, dtype=np.int32)
        d = r02.decode_int_residuals(res_bytes, C, T, ent_id)
        return r02._invert_int_lag_predictor(d, lag_table, seg_len)

    raise ValueError(f"Unknown R26 fallback selector byte: 0x{sel:02x}")


def verify_bit_exact(x: np.ndarray, y: np.ndarray) -> bool:
    return y.dtype == x.dtype and y.shape == x.shape and y.tobytes() == x.tobytes()


# ---------------------------------------------------------------------------
# Local Best & Tie-Keep-Local Selection Helpers
# ---------------------------------------------------------------------------

def pick_local_best(blob_d1: bytes, blob_d2: bytes):
    """
    Pick shorter of local fixed delta1 (0xE1, lag=1) and delta2 (0xE2, lag=0).
    Tie matches r02.encode_int_block_fb: strict `<` for d2 to beat d1, so tie keeps d1 (0xE1).
    """
    if len(blob_d2) < len(blob_d1):
        return blob_d2, 0, SEL_LOCAL_D2
    return blob_d1, 1, SEL_LOCAL_D1


def pick_with_local_fallback(cand_blob: bytes, cand_lag: int, local_blob: bytes, local_lag: int, local_sel: int):
    """
    Allow local fixed d1/d2 fallback with strict tie-keep-local rule:
      - If cand_lag in {0, 1}: return local best (both sets bill local candidates identically).
      - If cand_lag >= 2: long lag wins ONLY IF len(cand_blob) < len(local_blob) (strict `<`).
        Ties (`==`) keep local!
    Returns (final_blob, final_lag, final_sel, long_won, tied_with_local).
    """
    if cand_lag <= 1:
        return local_blob, local_lag, local_sel, 0, 0
    if len(cand_blob) < len(local_blob):
        return cand_blob, int(cand_lag), int(cand_blob[0]), 1, 0
    tied = 1 if len(cand_blob) == len(local_blob) else 0
    return local_blob, local_lag, local_sel, 0, tied

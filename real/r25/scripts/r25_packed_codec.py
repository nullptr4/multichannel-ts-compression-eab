"""
R25 Bit-Packed Shared Path Codec (Post-Hoc Sensitivity Extension of R22 Shared Huffman SLI2).

Preserves R22's exact 18-byte SLI2 header, shared Viterbi path, Huffman residuals
(ENT_BITLEN_HUFF), fixed-difference fallback (0xE0/0xE1/0xE2, strict `<`), and all
legacy path modes (0x00/0x01/0x02/0x04).

Adds explicit 1-byte mode IDs for bit-packed paths (LSB-first bit stream, last byte
zero-padded, strict trailing-zero validation on decode):
  - 0x10 (16): dataset_config_id="binary_0_1"             | cands=[0,1] (M=2, 1 bit/decision)
  - 0x11 (17): dataset_config_id="chest_uci287_lag20_67"  | cands=[0,1] U [20..67] (M=50, 6 bits/decision)
  - 0x12 (18): dataset_config_id="ecg_mitbih_lag140_460"  | cands=[0,1] U [140..460] (M=323, 9 bits/decision)

All imports are resolved relative to this file (offline-package compatible).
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
from numba import njit

SCRIPT_DIR = Path(__file__).resolve().parent
R25_DIR = SCRIPT_DIR.parent
REAL_DIR = R25_DIR.parent
ROOT_DIR = REAL_DIR.parent

for p in (
    str(REAL_DIR / "r15" / "scripts"),
    str(REAL_DIR / "r02" / "scripts"),
    str(REAL_DIR / "scripts"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import task3_eval_mitbih as r02

# ---------------------------------------------------------------------------
# Frozen Candidate Tables & Explicit 1-Byte Mode Registry
# ---------------------------------------------------------------------------

CAND_BIN = np.array([0, 1], dtype=np.int32)
CAND_CHEST_EXP = np.concatenate([CAND_BIN, np.arange(20, 68, dtype=np.int32)])   # M = 50 -> 6 bits
CAND_ECG_EXP = np.concatenate([CAND_BIN, np.arange(140, 461, dtype=np.int32)])   # M = 323 -> 9 bits

MODE_PACK_BIN = 0x10          # 16
MODE_PACK_IDX_CHEST = 0x11    # 17
MODE_PACK_IDX_ECG = 0x12      # 18


def _ceil_log2(m: int) -> int:
    assert m >= 2
    return (m - 1).bit_length()


def _build_lag_to_index(table: np.ndarray) -> np.ndarray:
    max_lag = int(table.max())
    lut = np.full(max_lag + 1, -1, dtype=np.int32)
    for idx, lag in enumerate(table):
        lut[int(lag)] = idx
    return lut


PACKED_MODE_SPECS = {
    MODE_PACK_BIN: {
        "mode_id": MODE_PACK_BIN,
        "dataset_config_id": "binary_0_1",
        "candidates": CAND_BIN,
        "n_candidates": int(len(CAND_BIN)),
        "bits_per_decision": _ceil_log2(len(CAND_BIN)),
        "lag_to_idx": _build_lag_to_index(CAND_BIN),
    },
    MODE_PACK_IDX_CHEST: {
        "mode_id": MODE_PACK_IDX_CHEST,
        "dataset_config_id": "chest_uci287_lag20_67",
        "candidates": CAND_CHEST_EXP,
        "n_candidates": int(len(CAND_CHEST_EXP)),
        "bits_per_decision": _ceil_log2(len(CAND_CHEST_EXP)),
        "lag_to_idx": _build_lag_to_index(CAND_CHEST_EXP),
    },
    MODE_PACK_IDX_ECG: {
        "mode_id": MODE_PACK_IDX_ECG,
        "dataset_config_id": "ecg_mitbih_lag140_460",
        "candidates": CAND_ECG_EXP,
        "n_candidates": int(len(CAND_ECG_EXP)),
        "bits_per_decision": _ceil_log2(len(CAND_ECG_EXP)),
        "lag_to_idx": _build_lag_to_index(CAND_ECG_EXP),
    },
}

# Sanity assertions on bit widths
assert PACKED_MODE_SPECS[MODE_PACK_BIN]["bits_per_decision"] == 1
assert PACKED_MODE_SPECS[MODE_PACK_IDX_CHEST]["n_candidates"] == 50
assert PACKED_MODE_SPECS[MODE_PACK_IDX_CHEST]["bits_per_decision"] == 6
assert PACKED_MODE_SPECS[MODE_PACK_IDX_ECG]["n_candidates"] == 323
assert PACKED_MODE_SPECS[MODE_PACK_IDX_ECG]["bits_per_decision"] == 9


# ---------------------------------------------------------------------------
# LSB-First Bit Packing & Unpacking (Numba + Pure-Python Reference)
# ---------------------------------------------------------------------------

def pack_indices_lsb_py(indices: np.ndarray, bits: int) -> bytes:
    """Pure-Python reference implementation of LSB-first fixed-width bit packing (zero-padded tail)."""
    K = int(len(indices))
    n_bytes = (K * bits + 7) // 8
    out = bytearray(n_bytes)
    mask = (1 << bits) - 1
    bit_pos = 0
    for v in indices:
        iv = int(v)
        if iv < 0 or iv > mask:
            raise ValueError(f"Index {iv} out of range [0, {mask}] for {bits}-bit packing")
        rem = bits
        val = iv
        while rem > 0:
            byte_idx = bit_pos >> 3
            bit_off = bit_pos & 7
            take = min(rem, 8 - bit_off)
            out[byte_idx] |= (val & ((1 << take) - 1)) << bit_off
            val >>= take
            rem -= take
            bit_pos += take
    return bytes(out)


def unpack_indices_lsb_py(payload: bytes, K: int, bits: int) -> np.ndarray:
    """Pure-Python reference implementation of LSB-first fixed-width bit unpacking with zero-pad check."""
    total_bits = K * bits
    expected_bytes = (total_bits + 7) // 8
    if len(payload) != expected_bytes:
        raise ValueError(f"Packed payload length mismatch: got {len(payload)}, expected {expected_bytes}")
    rem_tail = total_bits & 7
    if rem_tail != 0:
        if (payload[-1] >> rem_tail) != 0:
            raise ValueError(f"Non-zero trailing padding bits in final byte: 0x{payload[-1]:02x} (rem_tail={rem_tail})")
    out = np.empty(K, dtype=np.int32)
    bit_pos = 0
    for k in range(K):
        val = 0
        got = 0
        rem = bits
        while rem > 0:
            byte_idx = bit_pos >> 3
            bit_off = bit_pos & 7
            take = min(rem, 8 - bit_off)
            chunk = (payload[byte_idx] >> bit_off) & ((1 << take) - 1)
            val |= chunk << got
            got += take
            rem -= take
            bit_pos += take
        out[k] = val
    return out


@njit
def _pack_indices_lsb_numba(indices, bits):
    K = len(indices)
    n_bytes = (K * bits + 7) // 8
    out = np.zeros(n_bytes, dtype=np.uint8)
    bit_pos = 0
    for k in range(K):
        val = int(indices[k])
        rem = bits
        while rem > 0:
            byte_idx = bit_pos >> 3
            bit_off = bit_pos & 7
            avail = 8 - bit_off
            take = rem if rem < avail else avail
            out[byte_idx] = np.uint8(out[byte_idx] | np.uint8((val & ((1 << take) - 1)) << bit_off))
            val >>= take
            rem -= take
            bit_pos += take
    return out


@njit
def _unpack_indices_lsb_numba(payload_u8, K, bits):
    out = np.empty(K, dtype=np.int32)
    bit_pos = 0
    for k in range(K):
        val = 0
        got = 0
        rem = bits
        while rem > 0:
            byte_idx = bit_pos >> 3
            bit_off = bit_pos & 7
            avail = 8 - bit_off
            take = rem if rem < avail else avail
            chunk = (int(payload_u8[byte_idx]) >> bit_off) & ((1 << take) - 1)
            val |= chunk << got
            got += take
            rem -= take
            bit_pos += take
        out[k] = val
    return out


def encode_packed_path_only(sh_path: np.ndarray, pack_mode: int) -> bytes:
    """
    Serialize 1D shared path `sh_path` (length K) using explicit 1-byte `pack_mode`
    + LSB-first fixed-width bit-packed indices (last byte zero-padded).
    """
    spec = PACKED_MODE_SPECS[pack_mode]
    lut = spec["lag_to_idx"]
    bits = spec["bits_per_decision"]
    p = np.asarray(sh_path, dtype=np.int32).reshape(-1)
    if p.size == 0:
        raise ValueError("Empty path")
    if int(p.min()) < 0 or int(p.max()) >= len(lut):
        raise ValueError(f"Lag out of frozen table range for mode 0x{pack_mode:02x}")
    idx = lut[p]
    if int(idx.min()) < 0:
        raise ValueError(f"Lag not present in frozen candidate table for mode 0x{pack_mode:02x}")
    payload_u8 = _pack_indices_lsb_numba(idx, bits)
    return bytes([pack_mode]) + payload_u8.tobytes()


def decode_path_r25(side_bytes: bytes, K: int) -> np.ndarray:
    """
    Standalone decoder for R25 shared path (P=1, length K).
    Supports legacy modes 0x00/0x01/0x02/0x04 and new packed modes 0x10/0x11/0x12.
    """
    if len(side_bytes) < 1:
        raise ValueError("Empty side_bytes")
    mode = side_bytes[0]
    if mode in (0, 1, 2, 4):
        arr = r02.decode_paths_u16_smart(side_bytes, 1, K, joint=False)
        return np.ascontiguousarray(arr[0], dtype=np.int32)
    if mode in PACKED_MODE_SPECS:
        spec = PACKED_MODE_SPECS[mode]
        bits = spec["bits_per_decision"]
        table = spec["candidates"]
        n_cands = spec["n_candidates"]
        total_bits = K * bits
        expected_bytes = (total_bits + 7) // 8
        payload = side_bytes[1:]
        if len(payload) != expected_bytes:
            raise ValueError(
                f"Mode 0x{mode:02x} side payload length mismatch: got {len(payload)}, expected {expected_bytes} (K={K}, bits={bits})"
            )
        rem_tail = total_bits & 7
        if rem_tail != 0 and (payload[-1] >> rem_tail) != 0:
            raise ValueError(
                f"Mode 0x{mode:02x} non-zero trailing padding bits: final_byte=0x{payload[-1]:02x}, rem_tail={rem_tail}"
            )
        payload_u8 = np.frombuffer(payload, dtype=np.uint8)
        idx = _unpack_indices_lsb_numba(payload_u8, K, bits)
        if int(idx.min()) < 0 or int(idx.max()) >= n_cands:
            raise ValueError(f"Mode 0x{mode:02x} unpacked index out of range [0, {n_cands - 1}]")
        return np.ascontiguousarray(table[idx], dtype=np.int32)
    raise ValueError(f"Unknown R25 shared path mode: 0x{mode:02x}")


def encode_path_old_and_new(sh_path: np.ndarray, dataset_pack_mode: int):
    """
    Given 1D shared path `sh_path` (length K):
      1. Serialize legacy R22 side_bytes (`side_old`, modes 0/1/2/4).
      2. Determine path type:
           - If all lags in {0, 1} (`n_long == 0`), offer 1-bit packed mode 0x10 (even for expanded!).
           - Otherwise (`n_long > 0`), offer dataset-specific frozen table mode (`dataset_pack_mode`).
      3. Serialize packed candidate `side_pack` and verify exact round-trip decode.
      4. Pick shortest of `(side_old, side_pack)`; ties keep `side_old` (strict `<`).
    """
    K = int(len(sh_path))
    side_old = r02.encode_paths_u16_smart(sh_path.reshape(1, K), joint=False)
    n_long = int(np.sum(sh_path > 1))
    if n_long == 0:
        path_type = "binary_0_1"
        pack_mode = MODE_PACK_BIN
    else:
        path_type = "long_lag"
        pack_mode = dataset_pack_mode

    side_pack = encode_packed_path_only(sh_path, pack_mode)
    dec_pack = decode_path_r25(side_pack, K)
    if not np.array_equal(sh_path, dec_pack):
        raise AssertionError(f"Packed path roundtrip FAILED for mode 0x{pack_mode:02x}, K={K}")

    if len(side_pack) < len(side_old):
        side_new = side_pack
        used_packed = 1
    else:
        side_new = side_old
        used_packed = 0

    return {
        "side_old": side_old,
        "side_pack": side_pack,
        "side_new": side_new,
        "path_type": path_type,
        "n_long": n_long,
        "old_mode": int(side_old[0]),
        "pack_mode": int(pack_mode),
        "new_mode": int(side_new[0]),
        "used_packed": used_packed,
    }


def pack_sli2_shared_huff(C: int, T: int, seg_len: int, side_bytes: bytes, res_bytes: bytes) -> bytes:
    """Pack complete 18-byte SLI2 header + side_bytes + Huffman res_bytes."""
    header = struct.pack(
        "<4sBBHIHI",
        r02.MAGIC_INT,
        r02.INT_M_SHARED_VAR,
        r02.ENT_BITLEN_HUFF,
        C,
        T,
        seg_len,
        len(side_bytes),
    )
    return header + side_bytes + res_bytes


def select_with_fb(blob_prim: bytes, blob_d1: bytes, blob_d2: bytes):
    """Exact R02/R15/R22 fallback rule: strict `<` in order 0xE0 primary -> 0xE1 d1 -> 0xE2 d2."""
    best_code = 0xE0
    best_blob = blob_prim
    if len(blob_d1) < len(best_blob):
        best_code = 0xE1
        best_blob = blob_d1
    if len(blob_d2) < len(best_blob):
        best_code = 0xE2
        best_blob = blob_d2
    return bytes([best_code]) + best_blob, int(best_code - 0xE0)


def decode_int_block_r25(blob: bytes) -> np.ndarray:
    """
    Standalone bit-exact decoder for R25 SLI2 blocks (both pre-fallback and post-fallback).
    Depends ONLY on `blob` and static `PACKED_MODE_SPECS` (no external metadata).
    """
    if len(blob) < 18:
        raise ValueError(f"Truncated SLI2 blob: {len(blob)} bytes")
    if blob[0] in (0xE0, 0xE1, 0xE2):
        return decode_int_block_r25(blob[1:])
    magic, method_id, ent_id, C, T, seg_len, side_len = struct.unpack("<4sBBHIHI", blob[:18])
    if magic != r02.MAGIC_INT:
        raise ValueError(f"Invalid SLI2 magic: {magic!r}")
    if 18 + side_len > len(blob):
        raise ValueError(f"Invalid side_len={side_len} for blob len={len(blob)}")
    side_bytes = blob[18:18 + side_len]
    res_bytes = blob[18 + side_len:]
    d = r02.decode_int_residuals(res_bytes, C, T, ent_id)
    if method_id == r02.INT_M_RAW:
        return d
    if method_id == r02.INT_M_DELTA1:
        return r02._decode_delta1_i16(d)
    if method_id == r02.INT_M_DELTA2:
        return r02._decode_delta2_i16(d)
    if method_id == r02.INT_M_SHARED_VAR:
        K = (T + seg_len - 1) // seg_len
        sh = decode_path_r25(side_bytes, K)
        lag_table = np.broadcast_to(sh.reshape(1, K), (C, K)).copy()
        return r02._invert_int_lag_predictor(d, lag_table, seg_len)
    raise ValueError(f"Unsupported method_id in R25 decoder: {method_id}")


def assert_raw_bytes_exact(orig: np.ndarray, rec: np.ndarray, label: str):
    if rec.dtype != np.int16 or rec.shape != orig.shape or orig.tobytes() != rec.tobytes():
        raise AssertionError(f"Bit-exact raw-bytes verification FAILED for {label}")

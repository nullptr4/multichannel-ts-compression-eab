"""
R02 Task 1: Testing R01's "low-18-bit incompressible white noise" inference on UCI HAR DEV ONLY.

Methodological corrections enforced:
  - Sum of marginal bit-plane entropies does NOT prove independence or white noise.
  - Gaussian RMSE log-ratio is NOT a general lossless upper bound and is NOT used here.
  - Only real, standalone-decodable, bit-exact verified achieved codelengths (bits/val)
    and explicit empirical limitations are reported.
  - ZERO test-set access: strictly uses UCI HAR dev_segments_meta (21 subjects, 600 segments).

Experiments on low 18 bits (bits 17..0, uncompressed = 18.000 bits/val) of
raw, adj_xor (L=1), m4_xor (M4_shared_var_S8), and adj_orddelta (6 raw IMU channels, float32):
  A. Exact 18-bit packing + general lossless compressors:
     - bitpack18 (tight 18-bit stream) + zstd(3,19), zlib(6), lzma(6), bz2(9)
     - plane18 (18 bit-planes transposed) + zstd(3), zlib(6), lzma(6)
     - split2b2 (8-bit + 8-bit + packed 2-bit planes) + zstd(3,19), zlib(6), lzma(6)
  B. Cross-time conditional coding (causal, standalone bit-exact):
     - Cross-time modular diff ((L_t - L_{t-1}) mod 2^18) & XOR diff + split2b2 zstd/lzma
     - Exact adaptive binary arithmetic coding (32-bit integer range/arithmetic coder in Numba):
       * bac_order0_plane (18 bit-plane marginal contexts)
       * bac_time_o4 (cross-time order-4 context per bit plane)
       * bac_time_nbr (cross-time + intra-word neighbor bit context)
       * bac_time_lag (cross-time adj + M4 lag-L bit context)
  C. Upper-14-bit conditioned exact decimal-lattice coding (testing intra-word dependence
     induced by UCI HAR's 7-significant-digit ASCII serialization; 100% bit-exact with escape
     for any off-grid value, zero unbilled tables).
  D. Bitwise-shuffled control (per-bit-plane independent permutation, 3 seeds: 201..203)
     and word-shuffled control (18-bit word temporal permutation, 3 seeds), preserving
     exact marginal bit-plane entropies to machine precision while breaking dependence.
"""

import json
import math
import os
import struct
import sys
import time
import zlib
import lzma
import bz2
from compression import zstd as std_zstd
import numpy as np
from numba import njit

# Paths (write ONLY inside real/r02/)
R02_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_DIR = os.path.dirname(R02_DIR)
DATA_DIR = os.path.join(REAL_DIR, "data")
SCRIPTS_R01_DIR = os.path.join(REAL_DIR, "scripts")
RESULTS_DIR = os.path.join(R02_DIR, "results")
LOGS_DIR = os.path.join(R02_DIR, "logs")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

sys.path.insert(0, SCRIPTS_R01_DIR)
from slc_codecs import (
    RES_XOR,
    RES_ORD_DELTA,
    float_to_ord_u,
    _apply_predictor_u32,
    _segment_costs_u32,
    _viterbi_lag_path,
)

LOW18_MASK = np.uint32(0x3FFFF)


# ---------------------------------------------------------------------------
# 1. Exact 18-bit Packers & Unpackers (0 redundancy: 18.000 bits/val raw)
# ---------------------------------------------------------------------------

@njit
def pack_bitpack18(vals_1d):
    """Tightly pack 18-bit integers (LSB-first or MSB-first) into exact ceil(18*N/8) bytes."""
    n = len(vals_1d)
    total_bits = n * 18
    n_bytes = (total_bits + 7) // 8
    out = np.zeros(n_bytes, dtype=np.uint8)
    bit_pos = 0
    for i in range(n):
        v = np.uint32(vals_1d[i]) & np.uint32(0x3FFFF)
        for b in range(17, -1, -1):
            if (v >> np.uint32(b)) & np.uint32(1):
                out[bit_pos >> 3] |= np.uint8(1 << (7 - (bit_pos & 7)))
            bit_pos += 1
    return out


@njit
def unpack_bitpack18(buf, n):
    out = np.zeros(n, dtype=np.uint32)
    bit_pos = 0
    for i in range(n):
        v = np.uint32(0)
        for b in range(17, -1, -1):
            if (int(buf[bit_pos >> 3]) >> (7 - (bit_pos & 7))) & 1:
                v |= np.uint32(1) << np.uint32(b)
            bit_pos += 1
        out[i] = v
    return out


def pack_plane18(vals_1d: np.ndarray) -> bytes:
    """Transpose into 18 separate bit-planes (bit 17..0), each np.packbits'd."""
    n = len(vals_1d)
    parts = []
    for b in range(17, -1, -1):
        bits = ((vals_1d >> np.uint32(b)) & np.uint32(1)).astype(np.uint8)
        parts.append(np.packbits(bits).tobytes())
    return b"".join(parts)


def unpack_plane18(buf: bytes, n: int) -> np.ndarray:
    pb = (n + 7) // 8
    out = np.zeros(n, dtype=np.uint32)
    for idx, b in enumerate(range(17, -1, -1)):
        chunk = np.frombuffer(buf, dtype=np.uint8, offset=idx * pb, count=pb)
        bits = np.unpackbits(chunk)[:n].astype(np.uint32)
        out |= bits << np.uint32(b)
    return out


def pack_split2b2(vals_1d: np.ndarray) -> bytes:
    """Split 18-bit values into 3 aligned planes: byte0 (bits 7..0), byte1 (bits 15..8), packed 2-bit (bits 17..16)."""
    n = len(vals_1d)
    b0 = (vals_1d & np.uint32(0xFF)).astype(np.uint8)
    b1 = ((vals_1d >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
    hi2 = ((vals_1d >> np.uint32(16)) & np.uint32(0x3)).astype(np.uint8)
    pad = (-n) % 4
    if pad:
        hi2_p = np.concatenate([hi2, np.zeros(pad, dtype=np.uint8)])
    else:
        hi2_p = hi2
    hi2_r = hi2_p.reshape(-1, 4)
    b2 = (hi2_r[:, 0] | (hi2_r[:, 1] << 2) | (hi2_r[:, 2] << 4) | (hi2_r[:, 3] << 6)).astype(np.uint8)
    return b0.tobytes() + b1.tobytes() + b2.tobytes()


def unpack_split2b2(buf: bytes, n: int) -> np.ndarray:
    b0 = np.frombuffer(buf, dtype=np.uint8, offset=0, count=n).astype(np.uint32)
    b1 = np.frombuffer(buf, dtype=np.uint8, offset=n, count=n).astype(np.uint32)
    n2 = (n + 3) // 4
    b2 = np.frombuffer(buf, dtype=np.uint8, offset=2 * n, count=n2)
    hi2 = np.empty(n2 * 4, dtype=np.uint32)
    hi2[0::4] = b2 & 0x3
    hi2[1::4] = (b2 >> 2) & 0x3
    hi2[2::4] = (b2 >> 4) & 0x3
    hi2[3::4] = (b2 >> 6) & 0x3
    return b0 | (b1 << np.uint32(8)) | (hi2[:n] << np.uint32(16))


# ---------------------------------------------------------------------------
# 2. Exact 32-bit Adaptive Binary Arithmetic Coder (Moffat-Neal-Witten, Numba)
# ---------------------------------------------------------------------------

@njit
def _bac_encode(bits, ctxs, n_ctx):
    """
    Exact bit-level adaptive binary arithmetic coder (32-bit state).
    bits: uint8 1D array of {0, 1}
    ctxs: int32 1D array in [0, n_ctx - 1]
    Returns packed uint8 byte array (standalone decodable given len(bits) and same causal ctx rule).
    """
    n = len(bits)
    # Allocate generous output buffer (worst case <= 2*n bits + context adaptation + 256B)
    out = np.zeros((n // 4) + n_ctx * 4 + 256, dtype=np.uint8)
    out_bit = 0

    c0 = np.ones(n_ctx, dtype=np.int32)
    c1 = np.ones(n_ctx, dtype=np.int32)

    low = np.uint64(0)
    high = np.uint64(0xFFFFFFFF)
    HALF = np.uint64(0x80000000)
    Q1 = np.uint64(0x40000000)
    Q3 = np.uint64(0xC0000000)
    MASK = np.uint64(0xFFFFFFFF)
    pending = 0

    for i in range(n):
        c = ctxs[i]
        cnt0 = c0[c]
        cnt1 = c1[c]
        tot = cnt0 + cnt1
        rng = (high - low) + np.uint64(1)
        mid = low + (rng * np.uint64(cnt0)) // np.uint64(tot) - np.uint64(1)

        bit = bits[i]
        if bit == 0:
            high = mid
            c0[c] = cnt0 + 1
        else:
            low = mid + np.uint64(1)
            c1[c] = cnt1 + 1

        if tot >= 16384:
            c0[c] = (c0[c] + 1) >> 1
            c1[c] = (c1[c] + 1) >> 1

        while True:
            if high < HALF:
                # emit 0, then pending 1s
                out_bit += 1  # 0 bit already zero in out
                while pending > 0:
                    out[out_bit >> 3] |= np.uint8(1 << (7 - (out_bit & 7)))
                    out_bit += 1
                    pending -= 1
            elif low >= HALF:
                # emit 1, then pending 0s
                out[out_bit >> 3] |= np.uint8(1 << (7 - (out_bit & 7)))
                out_bit += 1
                while pending > 0:
                    out_bit += 1
                    pending -= 1
                low -= HALF
                high -= HALF
            elif low >= Q1 and high < Q3:
                pending += 1
                low -= Q1
                high -= Q1
            else:
                break
            low = (low << np.uint64(1)) & MASK
            high = ((high << np.uint64(1)) | np.uint64(1)) & MASK

    # Flush final state
    pending += 1
    if low < Q1:
        out_bit += 1
        while pending > 0:
            out[out_bit >> 3] |= np.uint8(1 << (7 - (out_bit & 7)))
            out_bit += 1
            pending -= 1
    else:
        out[out_bit >> 3] |= np.uint8(1 << (7 - (out_bit & 7)))
        out_bit += 1
        while pending > 0:
            out_bit += 1
            pending -= 1

    n_bytes = (out_bit + 7) // 8
    return out[:n_bytes]


@njit
def _bac_decode_from_ctxs(data, ctxs, n_ctx):
    """
    Helper to verify exact arithmetic decoding when contexts are known causally.
    For causal contexts depending on decoded bits, dedicated causal decoders below are used!
    """
    n = len(ctxs)
    out_bits = np.zeros(n, dtype=np.uint8)
    n_bytes = len(data)
    c0 = np.ones(n_ctx, dtype=np.int32)
    c1 = np.ones(n_ctx, dtype=np.int32)

    low = np.uint64(0)
    high = np.uint64(0xFFFFFFFF)
    HALF = np.uint64(0x80000000)
    Q1 = np.uint64(0x40000000)
    Q3 = np.uint64(0xC0000000)
    MASK = np.uint64(0xFFFFFFFF)

    val = np.uint64(0)
    bit_pos = 0
    for _ in range(32):
        byte_idx = bit_pos >> 3
        b = 0
        if byte_idx < n_bytes:
            b = (int(data[byte_idx]) >> (7 - (bit_pos & 7))) & 1
        bit_pos += 1
        val = (val << np.uint64(1)) | np.uint64(b)

    for i in range(n):
        c = ctxs[i]
        cnt0 = c0[c]
        cnt1 = c1[c]
        tot = cnt0 + cnt1
        rng = (high - low) + np.uint64(1)
        mid = low + (rng * np.uint64(cnt0)) // np.uint64(tot) - np.uint64(1)

        if val <= mid:
            out_bits[i] = 0
            high = mid
            c0[c] = cnt0 + 1
        else:
            out_bits[i] = 1
            low = mid + np.uint64(1)
            c1[c] = cnt1 + 1

        if tot >= 16384:
            c0[c] = (c0[c] + 1) >> 1
            c1[c] = (c1[c] + 1) >> 1

        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                low -= HALF
                high -= HALF
                val -= HALF
            elif low >= Q1 and high < Q3:
                low -= Q1
                high -= Q1
                val -= Q1
            else:
                break
            low = (low << np.uint64(1)) & MASK
            high = ((high << np.uint64(1)) | np.uint64(1)) & MASK
            byte_idx = bit_pos >> 3
            b = 0
            if byte_idx < n_bytes:
                b = (int(data[byte_idx]) >> (7 - (bit_pos & 7))) & 1
            bit_pos += 1
            val = ((val << np.uint64(1)) | np.uint64(b)) & MASK

    return out_bits


@njit
def _causal_bac_encode_seg(low18, mode, lag_path, seg_len):
    """
    Standalone causal cross-time binary arithmetic encoder for low18 (C, T) uint32.
    mode:
      0: Order-0 per bit plane (18 contexts)
      1: Cross-time Order-4 per bit plane: ctx = (b, x[t-1,b], x[t-2,b], x[t-3,b], x[t-4,b]) (288 ctx)
      2: Cross-time + intra-word neighbor (MSB->LSB within low18):
         ctx = (b, x[t,b+1], x[t,b+2], x[t-1,b], x[t-1,b+1], x[t-1,b-1]) (576 ctx)
      3: Cross-time adj + lag-L + upper neighbor:
         ctx = (b, x[t-1,b], x[t-L,b], x[t,b+1], x[t-L,b+1]) (288 ctx)
    """
    C, T = low18.shape
    n_bits = C * T * 18
    bits = np.empty(n_bits, dtype=np.uint8)
    ctxs = np.empty(n_bits, dtype=np.int32)
    idx = 0
    if mode == 0:
        n_ctx = 18
        for c in range(C):
            for t in range(T):
                v = low18[c, t]
                for b in range(17, -1, -1):
                    bits[idx] = np.uint8((v >> np.uint32(b)) & np.uint32(1))
                    ctxs[idx] = b
                    idx += 1
    elif mode == 1:
        n_ctx = 18 * 16
        for c in range(C):
            for t in range(T):
                v = low18[c, t]
                v1 = low18[c, t - 1] if t >= 1 else np.uint32(0)
                v2 = low18[c, t - 2] if t >= 2 else np.uint32(0)
                v3 = low18[c, t - 3] if t >= 3 else np.uint32(0)
                v4 = low18[c, t - 4] if t >= 4 else np.uint32(0)
                for b in range(17, -1, -1):
                    ub = np.uint32(b)
                    bits[idx] = np.uint8((v >> ub) & np.uint32(1))
                    h = (
                        (((v1 >> ub) & np.uint32(1)) << np.uint32(3))
                        | (((v2 >> ub) & np.uint32(1)) << np.uint32(2))
                        | (((v3 >> ub) & np.uint32(1)) << np.uint32(1))
                        | ((v4 >> ub) & np.uint32(1))
                    )
                    ctxs[idx] = b * 16 + int(h)
                    idx += 1
    elif mode == 2:
        n_ctx = 18 * 32
        for c in range(C):
            for t in range(T):
                v = low18[c, t]
                v1 = low18[c, t - 1] if t >= 1 else np.uint32(0)
                for b in range(17, -1, -1):
                    ub = np.uint32(b)
                    bits[idx] = np.uint8((v >> ub) & np.uint32(1))
                    cur_p1 = (v >> np.uint32(b + 1)) & np.uint32(1) if b + 1 < 18 else np.uint32(0)
                    cur_p2 = (v >> np.uint32(b + 2)) & np.uint32(1) if b + 2 < 18 else np.uint32(0)
                    prv_0 = (v1 >> ub) & np.uint32(1)
                    prv_p1 = (v1 >> np.uint32(b + 1)) & np.uint32(1) if b + 1 < 18 else np.uint32(0)
                    prv_m1 = (v1 >> np.uint32(b - 1)) & np.uint32(1) if b - 1 >= 0 else np.uint32(0)
                    h = (cur_p1 << 4) | (cur_p2 << 3) | (prv_0 << 2) | (prv_p1 << 1) | prv_m1
                    ctxs[idx] = b * 32 + int(h)
                    idx += 1
    else:
        n_ctx = 18 * 16
        for c in range(C):
            for t in range(T):
                v = low18[c, t]
                v1 = low18[c, t - 1] if t >= 1 else np.uint32(0)
                L = int(lag_path[t // seg_len])
                vL = low18[c, t - L] if t >= L else v1
                for b in range(17, -1, -1):
                    ub = np.uint32(b)
                    bits[idx] = np.uint8((v >> ub) & np.uint32(1))
                    prv_0 = (v1 >> ub) & np.uint32(1)
                    lag_0 = (vL >> ub) & np.uint32(1)
                    cur_p1 = (v >> np.uint32(b + 1)) & np.uint32(1) if b + 1 < 18 else np.uint32(0)
                    lag_p1 = (vL >> np.uint32(b + 1)) & np.uint32(1) if b + 1 < 18 else np.uint32(0)
                    h = (prv_0 << 3) | (lag_0 << 2) | (cur_p1 << 1) | lag_p1
                    ctxs[idx] = b * 16 + int(h)
                    idx += 1
    return _bac_encode(bits, ctxs, n_ctx)


@njit
def _causal_bac_decode_seg(data, C, T, mode, lag_path, seg_len):
    """True causal decoder: computes each context ONLY from already-decoded bits."""
    out = np.zeros((C, T), dtype=np.uint32)
    n_bytes = len(data)
    if mode == 0:
        n_ctx = 18
    elif mode == 1 or mode == 3:
        n_ctx = 18 * 16
    else:
        n_ctx = 18 * 32

    c0 = np.ones(n_ctx, dtype=np.int32)
    c1 = np.ones(n_ctx, dtype=np.int32)

    low = np.uint64(0)
    high = np.uint64(0xFFFFFFFF)
    HALF = np.uint64(0x80000000)
    Q1 = np.uint64(0x40000000)
    Q3 = np.uint64(0xC0000000)
    MASK = np.uint64(0xFFFFFFFF)

    val = np.uint64(0)
    bit_pos = 0
    for _ in range(32):
        byte_idx = bit_pos >> 3
        b = 0
        if byte_idx < n_bytes:
            b = (int(data[byte_idx]) >> (7 - (bit_pos & 7))) & 1
        bit_pos += 1
        val = (val << np.uint64(1)) | np.uint64(b)

    for c in range(C):
        for t in range(T):
            v = np.uint32(0)
            v1 = out[c, t - 1] if t >= 1 else np.uint32(0)
            v2 = out[c, t - 2] if t >= 2 else np.uint32(0)
            v3 = out[c, t - 3] if t >= 3 else np.uint32(0)
            v4 = out[c, t - 4] if t >= 4 else np.uint32(0)
            if mode == 3:
                L = int(lag_path[t // seg_len])
                vL = out[c, t - L] if t >= L else v1
            else:
                vL = np.uint32(0)

            for b in range(17, -1, -1):
                ub = np.uint32(b)
                if mode == 0:
                    ctx = b
                elif mode == 1:
                    h = (
                        (((v1 >> ub) & np.uint32(1)) << np.uint32(3))
                        | (((v2 >> ub) & np.uint32(1)) << np.uint32(2))
                        | (((v3 >> ub) & np.uint32(1)) << np.uint32(1))
                        | ((v4 >> ub) & np.uint32(1))
                    )
                    ctx = b * 16 + int(h)
                elif mode == 2:
                    cur_p1 = (v >> np.uint32(b + 1)) & np.uint32(1) if b + 1 < 18 else np.uint32(0)
                    cur_p2 = (v >> np.uint32(b + 2)) & np.uint32(1) if b + 2 < 18 else np.uint32(0)
                    prv_0 = (v1 >> ub) & np.uint32(1)
                    prv_p1 = (v1 >> np.uint32(b + 1)) & np.uint32(1) if b + 1 < 18 else np.uint32(0)
                    prv_m1 = (v1 >> np.uint32(b - 1)) & np.uint32(1) if b - 1 >= 0 else np.uint32(0)
                    h = (cur_p1 << 4) | (cur_p2 << 3) | (prv_0 << 2) | (prv_p1 << 1) | prv_m1
                    ctx = b * 32 + int(h)
                else:
                    prv_0 = (v1 >> ub) & np.uint32(1)
                    lag_0 = (vL >> ub) & np.uint32(1)
                    cur_p1 = (v >> np.uint32(b + 1)) & np.uint32(1) if b + 1 < 18 else np.uint32(0)
                    lag_p1 = (vL >> np.uint32(b + 1)) & np.uint32(1) if b + 1 < 18 else np.uint32(0)
                    h = (prv_0 << 3) | (lag_0 << 2) | (cur_p1 << 1) | lag_p1
                    ctx = b * 16 + int(h)

                cnt0 = c0[ctx]
                cnt1 = c1[ctx]
                tot = cnt0 + cnt1
                rng = (high - low) + np.uint64(1)
                mid = low + (rng * np.uint64(cnt0)) // np.uint64(tot) - np.uint64(1)

                if val <= mid:
                    bit = np.uint32(0)
                    high = mid
                    c0[ctx] = cnt0 + 1
                else:
                    bit = np.uint32(1)
                    low = mid + np.uint64(1)
                    c1[ctx] = cnt1 + 1

                if tot >= 16384:
                    c0[ctx] = (c0[ctx] + 1) >> 1
                    c1[ctx] = (c1[ctx] + 1) >> 1

                if bit == 1:
                    v |= np.uint32(1) << ub

                while True:
                    if high < HALF:
                        pass
                    elif low >= HALF:
                        low -= HALF
                        high -= HALF
                        val -= HALF
                    elif low >= Q1 and high < Q3:
                        low -= Q1
                        high -= Q1
                        val -= Q1
                    else:
                        break
                    low = (low << np.uint64(1)) & MASK
                    high = ((high << np.uint64(1)) | np.uint64(1)) & MASK
                    byte_idx = bit_pos >> 3
                    rb = 0
                    if byte_idx < n_bytes:
                        rb = (int(data[byte_idx]) >> (7 - (bit_pos & 7))) & 1
                    bit_pos += 1
                    val = ((val << np.uint64(1)) | np.uint64(rb)) & MASK

            out[c, t] = v
    return out


# ---------------------------------------------------------------------------
# 3. Upper-14-bit Conditioned Exact 7-Sig-Fig Decimal-Lattice Codec (bit-exact!)
# ---------------------------------------------------------------------------

_DEC_LATTICE_CACHE = {}


def get_decimal7_lattice_for_hi14(hi14: int):
    """
    Deterministically enumerate ALL float32 values whose top 14 bits == hi14
    AND which equal float32(f"{x:.6e}") (exact 7-significant-digit decimal values).
    Computed purely from hi14 (ZERO table bytes stored in bitstream; decoder computes identically).
    Returns sorted uint32 array of low18 values on the 7-sig-fig grid, and a dict map low18 -> rank.
    """
    cached = _DEC_LATTICE_CACHE.get(hi14)
    if cached is not None:
        return cached

    sign_bit = (hi14 >> 13) & 1
    exp_bits = (hi14 >> 5) & 0xFF
    if exp_bits == 0 or exp_bits == 255:
        res = (np.empty(0, dtype=np.uint32), {})
        _DEC_LATTICE_CACHE[hi14] = res
        return res

    # Exact magnitude interval covered by this hi14
    u_lo = np.uint32((hi14 & 0x1FFF) << 18)
    u_hi = np.uint32(((hi14 & 0x1FFF) << 18) | 0x3FFFF)
    v_lo = float(np.array([u_lo], dtype=np.uint32).view(np.float32)[0])
    v_hi = float(np.array([u_hi], dtype=np.uint32).view(np.float32)[0])

    # Enumerate 7-sig-fig decimal numbers m * 10^(d-6) in [v_lo, v_hi]
    d_lo = int(math.floor(math.log10(v_lo)))
    d_hi = int(math.floor(math.log10(v_hi)))
    sign_mask = np.uint32(sign_bit << 31)
    target_hi14 = np.uint32(hi14)

    lows = []
    for d in range(d_lo, d_hi + 1):
        scale = 10.0 ** (d - 6)
        m_min = max(1_000_000, int(math.floor(v_lo / scale)) - 2)
        m_max = min(9_999_999, int(math.ceil(v_hi / scale)) + 2)
        if m_max < m_min:
            continue
        ms = np.arange(m_min, m_max + 1, dtype=np.int64)
        # Note: float(m) * 10^(d-6) -> float32 matches str->float->float32 for almost all m,
        # and to be 100% faithful to IEEE-754 decimal parsing we use float64 division/mul cleanly:
        if d - 6 >= 0:
            vals64 = ms.astype(np.float64) * (10.0 ** (d - 6))
        else:
            vals64 = ms.astype(np.float64) / (10.0 ** (6 - d))
        vals32 = vals64.astype(np.float32)
        u32 = vals32.view(np.uint32) | sign_mask
        ok = (u32 >> np.uint32(18)) == target_hi14
        if np.any(ok):
            lows.append(u32[ok] & LOW18_MASK)

    if lows:
        uniq = np.unique(np.concatenate(lows))
    else:
        uniq = np.empty(0, dtype=np.uint32)
    rank_map = {int(v): i for i, v in enumerate(uniq)}
    res = (uniq, rank_map)
    _DEC_LATTICE_CACHE[hi14] = res
    return res


@njit
def _uniform_range_encode(syms, radices):
    """
    Exact bit-level uniform-radix arithmetic/range coder (32-bit state).
    Encodes each integer syms[i] in [0, radices[i] - 1] in ~log2(radices[i]) bits.
    Exact bit-level inversion guaranteed.
    """
    n = len(syms)
    out = np.zeros(n * 3 + 64, dtype=np.uint8)
    out_bit = 0

    low = np.uint64(0)
    high = np.uint64(0xFFFFFFFF)
    HALF = np.uint64(0x80000000)
    Q1 = np.uint64(0x40000000)
    Q3 = np.uint64(0xC0000000)
    MASK = np.uint64(0xFFFFFFFF)
    pending = 0

    for i in range(n):
        rad = np.uint64(radices[i])
        if rad <= np.uint64(1):
            continue
        s = np.uint64(syms[i])
        rng = (high - low) + np.uint64(1)
        new_low = low + (rng * s) // rad
        new_high = low + (rng * (s + np.uint64(1))) // rad - np.uint64(1)
        low = new_low
        high = new_high

        while True:
            if high < HALF:
                out_bit += 1
                while pending > 0:
                    out[out_bit >> 3] |= np.uint8(1 << (7 - (out_bit & 7)))
                    out_bit += 1
                    pending -= 1
            elif low >= HALF:
                out[out_bit >> 3] |= np.uint8(1 << (7 - (out_bit & 7)))
                out_bit += 1
                while pending > 0:
                    out_bit += 1
                    pending -= 1
                low -= HALF
                high -= HALF
            elif low >= Q1 and high < Q3:
                pending += 1
                low -= Q1
                high -= Q1
            else:
                break
            low = (low << np.uint64(1)) & MASK
            high = ((high << np.uint64(1)) | np.uint64(1)) & MASK

    pending += 1
    if low < Q1:
        out_bit += 1
        while pending > 0:
            out[out_bit >> 3] |= np.uint8(1 << (7 - (out_bit & 7)))
            out_bit += 1
            pending -= 1
    else:
        out[out_bit >> 3] |= np.uint8(1 << (7 - (out_bit & 7)))
        out_bit += 1
        while pending > 0:
            out_bit += 1
            pending -= 1

    return out[: (out_bit + 7) // 8]


@njit
def _uniform_range_decode(data, radices):
    n = len(radices)
    out_syms = np.zeros(n, dtype=np.uint32)
    n_bytes = len(data)

    low = np.uint64(0)
    high = np.uint64(0xFFFFFFFF)
    HALF = np.uint64(0x80000000)
    Q1 = np.uint64(0x40000000)
    Q3 = np.uint64(0xC0000000)
    MASK = np.uint64(0xFFFFFFFF)

    val = np.uint64(0)
    bit_pos = 0
    for _ in range(32):
        byte_idx = bit_pos >> 3
        b = 0
        if byte_idx < n_bytes:
            b = (int(data[byte_idx]) >> (7 - (bit_pos & 7))) & 1
        bit_pos += 1
        val = (val << np.uint64(1)) | np.uint64(b)

    for i in range(n):
        rad = np.uint64(radices[i])
        if rad <= np.uint64(1):
            out_syms[i] = np.uint32(0)
            continue
        rng = (high - low) + np.uint64(1)
        # Find s such that low + (rng*s)//rad <= val <= low + (rng*(s+1))//rad - 1
        s = ((val - low + np.uint64(1)) * rad - np.uint64(1)) // rng
        if s >= rad:
            s = rad - np.uint64(1)
        # Verify/adjust by +/-1 against integer division rounding
        while low + (rng * s) // rad > val:
            s -= np.uint64(1)
        while s + np.uint64(1) < rad and low + (rng * (s + np.uint64(1))) // rad <= val:
            s += np.uint64(1)
        out_syms[i] = np.uint32(s)
        new_low = low + (rng * s) // rad
        new_high = low + (rng * (s + np.uint64(1))) // rad - np.uint64(1)
        low = new_low
        high = new_high

        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                low -= HALF
                high -= HALF
                val -= HALF
            elif low >= Q1 and high < Q3:
                low -= Q1
                high -= Q1
                val -= Q1
            else:
                break
            low = (low << np.uint64(1)) & MASK
            high = ((high << np.uint64(1)) | np.uint64(1)) & MASK
            byte_idx = bit_pos >> 3
            rb = 0
            if byte_idx < n_bytes:
                rb = (int(data[byte_idx]) >> (7 - (bit_pos & 7))) & 1
            bit_pos += 1
            val = ((val << np.uint64(1)) | np.uint64(rb)) & MASK

    return out_syms


def encode_low18_decimal7_cond_hi14(hi14_1d: np.ndarray, low18_1d: np.ndarray):
    """
    Standalone bit-exact encoder for low18 conditioned ONLY on known hi14 = u >> 18.
    Format:
      [4B len_flags_zstd][flags_zstd][4B len_ranks][ranks_stream][raw_escapes_bitpack18]
    Where flag=0 means on 7-sig-fig decimal lattice (coded in uniform radix K(hi14)),
    flag=1 means escape (coded as raw 18 bits).
    """
    n = len(low18_1d)
    flags = np.empty(n, dtype=np.uint8)
    ranks = []
    radices = []
    escapes = []

    for i in range(n):
        h = int(hi14_1d[i])
        lo = int(low18_1d[i])
        uniq, rmap = get_decimal7_lattice_for_hi14(h)
        rk = rmap.get(lo, -1)
        if rk >= 0:
            flags[i] = 0
            ranks.append(rk)
            radices.append(len(uniq))
        else:
            flags[i] = 1
            escapes.append(lo)

    # Encode flags with adaptive BAC (exact Order-0, handles all-0 in ~0 bits!)
    flag_ctxs = np.zeros(n, dtype=np.int32)
    flags_blob = _bac_encode(flags, flag_ctxs, 1).tobytes()

    if len(ranks) > 0:
        ranks_arr = np.array(ranks, dtype=np.uint32)
        rad_arr = np.array(radices, dtype=np.uint32)
        ranks_blob = _uniform_range_encode(ranks_arr, rad_arr).tobytes()
    else:
        ranks_blob = b""

    if len(escapes) > 0:
        esc_arr = np.array(escapes, dtype=np.uint32)
        esc_blob = pack_bitpack18(esc_arr).tobytes()
    else:
        esc_blob = b""

    blob = struct.pack("<II", len(flags_blob), len(ranks_blob)) + flags_blob + ranks_blob + esc_blob
    stats = {
        "on_grid_count": len(ranks),
        "escape_count": len(escapes),
        "on_grid_pct": 100.0 * len(ranks) / n if n > 0 else 0.0,
        "flags_bytes": len(flags_blob),
        "ranks_bytes": len(ranks_blob),
        "escapes_bytes": len(esc_blob),
        "total_bytes": len(blob),
        "bits_per_val": 8.0 * len(blob) / n if n > 0 else 0.0,
    }
    return blob, stats


def decode_low18_decimal7_cond_hi14(blob: bytes, hi14_1d: np.ndarray) -> np.ndarray:
    n = len(hi14_1d)
    len_f, len_r = struct.unpack("<II", blob[:8])
    flags_blob = np.frombuffer(blob, dtype=np.uint8, offset=8, count=len_f)
    ranks_blob = np.frombuffer(blob, dtype=np.uint8, offset=8 + len_f, count=len_r)
    esc_blob = np.frombuffer(blob, dtype=np.uint8, offset=8 + len_f + len_r)

    flag_ctxs = np.zeros(n, dtype=np.int32)
    flags = _bac_decode_from_ctxs(flags_blob, flag_ctxs, 1)

    on_idx = np.flatnonzero(flags == 0)
    esc_idx = np.flatnonzero(flags == 1)

    out = np.empty(n, dtype=np.uint32)
    if len(on_idx) > 0:
        rad_arr = np.empty(len(on_idx), dtype=np.uint32)
        uniq_list = []
        for j, i in enumerate(on_idx):
            uniq, _ = get_decimal7_lattice_for_hi14(int(hi14_1d[i]))
            rad_arr[j] = len(uniq)
            uniq_list.append(uniq)
        ranks = _uniform_range_decode(ranks_blob, rad_arr)
        for j, i in enumerate(on_idx):
            out[i] = uniq_list[j][ranks[j]]

    if len(esc_idx) > 0:
        escs = unpack_bitpack18(esc_blob, len(esc_idx))
        out[esc_idx] = escs

    return out


# ---------------------------------------------------------------------------
# 4. Shuffle Controls (Bitwise per-plane & Word-level temporal)
# ---------------------------------------------------------------------------

def bitwise_shuffle_low18(low18_list, seed: int):
    """Independently permute each of the 18 bit-planes within each segment (exact marginal entropy preserved)."""
    rng = np.random.default_rng(seed)
    out = []
    for arr in low18_list:
        C, T = arr.shape
        n = C * T
        flat = arr.reshape(-1)
        shuf = np.zeros(n, dtype=np.uint32)
        for b in range(18):
            bits = (flat >> np.uint32(b)) & np.uint32(1)
            perm = rng.permutation(n)
            shuf |= bits[perm] << np.uint32(b)
        out.append(shuf.reshape(C, T))
    return out


def word_shuffle_low18(low18_list, seed: int):
    """Permute entire 18-bit words across time within each channel (preserves intra-word bit joint dist)."""
    rng = np.random.default_rng(seed)
    out = []
    for arr in low18_list:
        C, T = arr.shape
        shuf = np.empty_like(arr)
        for c in range(C):
            shuf[c] = arr[c, rng.permutation(T)]
        out.append(shuf)
    return out


def marginal_bitplane_entropy_low18(low18_list):
    flat = np.concatenate([a.reshape(-1) for a in low18_list])
    n = len(flat)
    ents = []
    for b in range(17, -1, -1):
        p1 = int(np.count_nonzero((flat >> np.uint32(b)) & np.uint32(1))) / n
        p0 = 1.0 - p1
        h = 0.0
        if p1 > 0:
            h -= p1 * math.log2(p1)
        if p0 > 0:
            h -= p0 * math.log2(p0)
        ents.append(h)
    return float(sum(ents)), [round(e, 6) for e in ents]


# ---------------------------------------------------------------------------
# 5. Unified Evaluator for One Low-18-Bit Dataset Stream (100% Bit-Exact)
# ---------------------------------------------------------------------------

def eval_low18_suite(low18_list, lag_paths=None, hi14_list=None, run_decimal_cond=False, run_heavy=True):
    """
    Evaluate all exact lossless compressors on a list of (C, T) low18 arrays.
    Concatenates across segments for stream-level general compressors (with exact segment-count header
    not distorting per-value bits; we also verify 100% exact round-trip!).
    And evaluates segment-level causal cross-time BAC (billing every segment's exact byte stream).
    """
    flat_all = np.concatenate([a.reshape(-1) for a in low18_list])
    n_vals = len(flat_all)
    res = {"n_vals": int(n_vals)}

    # Check exact marginal entropy sum (diagnostic only, NOT an upper/lower bound)
    h_sum, h_planes = marginal_bitplane_entropy_low18(low18_list)
    res["marginal_bitplane_entropy_sum"] = h_sum

    # --- Group A: Exact 18-bit Packing + General Compressors ---
    # A1: tight bitpack18
    bp_arr = pack_bitpack18(flat_all)
    assert np.array_equal(unpack_bitpack18(bp_arr, n_vals), flat_all), "bitpack18 roundtrip failed!"
    bp_bytes = bp_arr.tobytes()
    res["raw_bitpack18_bval"] = 8.0 * len(bp_bytes) / n_vals

    def _bench_comp(name, raw_bytes, unpack_fn, comp_fn, decomp_fn, expect_arr):
        cbytes = comp_fn(raw_bytes)
        dbytes = decomp_fn(cbytes)
        rec = unpack_fn(dbytes)
        assert np.array_equal(rec, expect_arr), f"Bit-exact failed for {name}!"
        res[name] = round(8.0 * len(cbytes) / n_vals, 5)

    _bench_comp("bitpack18_zstd3", bp_bytes, lambda b: unpack_bitpack18(np.frombuffer(b, dtype=np.uint8), n_vals),
                lambda b: std_zstd.compress(b, level=3), std_zstd.decompress, flat_all)
    _bench_comp("bitpack18_zlib6", bp_bytes, lambda b: unpack_bitpack18(np.frombuffer(b, dtype=np.uint8), n_vals),
                lambda b: zlib.compress(b, level=6), zlib.decompress, flat_all)
    if run_heavy:
        _bench_comp("bitpack18_zstd19", bp_bytes, lambda b: unpack_bitpack18(np.frombuffer(b, dtype=np.uint8), n_vals),
                    lambda b: std_zstd.compress(b, level=19), std_zstd.decompress, flat_all)
        _bench_comp("bitpack18_lzma6", bp_bytes, lambda b: unpack_bitpack18(np.frombuffer(b, dtype=np.uint8), n_vals),
                    lambda b: lzma.compress(b, preset=6), lzma.decompress, flat_all)
        _bench_comp("bitpack18_bz2", bp_bytes, lambda b: unpack_bitpack18(np.frombuffer(b, dtype=np.uint8), n_vals),
                    lambda b: bz2.compress(b, compresslevel=9), bz2.decompress, flat_all)

    # A2: plane18 (18 separate bit-planes)
    pl_bytes = pack_plane18(flat_all)
    assert np.array_equal(unpack_plane18(pl_bytes, n_vals), flat_all), "plane18 roundtrip failed!"
    _bench_comp("plane18_zstd3", pl_bytes, lambda b: unpack_plane18(b, n_vals),
                lambda b: std_zstd.compress(b, level=3), std_zstd.decompress, flat_all)
    _bench_comp("plane18_zlib6", pl_bytes, lambda b: unpack_plane18(b, n_vals),
                lambda b: zlib.compress(b, level=6), zlib.decompress, flat_all)
    if run_heavy:
        _bench_comp("plane18_lzma6", pl_bytes, lambda b: unpack_plane18(b, n_vals),
                    lambda b: lzma.compress(b, preset=6), lzma.decompress, flat_all)

    # A3: split2b2 (8+8+2 byte-aligned planes)
    sp_bytes = pack_split2b2(flat_all)
    assert np.array_equal(unpack_split2b2(sp_bytes, n_vals), flat_all), "split2b2 roundtrip failed!"
    _bench_comp("split2b2_zstd3", sp_bytes, lambda b: unpack_split2b2(b, n_vals),
                lambda b: std_zstd.compress(b, level=3), std_zstd.decompress, flat_all)
    _bench_comp("split2b2_zlib6", sp_bytes, lambda b: unpack_split2b2(b, n_vals),
                lambda b: zlib.compress(b, level=6), zlib.decompress, flat_all)
    if run_heavy:
        _bench_comp("split2b2_zstd19", sp_bytes, lambda b: unpack_split2b2(b, n_vals),
                    lambda b: std_zstd.compress(b, level=19), std_zstd.decompress, flat_all)
        _bench_comp("split2b2_lzma6", sp_bytes, lambda b: unpack_split2b2(b, n_vals),
                    lambda b: lzma.compress(b, preset=6), lzma.decompress, flat_all)

    # --- Group B: Cross-Time Conditional Coding ---
    # B1: Cross-time modular diff ((L_t - L_{t-1}) mod 2^18) & XOR diff, per segment/channel
    mod_diffs = []
    xor_diffs = []
    for arr in low18_list:
        d_mod = np.empty_like(arr)
        d_mod[:, 0] = arr[:, 0]
        d_mod[:, 1:] = (arr[:, 1:] - arr[:, :-1]) & LOW18_MASK
        # Exact inverse check
        rec_mod = np.cumsum(d_mod, axis=1, dtype=np.uint32) & LOW18_MASK
        assert np.array_equal(rec_mod, arr), "mod18 diff invert failed!"
        mod_diffs.append(d_mod.reshape(-1))

        d_xor = np.empty_like(arr)
        d_xor[:, 0] = arr[:, 0]
        d_xor[:, 1:] = arr[:, 1:] ^ arr[:, :-1]
        # Exact inverse check
        rec_xor = np.empty_like(arr)
        rec_xor[:, 0] = d_xor[:, 0]
        for t in range(1, arr.shape[1]):
            rec_xor[:, t] = rec_xor[:, t - 1] ^ d_xor[:, t]
        assert np.array_equal(rec_xor, arr), "xor18 diff invert failed!"
        xor_diffs.append(d_xor.reshape(-1))

    mod_flat = np.concatenate(mod_diffs)
    xor_flat = np.concatenate(xor_diffs)
    sp_mod = pack_split2b2(mod_flat)
    sp_xor = pack_split2b2(xor_flat)
    _bench_comp("dt_mod18_split2b2_zstd3", sp_mod, lambda b: unpack_split2b2(b, n_vals),
                lambda b: std_zstd.compress(b, level=3), std_zstd.decompress, mod_flat)
    _bench_comp("dt_xor18_split2b2_zstd3", sp_xor, lambda b: unpack_split2b2(b, n_vals),
                lambda b: std_zstd.compress(b, level=3), std_zstd.decompress, xor_flat)
    if run_heavy:
        _bench_comp("dt_mod18_split2b2_lzma6", sp_mod, lambda b: unpack_split2b2(b, n_vals),
                    lambda b: lzma.compress(b, preset=6), lzma.decompress, mod_flat)
        _bench_comp("dt_xor18_split2b2_lzma6", sp_xor, lambda b: unpack_split2b2(b, n_vals),
                    lambda b: lzma.compress(b, preset=6), lzma.decompress, xor_flat)

    # B2: Exact causal adaptive Binary Arithmetic Coding (per-segment standalone streams + 4B len header)
    bac_modes = [(0, "bac_order0_plane"), (1, "bac_time_o4"), (2, "bac_time_nbr")]
    if lag_paths is not None:
        bac_modes.append((3, "bac_time_lagM4"))

    dummy_lag = np.ones(1, dtype=np.int32)
    for mode_id, mname in bac_modes:
        tot_bytes = 0
        for s_i, arr in enumerate(low18_list):
            lp = lag_paths[s_i] if (mode_id == 3 and lag_paths is not None) else dummy_lag
            enc = _causal_bac_encode_seg(arr, mode_id, lp, 8)
            dec = _causal_bac_decode_seg(enc, arr.shape[0], arr.shape[1], mode_id, lp, 8)
            assert np.array_equal(dec, arr), f"Causal BAC bit-exact failed for {mname} seg {s_i}!"
            tot_bytes += len(enc) + 4  # include 4B stream length framing per segment
        res[mname] = round(8.0 * tot_bytes / n_vals, 5)

    # --- Group C: Upper-14-bit Conditioned Exact 7-Sig-Fig Decimal-Lattice Codec ---
    if run_decimal_cond and hi14_list is not None:
        hi14_flat = np.concatenate([h.reshape(-1) for h in hi14_list])
        blob, dstats = encode_low18_decimal7_cond_hi14(hi14_flat, flat_all)
        rec = decode_low18_decimal7_cond_hi14(blob, hi14_flat)
        assert np.array_equal(rec, flat_all), "decimal7_cond_hi14 bit-exact failed!"
        res["dec7_cond_hi14_bval"] = round(dstats["bits_per_val"], 5)
        res["dec7_cond_hi14_on_grid_pct"] = round(dstats["on_grid_pct"], 4)
        res["dec7_cond_hi14_details"] = dstats

    return res


def main():
    t0 = time.time()
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=== R02 Task 1: Low-18-Bit Compressibility & Control Audit (UCI HAR DEV ONLY) ===")
    manifest = json.load(open(os.path.join(DATA_DIR, "data_manifest.json")))
    npz = np.load(os.path.join(DATA_DIR, "uci_har_dedup_segments.npz"))

    # Strict DEV-only assertion
    dev_meta = manifest["dev_segments_meta"]
    dev_subjects = sorted(set(s["subject"] for s in dev_meta))
    assert len(dev_subjects) == 21 and len(dev_meta) == 600, "Unexpected DEV split size!"
    log(f"[DEV ONLY] Loaded {len(dev_meta)} deduplicated segments across {len(dev_subjects)} dev subjects (ZERO test access).")

    # Warm up Numba functions
    _d = np.zeros((2, 16), dtype=np.uint32)
    _lp = np.ones(2, dtype=np.int32)
    _ = pack_bitpack18(_d.reshape(-1))
    _ = unpack_bitpack18(pack_bitpack18(_d.reshape(-1)), 32)
    _ = _causal_bac_decode_seg(_causal_bac_encode_seg(_d, 0, _lp, 8), 2, 16, 0, _lp, 8)
    _ = _uniform_range_decode(_uniform_range_encode(np.array([0, 1], dtype=np.uint32), np.array([3, 5], dtype=np.uint32)),
                              np.array([3, 5], dtype=np.uint32))
    log(f"Numba warmup done ({time.time() - t0:.2f}s).")

    # Precompute streams for all 600 dev segments (6 raw IMU channels, float32)
    # Using frozen R01 dev params for M4_S8: S=8, Lmin=20, Lmax=128, dp=(6.0, 15.0)
    raw_u_all = []
    hi14_all = []
    adj_xor_all = []
    m4_xor_all = []
    adj_ord_all = []
    m4_paths_all = []

    for s in dev_meta:
        key = f"dev_seg_{s['seg_id']:04d}_f32"
        assert key.startswith("dev_seg_"), "Attempted non-dev access!"
        x = npz[key][:6]  # 6 raw IMU channels
        C, T = x.shape
        u = np.ascontiguousarray(x.view(np.uint32))
        raw_u_all.append(u & LOW18_MASK)
        hi14_all.append(u >> np.uint32(18))

        K = (T + 7) // 8
        lt_adj = np.ones((C, K), dtype=np.int32)
        r1 = _apply_predictor_u32(u, lt_adj, 8, RES_XOR)
        adj_xor_all.append(r1 & LOW18_MASK)

        L_cap = min(128, T - 1)
        cand = np.unique(np.concatenate([np.array([1], dtype=np.int32), np.arange(min(20, L_cap), L_cap + 1, dtype=np.int32)]))
        costs = _segment_costs_u32(u, cand, 8, RES_XOR)
        path = _viterbi_lag_path(costs.sum(axis=1), cand, 6.0, 15.0)
        lt_m4 = np.broadcast_to(path.reshape(1, K), (C, K)).copy()
        r4 = _apply_predictor_u32(u, lt_m4, 8, RES_XOR)
        m4_xor_all.append(r4 & LOW18_MASK)
        m4_paths_all.append(path)

        u_ord = np.ascontiguousarray(float_to_ord_u(x))
        r1_ord = _apply_predictor_u32(u_ord, lt_adj, 8, RES_ORD_DELTA)
        adj_ord_all.append(r1_ord & LOW18_MASK)

    log(f"Precomputed low-18-bit streams for all 600 dev segments ({time.time() - t0:.2f}s).")

    # Scopes to evaluate: WALKING (most periodic), PERIODIC (3 gait activities), ALL (600 segments)
    scopes = [
        ("WALKING", [i for i, s in enumerate(dev_meta) if s["activity_name"] == "WALKING"]),
        ("PERIODIC", [i for i, s in enumerate(dev_meta) if s["is_periodic_activity"]]),
        ("ALL", list(range(len(dev_meta)))),
    ]

    streams = [
        ("raw", raw_u_all, True),
        ("adj_xor", adj_xor_all, False),
        ("m4_xor", m4_xor_all, False),
        ("adj_orddelta", adj_ord_all, False),
    ]

    all_results = {
        "dataset": "UCI HAR Inertial Signals DEV split ONLY (21 subjects, 600 segments, 6 raw IMU ch, float32)",
        "uncompressed_low18_bits_per_val": 18.0,
        "notes": [
            "All codelengths are achieved standalone-decodable bits/val with 100% bit-exact verification.",
            "Marginal bit-plane entropy sum is reported ONLY as a descriptive statistic, NOT as a compression bound or white-noise proof.",
            "Gaussian RMSE log-ratio is intentionally omitted as it is not a general lossless bound.",
        ],
        "scopes": {},
    }

    SHUF_SEEDS = [201, 202, 203]

    for scope_name, idxs in scopes:
        log(f"\n==================== SCOPE: {scope_name} ({len(idxs)} dev segments) ====================")
        scope_res = {"n_segments": len(idxs), "streams": {}}
        hi14_sub = [hi14_all[i] for i in idxs]
        paths_sub = [m4_paths_all[i] for i in idxs]

        for st_name, st_all, is_raw in streams:
            st_sub = [st_all[i] for i in idxs]
            t_s = time.time()
            orig_metrics = eval_low18_suite(
                st_sub,
                lag_paths=paths_sub,
                hi14_list=hi14_sub if is_raw else None,
                run_decimal_cond=is_raw,
                run_heavy=True,
            )

            # Bitwise-shuffled control (3 seeds) — exact same marginal bit-plane entropies
            bitshuf_runs = []
            for sd in SHUF_SEEDS:
                shuf_sub = bitwise_shuffle_low18(st_sub, seed=sd)
                # Verify exact marginal entropy preservation
                h_orig, _ = marginal_bitplane_entropy_low18(st_sub)
                h_shuf, _ = marginal_bitplane_entropy_low18(shuf_sub)
                assert abs(h_orig - h_shuf) < 1e-12, f"Bitwise shuffle altered marginal entropy: {h_orig} vs {h_shuf}"
                m_shuf = eval_low18_suite(
                    shuf_sub,
                    lag_paths=paths_sub,
                    hi14_list=hi14_sub if is_raw else None,
                    run_decimal_cond=is_raw,
                    run_heavy=(sd == SHUF_SEEDS[0]),  # run heavy lzma/zstd19/bz2 on seed 201 + fast on all 3
                )
                bitshuf_runs.append({"seed": sd, "metrics": m_shuf})

            # Word-shuffled control (1 seed on ALL, 3 seeds on WALKING/PERIODIC)
            w_seeds = SHUF_SEEDS if scope_name != "ALL" else [301]
            wordshuf_runs = []
            for sd in w_seeds:
                wshuf_sub = word_shuffle_low18(st_sub, seed=sd)
                m_wshuf = eval_low18_suite(
                    wshuf_sub,
                    lag_paths=paths_sub,
                    hi14_list=None,
                    run_decimal_cond=False,
                    run_heavy=(sd == w_seeds[0]),
                )
                wordshuf_runs.append({"seed": sd, "metrics": m_wshuf})

            # Aggregate bitwise-shuffled means
            common_keys = [k for k in orig_metrics if isinstance(orig_metrics[k], (int, float)) and k != "n_vals"]
            bitshuf_mean = {}
            for k in common_keys:
                vals = [r["metrics"][k] for r in bitshuf_runs if k in r["metrics"]]
                if vals:
                    bitshuf_mean[k] = {
                        "mean": round(float(np.mean(vals)), 5),
                        "std": round(float(np.std(vals)), 5),
                        "n_seeds": len(vals),
                    }

            wordshuf_mean = {}
            for k in common_keys:
                vals = [r["metrics"][k] for r in wordshuf_runs if k in r["metrics"]]
                if vals:
                    wordshuf_mean[k] = {
                        "mean": round(float(np.mean(vals)), 5),
                        "std": round(float(np.std(vals)), 5),
                        "n_seeds": len(vals),
                    }

            scope_res["streams"][st_name] = {
                "original": orig_metrics,
                "bitwise_shuffled_summary": bitshuf_mean,
                "bitwise_shuffled_runs": bitshuf_runs,
                "word_shuffled_summary": wordshuf_mean,
                "word_shuffled_runs": wordshuf_runs,
            }

            log(f"  [{scope_name:8s} | {st_name:12s}] n={orig_metrics['n_vals']} | H_marg_sum={orig_metrics['marginal_bitplane_entropy_sum']:.4f} ({time.time()-t_s:.1f}s)")
            log(
                f"    Pack+Comp: bp18_zstd3={orig_metrics['bitpack18_zstd3']:.4f} (bshuf={bitshuf_mean['bitpack18_zstd3']['mean']:.4f}), "
                f"bp18_lzma6={orig_metrics['bitpack18_lzma6']:.4f} (bshuf={bitshuf_mean['bitpack18_lzma6']['mean']:.4f}), "
                f"pl18_lzma6={orig_metrics['plane18_lzma6']:.4f} (bshuf={bitshuf_mean['plane18_lzma6']['mean']:.4f}), "
                f"sp2b2_zstd3={orig_metrics['split2b2_zstd3']:.4f} (bshuf={bitshuf_mean['split2b2_zstd3']['mean']:.4f}), "
                f"sp2b2_lzma6={orig_metrics['split2b2_lzma6']:.4f} (bshuf={bitshuf_mean['split2b2_lzma6']['mean']:.4f})"
            )
            log(
                f"    CrossTime: dt_mod_zstd3={orig_metrics['dt_mod18_split2b2_zstd3']:.4f}, "
                f"dt_mod_lzma6={orig_metrics['dt_mod18_split2b2_lzma6']:.4f}, "
                f"bac_o0={orig_metrics['bac_order0_plane']:.4f}, "
                f"bac_t4={orig_metrics['bac_time_o4']:.4f} (bshuf={bitshuf_mean['bac_time_o4']['mean']:.4f}), "
                f"bac_tnbr={orig_metrics['bac_time_nbr']:.4f} (bshuf={bitshuf_mean['bac_time_nbr']['mean']:.4f}), "
                f"bac_tlag={orig_metrics['bac_time_lagM4']:.4f} (bshuf={bitshuf_mean['bac_time_lagM4']['mean']:.4f})"
            )
            if is_raw:
                log(
                    f"    Hi14->Dec7: dec7_cond_hi14={orig_metrics['dec7_cond_hi14_bval']:.4f} b/val "
                    f"(on_grid={orig_metrics['dec7_cond_hi14_on_grid_pct']:.2f}%) vs "
                    f"bshuf={bitshuf_mean['dec7_cond_hi14_bval']['mean']:.4f} b/val "
                    f"(on_grid={bitshuf_mean['dec7_cond_hi14_on_grid_pct']['mean']:.2f}%)"
                )

        all_results["scopes"][scope_name] = scope_res

        # Incremental checkpoint save after each scope
        out_path = os.path.join(RESULTS_DIR, "task1_low18_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)

    all_results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = os.path.join(RESULTS_DIR, "task1_low18_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    log(f"\n[DONE] Task 1 completed in {time.time() - t0:.2f}s. All bit-exact assertions PASSED. Saved {out_path}")
    log_path = os.path.join(LOGS_DIR, "task1_low18_audit.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()

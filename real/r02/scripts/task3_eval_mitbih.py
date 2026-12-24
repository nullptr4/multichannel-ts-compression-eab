"""
R02 Task 3 (Part 2): Native Integer Multi-Channel Periodic Signal Benchmark
on PhysioNet MIT-BIH Arrhythmia Database (mitdb v1.0.0, native 11-bit ADC integer ECG, 2ch, 360 Hz).

Strict methodology:
  - Native integer ADC samples (int16 container, 11-bit ADC resolution; NOT artificially quantized float).
  - Strict subject isolation: 10 Dev subjects vs 10 Held-out Test subjects (0 overlap asserted).
  - Hyperparameters (seg_len, dp penalties) frozen on Dev subjects ONLY, then evaluated on Held-out Test.
  - Compares:
      * Raw native int16 + simple general compressors (zstd-3, zlib-6, lzma-6, bytesplit_zstd, bitlen_huff)
      * 1st-order integer diff (delta1) + (zstd-3, zlib-6, lzma-6, bytesplit_zstd, bitlen_huff)
      * 2nd-order integer diff (delta2) + (zstd-3, zlib-6, lzma-6, bytesplit_zstd, bitlen_huff)
      * Periodic integer alignment (M2a_fixed, M3_indep, M3_indep_joint, M4_shared) using exact integer
        differences x[t] - x[t-L] (with L=1 fallback / L in [140..460] covering ~47-154 bpm at 360 Hz),
        both without fallback and with identical per-block fallback to {delta1, delta2} (+1B billed selector),
        under both `bitlen_huff` and `bytesplit_zstd` backends.
  - 100% bit-exact assertions on EVERY block of EVERY method (0 failures tolerated).
  - Reports per-subject full-billed costs, subject-level paired statistics (Wilcoxon), and CPU encode/decode times.
"""

import csv
import json
import os
import struct
import sys
import time
import zlib
import lzma
from compression import zstd as std_zstd
import numpy as np
from numba import njit
from scipy.stats import wilcoxon

R02_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_DIR = os.path.dirname(R02_DIR)
SCRIPTS_R01_DIR = os.path.join(REAL_DIR, "scripts")
SCRIPTS_R02_DIR = os.path.join(R02_DIR, "scripts")
DATA_DIR = os.path.join(R02_DIR, "data", "mitdb")
RESULTS_DIR = os.path.join(R02_DIR, "results")
LOGS_DIR = os.path.join(R02_DIR, "logs")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

sys.path.insert(0, SCRIPTS_R01_DIR)
sys.path.insert(0, SCRIPTS_R02_DIR)

from slc_codecs import (
    _bitlen_u32,
    _pack_bitlen_payload_u32,
    _unpack_bitlen_payload_u32,
    _viterbi_lag_path,
    huff_decode_u8,
    huff_encode_u8,
)
from task3_download_mitbih import verify_wfdb_record

MAGIC_INT = b"SLI2"


# ---------------------------------------------------------------------------
# 1. Native Integer Exact Predictors & Cost Functions (Numba, int16 -> uint32 ZigZag)
# ---------------------------------------------------------------------------

@njit
def _zz_i32(v):
    s = np.int32(v)
    return np.uint32((s << 1) ^ (s >> 31))


@njit
def _unzz_i32(u):
    return np.int32((u >> np.uint32(1)) ^ np.uint32(-np.int32(u & np.uint32(1))))


@njit
def _encode_delta1_i16(x):
    """x: (C, T) int16 -> signed int16 exact diff (safe for 11/12-bit ADC: max diff <= 4095 << 32767)."""
    C, T = x.shape
    d = np.empty((C, T), dtype=np.int16)
    for c in range(C):
        d[c, 0] = x[c, 0]
        for t in range(1, T):
            d[c, t] = np.int16(np.int32(x[c, t]) - np.int32(x[c, t - 1]))
    return d


@njit
def _decode_delta1_i16(d):
    C, T = d.shape
    x = np.empty((C, T), dtype=np.int16)
    for c in range(C):
        x[c, 0] = d[c, 0]
        for t in range(1, T):
            x[c, t] = np.int16(np.int32(x[c, t - 1]) + np.int32(d[c, t]))
    return x


@njit
def _encode_delta2_i16(x):
    """x: (C, T) int16 -> 2nd-order exact diff: r[0]=x[0], r[1]=x[1]-x[0], r[t]=x[t]-2*x[t-1]+x[t-2]."""
    C, T = x.shape
    d = np.empty((C, T), dtype=np.int16)
    for c in range(C):
        d[c, 0] = x[c, 0]
        if T > 1:
            d[c, 1] = np.int16(np.int32(x[c, 1]) - np.int32(x[c, 0]))
        for t in range(2, T):
            pred = np.int32(2) * np.int32(x[c, t - 1]) - np.int32(x[c, t - 2])
            d[c, t] = np.int16(np.int32(x[c, t]) - pred)
    return d


@njit
def _decode_delta2_i16(d):
    C, T = d.shape
    x = np.empty((C, T), dtype=np.int16)
    for c in range(C):
        x[c, 0] = d[c, 0]
        if T > 1:
            x[c, 1] = np.int16(np.int32(x[c, 0]) + np.int32(d[c, 1]))
        for t in range(2, T):
            pred = np.int32(2) * np.int32(x[c, t - 1]) - np.int32(x[c, t - 2])
            x[c, t] = np.int16(pred + np.int32(d[c, t]))
    return x


@njit
def _int_segment_costs(x, cand_lags, seg_len):
    """
    x: (C, T) int16
    cand_lags: sorted int32 array; convention:
      L == 0 -> delta2 predictor (2*x[t-1] - x[t-2])
      L == 1 -> delta1 predictor (x[t-1])
      L >= 2 -> periodic lag predictor (x[t-L] if t >= L else x[t-1])
    Returns costs: (K, C, M) int64 of payload bit-length cost.
    """
    C, T = x.shape
    M = len(cand_lags)
    K = (T + seg_len - 1) // seg_len
    costs = np.zeros((K, C, M), dtype=np.int64)
    for k in range(K):
        t0 = k * seg_len
        t1 = min(T, t0 + seg_len)
        for c in range(C):
            for m_idx in range(M):
                L = int(cand_lags[m_idx])
                tot = 0
                for t in range(t0, t1):
                    if t == 0:
                        diff = np.int32(x[c, 0])
                    elif L == 0:
                        if t == 1:
                            diff = np.int32(x[c, 1]) - np.int32(x[c, 0])
                        else:
                            diff = np.int32(x[c, t]) - (np.int32(2) * np.int32(x[c, t - 1]) - np.int32(x[c, t - 2]))
                    else:
                        p = t - L if t >= L else t - 1
                        diff = np.int32(x[c, t]) - np.int32(x[c, p])
                    zz = _zz_i32(diff)
                    b = _bitlen_u32(zz)
                    tot += (b - 1) if b > 1 else 0
                costs[k, c, m_idx] = tot
    return costs


@njit
def _apply_int_lag_predictor(x, lag_table, seg_len):
    C, T = x.shape
    d = np.empty((C, T), dtype=np.int16)
    for c in range(C):
        for t in range(T):
            if t == 0:
                diff = np.int32(x[c, 0])
            else:
                L = int(lag_table[c, t // seg_len])
                if L == 0:
                    if t == 1:
                        diff = np.int32(x[c, 1]) - np.int32(x[c, 0])
                    else:
                        diff = np.int32(x[c, t]) - (np.int32(2) * np.int32(x[c, t - 1]) - np.int32(x[c, t - 2]))
                else:
                    p = t - L if t >= L else t - 1
                    diff = np.int32(x[c, t]) - np.int32(x[c, p])
            d[c, t] = np.int16(diff)
    return d


@njit
def _invert_int_lag_predictor(d, lag_table, seg_len):
    C, T = d.shape
    x = np.empty((C, T), dtype=np.int16)
    for c in range(C):
        for t in range(T):
            if t == 0:
                x[c, 0] = d[c, 0]
            else:
                L = int(lag_table[c, t // seg_len])
                if L == 0:
                    if t == 1:
                        x[c, 1] = np.int16(np.int32(x[c, 0]) + np.int32(d[c, 1]))
                    else:
                        pred = np.int32(2) * np.int32(x[c, t - 1]) - np.int32(x[c, t - 2])
                        x[c, t] = np.int16(pred + np.int32(d[c, t]))
                else:
                    p = t - L if t >= L else t - 1
                    x[c, t] = np.int16(np.int32(x[c, p]) + np.int32(d[c, t]))
    return x


# ---------------------------------------------------------------------------
# 2. Integer Residual Backends & Lag-Path Coding (Supports L up to 1024)
# ---------------------------------------------------------------------------

ENT_BITLEN_HUFF = 0
ENT_BYTESPLIT_ZSTD = 1
ENT_ZSTD = 2
ENT_ZLIB = 3
ENT_LZMA = 4


def encode_int_residuals(d_i16: np.ndarray, ent_id: int) -> bytes:
    C, T = d_i16.shape
    if ent_id == ENT_BITLEN_HUFF:
        # ZigZag int16 -> uint32 -> bitlen + implicit-MSB payload + Order-0 Huffman
        s = d_i16.reshape(-1).astype(np.int32)
        zz = np.ascontiguousarray(((s << 1) ^ (s >> 31)).astype(np.uint32))
        blens, payload = _pack_bitlen_payload_u32(zz)
        huff_bl = huff_encode_u8(blens)
        return struct.pack("<I", len(huff_bl)) + huff_bl + payload.tobytes()
    elif ent_id == ENT_BYTESPLIT_ZSTD:
        raw_b = np.ascontiguousarray(d_i16).view(np.uint8).reshape(C, T, 2)
        sp = np.ascontiguousarray(raw_b.transpose(2, 0, 1)).tobytes()
        return std_zstd.compress(sp, level=3)
    elif ent_id == ENT_ZSTD:
        return std_zstd.compress(np.ascontiguousarray(d_i16).tobytes(), level=3)
    elif ent_id == ENT_ZLIB:
        return zlib.compress(np.ascontiguousarray(d_i16).tobytes(), level=6)
    elif ent_id == ENT_LZMA:
        return lzma.compress(np.ascontiguousarray(d_i16).tobytes(), preset=6)
    else:
        raise ValueError(f"Unknown ent_id: {ent_id}")


def decode_int_residuals(buf: bytes, C: int, T: int, ent_id: int) -> np.ndarray:
    if ent_id == ENT_BITLEN_HUFF:
        hlen = struct.unpack("<I", buf[:4])[0]
        blens = huff_decode_u8(buf[4:4 + hlen], C * T)
        payload = np.frombuffer(buf, dtype=np.uint8, offset=4 + hlen)
        zz = _unpack_bitlen_payload_u32(blens, payload)
        s = (zz >> np.uint32(1)).astype(np.int32) ^ -(zz & np.uint32(1)).astype(np.int32)
        return s.astype(np.int16).reshape(C, T)
    elif ent_id == ENT_BYTESPLIT_ZSTD:
        sp = std_zstd.decompress(buf)
        arr = np.frombuffer(sp, dtype=np.uint8).reshape(2, C, T)
        unsp = np.ascontiguousarray(arr.transpose(1, 2, 0))
        return unsp.view(np.int16).reshape(C, T)
    elif ent_id == ENT_ZSTD:
        return np.frombuffer(std_zstd.decompress(buf), dtype=np.int16).reshape(C, T).copy()
    elif ent_id == ENT_ZLIB:
        return np.frombuffer(zlib.decompress(buf), dtype=np.int16).reshape(C, T).copy()
    elif ent_id == ENT_LZMA:
        return np.frombuffer(lzma.decompress(buf), dtype=np.int16).reshape(C, T).copy()
    else:
        raise ValueError(f"Unknown ent_id: {ent_id}")


def encode_paths_u16_smart(paths: np.ndarray, joint: bool = False) -> bytes:
    """
    Bit-exact encoder for (P, K) int32 lag paths with lags in [0, 65535].
    Handles large ECG lags (e.g. 140..460) cleanly!
      mode 0: raw uint16 + zstd(3) (transposed (K, P) if joint else (P, K))
      mode 1: init uint16 + temporal deltas (int16) -> zstd(3)
      mode 2: init uint16 + temporal deltas (ZigZag u8 if |d|<=127) -> Order-0 Huff
      mode 3 (joint & P>1): base path (row 0) via mode 2/1 + cross-channel diff (paths[1:] - paths[0]) -> Huff/zstd
    """
    P, K = paths.shape
    cands = []

    # Mode 0: transposed (K, P) uint16 -> zstd(3)
    arr_kp = np.ascontiguousarray(paths.T, dtype=np.uint16).tobytes()
    cands.append(b"\x00" + std_zstd.compress(arr_kp, level=3))

    if K > 1:
        init_b = paths[:, 0].astype(np.uint16).tobytes()
        dt = (paths[:, 1:] - paths[:, :-1]).astype(np.int16)
        dt_b = np.ascontiguousarray(dt.T if joint else dt, dtype=np.int16).tobytes()
        cands.append(b"\x01" + init_b + std_zstd.compress(dt_b, level=3))

        if int(np.max(np.abs(dt))) <= 127:
            d32 = dt.reshape(-1).astype(np.int32)
            zz = ((d32 << 1) ^ (d32 >> 31)).astype(np.uint8)
            cands.append(b"\x02" + init_b + huff_encode_u8(zz))

        # Mode 4: Escape-coded temporal delta Huffman (|d|<=126 -> zz in [0..252], escape 255 + int16)
        d_flat = dt.reshape(-1).astype(np.int32)
        sym = np.empty(len(d_flat), dtype=np.uint8)
        escs = []
        for i, v in enumerate(d_flat):
            if -126 <= v <= 126:
                sym[i] = np.uint8((v << 1) ^ (v >> 31))
            else:
                sym[i] = 255
                escs.append(int(v))
        h_sym = huff_encode_u8(sym)
        esc_b = np.array(escs, dtype=np.int16).tobytes()
        cands.append(b"\x04" + init_b + struct.pack("<H", len(h_sym)) + h_sym + esc_b)

    if joint and P > 1:
        # Mode 3: Base path (channel 0) + cross-channel diffs (ch1..P-1 minus ch0)
        base_b = encode_paths_u16_smart(paths[0:1, :], joint=False)
        dev = (paths[1:, :] - paths[0:1, :]).astype(np.int16)
        dev_flat = dev.reshape(-1).astype(np.int32)
        sym = np.empty(len(dev_flat), dtype=np.uint8)
        escs = []
        for i, v in enumerate(dev_flat):
            if -126 <= v <= 126:
                sym[i] = np.uint8((v << 1) ^ (v >> 31))
            else:
                sym[i] = 255
                escs.append(int(v))
        h_dev = huff_encode_u8(sym)
        esc_b = np.array(escs, dtype=np.int16).tobytes()
        cands.append(b"\x03" + struct.pack("<HH", len(base_b), len(h_dev)) + base_b + h_dev + esc_b)

    return min(cands, key=len)


def decode_paths_u16_smart(buf: bytes, P: int, K: int, joint: bool = False) -> np.ndarray:
    mode = buf[0]
    if mode == 0:
        arr = np.frombuffer(std_zstd.decompress(buf[1:]), dtype=np.uint16).reshape(K, P).T.astype(np.int32)
        return np.ascontiguousarray(arr)
    elif mode == 1:
        init = np.frombuffer(buf, dtype=np.uint16, offset=1, count=P).astype(np.int32)
        raw_dt = std_zstd.decompress(buf[1 + 2 * P:])
        if joint:
            dt = np.frombuffer(raw_dt, dtype=np.int16).reshape(K - 1, P).T.astype(np.int32)
        else:
            dt = np.frombuffer(raw_dt, dtype=np.int16).reshape(P, K - 1).astype(np.int32)
        out = np.empty((P, K), dtype=np.int32)
        out[:, 0] = init
        for k in range(1, K):
            out[:, k] = out[:, k - 1] + dt[:, k - 1]
        return out
    elif mode == 2:
        init = np.frombuffer(buf, dtype=np.uint16, offset=1, count=P).astype(np.int32)
        zz = huff_decode_u8(buf[1 + 2 * P:], P * (K - 1)).astype(np.int32)
        dt = ((zz >> 1) ^ -(zz & 1)).reshape(P, K - 1)
        out = np.empty((P, K), dtype=np.int32)
        out[:, 0] = init
        for k in range(1, K):
            out[:, k] = out[:, k - 1] + dt[:, k - 1]
        return out
    elif mode == 4:
        pos = 1
        init = np.frombuffer(buf, dtype=np.uint16, offset=pos, count=P).astype(np.int32)
        pos += 2 * P
        hlen = struct.unpack("<H", buf[pos:pos + 2])[0]
        pos += 2
        sym = huff_decode_u8(buf[pos:pos + hlen], P * (K - 1))
        pos += hlen
        escs = np.frombuffer(buf, dtype=np.int16, offset=pos).astype(np.int32)
        d_flat = np.empty(P * (K - 1), dtype=np.int32)
        ei = 0
        for i in range(len(sym)):
            s = int(sym[i])
            if s == 255:
                d_flat[i] = escs[ei]
                ei += 1
            else:
                d_flat[i] = (s >> 1) ^ -(s & 1)
        dt = d_flat.reshape(P, K - 1)
        out = np.empty((P, K), dtype=np.int32)
        out[:, 0] = init
        for k in range(1, K):
            out[:, k] = out[:, k - 1] + dt[:, k - 1]
        return out
    elif mode == 3:
        blen, hlen = struct.unpack("<HH", buf[1:5])
        pos = 5
        base = decode_paths_u16_smart(buf[pos:pos + blen], 1, K, joint=False)
        pos += blen
        sym = huff_decode_u8(buf[pos:pos + hlen], (P - 1) * K)
        pos += hlen
        escs = np.frombuffer(buf, dtype=np.int16, offset=pos).astype(np.int32)
        dev_flat = np.empty((P - 1) * K, dtype=np.int32)
        ei = 0
        for i in range(len(sym)):
            s = int(sym[i])
            if s == 255:
                dev_flat[i] = escs[ei]
                ei += 1
            else:
                dev_flat[i] = (s >> 1) ^ -(s & 1)
        dev = dev_flat.reshape(P - 1, K)
        out = np.empty((P, K), dtype=np.int32)
        out[0] = base[0]
        out[1:] = base[0:1, :] + dev
        return out
    else:
        raise ValueError(f"Unknown path mode: {mode}")


# ---------------------------------------------------------------------------
# 3. Full-Billed Native Integer Block Encoder & Standalone Decoder
# ---------------------------------------------------------------------------

INT_M_RAW = 0
INT_M_DELTA1 = 1
INT_M_DELTA2 = 2
INT_M_FIXED_PER = 3
INT_M_INDEP_VAR = 4
INT_M_INDEP_JOINT = 5
INT_M_SHARED_VAR = 6


def encode_int_block(
    x: np.ndarray,
    method_id: int,
    ent_id: int,
    seg_len: int = 32,
    lag_min: int = 140,
    lag_max: int = 460,
    dp_c: float = 6.0,
    dp_j: float = 15.0,
    include_delta2_in_cand: bool = True,
):
    assert x.ndim == 2 and x.dtype == np.int16
    C, T = x.shape
    K = (T + seg_len - 1) // seg_len
    side_bytes = b""

    if method_id == INT_M_RAW:
        d = x
    elif method_id == INT_M_DELTA1:
        d = _encode_delta1_i16(x)
    elif method_id == INT_M_DELTA2:
        d = _encode_delta2_i16(x)
    else:
        L_cap = min(lag_max, T - 1)
        per = np.arange(min(lag_min, L_cap), L_cap + 1, dtype=np.int32)
        if method_id == INT_M_FIXED_PER:
            cand = per
        else:
            prefix = np.array([0, 1], dtype=np.int32) if include_delta2_in_cand else np.array([1], dtype=np.int32)
            cand = np.unique(np.concatenate([prefix, per]))

        costs = _int_segment_costs(x, cand, seg_len)  # (K, C, M)
        if method_id == INT_M_FIXED_PER:
            best_L = int(cand[int(np.argmin(costs.sum(axis=(0, 1))))])
            lag_table = np.full((C, K), best_L, dtype=np.int32)
            side_bytes = struct.pack("<H", best_L)
        elif method_id in (INT_M_INDEP_VAR, INT_M_INDEP_JOINT):
            lag_table = np.empty((C, K), dtype=np.int32)
            for c in range(C):
                lag_table[c] = _viterbi_lag_path(costs[:, c, :], cand, dp_c, dp_j)
            side_bytes = encode_paths_u16_smart(lag_table, joint=(method_id == INT_M_INDEP_JOINT))
        elif method_id == INT_M_SHARED_VAR:
            sh_path = _viterbi_lag_path(costs.sum(axis=1), cand, dp_c, dp_j)
            lag_table = np.broadcast_to(sh_path.reshape(1, K), (C, K)).copy()
            side_bytes = encode_paths_u16_smart(sh_path.reshape(1, K), joint=False)
        else:
            raise ValueError(f"Unknown method_id: {method_id}")

        d = _apply_int_lag_predictor(x, lag_table, seg_len)

    res_bytes = encode_int_residuals(d, ent_id)
    # 18-byte header: magic(4) + method(1) + ent(1) + C(2) + T(4) + seg_len(2) + side_len(4)
    header = struct.pack("<4sBBHIHI", MAGIC_INT, method_id, ent_id, C, T, seg_len, len(side_bytes))
    blob = header + side_bytes + res_bytes
    bd = {
        "raw_bytes": int(x.nbytes),
        "total_bytes": int(len(blob)),
        "header_bytes": int(len(header)),
        "selector_bytes": 0,
        "side_bytes": int(len(side_bytes)),
        "residual_bytes": int(len(res_bytes)),
        "fell_back": 0,
    }
    return blob, bd


def encode_int_block_fb(x, method_id, ent_id, fb_mode="none", **kwargs):
    """Identical per-block fallback to {delta1, delta2} with explicit +1B billed selector."""
    b_prim, bd_prim = encode_int_block(x, method_id, ent_id, **kwargs)
    if fb_mode == "none":
        return b_prim, bd_prim

    best_code = 0xE0
    best_blob = b_prim
    best_bd = bd_prim
    fell_back = 0

    b_d1, bd_d1 = encode_int_block(x, INT_M_DELTA1, ent_id)
    if len(b_d1) < len(best_blob):
        best_code = 0xE1
        best_blob = b_d1
        best_bd = bd_d1
        fell_back = 1

    if fb_mode == "d1_d2":
        b_d2, bd_d2 = encode_int_block(x, INT_M_DELTA2, ent_id)
        if len(b_d2) < len(best_blob):
            best_code = 0xE2
            best_blob = b_d2
            best_bd = bd_d2
            fell_back = 2

    final_blob = bytes([best_code]) + best_blob
    return final_blob, {
        "raw_bytes": int(x.nbytes),
        "total_bytes": int(len(final_blob)),
        "header_bytes": int(best_bd["header_bytes"]),
        "selector_bytes": 1,
        "side_bytes": int(best_bd["side_bytes"]),
        "residual_bytes": int(best_bd["residual_bytes"]),
        "fell_back": fell_back,
    }


def decode_int_block(blob: bytes) -> np.ndarray:
    if blob[0] in (0xE0, 0xE1, 0xE2):
        return decode_int_block(blob[1:])
    magic, method_id, ent_id, C, T, seg_len, side_len = struct.unpack("<4sBBHIHI", blob[:18])
    assert magic == MAGIC_INT
    side_bytes = blob[18:18 + side_len]
    res_bytes = blob[18 + side_len:]
    d = decode_int_residuals(res_bytes, C, T, ent_id)
    if method_id == INT_M_RAW:
        return d
    elif method_id == INT_M_DELTA1:
        return _decode_delta1_i16(d)
    elif method_id == INT_M_DELTA2:
        return _decode_delta2_i16(d)
    K = (T + seg_len - 1) // seg_len
    if method_id == INT_M_FIXED_PER:
        best_L = struct.unpack("<H", side_bytes)[0]
        lag_table = np.full((C, K), best_L, dtype=np.int32)
    elif method_id in (INT_M_INDEP_VAR, INT_M_INDEP_JOINT):
        lag_table = decode_paths_u16_smart(side_bytes, C, K, joint=(method_id == INT_M_INDEP_JOINT))
    elif method_id == INT_M_SHARED_VAR:
        sh = decode_paths_u16_smart(side_bytes, 1, K, joint=False)
        lag_table = np.broadcast_to(sh, (C, K)).copy()
    else:
        raise ValueError(f"Unknown method_id: {method_id}")
    return _invert_int_lag_predictor(d, lag_table, seg_len)


def verify_int_exact(orig: np.ndarray, rec: np.ndarray) -> bool:
    return orig.dtype == rec.dtype and orig.shape == rec.shape and orig.tobytes() == rec.tobytes()


# ---------------------------------------------------------------------------
# 4. Data Slicing & Main Evaluation
# ---------------------------------------------------------------------------

def load_blocks_from_records(records_meta, block_len=4096, n_blocks_per_subj=16):
    """
    Uniformly sample `n_blocks_per_subj` non-overlapping blocks of length `block_len`
    across the 650,000-sample (~30 min) recording of each subject.
    """
    blocks = []
    for rmeta in records_meta:
        rec = rmeta["record"]
        hea = os.path.join(DATA_DIR, f"{rec}.hea")
        dat = os.path.join(DATA_DIR, f"{rec}.dat")
        hdr, sig = verify_wfdb_record(hea, dat)
        T_tot = sig.shape[1]
        stride = (T_tot - block_len) // max(1, n_blocks_per_subj - 1)
        assert stride >= block_len, "Overlapping blocks!"
        for bi in range(n_blocks_per_subj):
            st = bi * stride
            blk = np.ascontiguousarray(sig[:, st:st + block_len], dtype=np.int16)
            blocks.append({"subject": rec, "block_idx": bi, "start_sample": st, "x": blk})
    return blocks


def paired_stats_subjs(subj_a, subj_b):
    subjs = sorted(set(subj_a.keys()) & set(subj_b.keys()))
    diffs = [100.0 * (subj_a[s]["total_bytes"] - subj_b[s]["total_bytes"]) / subj_a[s]["total_bytes"] for s in subjs]
    arr = np.array(diffs, dtype=np.float64)
    wins = int(np.sum(arr > 0))
    ties = int(np.sum(arr == 0))
    losses = int(np.sum(arr < 0))
    if np.all(arr == 0) or len(arr) < 2:
        pval = 1.0
    else:
        try:
            pval = float(wilcoxon(arr, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            pval = float("nan")
    return {
        "n_subjects": len(subjs),
        "mean_saving_pct": round(float(np.mean(arr)), 4),
        "median_saving_pct": round(float(np.median(arr)), 4),
        "min_saving_pct": round(float(np.min(arr)), 4),
        "max_saving_pct": round(float(np.max(arr)), 4),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "wilcoxon_p": round(pval, 6) if not np.isnan(pval) else None,
    }


def main():
    t0 = time.time()
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=== R02 Task 3: Native Integer ECG Evaluation (PhysioNet MIT-BIH mitdb v1.0.0) ===")
    mpath = os.path.join(DATA_DIR, "mitdb_manifest.json")
    assert os.path.exists(mpath), f"Missing {mpath}; run task3_download_mitbih.py first!"
    manifest = json.load(open(mpath, encoding="utf-8"))

    dev_recs = manifest["dev_records"]
    test_recs = manifest["test_records"]
    dev_ids = {r["record"] for r in dev_recs}
    test_ids = {r["record"] for r in test_recs}
    assert len(dev_ids & test_ids) == 0, "Subject leakage between Dev and Test!"
    assert len(dev_recs) >= 2 and len(test_recs) >= 2, "Insufficient downloaded records!"

    log(f"Loaded manifest: Dev={sorted(dev_ids)} ({len(dev_recs)} subjects), Held-out Test={sorted(test_ids)} ({len(test_recs)} subjects), overlap=0.")

    BLOCK_LEN = 4096
    N_BLOCKS_PER_SUBJ = 32
    dev_blocks = load_blocks_from_records(dev_recs, BLOCK_LEN, N_BLOCKS_PER_SUBJ)
    test_blocks = load_blocks_from_records(test_recs, BLOCK_LEN, N_BLOCKS_PER_SUBJ)
    log(f"Sliced non-overlapping native int16 blocks (T={BLOCK_LEN}, C=2): Dev={len(dev_blocks)} blocks, Test={len(test_blocks)} blocks.")

    # Warm up Numba JIT
    _x0 = dev_blocks[0]["x"]
    for mid in (INT_M_RAW, INT_M_DELTA1, INT_M_DELTA2, INT_M_FIXED_PER, INT_M_INDEP_VAR, INT_M_INDEP_JOINT, INT_M_SHARED_VAR):
        _b, _ = encode_int_block(_x0, mid, ENT_BITLEN_HUFF, seg_len=64)
        assert verify_int_exact(_x0, decode_int_block(_b))
    log(f"Numba JIT warmup + bit-exact sanity passed ({time.time()-t0:.2f}s).")

    # Step 1: Quick Dev-only selection of seg_len (32 vs 64) & dp penalty for periodic ECG
    log("\n--- Step 1: Dev-Only Hyperparameter Selection (seg_len & dp penalty, ZERO test access) ---")
    dev_tune = []
    # Reference delta2 on dev
    dev_d2_bytes = 0
    for blk in dev_blocks:
        b, _ = encode_int_block(blk["x"], INT_M_DELTA2, ENT_BITLEN_HUFF)
        assert verify_int_exact(blk["x"], decode_int_block(b))
        dev_d2_bytes += len(b)
    dev_vals = sum(b["x"].size for b in dev_blocks)
    log(f"  [Dev Ref] delta2 + bitlen_huff: {8*dev_d2_bytes/dev_vals:.4f} bits/val ({dev_d2_bytes:,} B)")

    for seg_len in (32, 64, 128):
        for dp_c, dp_j in ((6.0, 15.0), (10.0, 25.0)):
            tb = 0
            for blk in dev_blocks:
                b, _ = encode_int_block_fb(
                    blk["x"], INT_M_SHARED_VAR, ENT_BITLEN_HUFF, fb_mode="d1_d2",
                    seg_len=seg_len, lag_min=140, lag_max=460, dp_c=dp_c, dp_j=dp_j, include_delta2_in_cand=True,
                )
                assert verify_int_exact(blk["x"], decode_int_block(b))
                tb += len(b)
            rec = {
                "seg_len": seg_len,
                "dp_c": dp_c,
                "dp_j": dp_j,
                "total_bytes": tb,
                "bits_per_val": round(8.0 * tb / dev_vals, 5),
                "vs_delta2_pct": round(100.0 * (dev_d2_bytes - tb) / dev_d2_bytes, 4),
            }
            dev_tune.append(rec)
            log(f"  [Dev Tune] M4_shared_fb(d1,d2) S={seg_len:3d} dp=({dp_c:4.1f},{dp_j:4.1f}): {rec['bits_per_val']:.4f} b/val ({rec['vs_delta2_pct']:+.2f}% vs delta2)")

    best_cfg = min(dev_tune, key=lambda r: r["total_bytes"])
    BEST_S = best_cfg["seg_len"]
    BEST_DPC = best_cfg["dp_c"]
    BEST_DPJ = best_cfg["dp_j"]
    log(f"Frozen on Dev ONLY: seg_len={BEST_S}, dp=({BEST_DPC}, {BEST_DPJ}), lag_range=[140, 460].")

    # Step 2: Comprehensive Evaluation on BOTH Dev and Locked Held-Out Test (subject-isolated)
    METHODS = [
        # Simple general compressors on raw native int16
        ("raw_zstd3", INT_M_RAW, ENT_ZSTD, "none", {}),
        ("raw_zlib6", INT_M_RAW, ENT_ZLIB, "none", {}),
        ("raw_lzma6", INT_M_RAW, ENT_LZMA, "none", {}),
        ("raw_bs_zstd3", INT_M_RAW, ENT_BYTESPLIT_ZSTD, "none", {}),
        ("raw_bl_huff", INT_M_RAW, ENT_BITLEN_HUFF, "none", {}),
        # 1st-order integer difference (delta1)
        ("delta1_zstd3", INT_M_DELTA1, ENT_ZSTD, "none", {}),
        ("delta1_zlib6", INT_M_DELTA1, ENT_ZLIB, "none", {}),
        ("delta1_lzma6", INT_M_DELTA1, ENT_LZMA, "none", {}),
        ("delta1_bs_zstd3", INT_M_DELTA1, ENT_BYTESPLIT_ZSTD, "none", {}),
        ("delta1_bl_huff", INT_M_DELTA1, ENT_BITLEN_HUFF, "none", {}),
        # 2nd-order integer difference (delta2)
        ("delta2_zstd3", INT_M_DELTA2, ENT_ZSTD, "none", {}),
        ("delta2_zlib6", INT_M_DELTA2, ENT_ZLIB, "none", {}),
        ("delta2_lzma6", INT_M_DELTA2, ENT_LZMA, "none", {}),
        ("delta2_bs_zstd3", INT_M_DELTA2, ENT_BYTESPLIT_ZSTD, "none", {}),
        ("delta2_bl_huff", INT_M_DELTA2, ENT_BITLEN_HUFF, "none", {}),
        # Periodic integer alignment + bitlen_huff (with identical d1/d2 fallback +1B selector)
        ("M2a_fixPer_bl_huff", INT_M_FIXED_PER, ENT_BITLEN_HUFF, "none", {"seg_len": BEST_S, "lag_min": 140, "lag_max": 460}),
        ("M2a_fixPer_fb_bl_huff", INT_M_FIXED_PER, ENT_BITLEN_HUFF, "d1_d2", {"seg_len": BEST_S, "lag_min": 140, "lag_max": 460}),
        ("M3_indep_bl_huff", INT_M_INDEP_VAR, ENT_BITLEN_HUFF, "none", {"seg_len": BEST_S, "lag_min": 140, "lag_max": 460, "dp_c": BEST_DPC, "dp_j": BEST_DPJ, "include_delta2_in_cand": True}),
        ("M3_indep_fb_bl_huff", INT_M_INDEP_VAR, ENT_BITLEN_HUFF, "d1_d2", {"seg_len": BEST_S, "lag_min": 140, "lag_max": 460, "dp_c": BEST_DPC, "dp_j": BEST_DPJ, "include_delta2_in_cand": True}),
        ("M3j_indep_fb_bl_huff", INT_M_INDEP_JOINT, ENT_BITLEN_HUFF, "d1_d2", {"seg_len": BEST_S, "lag_min": 140, "lag_max": 460, "dp_c": BEST_DPC, "dp_j": BEST_DPJ, "include_delta2_in_cand": True}),
        ("M4_shared_bl_huff", INT_M_SHARED_VAR, ENT_BITLEN_HUFF, "none", {"seg_len": BEST_S, "lag_min": 140, "lag_max": 460, "dp_c": BEST_DPC, "dp_j": BEST_DPJ, "include_delta2_in_cand": True}),
        ("M4_shared_fb_bl_huff", INT_M_SHARED_VAR, ENT_BITLEN_HUFF, "d1_d2", {"seg_len": BEST_S, "lag_min": 140, "lag_max": 460, "dp_c": BEST_DPC, "dp_j": BEST_DPJ, "include_delta2_in_cand": True}),
        # Periodic integer alignment + bytesplit_zstd3 (cross-backend check!)
        ("M3j_indep_fb_bs_zstd3", INT_M_INDEP_JOINT, ENT_BYTESPLIT_ZSTD, "d1_d2", {"seg_len": BEST_S, "lag_min": 140, "lag_max": 460, "dp_c": BEST_DPC, "dp_j": BEST_DPJ, "include_delta2_in_cand": True}),
        ("M4_shared_fb_bs_zstd3", INT_M_SHARED_VAR, ENT_BYTESPLIT_ZSTD, "d1_d2", {"seg_len": BEST_S, "lag_min": 140, "lag_max": 460, "dp_c": BEST_DPC, "dp_j": BEST_DPJ, "include_delta2_in_cand": True}),
        # Periodic integer alignment + zstd3 (plain int16 stream)
        ("M4_shared_fb_zstd3", INT_M_SHARED_VAR, ENT_ZSTD, "d1_d2", {"seg_len": BEST_S, "lag_min": 140, "lag_max": 460, "dp_c": BEST_DPC, "dp_j": BEST_DPJ, "include_delta2_in_cand": True}),
    ]

    total_checks = 0
    split_results = {}

    for split_name, blocks in [("dev", dev_blocks), ("test_heldout", test_blocks)]:
        log(f"\n==================== SPLIT: {split_name} ({len(blocks)} blocks, {len(set(b['subject'] for b in blocks))} subjects) ====================")
        s_summary = {}
        s_per_subj = {}
        subjs = sorted(set(b["subject"] for b in blocks))

        for mname, mid, ent_id, fb_mode, kw in METHODS:
            t_m = time.time()
            tb = rb = nv = sb = selb = resb = fb_cnt = 0
            by_subj = {s: {"total_bytes": 0, "side_bytes": 0, "selector_bytes": 0, "n_vals": 0, "fb_blocks": 0} for s in subjs}
            for blk in blocks:
                x = blk["x"]
                blob, bd = encode_int_block_fb(x, mid, ent_id, fb_mode=fb_mode, **kw)
                rec = decode_int_block(blob)
                assert verify_int_exact(x, rec), f"Bit-exact FAILED on {split_name} {mname} subj {blk['subject']} blk {blk['block_idx']}!"
                total_checks += 1
                tb += bd["total_bytes"]
                rb += bd["raw_bytes"]
                nv += x.size
                sb += bd["side_bytes"]
                selb += bd["selector_bytes"]
                resb += bd["residual_bytes"]
                if bd["fell_back"] > 0:
                    fb_cnt += 1
                    by_subj[blk["subject"]]["fb_blocks"] += 1
                by_subj[blk["subject"]]["total_bytes"] += bd["total_bytes"]
                by_subj[blk["subject"]]["side_bytes"] += bd["side_bytes"]
                by_subj[blk["subject"]]["selector_bytes"] += bd["selector_bytes"]
                by_subj[blk["subject"]]["n_vals"] += int(x.size)

            for s in subjs:
                by_subj[s]["bits_per_val"] = round(8.0 * by_subj[s]["total_bytes"] / by_subj[s]["n_vals"], 5)

            s_summary[mname] = {
                "n_blocks": len(blocks),
                "n_vals": nv,
                "raw_int16_bytes": rb,
                "native_12bit_packed_bytes": (nv * 3) // 2,
                "total_bytes": tb,
                "side_bytes": sb,
                "selector_bytes": selb,
                "residual_bytes": resb,
                "bits_per_val": round(8.0 * tb / nv, 5),
                "ratio_vs_int16": round(rb / tb, 4),
                "ratio_vs_fmt212_12bit": round(((nv * 3) / 2.0) / tb, 4),
                "fallback_blocks": fb_cnt,
                "fallback_pct": round(100.0 * fb_cnt / len(blocks), 2),
                "eval_sec": round(time.time() - t_m, 2),
            }
            s_per_subj[mname] = by_subj
            log(
                f"  {mname:24s} | {s_summary[mname]['bits_per_val']:7.4f} b/val | "
                f"ratio(i16)={s_summary[mname]['ratio_vs_int16']:.3f}x | "
                f"ratio(12b)={s_summary[mname]['ratio_vs_fmt212_12bit']:.3f}x | "
                f"side={sb:6d}B sel={selb:3d}B fb={s_summary[mname]['fallback_pct']:5.1f}% ({time.time()-t_m:.1f}s)"
            )

        # Paired subject-level comparisons
        pairs = [
            ("raw_bs_zstd3", "delta1_bs_zstd3"),
            ("raw_bs_zstd3", "delta2_bs_zstd3"),
            ("delta1_bl_huff", "delta2_bl_huff"),
            ("delta1_bl_huff", "M4_shared_fb_bl_huff"),
            ("delta2_bl_huff", "M4_shared_fb_bl_huff"),
            ("delta2_bl_huff", "M3j_indep_fb_bl_huff"),
            ("M3j_indep_fb_bl_huff", "M4_shared_fb_bl_huff"),
            ("delta2_bs_zstd3", "M4_shared_fb_bs_zstd3"),
            ("delta2_zstd3", "M4_shared_fb_zstd3"),
            ("delta2_lzma6", "M4_shared_fb_bl_huff"),
        ]
        paired = {}
        log(f"  --- Paired Subject Stats ({split_name}, n={len(subjs)} subjects) ---")
        for a, b in pairs:
            st = paired_stats_subjs(s_per_subj[a], s_per_subj[b])
            paired[f"{b}_vs_{a}"] = st
            log(
                f"    {b:24s} vs {a:20s}: mean={st['mean_saving_pct']:+.3f}% med={st['median_saving_pct']:+.3f}% "
                f"[{st['min_saving_pct']:+.2f}%, {st['max_saving_pct']:+.2f}%] W/T/L={st['wins']}/{st['ties']}/{st['losses']} p={st['wilcoxon_p']}"
            )

        split_results[split_name] = {
            "summary": s_summary,
            "paired_subject_comparisons": paired,
            "per_subject": s_per_subj,
        }

    # Step 3: Repeated CPU timing on Held-out Test blocks (3 reps)
    log("\n--- Step 3: Repeated CPU Encode & Decode+Readback Timing on Held-Out Test (3 reps) ---")
    test_xs = [b["x"] for b in test_blocks]
    raw_mb = sum(x.nbytes for x in test_xs) / (1024.0 * 1024.0)
    cpu_bench = {}
    for mname, mid, ent_id, fb_mode, kw in [
        ("raw_bs_zstd3", INT_M_RAW, ENT_BYTESPLIT_ZSTD, "none", {}),
        ("delta1_bl_huff", INT_M_DELTA1, ENT_BITLEN_HUFF, "none", {}),
        ("delta2_bl_huff", INT_M_DELTA2, ENT_BITLEN_HUFF, "none", {}),
        ("delta2_bs_zstd3", INT_M_DELTA2, ENT_BYTESPLIT_ZSTD, "none", {}),
        ("M3j_indep_fb_bl_huff", INT_M_INDEP_JOINT, ENT_BITLEN_HUFF, "d1_d2", {"seg_len": BEST_S, "lag_min": 140, "lag_max": 460, "dp_c": BEST_DPC, "dp_j": BEST_DPJ, "include_delta2_in_cand": True}),
        ("M4_shared_fb_bl_huff", INT_M_SHARED_VAR, ENT_BITLEN_HUFF, "d1_d2", {"seg_len": BEST_S, "lag_min": 140, "lag_max": 460, "dp_c": BEST_DPC, "dp_j": BEST_DPJ, "include_delta2_in_cand": True}),
    ]:
        enc_t = []
        dec_t = []
        for _ in range(3):
            te0 = time.perf_counter()
            blobs = [encode_int_block_fb(x, mid, ent_id, fb_mode=fb_mode, **kw)[0] for x in test_xs]
            te1 = time.perf_counter()
            enc_t.append(te1 - te0)

            td0 = time.perf_counter()
            sink = 0
            recs = []
            for b in blobs:
                r = decode_int_block(b)
                sink += int(r.sum())
                recs.append(r)
            td1 = time.perf_counter()
            dec_t.append(td1 - td0)
            for x, r in zip(test_xs, recs):
                assert verify_int_exact(x, r)
                total_checks += 1
        cpu_bench[mname] = {
            "raw_mb": round(raw_mb, 4),
            "encode_sec_median": round(float(np.median(enc_t)), 4),
            "encode_mb_s_median": round(float(raw_mb / np.median(enc_t)), 2),
            "decode_sec_median": round(float(np.median(dec_t)), 4),
            "decode_mb_s_median": round(float(raw_mb / np.median(dec_t)), 2),
            "encode_runs": [round(float(v), 4) for v in enc_t],
            "decode_runs": [round(float(v), 4) for v in dec_t],
        }
        log(
            f"  {mname:24s} | enc={cpu_bench[mname]['encode_sec_median']:.4f}s ({cpu_bench[mname]['encode_mb_s_median']:6.2f} MB/s) | "
            f"dec={cpu_bench[mname]['decode_sec_median']:.4f}s ({cpu_bench[mname]['decode_mb_s_median']:6.2f} MB/s)"
        )

    # Save per-subject CSV for Held-out Test + Dev
    csv_path = os.path.join(RESULTS_DIR, "task3_mitbih_per_subject.csv")
    csv_cols = [
        "raw_zstd3", "raw_bs_zstd3", "delta1_zstd3", "delta1_bl_huff",
        "delta2_zstd3", "delta2_bs_zstd3", "delta2_lzma6", "delta2_bl_huff",
        "M3j_indep_fb_bl_huff", "M4_shared_fb_bl_huff", "M4_shared_fb_bs_zstd3",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        hdr = ["split", "subject", "n_vals"]
        for c in csv_cols:
            hdr.extend([f"{c}_bytes", f"{c}_bval"])
        w.writerow(hdr)
        for sp in ("dev", "test_heldout"):
            subjs = sorted(split_results[sp]["per_subject"][csv_cols[0]].keys())
            for s in subjs:
                row = [sp, s, split_results[sp]["per_subject"][csv_cols[0]][s]["n_vals"]]
                for c in csv_cols:
                    d = split_results[sp]["per_subject"][c][s]
                    row.extend([d["total_bytes"], d["bits_per_val"]])
                w.writerow(row)

    out_obj = {
        "dataset": manifest["dataset"],
        "license": manifest["license"],
        "base_url": manifest["base_url"],
        "native_format": manifest["native_format"],
        "block_len": BLOCK_LEN,
        "blocks_per_subject": N_BLOCKS_PER_SUBJ,
        "dev_subjects": sorted(dev_ids),
        "test_subjects": sorted(test_ids),
        "frozen_dev_config": {"seg_len": BEST_S, "dp_c": BEST_DPC, "dp_j": BEST_DPJ, "lag_min": 140, "lag_max": 460},
        "dev_tuning": dev_tune,
        "splits": split_results,
        "cpu_bench_test_heldout": cpu_bench,
        "total_bit_exact_assertions_passed": total_checks,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = os.path.join(RESULTS_DIR, "task3_mitbih_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)

    log(f"\n[DONE] Task 3 MIT-BIH completed in {time.time()-t0:.2f}s. Total bit-exact assertions PASSED: {total_checks} (0 failures). Saved {out_path}")
    with open(os.path.join(LOGS_DIR, "task3_eval_mitbih.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()

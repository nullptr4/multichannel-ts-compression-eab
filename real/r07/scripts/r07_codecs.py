"""
R07 Core Codecs & Utilities (VLDB2: Disentangling Diff-Order Granularity vs Periodic Lag).

Strict boundaries:
  - Read-only reuse of R02/R01 codecs and MIT-BIH dev records [100, 101, 102] ONLY.
  - Self-contained, full-billed, bit-exact encoders & decoders for:
      1) Compact binary {0 (delta2), 1 (delta1)} path codec (Constant / Bitmap / Byte-RLE / Gamma-RLE,
         plus 1-byte joint XOR tag for C=2 per-column paths).
      2) Generalized segment cost kernel supporting arbitrary per-bitlen cost LUTs
         (original max(0, b-1) vs LORO Huffman / Shannon symbol code length + max(0, b-1)).
      3) Fast specialized binary {0, 1} segment cost, 2-state Viterbi DP, predictor & inverse.
      4) Optional compact small-alphabet (M <= 8) path codec & non-periodic local predictors
         (small lags and higher-order / damped local linear predictors) for Stage 3 controls.
  - All codecs emit standalone 18-byte-header streams (`SLR7`, matching `SLI2` header width)
    and are 100% bit-exact verified by standalone decoders.
"""

import hashlib
import os
import struct
import sys
from pathlib import Path

# Fix single-thread BLAS/OMP/Numba BEFORE importing numpy/numba when imported standalone
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np
from numba import njit

R07_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R07_DIR.parent
R01_SCRIPTS = REAL_DIR / "scripts"
R02_SCRIPTS = REAL_DIR / "r02" / "scripts"
MITDB_DIR = REAL_DIR / "r02" / "data" / "mitdb"

if str(R01_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R01_SCRIPTS))
if str(R02_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R02_SCRIPTS))

import slc_codecs as sc  # noqa: E402
import task3_eval_mitbih as e  # noqa: E402

DEV_RECORDS = ["100", "101", "102"]
BLOCK_LEN = 4096
BLOCKS_PER_SUBJ = 32

MAGIC_R07 = b"SLR7"

# Method IDs for SLR7 (disjoint from SLI2 or matching semantics)
R07_M_DELTA1 = 1
R07_M_DELTA2 = 2
R07_M_BIN01_SHARED = 10
R07_M_BIN01_PERCOL = 11
R07_M_SMALL_LAG_SHARED = 12
R07_M_SMALL_LAG_PERCOL = 13
R07_M_LOCAL_PRED_SHARED = 14
R07_M_LOCAL_PRED_PERCOL = 15

# Binary 1D path sub-modes (3 bits: 0..6)
BIN_MODE_CONST0 = 0
BIN_MODE_CONST1 = 1
BIN_MODE_BITMAP = 2
BIN_MODE_BYTERLE0 = 3
BIN_MODE_BYTERLE1 = 4
BIN_MODE_GAMMARLE0 = 5
BIN_MODE_GAMMARLE1 = 6

BIN_MODE_NAMES = {
    BIN_MODE_CONST0: "const0",
    BIN_MODE_CONST1: "const1",
    BIN_MODE_BITMAP: "bitmap",
    BIN_MODE_BYTERLE0: "byte_rle0",
    BIN_MODE_BYTERLE1: "byte_rle1",
    BIN_MODE_GAMMARLE0: "gamma_rle0",
    BIN_MODE_GAMMARLE1: "gamma_rle1",
}


# ---------------------------------------------------------------------------
# 1. Strict Dev-Only Data Loader (100, 101, 102 ONLY)
# ---------------------------------------------------------------------------

def load_dev_ecg_blocks():
    """Verify SHA-256 of 100/101/102 (.hea/.dat) ONLY and load the exact 96 dev blocks."""
    sha_map = {}
    for line in (MITDB_DIR / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            sha_map[parts[1]] = parts[0]

    verified_hashes = {}
    for rec in DEV_RECORDS:
        assert rec in ("100", "101", "102"), f"Forbidden record access: {rec}"
        for ext in (".hea", ".dat"):
            fname = rec + ext
            fpath = MITDB_DIR / fname
            h = hashlib.sha256(fpath.read_bytes()).hexdigest()
            assert h == sha_map[fname], f"SHA256 mismatch on {fname}"
            verified_hashes[fname] = h

    blocks = e.load_blocks_from_records(
        [{"record": r} for r in DEV_RECORDS],
        block_len=BLOCK_LEN,
        n_blocks_per_subj=BLOCKS_PER_SUBJ,
    )
    assert len(blocks) == 96, f"Expected 96 dev blocks, got {len(blocks)}"
    assert sorted({b["subject"] for b in blocks}) == DEV_RECORDS
    for b in blocks:
        assert b["x"].shape == (2, BLOCK_LEN) and b["x"].dtype == np.int16
    return blocks, verified_hashes


def verify_exact(orig: np.ndarray, rec: np.ndarray) -> bool:
    return orig.dtype == rec.dtype and orig.shape == rec.shape and orig.tobytes() == rec.tobytes()


# ---------------------------------------------------------------------------
# 2. Compact Binary Path Codec (Constant / Bitmap / Byte-RLE / Elias-Gamma RLE)
# ---------------------------------------------------------------------------

@njit
def _extract_runs_bin(bits):
    """Return (init_bit, runs_int32_array) for 1D uint8/int32 binary array."""
    K = len(bits)
    runs = np.empty(K, dtype=np.int32)
    init_bit = int(bits[0]) & 1
    cur = init_bit
    cnt = 1
    n_runs = 0
    for i in range(1, K):
        v = int(bits[i]) & 1
        if v == cur:
            cnt += 1
        else:
            runs[n_runs] = cnt
            n_runs += 1
            cur = v
            cnt = 1
    runs[n_runs] = cnt
    n_runs += 1
    return init_bit, runs[:n_runs]


@njit
def _pack_bitmap_1d(bits):
    K = len(bits)
    n_bytes = (K + 7) // 8
    out = np.zeros(n_bytes, dtype=np.uint8)
    for i in range(K):
        if bits[i] & 1:
            out[i >> 3] |= np.uint8(1 << (7 - (i & 7)))
    return out


@njit
def _unpack_bitmap_1d(buf, pos, K):
    n_bytes = (K + 7) // 8
    out = np.empty(K, dtype=np.int32)
    for i in range(K):
        b = buf[pos + (i >> 3)]
        out[i] = (int(b) >> (7 - (i & 7))) & 1
    return out, pos + n_bytes


@njit
def _encode_byte_rle(runs):
    """Each run r >= 1: if r <= 255 -> 1B (r-1); else 255 + uint16 LE r."""
    n_runs = len(runs)
    # First count output bytes
    sz = 0
    for i in range(n_runs):
        r = int(runs[i])
        sz += 1 if r <= 255 else 3
    out = np.empty(sz, dtype=np.uint8)
    p = 0
    for i in range(n_runs):
        r = int(runs[i])
        if r <= 255:
            out[p] = np.uint8(r - 1)
            p += 1
        else:
            out[p] = np.uint8(255)
            out[p + 1] = np.uint8(r & 0xFF)
            out[p + 2] = np.uint8((r >> 8) & 0xFF)
            p += 3
    return out


@njit
def _decode_byte_rle(buf, pos, K, init_bit):
    out = np.empty(K, dtype=np.int32)
    cur = init_bit
    w = 0
    p = pos
    while w < K:
        b = int(buf[p])
        p += 1
        if b < 255:
            r = b + 1
        else:
            r = int(buf[p]) | (int(buf[p + 1]) << 8)
            p += 2
        for _ in range(r):
            out[w] = cur
            w += 1
        cur ^= 1
    return out, p


@njit
def _encode_gamma_rle(runs):
    """Bit-packed Elias-Gamma encoding of positive run lengths r >= 1."""
    n_runs = len(runs)
    total_bits = 0
    for i in range(n_runs):
        r = int(runs[i])
        # bitlen of r >= 1
        bl = 0
        tmp = r
        while tmp > 0:
            tmp >>= 1
            bl += 1
        total_bits += 2 * bl - 1
    n_bytes = (total_bits + 7) // 8
    out = np.zeros(n_bytes, dtype=np.uint8)
    bp = 0
    for i in range(n_runs):
        r = int(runs[i])
        bl = 0
        tmp = r
        while tmp > 0:
            tmp >>= 1
            bl += 1
        # Emit (bl - 1) zeros
        bp += bl - 1
        # Emit bl bits of r (MSB first)
        for s in range(bl - 1, -1, -1):
            if (r >> s) & 1:
                out[bp >> 3] |= np.uint8(1 << (7 - (bp & 7)))
            bp += 1
    return out


@njit
def _decode_gamma_rle(buf, pos, K, init_bit):
    out = np.empty(K, dtype=np.int32)
    cur = init_bit
    w = 0
    bp = 0
    while w < K:
        zeros = 0
        while True:
            b = (int(buf[pos + (bp >> 3)]) >> (7 - (bp & 7))) & 1
            bp += 1
            if b == 1:
                break
            zeros += 1
        r = 1
        for _ in range(zeros):
            b = (int(buf[pos + (bp >> 3)]) >> (7 - (bp & 7))) & 1
            bp += 1
            r = (r << 1) | b
        for _ in range(r):
            out[w] = cur
            w += 1
        cur ^= 1
    n_bytes = (bp + 7) // 8
    return out, pos + n_bytes


def _encode_bin_stream_1d(bits_1d: np.ndarray):
    """
    Choose shortest among Constant, Bitmap, Byte-RLE, Elias-Gamma RLE for 1D binary array.
    Returns (mode_id: int in 0..6, payload: bytes).
    """
    init_bit, runs = _extract_runs_bin(bits_1d)
    if len(runs) == 1:
        return (BIN_MODE_CONST1 if init_bit == 1 else BIN_MODE_CONST0), b""

    bm = _pack_bitmap_1d(bits_1d)
    best_mode = BIN_MODE_BITMAP
    best_arr = bm

    brle = _encode_byte_rle(runs)
    if len(brle) < len(best_arr):
        best_mode = BIN_MODE_BYTERLE1 if init_bit == 1 else BIN_MODE_BYTERLE0
        best_arr = brle

    grle = _encode_gamma_rle(runs)
    if len(grle) < len(best_arr):
        best_mode = BIN_MODE_GAMMARLE1 if init_bit == 1 else BIN_MODE_GAMMARLE0
        best_arr = grle

    return best_mode, best_arr.tobytes()


def _decode_bin_stream_1d(buf_u8: np.ndarray, pos: int, K: int, mode: int):
    if mode == BIN_MODE_CONST0:
        return np.zeros(K, dtype=np.int32), pos
    elif mode == BIN_MODE_CONST1:
        return np.ones(K, dtype=np.int32), pos
    elif mode == BIN_MODE_BITMAP:
        return _unpack_bitmap_1d(buf_u8, pos, K)
    elif mode == BIN_MODE_BYTERLE0:
        return _decode_byte_rle(buf_u8, pos, K, 0)
    elif mode == BIN_MODE_BYTERLE1:
        return _decode_byte_rle(buf_u8, pos, K, 1)
    elif mode == BIN_MODE_GAMMARLE0:
        return _decode_gamma_rle(buf_u8, pos, K, 0)
    elif mode == BIN_MODE_GAMMARLE1:
        return _decode_gamma_rle(buf_u8, pos, K, 1)
    else:
        raise ValueError(f"Unknown binary path mode: {mode}")


def encode_bin_paths(paths: np.ndarray, allow_xor_joint: bool = True):
    """
    Encode (P, K) binary {0,1} paths with full decoder billing.
    Returns (side_bytes: bytes, meta: dict).
      - P == 1: 1-byte tag (mode in 0..6) + payload.
      - P == 2: 1-byte tag = (xor_flag << 6) | (m0 << 3) | m1 + payload0 + payload1.
                When allow_xor_joint=True, selects shortest of independent vs (col0, col0^col1).
      - P > 2:  general 1 byte per row (independent).
    """
    P, K = paths.shape
    if P == 1:
        m0, p0 = _encode_bin_stream_1d(paths[0])
        blob = bytes([m0]) + p0
        return blob, {"mode0": BIN_MODE_NAMES[m0], "xor_joint": 0}
    elif P == 2:
        m0, p0 = _encode_bin_stream_1d(paths[0])
        m1, p1 = _encode_bin_stream_1d(paths[1])
        tag_ind = (0 << 6) | (m0 << 3) | m1
        best_blob = bytes([tag_ind]) + p0 + p1
        best_meta = {"mode0": BIN_MODE_NAMES[m0], "mode1": BIN_MODE_NAMES[m1], "xor_joint": 0}
        if allow_xor_joint:
            xor_row = np.bitwise_xor(paths[0], paths[1])
            m1x, p1x = _encode_bin_stream_1d(xor_row)
            if len(p1x) < len(p1):
                tag_xor = (1 << 6) | (m0 << 3) | m1x
                best_blob = bytes([tag_xor]) + p0 + p1x
                best_meta = {"mode0": BIN_MODE_NAMES[m0], "mode1": BIN_MODE_NAMES[m1x], "xor_joint": 1}
        return best_blob, best_meta
    else:
        parts = []
        modes = []
        for r in range(P):
            mr, pr = _encode_bin_stream_1d(paths[r])
            parts.append(bytes([mr]) + pr)
            modes.append(BIN_MODE_NAMES[mr])
        return b"".join(parts), {"modes": modes, "xor_joint": 0}


def decode_bin_paths(buf: bytes, P: int, K: int) -> np.ndarray:
    buf_u8 = np.frombuffer(buf, dtype=np.uint8)
    out = np.empty((P, K), dtype=np.int32)
    if P == 1:
        m0 = int(buf_u8[0])
        row0, pos = _decode_bin_stream_1d(buf_u8, 1, K, m0)
        assert pos == len(buf_u8), f"Trailing bytes in binary path: {pos} != {len(buf_u8)}"
        out[0] = row0
        return out
    elif P == 2:
        tag = int(buf_u8[0])
        xor_flag = (tag >> 6) & 1
        m0 = (tag >> 3) & 7
        m1 = tag & 7
        row0, pos = _decode_bin_stream_1d(buf_u8, 1, K, m0)
        row1, pos = _decode_bin_stream_1d(buf_u8, pos, K, m1)
        assert pos == len(buf_u8), f"Trailing bytes in P=2 binary path: {pos} != {len(buf_u8)}"
        out[0] = row0
        if xor_flag:
            out[1] = np.bitwise_xor(row0, row1)
        else:
            out[1] = row1
        return out
    else:
        pos = 0
        for r in range(P):
            mr = int(buf_u8[pos])
            row, pos = _decode_bin_stream_1d(buf_u8, pos + 1, K, mr)
            out[r] = row
        assert pos == len(buf_u8)
        return out


# ---------------------------------------------------------------------------
# 3. Generalized LUT Segment Cost Kernels & Fast Binary {0,1} Kernels
# ---------------------------------------------------------------------------

def make_orig_cost_lut() -> np.ndarray:
    """Exact equivalent of original _int_segment_costs: max(0, b - 1)."""
    lut = np.zeros(33, dtype=np.float64)
    for b in range(2, 33):
        lut[b] = float(b - 1)
    return lut


@njit
def int_segment_costs_lut(x, cand_lags, seg_len, cost_lut):
    """
    Generalized _int_segment_costs with per-bitlen float64 cost_lut[b].
    cand_lags convention matches task3_eval_mitbih:
      L == 0 -> delta2 (2*x[t-1] - x[t-2])
      L == 1 -> delta1 (x[t-1])
      L >= 2 -> x[t-L] if t >= L else x[t-1]
    Returns costs: (K, C, M) float64.
    """
    C, T = x.shape
    M = len(cand_lags)
    K = (T + seg_len - 1) // seg_len
    costs = np.zeros((K, C, M), dtype=np.float64)
    for k in range(K):
        t0 = k * seg_len
        t1 = min(T, t0 + seg_len)
        for c in range(C):
            for m_idx in range(M):
                L = int(cand_lags[m_idx])
                tot = 0.0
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
                    zz = e._zz_i32(diff)
                    b = sc._bitlen_u32(zz)
                    tot += cost_lut[b]
                costs[k, c, m_idx] = tot
    return costs


@njit
def bin01_segment_costs_lut(x, seg_len, cost_lut):
    """
    Fast single-pass segment costs for candidate set {0 (delta2), 1 (delta1)}.
    Returns costs: (K, C, 2) float64 where [:, :, 0] = delta2, [:, :, 1] = delta1.
    """
    C, T = x.shape
    K = (T + seg_len - 1) // seg_len
    costs = np.zeros((K, C, 2), dtype=np.float64)
    for c in range(C):
        prev_x = np.int32(0)
        prev_d1 = np.int32(0)
        for k in range(K):
            t0 = k * seg_len
            t1 = min(T, t0 + seg_len)
            c0 = 0.0  # delta2
            c1 = 0.0  # delta1
            for t in range(t0, t1):
                cur_x = np.int32(x[c, t])
                if t == 0:
                    d1 = cur_x
                    d2 = cur_x
                elif t == 1:
                    d1 = cur_x - prev_x
                    d2 = d1
                else:
                    d1 = cur_x - prev_x
                    d2 = d1 - prev_d1
                prev_x = cur_x
                prev_d1 = d1
                zz0 = e._zz_i32(d2)
                b0 = sc._bitlen_u32(zz0)
                c0 += cost_lut[b0]
                zz1 = e._zz_i32(d1)
                b1 = sc._bitlen_u32(zz1)
                c1 += cost_lut[b1]
            costs[k, c, 0] = c0
            costs[k, c, 1] = c1
    return costs


@njit
def viterbi_binary(seg_costs_k2, switch_penalty):
    """
    Exact 2-state Viterbi DP for binary {0, 1} path.
    Tie-breaking matches slc_codecs._viterbi_lag_path (strict '<' favors state 0 on ties).
    """
    K = seg_costs_k2.shape[0]
    path = np.empty(K, dtype=np.int32)
    if switch_penalty <= 0.0:
        for k in range(K):
            path[k] = 1 if seg_costs_k2[k, 1] < seg_costs_k2[k, 0] else 0
        return path

    back = np.zeros((K, 2), dtype=np.int8)
    dp0 = seg_costs_k2[0, 0]
    dp1 = seg_costs_k2[0, 1]
    for k in range(1, K):
        # State 0: stay from 0 vs switch from 1
        stay0 = dp0
        sw0 = dp1 + switch_penalty
        if sw0 < stay0:
            n0 = sw0 + seg_costs_k2[k, 0]
            back[k, 0] = 1
        else:
            n0 = stay0 + seg_costs_k2[k, 0]
            back[k, 0] = 0
        # State 1: stay from 1 vs switch from 0
        stay1 = dp1
        sw1 = dp0 + switch_penalty
        if sw1 < stay1:
            n1 = sw1 + seg_costs_k2[k, 1]
            back[k, 1] = 0
        else:
            n1 = stay1 + seg_costs_k2[k, 1]
            back[k, 1] = 1
        dp0 = n0
        dp1 = n1

    cur = 1 if dp1 < dp0 else 0
    for k in range(K - 1, -1, -1):
        path[k] = cur
        cur = int(back[k, cur])
    return path


@njit
def apply_bin01_predictor(x, mode_table, seg_len):
    """
    Fast segment-loop binary predictor:
      mode_table[c, k] == 0 -> delta2 (2*x[t-1] - x[t-2])
      mode_table[c, k] == 1 -> delta1 (x[t-1])
    Bit-identical to task3_eval_mitbih._apply_int_lag_predictor for lags in {0, 1}.
    """
    C, T = x.shape
    K = (T + seg_len - 1) // seg_len
    d = np.empty((C, T), dtype=np.int16)
    for c in range(C):
        for k in range(K):
            t0 = k * seg_len
            t1 = min(T, t0 + seg_len)
            m = int(mode_table[c, k])
            if m == 1:
                for t in range(t0, t1):
                    if t == 0:
                        d[c, 0] = x[c, 0]
                    else:
                        d[c, t] = np.int16(np.int32(x[c, t]) - np.int32(x[c, t - 1]))
            else:
                for t in range(t0, t1):
                    if t == 0:
                        d[c, 0] = x[c, 0]
                    elif t == 1:
                        d[c, 1] = np.int16(np.int32(x[c, 1]) - np.int32(x[c, 0]))
                    else:
                        pred = np.int32(2) * np.int32(x[c, t - 1]) - np.int32(x[c, t - 2])
                        d[c, t] = np.int16(np.int32(x[c, t]) - pred)
    return d


@njit
def invert_bin01_predictor(d, mode_table, seg_len):
    """Exact inverse of apply_bin01_predictor."""
    C, T = d.shape
    K = (T + seg_len - 1) // seg_len
    x = np.empty((C, T), dtype=np.int16)
    for c in range(C):
        for k in range(K):
            t0 = k * seg_len
            t1 = min(T, t0 + seg_len)
            m = int(mode_table[c, k])
            if m == 1:
                for t in range(t0, t1):
                    if t == 0:
                        x[c, 0] = d[c, 0]
                    else:
                        x[c, t] = np.int16(np.int32(x[c, t - 1]) + np.int32(d[c, t]))
            else:
                for t in range(t0, t1):
                    if t == 0:
                        x[c, 0] = d[c, 0]
                    elif t == 1:
                        x[c, 1] = np.int16(np.int32(x[c, 0]) + np.int32(d[c, 1]))
                    else:
                        pred = np.int32(2) * np.int32(x[c, t - 1]) - np.int32(x[c, t - 2])
                        x[c, t] = np.int16(pred + np.int32(d[c, t]))
    return x


# ---------------------------------------------------------------------------
# 4. Compact Small-Alphabet Path Codec (M <= 8) & Non-Periodic Local Predictors
#    (Used for Stage 3 optional stretch controls)
# ---------------------------------------------------------------------------

# Local non-periodic predictors (exact integer):
#   0: delta2        pred = 2*x[t-1] - x[t-2]
#   1: delta1        pred = x[t-1]
#   2: damped_d2     pred = (3*x[t-1] - x[t-2]) >> 1   (= x[t-1] + 0.5*(x[t-1]-x[t-2]))
#   3: delta3        pred = 3*x[t-1] - 3*x[t-2] + x[t-3]
#   4: mean2         pred = (x[t-1] + x[t-2]) >> 1
#   5: damped_d2_75  pred = (7*x[t-1] - 3*x[t-2]) >> 2 (= x[t-1] + 0.75*(x[t-1]-x[t-2]))

@njit
def local_pred_segment_costs_lut(x, pred_ids, seg_len, cost_lut):
    C, T = x.shape
    M = len(pred_ids)
    K = (T + seg_len - 1) // seg_len
    costs = np.zeros((K, C, M), dtype=np.float64)
    for k in range(K):
        t0 = k * seg_len
        t1 = min(T, t0 + seg_len)
        for c in range(C):
            for m_idx in range(M):
                pid = int(pred_ids[m_idx])
                tot = 0.0
                for t in range(t0, t1):
                    if t == 0:
                        diff = np.int32(x[c, 0])
                    elif t == 1 or pid == 1:
                        diff = np.int32(x[c, t]) - np.int32(x[c, t - 1])
                    elif pid == 0:
                        pred = np.int32(2) * np.int32(x[c, t - 1]) - np.int32(x[c, t - 2])
                        diff = np.int32(x[c, t]) - pred
                    elif pid == 2:
                        pred = (np.int32(3) * np.int32(x[c, t - 1]) - np.int32(x[c, t - 2])) >> np.int32(1)
                        diff = np.int32(x[c, t]) - pred
                    elif pid == 3:
                        if t == 2:
                            pred = np.int32(2) * np.int32(x[c, 1]) - np.int32(x[c, 0])
                        else:
                            pred = (
                                np.int32(3) * np.int32(x[c, t - 1])
                                - np.int32(3) * np.int32(x[c, t - 2])
                                + np.int32(x[c, t - 3])
                            )
                        diff = np.int32(x[c, t]) - pred
                    elif pid == 4:
                        pred = (np.int32(x[c, t - 1]) + np.int32(x[c, t - 2])) >> np.int32(1)
                        diff = np.int32(x[c, t]) - pred
                    elif pid == 5:
                        pred = (np.int32(7) * np.int32(x[c, t - 1]) - np.int32(3) * np.int32(x[c, t - 2])) >> np.int32(2)
                        diff = np.int32(x[c, t]) - pred
                    else:
                        diff = np.int32(x[c, t]) - np.int32(x[c, t - 1])
                    zz = e._zz_i32(diff)
                    b = sc._bitlen_u32(zz)
                    tot += cost_lut[b]
                costs[k, c, m_idx] = tot
    return costs


@njit
def apply_local_predictor(x, pred_table, seg_len):
    C, T = x.shape
    K = (T + seg_len - 1) // seg_len
    d = np.empty((C, T), dtype=np.int16)
    for c in range(C):
        for k in range(K):
            t0 = k * seg_len
            t1 = min(T, t0 + seg_len)
            pid = int(pred_table[c, k])
            for t in range(t0, t1):
                if t == 0:
                    diff = np.int32(x[c, 0])
                elif t == 1 or pid == 1:
                    diff = np.int32(x[c, t]) - np.int32(x[c, t - 1])
                elif pid == 0:
                    pred = np.int32(2) * np.int32(x[c, t - 1]) - np.int32(x[c, t - 2])
                    diff = np.int32(x[c, t]) - pred
                elif pid == 2:
                    pred = (np.int32(3) * np.int32(x[c, t - 1]) - np.int32(x[c, t - 2])) >> np.int32(1)
                    diff = np.int32(x[c, t]) - pred
                elif pid == 3:
                    if t == 2:
                        pred = np.int32(2) * np.int32(x[c, 1]) - np.int32(x[c, 0])
                    else:
                        pred = (
                            np.int32(3) * np.int32(x[c, t - 1])
                            - np.int32(3) * np.int32(x[c, t - 2])
                            + np.int32(x[c, t - 3])
                        )
                    diff = np.int32(x[c, t]) - pred
                elif pid == 4:
                    pred = (np.int32(x[c, t - 1]) + np.int32(x[c, t - 2])) >> np.int32(1)
                    diff = np.int32(x[c, t]) - pred
                elif pid == 5:
                    pred = (np.int32(7) * np.int32(x[c, t - 1]) - np.int32(3) * np.int32(x[c, t - 2])) >> np.int32(2)
                    diff = np.int32(x[c, t]) - pred
                else:
                    diff = np.int32(x[c, t]) - np.int32(x[c, t - 1])
                d[c, t] = np.int16(diff)
    return d


@njit
def invert_local_predictor(d, pred_table, seg_len):
    C, T = d.shape
    K = (T + seg_len - 1) // seg_len
    x = np.empty((C, T), dtype=np.int16)
    for c in range(C):
        for k in range(K):
            t0 = k * seg_len
            t1 = min(T, t0 + seg_len)
            pid = int(pred_table[c, k])
            for t in range(t0, t1):
                if t == 0:
                    x[c, 0] = d[c, 0]
                elif t == 1 or pid == 1:
                    x[c, t] = np.int16(np.int32(x[c, t - 1]) + np.int32(d[c, t]))
                elif pid == 0:
                    pred = np.int32(2) * np.int32(x[c, t - 1]) - np.int32(x[c, t - 2])
                    x[c, t] = np.int16(pred + np.int32(d[c, t]))
                elif pid == 2:
                    pred = (np.int32(3) * np.int32(x[c, t - 1]) - np.int32(x[c, t - 2])) >> np.int32(1)
                    x[c, t] = np.int16(pred + np.int32(d[c, t]))
                elif pid == 3:
                    if t == 2:
                        pred = np.int32(2) * np.int32(x[c, 1]) - np.int32(x[c, 0])
                    else:
                        pred = (
                            np.int32(3) * np.int32(x[c, t - 1])
                            - np.int32(3) * np.int32(x[c, t - 2])
                            + np.int32(x[c, t - 3])
                        )
                    x[c, t] = np.int16(pred + np.int32(d[c, t]))
                elif pid == 4:
                    pred = (np.int32(x[c, t - 1]) + np.int32(x[c, t - 2])) >> np.int32(1)
                    x[c, t] = np.int16(pred + np.int32(d[c, t]))
                elif pid == 5:
                    pred = (np.int32(7) * np.int32(x[c, t - 1]) - np.int32(3) * np.int32(x[c, t - 2])) >> np.int32(2)
                    x[c, t] = np.int16(pred + np.int32(d[c, t]))
                else:
                    x[c, t] = np.int16(np.int32(x[c, t - 1]) + np.int32(d[c, t]))
    return x


@njit
def viterbi_uniform_switch(seg_costs, cand_vals, switch_penalty):
    """Exact Viterbi DP where any state change costs switch_penalty (0 for staying)."""
    K, M = seg_costs.shape
    path = np.empty(K, dtype=np.int32)
    if switch_penalty <= 0.0:
        for k in range(K):
            best_j = 0
            best_v = seg_costs[k, 0]
            for j in range(1, M):
                if seg_costs[k, j] < best_v:
                    best_v = seg_costs[k, j]
                    best_j = j
            path[k] = cand_vals[best_j]
        return path

    dp = np.empty((K, M), dtype=np.float64)
    back = np.zeros((K, M), dtype=np.int32)
    for j in range(M):
        dp[0, j] = seg_costs[0, j]
    for k in range(1, K):
        best_prev_v = dp[k - 1, 0]
        best_prev_i = 0
        for i in range(1, M):
            if dp[k - 1, i] < best_prev_v:
                best_prev_v = dp[k - 1, i]
                best_prev_i = i
        for j in range(M):
            stay = dp[k - 1, j]
            sw = best_prev_v + switch_penalty
            if sw < stay:
                dp[k, j] = sw + seg_costs[k, j]
                back[k, j] = best_prev_i
            else:
                dp[k, j] = stay + seg_costs[k, j]
                back[k, j] = j
    cur = 0
    best_last = dp[K - 1, 0]
    for j in range(1, M):
        if dp[K - 1, j] < best_last:
            best_last = dp[K - 1, j]
            cur = j
    for k in range(K - 1, -1, -1):
        path[k] = cand_vals[cur]
        cur = back[k, cur]
    return path


def encode_small_paths(paths: np.ndarray) -> bytes:
    """
    Compact bit-exact encoder for (P, K) small-alphabet paths with values in [0..15]:
      mode 0: constant single value (2B: [0x00, val])
      mode 1: fixed-width bitpack (2-bit if max<=3 else 3-bit if max<=7 else 4-bit)
      mode 2: Order-0 Huffman on u8 values
      mode 3: RLE of (val, run_len) pairs (1B packed if val<16 and run<=16, else escape)
    """
    flat = np.ascontiguousarray(paths.reshape(-1), dtype=np.uint8)
    n = len(flat)
    cands = []
    if int(flat.min()) == int(flat.max()):
        return bytes([0, int(flat[0])])

    mx = int(flat.max())
    if mx <= 3:
        # 2 bits per symbol
        nb = (n * 2 + 7) // 8
        out = bytearray(nb)
        for i in range(n):
            bp = i * 2
            out[bp >> 3] |= int(flat[i]) << (6 - (bp & 7))
        cands.append(bytes([1, 2]) + bytes(out))
    elif mx <= 7:
        # 3 bits per symbol
        nb = (n * 3 + 7) // 8
        out = bytearray(nb)
        for i in range(n):
            v = int(flat[i])
            bp = i * 3
            for b in range(2, -1, -1):
                if (v >> b) & 1:
                    out[bp >> 3] |= 1 << (7 - (bp & 7))
                bp += 1
        cands.append(bytes([1, 3]) + bytes(out))
    else:
        nb = (n + 1) // 2
        out = bytearray(nb)
        for i in range(n):
            if (i & 1) == 0:
                out[i >> 1] |= (int(flat[i]) & 0xF) << 4
            else:
                out[i >> 1] |= int(flat[i]) & 0xF
        cands.append(bytes([1, 4]) + bytes(out))

    # Mode 2: Huffman u8
    cands.append(b"\x02" + sc.huff_encode_u8(flat))

    # Mode 3: (val, run_len) RLE: if val < 16 and 1 <= r <= 15 -> 1B (val<<4)|(r), else (val<<4)|0 + u16 r
    rle_out = bytearray([3])
    cur = int(flat[0])
    cnt = 1
    for i in range(1, n):
        v = int(flat[i])
        if v == cur:
            cnt += 1
        else:
            if cnt <= 15:
                rle_out.append((cur << 4) | cnt)
            else:
                rle_out.append(cur << 4)
                rle_out.extend(struct.pack("<H", cnt))
            cur = v
            cnt = 1
    if cnt <= 15:
        rle_out.append((cur << 4) | cnt)
    else:
        rle_out.append(cur << 4)
        rle_out.extend(struct.pack("<H", cnt))
    cands.append(bytes(rle_out))

    return min(cands, key=len)


def decode_small_paths(buf: bytes, P: int, K: int) -> np.ndarray:
    n = P * K
    mode = buf[0]
    if mode == 0:
        return np.full((P, K), buf[1], dtype=np.int32)
    elif mode == 1:
        bw = buf[1]
        data = buf[2:]
        out = np.empty(n, dtype=np.int32)
        if bw == 2:
            for i in range(n):
                bp = i * 2
                out[i] = (data[bp >> 3] >> (6 - (bp & 7))) & 3
        elif bw == 3:
            for i in range(n):
                bp = i * 3
                v = 0
                for _ in range(3):
                    v = (v << 1) | ((data[bp >> 3] >> (7 - (bp & 7))) & 1)
                    bp += 1
                out[i] = v
        elif bw == 4:
            for i in range(n):
                if (i & 1) == 0:
                    out[i] = (data[i >> 1] >> 4) & 0xF
                else:
                    out[i] = data[i >> 1] & 0xF
        else:
            raise ValueError(f"Unsupported bitwidth: {bw}")
        return out.reshape(P, K)
    elif mode == 2:
        return sc.huff_decode_u8(buf[1:], n).astype(np.int32).reshape(P, K)
    elif mode == 3:
        out = np.empty(n, dtype=np.int32)
        w = 0
        pos = 1
        while w < n:
            b = buf[pos]
            pos += 1
            val = (b >> 4) & 0xF
            r = b & 0xF
            if r == 0:
                r = struct.unpack_from("<H", buf, pos)[0]
                pos += 2
            out[w:w + r] = val
            w += r
        assert pos == len(buf)
        return out.reshape(P, K)
    else:
        raise ValueError(f"Unknown small path mode: {mode}")


# ---------------------------------------------------------------------------
# 5. Full-Billed Block Encoders & Standalone Decoder (SLR7 + SLI2)
# ---------------------------------------------------------------------------

def encode_r07_bin01(
    x: np.ndarray,
    seg_len: int,
    per_col: bool,
    switch_penalty: float,
    cost_lut: np.ndarray,
    allow_xor_joint: bool = True,
    use_u16_smart_path: bool = False,
):
    """
    Encode (C, T) int16 block with binary {0 (delta2), 1 (delta1)} selection at granularity seg_len.
    Uses 18-byte SLR7 header (identical width to SLI2).
    If use_u16_smart_path=True, encodes the exact same binary path with legacy encode_paths_u16_smart
    (into SLI2 format) for path-overhead ablation.
    """
    C, T = x.shape
    K = (T + seg_len - 1) // seg_len
    costs = bin01_segment_costs_lut(x, seg_len, cost_lut)  # (K, C, 2)

    if per_col:
        lag_table = np.empty((C, K), dtype=np.int32)
        for c in range(C):
            lag_table[c] = viterbi_binary(costs[:, c, :], switch_penalty)
        if use_u16_smart_path:
            side_bytes = e.encode_paths_u16_smart(lag_table, joint=True)
            path_meta = {"legacy_u16_smart": 1}
            magic = e.MAGIC_INT
            mid = e.INT_M_INDEP_JOINT
        else:
            side_bytes, path_meta = encode_bin_paths(lag_table, allow_xor_joint=allow_xor_joint)
            magic = MAGIC_R07
            mid = R07_M_BIN01_PERCOL
    else:
        sh_costs = costs[:, 0, :] + costs[:, 1, :] if C == 2 else costs.sum(axis=1)
        sh_path = viterbi_binary(sh_costs, switch_penalty)
        lag_table = np.broadcast_to(sh_path.reshape(1, K), (C, K)).copy()
        if use_u16_smart_path:
            side_bytes = e.encode_paths_u16_smart(sh_path.reshape(1, K), joint=False)
            path_meta = {"legacy_u16_smart": 1}
            magic = e.MAGIC_INT
            mid = e.INT_M_SHARED_VAR
        else:
            side_bytes, path_meta = encode_bin_paths(sh_path.reshape(1, K), allow_xor_joint=False)
            magic = MAGIC_R07
            mid = R07_M_BIN01_SHARED

    d = apply_bin01_predictor(x, lag_table, seg_len)
    res_bytes = e.encode_int_residuals(d, e.ENT_BITLEN_HUFF)
    header = struct.pack("<4sBBHIHI", magic, mid, e.ENT_BITLEN_HUFF, C, T, seg_len, len(side_bytes))
    blob = header + side_bytes + res_bytes
    bd = {
        "raw_bytes": int(x.nbytes),
        "total_bytes": int(len(blob)),
        "header_bytes": int(len(header)),
        "path_bytes": int(len(side_bytes)),
        "residual_bytes": int(len(res_bytes)),
        "path_meta": path_meta,
        "frac_d1": float(np.mean(lag_table == 1)),
        "n_switches": int(np.sum(lag_table[:, 1:] != lag_table[:, :-1])) if K > 1 else 0,
    }
    return blob, bd


def encode_r07_full_lag_lut(
    x: np.ndarray,
    per_col: bool,
    cost_lut: np.ndarray,
    seg_len: int = 32,
    lag_min: int = 140,
    lag_max: int = 460,
    dp_c: float = 6.0,
    dp_j: float = 15.0,
):
    """
    Encode with original full lag candidate set {0, 1, lag_min..lag_max} using arbitrary cost_lut.
    Emits standard SLI2 stream decodable by unmodified task3_eval_mitbih.decode_int_block!
    """
    C, T = x.shape
    K = (T + seg_len - 1) // seg_len
    L_cap = min(lag_max, T - 1)
    per = np.arange(min(lag_min, L_cap), L_cap + 1, dtype=np.int32)
    cand = np.unique(np.concatenate([np.array([0, 1], dtype=np.int32), per]))
    costs = int_segment_costs_lut(x, cand, seg_len, cost_lut)

    if per_col:
        lag_table = np.empty((C, K), dtype=np.int32)
        for c in range(C):
            lag_table[c] = sc._viterbi_lag_path(costs[:, c, :], cand, dp_c, dp_j)
        side_bytes = e.encode_paths_u16_smart(lag_table, joint=True)
        mid = e.INT_M_INDEP_JOINT
    else:
        sh_path = sc._viterbi_lag_path(costs.sum(axis=1), cand, dp_c, dp_j)
        lag_table = np.broadcast_to(sh_path.reshape(1, K), (C, K)).copy()
        side_bytes = e.encode_paths_u16_smart(sh_path.reshape(1, K), joint=False)
        mid = e.INT_M_SHARED_VAR

    d = e._apply_int_lag_predictor(x, lag_table, seg_len)
    res_bytes = e.encode_int_residuals(d, e.ENT_BITLEN_HUFF)
    header = struct.pack("<4sBBHIHI", e.MAGIC_INT, mid, e.ENT_BITLEN_HUFF, C, T, seg_len, len(side_bytes))
    blob = header + side_bytes + res_bytes
    bd = {
        "raw_bytes": int(x.nbytes),
        "total_bytes": int(len(blob)),
        "header_bytes": int(len(header)),
        "path_bytes": int(len(side_bytes)),
        "residual_bytes": int(len(res_bytes)),
        "frac_d2": float(np.mean(lag_table == 0)),
        "frac_d1": float(np.mean(lag_table == 1)),
        "frac_periodic": float(np.mean(lag_table >= lag_min)),
        "n_switches": int(np.sum(lag_table[:, 1:] != lag_table[:, :-1])) if K > 1 else 0,
    }
    return blob, bd


def encode_r07_small_candidates(
    x: np.ndarray,
    cand_vals: np.ndarray,
    is_local_pred: bool,
    seg_len: int,
    per_col: bool,
    switch_penalty: float,
    cost_lut: np.ndarray,
):
    """
    Stage 3 optional stretch: encode with small fixed lag set (e.g. {0,1,2,3,4}) or
    non-periodic local predictors (e.g. {delta2, delta1, damped_d2, delta3}), using compact small-alphabet path coding.
    """
    C, T = x.shape
    K = (T + seg_len - 1) // seg_len
    if is_local_pred:
        costs = local_pred_segment_costs_lut(x, cand_vals, seg_len, cost_lut)
    else:
        costs = int_segment_costs_lut(x, cand_vals, seg_len, cost_lut)

    if per_col:
        table = np.empty((C, K), dtype=np.int32)
        for c in range(C):
            table[c] = viterbi_uniform_switch(costs[:, c, :], cand_vals, switch_penalty)
        side_bytes = encode_small_paths(table)
        mid = R07_M_LOCAL_PRED_PERCOL if is_local_pred else R07_M_SMALL_LAG_PERCOL
    else:
        sh_path = viterbi_uniform_switch(costs.sum(axis=1), cand_vals, switch_penalty)
        table = np.broadcast_to(sh_path.reshape(1, K), (C, K)).copy()
        side_bytes = encode_small_paths(sh_path.reshape(1, K))
        mid = R07_M_LOCAL_PRED_SHARED if is_local_pred else R07_M_SMALL_LAG_SHARED

    if is_local_pred:
        d = apply_local_predictor(x, table, seg_len)
    else:
        d = e._apply_int_lag_predictor(x, table, seg_len)
    res_bytes = e.encode_int_residuals(d, e.ENT_BITLEN_HUFF)
    header = struct.pack("<4sBBHIHI", MAGIC_R07, mid, e.ENT_BITLEN_HUFF, C, T, seg_len, len(side_bytes))
    blob = header + side_bytes + res_bytes
    bd = {
        "raw_bytes": int(x.nbytes),
        "total_bytes": int(len(blob)),
        "header_bytes": int(len(header)),
        "path_bytes": int(len(side_bytes)),
        "residual_bytes": int(len(res_bytes)),
        "n_switches": int(np.sum(table[:, 1:] != table[:, :-1])) if K > 1 else 0,
    }
    return blob, bd


def decode_any_block(blob: bytes) -> np.ndarray:
    """Standalone bit-exact decoder handling both SLR7 and SLI2 streams (and optional 1-byte selector prefix)."""
    if blob[:4] == e.MAGIC_INT:
        return e.decode_int_block(blob)
    if blob[:4] != MAGIC_R07:
        # 1-byte selector prefix followed by SLI2 or SLR7
        if blob[1:5] in (e.MAGIC_INT, MAGIC_R07):
            return decode_any_block(blob[1:])
        raise ValueError(f"Unknown magic: {blob[:4]!r}")

    magic, mid, ent_id, C, T, seg_len, side_len = struct.unpack("<4sBBHIHI", blob[:18])
    assert magic == MAGIC_R07
    side_bytes = blob[18:18 + side_len]
    res_bytes = blob[18 + side_len:]
    d = e.decode_int_residuals(res_bytes, C, T, ent_id)

    if mid == R07_M_DELTA1:
        return e._decode_delta1_i16(d)
    elif mid == R07_M_DELTA2:
        return e._decode_delta2_i16(d)

    K = (T + seg_len - 1) // seg_len
    if mid == R07_M_BIN01_SHARED:
        sh = decode_bin_paths(side_bytes, 1, K)
        table = np.broadcast_to(sh, (C, K)).copy()
        return invert_bin01_predictor(d, table, seg_len)
    elif mid == R07_M_BIN01_PERCOL:
        table = decode_bin_paths(side_bytes, C, K)
        return invert_bin01_predictor(d, table, seg_len)
    elif mid == R07_M_SMALL_LAG_SHARED:
        sh = decode_small_paths(side_bytes, 1, K)
        table = np.broadcast_to(sh, (C, K)).copy()
        return e._invert_int_lag_predictor(d, table, seg_len)
    elif mid == R07_M_SMALL_LAG_PERCOL:
        table = decode_small_paths(side_bytes, C, K)
        return e._invert_int_lag_predictor(d, table, seg_len)
    elif mid == R07_M_LOCAL_PRED_SHARED:
        sh = decode_small_paths(side_bytes, 1, K)
        table = np.broadcast_to(sh, (C, K)).copy()
        return invert_local_predictor(d, table, seg_len)
    elif mid == R07_M_LOCAL_PRED_PERCOL:
        table = decode_small_paths(side_bytes, C, K)
        return invert_local_predictor(d, table, seg_len)
    else:
        raise ValueError(f"Unknown SLR7 method_id: {mid}")


# ---------------------------------------------------------------------------
# 6. LORO Huffman / Shannon Symbol Code-Length Estimator (Strict Dev LORO)
# ---------------------------------------------------------------------------

def extract_bitlen_histogram(blocks, source: str = "d1_d2_pool") -> np.ndarray:
    """
    Collect empirical histogram of bitlen symbols b in [0..32] from a list of blocks.
    source:
      - 'd1_d2_pool': pooled residuals of delta1 and delta2 (zero search, balanced)
      - 'base_min':   residuals of whichever of delta1/delta2 is shorter per block
      - 'd1_only':    delta1 residuals only
      - 'd2_only':    delta2 residuals only
    """
    hist = np.zeros(33, dtype=np.int64)
    for blk in blocks:
        x = blk["x"]
        if source == "d1_d2_pool":
            for d in (e._encode_delta1_i16(x), e._encode_delta2_i16(x)):
                s = d.reshape(-1).astype(np.int32)
                zz = ((s << 1) ^ (s >> 31)).astype(np.uint32)
                blens, _ = sc._pack_bitlen_payload_u32(zz)
                hist += np.bincount(blens, minlength=33)[:33]
        elif source == "base_min":
            b0, _ = e.encode_int_block(x, e.INT_M_DELTA1, e.ENT_BITLEN_HUFF)
            b1, _ = e.encode_int_block(x, e.INT_M_DELTA2, e.ENT_BITLEN_HUFF)
            d = e._encode_delta1_i16(x) if len(b0) <= len(b1) else e._encode_delta2_i16(x)
            s = d.reshape(-1).astype(np.int32)
            zz = ((s << 1) ^ (s >> 31)).astype(np.uint32)
            blens, _ = sc._pack_bitlen_payload_u32(zz)
            hist += np.bincount(blens, minlength=33)[:33]
        elif source == "d1_only":
            d = e._encode_delta1_i16(x)
            s = d.reshape(-1).astype(np.int32)
            zz = ((s << 1) ^ (s >> 31)).astype(np.uint32)
            blens, _ = sc._pack_bitlen_payload_u32(zz)
            hist += np.bincount(blens, minlength=33)[:33]
        elif source == "d2_only":
            d = e._encode_delta2_i16(x)
            s = d.reshape(-1).astype(np.int32)
            zz = ((s << 1) ^ (s >> 31)).astype(np.uint32)
            blens, _ = sc._pack_bitlen_payload_u32(zz)
            hist += np.bincount(blens, minlength=33)[:33]
        else:
            raise ValueError(f"Unknown histogram source: {source}")
    return hist


def build_cost_luts_from_hist(hist: np.ndarray, active_max_b: int = 16):
    """
    Given empirical bitlen counts hist[0..32], apply +1 Laplace smoothing on b in [0..active_max_b]
    and construct:
      - huff_sym_len[0..32]: integer canonical Huffman code length for symbol b
      - shannon_sym_len[0..32]: continuous -log2(p_b) for symbol b
      - cost_lut_huff[b]    = huff_sym_len[b] + max(0, b - 1)
      - cost_lut_shannon[b] = shannon_sym_len[b] + max(0, b - 1)
    """
    sm = hist.astype(np.float64).copy()
    sm[:active_max_b + 1] += 1.0
    # Ensure any b > active_max_b gets a safe large fallback length if ever encountered
    probs = sm[:active_max_b + 1] / np.sum(sm[:active_max_b + 1])
    shannon = np.full(33, float(-np.log2(probs.min())) + 4.0, dtype=np.float64)
    shannon[:active_max_b + 1] = -np.log2(probs)

    huff_freqs = np.zeros(256, dtype=np.int64)
    huff_freqs[:active_max_b + 1] = sm[:active_max_b + 1].astype(np.int64)
    h_lens_u8 = sc._build_huffman_lengths(huff_freqs)
    huff = np.full(33, float(h_lens_u8[:active_max_b + 1].max()) + 4.0, dtype=np.float64)
    huff[:active_max_b + 1] = h_lens_u8[:active_max_b + 1].astype(np.float64)

    payload = make_orig_cost_lut()
    return {
        "huff_sym_len": huff,
        "shannon_sym_len": shannon,
        "cost_lut_huff": huff + payload,
        "cost_lut_shannon": shannon + payload,
        "probs": probs,
    }


def build_loro_cost_luts(blocks, source: str = "d1_d2_pool"):
    """
    Strict Leave-One-Record-Out (LORO) cost LUTs on dev records [100, 101, 102].
    For held-out record r, ONLY blocks with subject != r are used to estimate symbol lengths!
    """
    out = {}
    for held_out in DEV_RECORDS:
        train_blocks = [b for b in blocks if b["subject"] != held_out]
        assert len(train_blocks) == 64
        assert all(b["subject"] != held_out for b in train_blocks)
        hist = extract_bitlen_histogram(train_blocks, source=source)
        luts = build_cost_luts_from_hist(hist)
        luts["train_records"] = sorted({b["subject"] for b in train_blocks})
        luts["hist"] = hist
        out[held_out] = luts
    return out


# ---------------------------------------------------------------------------
# 7. Parity Self-Test & Numba Warmup
# ---------------------------------------------------------------------------

def run_parity_checks_and_warmup(sample_x: np.ndarray):
    """
    Warm up all Numba JIT functions and assert strict mathematical/bit-level parity
    against task3_eval_mitbih reference implementations.
    """
    orig_lut = make_orig_cost_lut()
    cand01 = np.array([0, 1], dtype=np.int32)

    # 1. Parity: int_segment_costs_lut == task3_eval_mitbih._int_segment_costs
    ref_c = e._int_segment_costs(sample_x, cand01, 32)
    lut_c = int_segment_costs_lut(sample_x, cand01, 32, orig_lut)
    bin_c = bin01_segment_costs_lut(sample_x, 32, orig_lut)
    assert np.array_equal(ref_c.astype(np.float64), lut_c), "LUT segment cost mismatch vs ref!"
    assert np.array_equal(ref_c.astype(np.float64), bin_c), "Fast bin01 segment cost mismatch vs ref!"

    # 2. Parity: viterbi_binary == _viterbi_lag_path for cand=[0,1]
    for pen in (0.0, 6.0):
        p_ref = sc._viterbi_lag_path(ref_c.sum(axis=1), cand01, pen, max(pen, 15.0))
        p_bin = viterbi_binary(bin_c.sum(axis=1), pen)
        assert np.array_equal(p_ref, p_bin), f"viterbi_binary mismatch at pen={pen}!"

    # 3. Parity: apply_bin01_predictor & invert_bin01_predictor == _apply_int_lag_predictor
    lt = np.vstack([viterbi_binary(bin_c[:, 0, :], 6.0), viterbi_binary(bin_c[:, 1, :], 6.0)])
    d_ref = e._apply_int_lag_predictor(sample_x, lt, 32)
    d_bin = apply_bin01_predictor(sample_x, lt, 32)
    assert verify_exact(d_ref, d_bin), "apply_bin01_predictor mismatch!"
    x_rec = invert_bin01_predictor(d_bin, lt, 32)
    assert verify_exact(sample_x, x_rec), "invert_bin01_predictor mismatch!"

    # 4. Parity: binary path codec roundtrip across all modes (const0, const1, bitmap, byteRLE, gammaRLE, XOR)
    rng = np.random.default_rng(42)
    for K in (1, 32, 64, 128, 256, 512):
        tests_1d = [
            np.zeros(K, dtype=np.int32),
            np.ones(K, dtype=np.int32),
            rng.integers(0, 2, size=K, dtype=np.int32),
            (np.arange(K) // max(1, K // 5) % 2).astype(np.int32),
        ]
        for arr in tests_1d:
            b, _ = encode_bin_paths(arr.reshape(1, K))
            rec = decode_bin_paths(b, 1, K)
            assert np.array_equal(arr.reshape(1, K), rec), f"1D bin path roundtrip failed K={K}"
        for a0 in tests_1d:
            for a1 in tests_1d:
                pair = np.vstack([a0, a1])
                b, _ = encode_bin_paths(pair, allow_xor_joint=True)
                rec = decode_bin_paths(b, 2, K)
                assert np.array_equal(pair, rec), f"2D bin path roundtrip failed K={K}"

    # 5. Warmup full block codecs + local predictors
    for seg_len in (8, 32, 4096):
        for per_col in (False, True):
            blob, _ = encode_r07_bin01(sample_x, seg_len, per_col, 6.0, orig_lut)
            assert verify_exact(sample_x, decode_any_block(blob))
    for per_col in (False, True):
        blob, _ = encode_r07_full_lag_lut(sample_x, per_col, orig_lut)
        assert verify_exact(sample_x, decode_any_block(blob))
    for mid in (e.INT_M_DELTA1, e.INT_M_DELTA2, e.INT_M_SHARED_VAR, e.INT_M_INDEP_JOINT):
        blob, _ = e.encode_int_block(sample_x, mid, e.ENT_BITLEN_HUFF, seg_len=32, lag_min=140, lag_max=460, dp_c=6.0, dp_j=15.0, include_delta2_in_cand=True)
        assert verify_exact(sample_x, decode_any_block(blob))
    # Local predictor & small lag warmup
    for is_lp, cands in ((False, np.array([0, 1, 2, 3], dtype=np.int32)), (True, np.array([0, 1, 2, 3], dtype=np.int32))):
        for per_col in (False, True):
            blob, _ = encode_r07_small_candidates(sample_x, cands, is_lp, 32, per_col, 6.0, orig_lut)
            assert verify_exact(sample_x, decode_any_block(blob))
    return True


if __name__ == "__main__":
    blks, hashes = load_dev_ecg_blocks()
    ok = run_parity_checks_and_warmup(blks[0]["x"])
    print(f"r07_codecs parity checks & warmup PASSED ({len(blks)} dev blocks, {len(hashes)} verified files, ok={ok}).")

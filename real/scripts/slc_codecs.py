"""
Bit-exact, full-billed lossless compression codecs for VLDB2 R01 (Shared Latent Clocks).

Every encode_* call returns a standalone `bytes` blob containing ALL headers,
indices, lag paths, Huffman tables, and entropy-coded residuals.
`decode_block(blob)` takes ONLY `bytes` and reconstructs the exact original NumPy array
bit-for-bit (`orig.tobytes() == decoded.tobytes()`).
"""

import heapq
import struct
import zlib
from compression import zstd as std_zstd
import numpy as np
from numba import njit

MAGIC = b"SLC1"

METHOD_RAW = 0
METHOD_ADJ = 1
METHOD_FIXED_STRICT = 2
METHOD_FIXED_ANY = 3
METHOD_INDEP_VAR = 4
METHOD_SHARED_VAR = 5

METHOD_NAMES = {
    METHOD_RAW: "M0_raw",
    METHOD_ADJ: "M1_adj_xor",
    METHOD_FIXED_STRICT: "M2a_fixed_period_strict",
    METHOD_FIXED_ANY: "M2b_fixed_lag_any",
    METHOD_INDEP_VAR: "M3_indep_var_period",
    METHOD_SHARED_VAR: "M4_shared_var_align",
}

RES_XOR = 0
RES_ORD_DELTA = 1

ENTROPY_BITLEN_HUFF = 0
ENTROPY_BYTESPLIT_ZSTD = 1
ENTROPY_BYTESPLIT_ZLIB = 2

ENTROPY_NAMES = {
    ENTROPY_BITLEN_HUFF: "bitlen_huff",
    ENTROPY_BYTESPLIT_ZSTD: "bytesplit_zstd",
    ENTROPY_BYTESPLIT_ZLIB: "bytesplit_zlib",
}

DTYPE_F32 = 0
DTYPE_F64 = 1


# ---------------------------------------------------------------------------
# Canonical Order-0 Huffman (bit-exact, self-contained, alphabet 0..255)
# ---------------------------------------------------------------------------

def _build_huffman_lengths(freqs: np.ndarray, max_bits: int = 24) -> np.ndarray:
    """Build canonical Huffman code lengths for symbols with freq > 0."""
    n_sym = len(freqs)
    lengths = np.zeros(n_sym, dtype=np.uint8)
    nonzero = [int(i) for i in range(n_sym) if freqs[i] > 0]
    if len(nonzero) == 0:
        return lengths
    if len(nonzero) == 1:
        lengths[nonzero[0]] = 1
        return lengths

    # Standard Huffman tree using heap: (weight, tie_breaker, node)
    heap = []
    uid = 0
    for s in nonzero:
        heap.append((int(freqs[s]), uid, s))
        uid += 1
    heapq.heapify(heap)
    while len(heap) > 1:
        w1, _, n1 = heapq.heappop(heap)
        w2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, uid, (n1, n2)))
        uid += 1

    root = heap[0][2]
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, int):
            lengths[node] = depth
        else:
            stack.append((node[0], depth + 1))
            stack.append((node[1], depth + 1))

    # Guard against unlikely > max_bits depth (Kraft-valid length limiting if needed)
    if int(lengths.max()) > max_bits:
        # Fallback: flat fixed-length code for active symbols (still valid prefix code)
        b = max(1, int(np.ceil(np.log2(len(nonzero)))))
        for s in nonzero:
            lengths[s] = b
    return lengths


def _canonical_codes_from_lengths(lengths: np.ndarray):
    """Return arrays (codes, lengths) for symbols 0..len(lengths)-1."""
    n_sym = len(lengths)
    pairs = [(int(lengths[s]), s) for s in range(n_sym) if lengths[s] > 0]
    pairs.sort()
    codes = np.zeros(n_sym, dtype=np.uint32)
    code = 0
    prev_len = 0
    for clen, sym in pairs:
        code <<= (clen - prev_len)
        codes[sym] = code
        code += 1
        prev_len = clen
    return codes, pairs


@njit
def _huff_encode_bits(symbols, codes, lengths):
    n = len(symbols)
    total_bits = 0
    for i in range(n):
        total_bits += int(lengths[symbols[i]])
    n_bytes = (total_bits + 7) // 8
    out = np.zeros(n_bytes, dtype=np.uint8)
    bit_pos = 0
    for i in range(n):
        s = symbols[i]
        clen = int(lengths[s])
        c = int(codes[s])
        for b in range(clen - 1, -1, -1):
            if (c >> b) & 1:
                out[bit_pos >> 3] |= np.uint8(1 << (7 - (bit_pos & 7)))
            bit_pos += 1
    return out, total_bits


@njit
def _huff_decode_bits(data, n_symbols, first_code, first_sym_idx, len_counts, sorted_syms, max_len):
    out = np.empty(n_symbols, dtype=np.uint8)
    bit_pos = 0
    for i in range(n_symbols):
        code = 0
        for clen in range(1, max_len + 1):
            byte_idx = bit_pos >> 3
            bit_off = 7 - (bit_pos & 7)
            bit = (int(data[byte_idx]) >> bit_off) & 1
            bit_pos += 1
            code = (code << 1) | bit
            cnt = len_counts[clen]
            if cnt > 0:
                fc = first_code[clen]
                if code >= fc and code < fc + cnt:
                    out[i] = sorted_syms[first_sym_idx[clen] + (code - fc)]
                    break
    return out


def huff_encode_u8(symbols: np.ndarray) -> bytes:
    """
    Self-contained bit-exact canonical Order-0 Huffman encoding for uint8 array.
    Falls back to raw storage if Huffman + table is not smaller than raw + 1 byte.
    Format:
      mode=0 (raw): [0x00][raw uint8 bytes]
      mode=1 (single symbol): [0x01][sym u8]
      mode=2 (huff): [0x02][n_active u8][pairs of (sym u8, len u8)...][bitstream]
    """
    syms = np.ascontiguousarray(symbols, dtype=np.uint8)
    n = len(syms)
    if n == 0:
        return b"\x00"
    freqs = np.bincount(syms, minlength=256)
    active = np.flatnonzero(freqs)
    if len(active) == 1:
        cand = bytes([1, int(active[0])])
        if len(cand) < 1 + n:
            return cand
        return b"\x00" + syms.tobytes()

    lengths = _build_huffman_lengths(freqs)
    codes, pairs = _canonical_codes_from_lengths(lengths)
    bitstream, _ = _huff_encode_bits(syms, codes, lengths)
    # Compact table: store (sym, len) pairs if <= 128 active, else full 256 table
    if len(pairs) <= 127:
        # mode 2: sparse table
        tbl = bytearray([2, len(pairs)])
        for clen, s in pairs:
            tbl.append(s)
            tbl.append(clen)
        cand = bytes(tbl) + bitstream.tobytes()
    else:
        # mode 3: dense 256-byte length table
        cand = bytes([3]) + lengths.tobytes() + bitstream.tobytes()

    if len(cand) < 1 + n:
        return cand
    return b"\x00" + syms.tobytes()


def huff_decode_u8(buf: bytes, n_symbols: int) -> np.ndarray:
    if n_symbols == 0:
        return np.empty(0, dtype=np.uint8)
    mode = buf[0]
    if mode == 0:
        arr = np.frombuffer(buf, dtype=np.uint8, offset=1, count=n_symbols)
        return arr.copy()
    if mode == 1:
        return np.full(n_symbols, buf[1], dtype=np.uint8)
    if mode == 2:
        n_active = buf[1]
        lengths = np.zeros(256, dtype=np.uint8)
        pos = 2
        for _ in range(n_active):
            s = buf[pos]
            clen = buf[pos + 1]
            lengths[s] = clen
            pos += 2
        data = np.frombuffer(buf, dtype=np.uint8, offset=pos)
    elif mode == 3:
        lengths = np.frombuffer(buf, dtype=np.uint8, offset=1, count=256).copy()
        data = np.frombuffer(buf, dtype=np.uint8, offset=257)
    else:
        raise ValueError(f"Unknown huff mode: {mode}")

    _, pairs = _canonical_codes_from_lengths(lengths)
    max_len = max(clen for clen, _ in pairs)
    len_counts = np.zeros(max_len + 1, dtype=np.int32)
    for clen, _ in pairs:
        len_counts[clen] += 1
    first_code = np.zeros(max_len + 1, dtype=np.int32)
    first_sym_idx = np.zeros(max_len + 1, dtype=np.int32)
    sorted_syms = np.array([s for _, s in pairs], dtype=np.uint8)

    code = 0
    idx = 0
    for clen in range(1, max_len + 1):
        code <<= 1
        first_code[clen] = code
        first_sym_idx[clen] = idx
        code += int(len_counts[clen])
        idx += int(len_counts[clen])

    return _huff_decode_bits(data, n_symbols, first_code, first_sym_idx, len_counts, sorted_syms, max_len)


# ---------------------------------------------------------------------------
# Bit-length + Implicit-MSB Payload Bit-Packing (u32 and u64)
# ---------------------------------------------------------------------------

@njit
def _bitlen_u32(v):
    if v == 0:
        return 0
    n = 0
    while v > 0:
        v >>= 1
        n += 1
    return n


@njit
def _bitlen_u64(v):
    if v == 0:
        return 0
    n = 0
    while v > 0:
        v >>= 1
        n += 1
    return n


@njit
def _pack_bitlen_payload_u32(res_flat):
    n = len(res_flat)
    blens = np.empty(n, dtype=np.uint8)
    total_bits = 0
    for i in range(n):
        b = _bitlen_u32(res_flat[i])
        blens[i] = b
        if b > 1:
            total_bits += b - 1
    n_bytes = (total_bits + 7) // 8
    out = np.zeros(n_bytes, dtype=np.uint8)
    bit_pos = 0
    for i in range(n):
        b = int(blens[i])
        if b > 1:
            val = res_flat[i]
            # Store lower (b - 1) bits (MSB bit b-1 is implicitly 1)
            for k in range(b - 2, -1, -1):
                if (val >> np.uint32(k)) & np.uint32(1):
                    out[bit_pos >> 3] |= np.uint8(1 << (7 - (bit_pos & 7)))
                bit_pos += 1
    return blens, out


@njit
def _unpack_bitlen_payload_u32(blens, payload):
    n = len(blens)
    out = np.zeros(n, dtype=np.uint32)
    bit_pos = 0
    for i in range(n):
        b = int(blens[i])
        if b == 0:
            out[i] = np.uint32(0)
        elif b == 1:
            out[i] = np.uint32(1)
        else:
            val = np.uint32(1) << np.uint32(b - 1)
            for k in range(b - 2, -1, -1):
                byte_idx = bit_pos >> 3
                bit_off = 7 - (bit_pos & 7)
                if (int(payload[byte_idx]) >> bit_off) & 1:
                    val |= np.uint32(1) << np.uint32(k)
                bit_pos += 1
            out[i] = val
    return out


@njit
def _pack_bitlen_payload_u64(res_flat):
    n = len(res_flat)
    blens = np.empty(n, dtype=np.uint8)
    total_bits = 0
    for i in range(n):
        b = _bitlen_u64(res_flat[i])
        blens[i] = b
        if b > 1:
            total_bits += b - 1
    n_bytes = (total_bits + 7) // 8
    out = np.zeros(n_bytes, dtype=np.uint8)
    bit_pos = 0
    for i in range(n):
        b = int(blens[i])
        if b > 1:
            val = res_flat[i]
            for k in range(b - 2, -1, -1):
                if (val >> np.uint64(k)) & np.uint64(1):
                    out[bit_pos >> 3] |= np.uint8(1 << (7 - (bit_pos & 7)))
                bit_pos += 1
    return blens, out


@njit
def _unpack_bitlen_payload_u64(blens, payload):
    n = len(blens)
    out = np.zeros(n, dtype=np.uint64)
    bit_pos = 0
    for i in range(n):
        b = int(blens[i])
        if b == 0:
            out[i] = np.uint64(0)
        elif b == 1:
            out[i] = np.uint64(1)
        else:
            val = np.uint64(1) << np.uint64(b - 1)
            for k in range(b - 2, -1, -1):
                byte_idx = bit_pos >> 3
                bit_off = 7 - (bit_pos & 7)
                if (int(payload[byte_idx]) >> bit_off) & 1:
                    val |= np.uint64(1) << np.uint64(k)
                bit_pos += 1
            out[i] = val
    return out


# ---------------------------------------------------------------------------
# Bijective IEEE-754 Order-Preserving Uint <-> Float & ZigZag helpers
# ---------------------------------------------------------------------------

def float_to_ord_u(x: np.ndarray) -> np.ndarray:
    if x.dtype == np.float32:
        u = x.view(np.uint32)
        return np.where((u & np.uint32(0x80000000)) != 0, ~u, u ^ np.uint32(0x80000000)).astype(np.uint32)
    elif x.dtype == np.float64:
        u = x.view(np.uint64)
        return np.where((u & np.uint64(0x8000000000000000)) != 0, ~u, u ^ np.uint64(0x8000000000000000)).astype(np.uint64)
    raise ValueError(f"Unsupported dtype: {x.dtype}")


def ord_u_to_float(o: np.ndarray, dtype_flag: int) -> np.ndarray:
    if dtype_flag == DTYPE_F32:
        u = np.where((o & np.uint32(0x80000000)) != 0, o ^ np.uint32(0x80000000), ~o).astype(np.uint32)
        return u.view(np.float32)
    elif dtype_flag == DTYPE_F64:
        u = np.where((o & np.uint64(0x8000000000000000)) != 0, o ^ np.uint64(0x8000000000000000), ~o).astype(np.uint64)
        return u.view(np.float64)
    raise ValueError(f"Unsupported dtype_flag: {dtype_flag}")


@njit
def _zz_enc_u32(diff_u32):
    s = np.int32(diff_u32)
    return np.uint32((s << 1) ^ (s >> 31))


@njit
def _zz_dec_u32(zz):
    return np.uint32((zz >> np.uint32(1)) ^ np.uint32(-np.int32(zz & np.uint32(1))))


@njit
def _zz_enc_u64(diff_u64):
    s = np.int64(diff_u64)
    return np.uint64((s << 1) ^ (s >> 63))


@njit
def _zz_dec_u64(zz):
    return np.uint64((zz >> np.uint64(1)) ^ np.uint64(-np.int64(zz & np.uint64(1))))


# ---------------------------------------------------------------------------
# Fast Segment Cost Computation & 1D Viterbi DP Lag Selection
# ---------------------------------------------------------------------------

@njit
def _segment_costs_u32(u, cand_lags, seg_len, res_mode):
    """
    u: (C, T) uint32
    cand_lags: 1D int32 array of M candidate lags (sorted, >= 1)
    Returns costs: (K, C, M) int64 of payload bit-length cost per segment, channel, candidate lag.
    Note: for any segment k with t0 == 0 and L >= t1, lag L never activates (pure fallback to L=1);
    we still compute the exact residual cost using the exact decoder rule (t >= L ? t-L : t-1).
    """
    C, T = u.shape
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
                        r = u[c, 0]
                    else:
                        p = t - L if t >= L else t - 1
                        if res_mode == 0:
                            r = u[c, t] ^ u[c, p]
                        else:
                            r = _zz_enc_u32(u[c, t] - u[c, p])
                    b = _bitlen_u32(r)
                    # Payload bits + rough ~3.5 bits bitlen overhead (constant cancels across lags,
                    # only payload bits b-1 matter; b==0 saves 1 bit vs b==1)
                    tot += (b - 1) if b > 1 else 0
                costs[k, c, m_idx] = tot
    return costs


@njit
def _segment_costs_u64(u, cand_lags, seg_len, res_mode):
    C, T = u.shape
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
                        r = u[c, 0]
                    else:
                        p = t - L if t >= L else t - 1
                        if res_mode == 0:
                            r = u[c, t] ^ u[c, p]
                        else:
                            r = _zz_enc_u64(u[c, t] - u[c, p])
                    b = _bitlen_u64(r)
                    tot += (b - 1) if b > 1 else 0
                costs[k, c, m_idx] = tot
    return costs


@njit
def _viterbi_lag_path(seg_costs, cand_lags, penalty_change, penalty_jump):
    """
    Exact 1D Viterbi DP over K segments and M candidate lags.
    seg_costs: (K, M) float64/int64
    Transition penalty approximates lag-delta entropy cost:
      d == 0: 0
      |d| <= 2: penalty_change (e.g., ~3 bits for small drift)
      |d| > 2:  penalty_jump   (e.g., ~7 bits for jump)
    """
    K, M = seg_costs.shape
    dp = np.empty((K, M), dtype=np.float64)
    back = np.zeros((K, M), dtype=np.int32)

    for j in range(M):
        dp[0, j] = float(seg_costs[0, j])

    for k in range(1, K):
        # Compute best global previous state for O(M) jump transition
        best_prev_val = dp[k - 1, 0]
        best_prev_idx = 0
        for i in range(1, M):
            if dp[k - 1, i] < best_prev_val:
                best_prev_val = dp[k - 1, i]
                best_prev_idx = i

        for j in range(M):
            lj = int(cand_lags[j])
            # Candidate 1: jump from global best
            best_c = best_prev_val + penalty_jump
            best_p = best_prev_idx
            # Candidate 2: stay same
            stay_c = dp[k - 1, j]
            if stay_c < best_c:
                best_c = stay_c
                best_p = j
            # Candidate 3: local drift |lj - li| <= 2
            # Since cand_lags is sorted, check nearby indices j-2..j+2
            lo = max(0, j - 2)
            hi = min(M - 1, j + 2)
            for i in range(lo, hi + 1):
                if i == j:
                    continue
                if abs(lj - int(cand_lags[i])) <= 2:
                    c_drift = dp[k - 1, i] + penalty_change
                    if c_drift < best_c:
                        best_c = c_drift
                        best_p = i
            dp[k, j] = best_c + float(seg_costs[k, j])
            back[k, j] = best_p

    # Backtrack
    path = np.empty(K, dtype=np.int32)
    best_last = 0
    best_last_val = dp[K - 1, 0]
    for j in range(1, M):
        if dp[K - 1, j] < best_last_val:
            best_last_val = dp[K - 1, j]
            best_last = j
    cur = best_last
    for k in range(K - 1, -1, -1):
        path[k] = cand_lags[cur]
        cur = back[k, cur]
    return path


# ---------------------------------------------------------------------------
# Residual Application & Exact Inverse Reconstruction (u32 and u64)
# ---------------------------------------------------------------------------

@njit
def _apply_predictor_u32(u, lag_table, seg_len, res_mode):
    """
    lag_table: (C, K) int32 (for shared lag, all rows equal; for fixed lag, all entries equal).
    """
    C, T = u.shape
    res = np.empty((C, T), dtype=np.uint32)
    for c in range(C):
        for t in range(T):
            if t == 0:
                res[c, 0] = u[c, 0]
            else:
                L = int(lag_table[c, t // seg_len])
                p = t - L if t >= L else t - 1
                if res_mode == 0:
                    res[c, t] = u[c, t] ^ u[c, p]
                else:
                    res[c, t] = _zz_enc_u32(u[c, t] - u[c, p])
    return res


@njit
def _invert_predictor_u32(res, lag_table, seg_len, res_mode):
    C, T = res.shape
    u = np.empty((C, T), dtype=np.uint32)
    for c in range(C):
        for t in range(T):
            if t == 0:
                u[c, 0] = res[c, 0]
            else:
                L = int(lag_table[c, t // seg_len])
                p = t - L if t >= L else t - 1
                if res_mode == 0:
                    u[c, t] = res[c, t] ^ u[c, p]
                else:
                    u[c, t] = u[c, p] + _zz_dec_u32(res[c, t])
    return u


@njit
def _apply_predictor_u64(u, lag_table, seg_len, res_mode):
    C, T = u.shape
    res = np.empty((C, T), dtype=np.uint64)
    for c in range(C):
        for t in range(T):
            if t == 0:
                res[c, 0] = u[c, 0]
            else:
                L = int(lag_table[c, t // seg_len])
                p = t - L if t >= L else t - 1
                if res_mode == 0:
                    res[c, t] = u[c, t] ^ u[c, p]
                else:
                    res[c, t] = _zz_enc_u64(u[c, t] - u[c, p])
    return res


@njit
def _invert_predictor_u64(res, lag_table, seg_len, res_mode):
    C, T = res.shape
    u = np.empty((C, T), dtype=np.uint64)
    for c in range(C):
        for t in range(T):
            if t == 0:
                u[c, 0] = res[c, 0]
            else:
                L = int(lag_table[c, t // seg_len])
                p = t - L if t >= L else t - 1
                if res_mode == 0:
                    u[c, t] = res[c, t] ^ u[c, p]
                else:
                    u[c, t] = u[c, p] + _zz_dec_u64(res[c, t])
    return u


# ---------------------------------------------------------------------------
# Lag Path Coding (Bit-Exact, Self-Contained, Identical for M3 & M4)
# ---------------------------------------------------------------------------

def encode_lag_paths(paths: np.ndarray) -> bytes:
    """
    paths: (P, K) int32 with values in [1, 255].
    Encodes initial lag L[p, 0] (1 byte each) + ZigZag deltas for k=1..K-1
    using huff_encode_u8 (if max_lag <= 128, delta in [-127, 127] -> zz in [0, 254]).
    For general lags up to 255, uses uint16 if any |delta| > 127.
    """
    P, K = paths.shape
    init_lags = paths[:, 0].astype(np.uint16)
    if K == 1:
        return b"\x00" + init_lags.tobytes()

    deltas = paths[:, 1:] - paths[:, :-1]  # (P, K-1)
    if int(np.max(np.abs(deltas))) <= 127:
        d = deltas.reshape(-1).astype(np.int32)
        zz = ((d << 1) ^ (d >> 31)).astype(np.uint8)
        enc_deltas = huff_encode_u8(zz)
        return b"\x01" + init_lags.tobytes() + enc_deltas
    else:
        return b"\x02" + paths.astype(np.uint16).tobytes()


def decode_lag_paths(buf: bytes, P: int, K: int) -> np.ndarray:
    mode = buf[0]
    if mode == 0:
        init = np.frombuffer(buf, dtype=np.uint16, offset=1, count=P).astype(np.int32)
        return init.reshape(P, 1)
    elif mode == 1:
        init_bytes = P * 2
        init = np.frombuffer(buf, dtype=np.uint16, offset=1, count=P).astype(np.int32)
        zz = huff_decode_u8(buf[1 + init_bytes:], P * (K - 1))
        zz32 = zz.astype(np.int32)
        d = (zz32 >> 1) ^ -(zz32 & 1)
        d = d.reshape(P, K - 1)
        out = np.empty((P, K), dtype=np.int32)
        out[:, 0] = init
        for k in range(1, K):
            out[:, k] = out[:, k - 1] + d[:, k - 1]
        return out
    elif mode == 2:
        arr = np.frombuffer(buf, dtype=np.uint16, offset=1, count=P * K).astype(np.int32)
        return arr.reshape(P, K)
    else:
        raise ValueError(f"Unknown lag path mode: {mode}")


# ---------------------------------------------------------------------------
# Unified Residual Entropy Backends (Identical across all methods)
# ---------------------------------------------------------------------------

def encode_residuals(res: np.ndarray, entropy_id: int) -> bytes:
    """Encode (C, T) uint32 or uint64 residual array using specified entropy backend."""
    C, T = res.shape
    if entropy_id == ENTROPY_BITLEN_HUFF:
        flat = np.ascontiguousarray(res).reshape(-1)
        if res.dtype == np.uint32:
            blens, payload = _pack_bitlen_payload_u32(flat)
        else:
            blens, payload = _pack_bitlen_payload_u64(flat)
        huff_blens = huff_encode_u8(blens)
        return struct.pack("<I", len(huff_blens)) + huff_blens + payload.tobytes()

    # Byte-Split (columnar byte-plane transposition): (C, T, W) -> (W, C, T)
    w = res.dtype.itemsize
    raw_bytes = np.ascontiguousarray(res).view(np.uint8).reshape(C, T, w)
    split_bytes = np.ascontiguousarray(raw_bytes.transpose(2, 0, 1)).tobytes()

    if entropy_id == ENTROPY_BYTESPLIT_ZSTD:
        return std_zstd.compress(split_bytes, level=3)
    elif entropy_id == ENTROPY_BYTESPLIT_ZLIB:
        return zlib.compress(split_bytes, level=6)
    else:
        raise ValueError(f"Unknown entropy_id: {entropy_id}")


def decode_residuals(buf: bytes, C: int, T: int, dtype_flag: int, entropy_id: int) -> np.ndarray:
    u_dtype = np.uint32 if dtype_flag == DTYPE_F32 else np.uint64
    if entropy_id == ENTROPY_BITLEN_HUFF:
        huff_len = struct.unpack("<I", buf[:4])[0]
        huff_blens = buf[4:4 + huff_len]
        payload = np.frombuffer(buf, dtype=np.uint8, offset=4 + huff_len)
        blens = huff_decode_u8(huff_blens, C * T)
        if dtype_flag == DTYPE_F32:
            flat = _unpack_bitlen_payload_u32(blens, payload)
        else:
            flat = _unpack_bitlen_payload_u64(blens, payload)
        return flat.reshape(C, T)

    if entropy_id == ENTROPY_BYTESPLIT_ZSTD:
        split_bytes = std_zstd.decompress(buf)
    elif entropy_id == ENTROPY_BYTESPLIT_ZLIB:
        split_bytes = zlib.decompress(buf)
    else:
        raise ValueError(f"Unknown entropy_id: {entropy_id}")

    w = 4 if dtype_flag == DTYPE_F32 else 8
    arr = np.frombuffer(split_bytes, dtype=np.uint8).reshape(w, C, T)
    unsplit = np.ascontiguousarray(arr.transpose(1, 2, 0))
    return unsplit.view(u_dtype).reshape(C, T)


# ---------------------------------------------------------------------------
# Full-Billed Block Encoder & Standalone Decoder
# ---------------------------------------------------------------------------

def encode_block(
    x: np.ndarray,
    method_id: int,
    entropy_id: int = ENTROPY_BITLEN_HUFF,
    res_mode: int = RES_XOR,
    seg_len: int = 32,
    lag_min: int = 20,
    lag_max: int = 128,
    dp_penalty_change: float = 3.0,
    dp_penalty_jump: float = 7.5,
    allow_lag1_in_var: bool = True,
):
    """
    Encode (C, T) float32/float64 array into a standalone bit-exact bytes blob.
    Returns (blob: bytes, breakdown: dict).
    """
    assert x.ndim == 2
    C, T = x.shape
    if x.dtype == np.float32:
        dtype_flag = DTYPE_F32
        u = x.view(np.uint32) if res_mode == RES_XOR else float_to_ord_u(x)
    elif x.dtype == np.float64:
        dtype_flag = DTYPE_F64
        u = x.view(np.uint64) if res_mode == RES_XOR else float_to_ord_u(x)
    else:
        raise ValueError(f"Unsupported dtype: {x.dtype}")

    u = np.ascontiguousarray(u)
    K = (T + seg_len - 1) // seg_len
    L_cap = min(lag_max, max(1, T - 1))

    side_bytes = b""
    chosen_lags = None

    if method_id == METHOD_RAW:
        res = u
    elif method_id == METHOD_ADJ:
        lag_table = np.ones((C, K), dtype=np.int32)
        res = _apply_predictor_u32(u, lag_table, seg_len, res_mode) if dtype_flag == DTYPE_F32 else _apply_predictor_u64(u, lag_table, seg_len, res_mode)
    else:
        # Build candidate lag set
        if method_id == METHOD_FIXED_STRICT:
            lo = min(lag_min, L_cap)
            cand_lags = np.arange(lo, L_cap + 1, dtype=np.int32)
        elif method_id == METHOD_FIXED_ANY:
            if lag_min <= 2:
                cand_lags = np.arange(1, L_cap + 1, dtype=np.int32)
            else:
                per = np.arange(min(lag_min, L_cap), L_cap + 1, dtype=np.int32)
                cand_lags = np.unique(np.concatenate([np.array([1], dtype=np.int32), per]))
        else:
            # M3 (indep var) or M4 (shared var)
            if allow_lag1_in_var:
                if lag_min <= 2:
                    cand_lags = np.arange(1, L_cap + 1, dtype=np.int32)
                else:
                    per = np.arange(min(lag_min, L_cap), L_cap + 1, dtype=np.int32)
                    cand_lags = np.unique(np.concatenate([np.array([1], dtype=np.int32), per]))
            else:
                lo = min(lag_min, L_cap)
                cand_lags = np.arange(lo, L_cap + 1, dtype=np.int32)

        costs = (
            _segment_costs_u32(u, cand_lags, seg_len, res_mode)
            if dtype_flag == DTYPE_F32
            else _segment_costs_u64(u, cand_lags, seg_len, res_mode)
        )  # (K, C, M)

        if method_id in (METHOD_FIXED_STRICT, METHOD_FIXED_ANY):
            tot_cost = costs.sum(axis=(0, 1))  # (M,)
            best_L = int(cand_lags[int(np.argmin(tot_cost))])
            lag_table = np.full((C, K), best_L, dtype=np.int32)
            side_bytes = struct.pack("<H", best_L)
            chosen_lags = [best_L]
        elif method_id == METHOD_INDEP_VAR:
            lag_table = np.empty((C, K), dtype=np.int32)
            for c in range(C):
                lag_table[c] = _viterbi_lag_path(costs[:, c, :], cand_lags, dp_penalty_change, dp_penalty_jump)
            side_bytes = encode_lag_paths(lag_table)
            chosen_lags = lag_table.tolist()
        elif method_id == METHOD_SHARED_VAR:
            shared_costs = costs.sum(axis=1)  # (K, M)
            shared_path = _viterbi_lag_path(shared_costs, cand_lags, dp_penalty_change, dp_penalty_jump)
            lag_table = np.broadcast_to(shared_path.reshape(1, K), (C, K)).copy()
            side_bytes = encode_lag_paths(shared_path.reshape(1, K))
            chosen_lags = shared_path.tolist()
        else:
            raise ValueError(f"Unknown method_id: {method_id}")

        res = (
            _apply_predictor_u32(u, lag_table, seg_len, res_mode)
            if dtype_flag == DTYPE_F32
            else _apply_predictor_u64(u, lag_table, seg_len, res_mode)
        )

    res_bytes = encode_residuals(res, entropy_id)

    # Header: magic(4) + method(1) + dtype(1) + res_mode(1) + entropy(1) + C(2) + T(4) + seg_len(2) + side_len(4) = 20 bytes
    header = struct.pack(
        "<4sBBBBHIHI",
        MAGIC,
        method_id,
        dtype_flag,
        res_mode,
        entropy_id,
        C,
        T,
        seg_len,
        len(side_bytes),
    )
    blob = header + side_bytes + res_bytes
    breakdown = {
        "raw_bytes": int(x.nbytes),
        "total_bytes": int(len(blob)),
        "header_bytes": int(len(header)),
        "side_bytes": int(len(side_bytes)),
        "residual_bytes": int(len(res_bytes)),
        "chosen_lags": chosen_lags,
    }
    assert breakdown["header_bytes"] + breakdown["side_bytes"] + breakdown["residual_bytes"] == breakdown["total_bytes"]
    return blob, breakdown


def decode_block(blob: bytes) -> np.ndarray:
    """Standalone bit-exact decoder from full-billed bytes blob."""
    magic, method_id, dtype_flag, res_mode, entropy_id, C, T, seg_len, side_len = struct.unpack(
        "<4sBBBBHIHI", blob[:20]
    )
    assert magic == MAGIC, f"Bad magic: {magic}"
    side_bytes = blob[20:20 + side_len]
    res_bytes = blob[20 + side_len:]

    res = decode_residuals(res_bytes, C, T, dtype_flag, entropy_id)
    K = (T + seg_len - 1) // seg_len

    if method_id == METHOD_RAW:
        u = res
    else:
        if method_id == METHOD_ADJ:
            lag_table = np.ones((C, K), dtype=np.int32)
        elif method_id in (METHOD_FIXED_STRICT, METHOD_FIXED_ANY):
            best_L = struct.unpack("<H", side_bytes)[0]
            lag_table = np.full((C, K), best_L, dtype=np.int32)
        elif method_id == METHOD_INDEP_VAR:
            lag_table = decode_lag_paths(side_bytes, C, K)
        elif method_id == METHOD_SHARED_VAR:
            shared_path = decode_lag_paths(side_bytes, 1, K)
            lag_table = np.broadcast_to(shared_path, (C, K)).copy()
        else:
            raise ValueError(f"Unknown method_id: {method_id}")

        u = (
            _invert_predictor_u32(res, lag_table, seg_len, res_mode)
            if dtype_flag == DTYPE_F32
            else _invert_predictor_u64(res, lag_table, seg_len, res_mode)
        )

    if res_mode == RES_XOR:
        return u.view(np.float32 if dtype_flag == DTYPE_F32 else np.float64)
    else:
        return ord_u_to_float(u, dtype_flag)


def verify_bit_exact(orig: np.ndarray, decoded: np.ndarray) -> bool:
    return (
        orig.dtype == decoded.dtype
        and orig.shape == decoded.shape
        and np.ascontiguousarray(orig).tobytes() == np.ascontiguousarray(decoded).tobytes()
    )


if __name__ == "__main__":
    # Built-in self-test covering all methods, backends, residual modes, and dtypes
    rng = np.random.default_rng(42)
    for dt in (np.float32, np.float64):
        # Periodic + warping synthetic test block including zeros, -0.0, sign flips
        t = np.arange(300, dtype=np.float64)
        phase = 2 * np.pi * (t / 50.0 + 0.0002 * t * t)
        x = np.stack([np.sin(phase + c) + 0.01 * rng.standard_normal(300) for c in range(4)], axis=0).astype(dt)
        x[0, 10] = dt(-0.0)
        x[1, 20] = dt(0.0)
        for ent in (ENTROPY_BITLEN_HUFF, ENTROPY_BYTESPLIT_ZSTD, ENTROPY_BYTESPLIT_ZLIB):
            for rmode in (RES_XOR, RES_ORD_DELTA):
                for mid in METHOD_NAMES:
                    blob, bd = encode_block(x, mid, entropy_id=ent, res_mode=rmode, seg_len=32)
                    rec = decode_block(blob)
                    assert verify_bit_exact(x, rec), f"Bit-exact failed: {dt} ent={ent} rmode={rmode} mid={mid}"
    print("[slc_codecs] ALL bit-exact self-tests PASSED (2 dtypes x 3 backends x 2 res_modes x 6 methods = 72 cases)!")

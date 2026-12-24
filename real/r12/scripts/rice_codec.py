"""
R12 Independent Rice-256 Residual Entropy Backend & Self-Describing SLI2 Block Codec.

Replaces R02's `ENT_BITLEN_HUFF` residual backend with an independent Golomb-Rice backend:
  - Fixed 1 Rice partition per 256 samples per column (16 partitions/column for T=4096).
  - Exhaustive k search over k in 0..15 per partition (4-bit k per partition, tightly nibble-packed).
  - Signed int16 residuals mapped bijectively via ZigZag to uint32 in [0, 65535].
  - Full accounting of subheader (2B), warmup seed d[:, 0] (2*C B in standard mode, 0B in no_warmup),
    nibble-packed k table, unary quotients + stop bits + k-bit remainders + final byte-alignment padding.
  - Preserves R02's exact 18-byte SLI2 block header, exact path encoding (`encode_paths_u16_smart`),
    and exact +1B fallback selector (`0xE0` primary, `0xE1` delta1, `0xE2` delta2).
  - Standalone decoder `decode_int_block_r12(blob)` reconstructs bit-exact int16 arrays from bytes alone.
  - Also includes zero-test-tuning Rice-cost-aware segment cost functions (CA1 local min-k, CA2 partition-k CD).
"""

import struct
import sys
from pathlib import Path

import numpy as np
from numba import njit

R12_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R12_DIR.parent
sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "scripts"))

import task3_eval_mitbih as r02
from slc_codecs import _viterbi_lag_path

ENT_RICE_256 = 5         # Standard mode: raw int16 warmup d[:,0] + 16 fixed 256-pt Rice partitions per col
ENT_RICE_256_NOWARM = 6  # Sensitivity mode: d[:,0] coded inside partition 0 [0..255]


# ---------------------------------------------------------------------------
# 1. Numba Golomb-Rice Core (Exact Bitstream Encode & Decode)
# ---------------------------------------------------------------------------

@njit
def _zz_i16_to_u32(v):
    s = np.int32(v)
    return np.uint32((s << 1) ^ (s >> 31))


@njit
def _unzz_u32_to_i16(u):
    return np.int16(np.int32((u >> np.uint32(1)) ^ np.uint32(-np.int32(u & np.uint32(1)))))


@njit
def _best_rice_k_slice(d_row, t0, t1):
    """Exhaustively evaluate k=0..15 on signed int16 slice d_row[t0:t1]. Return (best_k, best_bits, unary_bits, rem_bits)."""
    best_k = 0
    best_bits = np.int64(1 << 60)
    best_unary = np.int64(0)
    best_rem = np.int64(0)
    n = t1 - t0
    for k in range(16):
        q_sum = np.int64(0)
        for t in range(t0, t1):
            u = _zz_i16_to_u32(d_row[t])
            q_sum += np.int64(u >> np.uint32(k))
        unary = q_sum + np.int64(n)  # q zero-bits + 1 stop-bit per sample
        rem = np.int64(n) * np.int64(k)
        tot = unary + rem
        if tot < best_bits:
            best_bits = tot
            best_k = k
            best_unary = unary
            best_rem = rem
    return np.uint8(best_k), best_bits, best_unary, best_rem


@njit
def _rice_encode_numba(d_i16, part_len, separate_warmup):
    """
    Encode (C, T) int16 residuals using fixed per-column Rice partitions of length `part_len`.
    Returns (ks (C, n_parts) uint8, bitbuf uint8[], total_bits, unary_bits, rem_bits, pad_bits).
    """
    C, T = d_i16.shape
    n_parts = (T + part_len - 1) // part_len
    ks = np.empty((C, n_parts), dtype=np.uint8)
    total_bits = np.int64(0)
    total_unary = np.int64(0)
    total_rem = np.int64(0)

    # Pass 1: exhaustive k=0..15 per (c, p)
    for c in range(C):
        for p in range(n_parts):
            t0 = p * part_len
            if separate_warmup and t0 == 0:
                t0 = 1
            t1 = min(T, (p + 1) * part_len)
            if t0 >= t1:
                ks[c, p] = np.uint8(0)
            else:
                bk, bbits, bunary, brem = _best_rice_k_slice(d_i16[c], t0, t1)
                ks[c, p] = bk
                total_bits += bbits
                total_unary += bunary
                total_rem += brem

    n_bytes = (total_bits + 7) // 8
    bitbuf = np.zeros(n_bytes, dtype=np.uint8)
    bit_pos = np.int64(0)

    # Pass 2: pack exact MSB-first bitstream
    for c in range(C):
        for p in range(n_parts):
            t0 = p * part_len
            if separate_warmup and t0 == 0:
                t0 = 1
            t1 = min(T, (p + 1) * part_len)
            k = int(ks[c, p])
            mask = np.uint32((1 << k) - 1) if k > 0 else np.uint32(0)
            for t in range(t0, t1):
                u = _zz_i16_to_u32(d_i16[c, t])
                q = int(u >> np.uint32(k))
                # Write q zero-bits (bitbuf is zero-initialized) + 1 stop-bit
                bit_pos += q
                bitbuf[bit_pos >> 3] |= np.uint8(1 << (7 - (bit_pos & 7)))
                bit_pos += 1
                # Write k remainder bits (MSB to LSB)
                if k > 0:
                    r = u & mask
                    for b in range(k - 1, -1, -1):
                        if (r >> np.uint32(b)) & np.uint32(1):
                            bitbuf[bit_pos >> 3] |= np.uint8(1 << (7 - (bit_pos & 7)))
                        bit_pos += 1

    assert bit_pos == total_bits
    pad_bits = (8 - (total_bits & 7)) & 7
    return ks, bitbuf, total_bits, total_unary, total_rem, pad_bits


@njit
def _rice_decode_numba(bitbuf, ks, C, T, part_len, separate_warmup, warmup_i16):
    """Decode exact Rice bitstream back to (C, T) int16 array. Returns (d_i16, bit_pos)."""
    d = np.empty((C, T), dtype=np.int16)
    n_parts = (T + part_len - 1) // part_len
    if separate_warmup:
        for c in range(C):
            d[c, 0] = warmup_i16[c]

    bit_pos = np.int64(0)
    n_bits_avail = np.int64(len(bitbuf)) * 8

    for c in range(C):
        for p in range(n_parts):
            t0 = p * part_len
            if separate_warmup and t0 == 0:
                t0 = 1
            t1 = min(T, (p + 1) * part_len)
            k = int(ks[c, p])
            for t in range(t0, t1):
                q = 0
                while True:
                    assert bit_pos < n_bits_avail
                    b = (int(bitbuf[bit_pos >> 3]) >> (7 - (bit_pos & 7))) & 1
                    bit_pos += 1
                    if b == 1:
                        break
                    q += 1
                r = np.uint32(0)
                for _ in range(k):
                    assert bit_pos < n_bits_avail
                    b = (int(bitbuf[bit_pos >> 3]) >> (7 - (bit_pos & 7))) & 1
                    bit_pos += 1
                    r = (r << np.uint32(1)) | np.uint32(b)
                u = (np.uint32(q) << np.uint32(k)) | r
                d[c, t] = _unzz_u32_to_i16(u)

    return d, bit_pos


def encode_int_residuals_rice(d_i16: np.ndarray, part_log2: int = 8, separate_warmup: bool = True):
    """
    Self-describing Rice-256 residual encoder.
    Layout:
      [flags: u8] (bit0 = separate_warmup)
      [part_log2: u8] (8 => 256)
      [warmup: C * int16 little-endian] (only if separate_warmup)
      [k_nibbles: ceil(C * n_parts / 2) bytes] (4 bits per partition, high nibble first)
      [bitstream: ceil(total_bits / 8) bytes]
    """
    assert d_i16.ndim == 2 and d_i16.dtype == np.int16
    C, T = d_i16.shape
    part_len = 1 << part_log2
    d_c = np.ascontiguousarray(d_i16, dtype=np.int16)
    ks, bitbuf, total_bits, unary_bits, rem_bits, pad_bits = _rice_encode_numba(d_c, part_len, separate_warmup)

    flags = 1 if separate_warmup else 0
    subhdr = bytes([flags, part_log2])
    warmup_b = np.ascontiguousarray(d_c[:, 0], dtype="<i2").tobytes() if separate_warmup else b""

    k_flat = ks.reshape(-1)
    n_k = len(k_flat)
    n_k_bytes = (n_k + 1) // 2
    k_packed = bytearray(n_k_bytes)
    for i in range(0, n_k, 2):
        hi = int(k_flat[i]) & 0x0F
        lo = int(k_flat[i + 1]) & 0x0F if (i + 1 < n_k) else 0
        k_packed[i >> 1] = (hi << 4) | lo
    k_bytes = bytes(k_packed)

    bs_bytes = bitbuf.tobytes()
    out = subhdr + warmup_b + k_bytes + bs_bytes
    info = {
        "res_total_bytes": len(out),
        "res_subhdr_bytes": len(subhdr),
        "res_warmup_bytes": len(warmup_b),
        "res_k_bytes": len(k_bytes),
        "res_bitstream_bytes": len(bs_bytes),
        "rice_total_bits": int(total_bits),
        "rice_unary_bits": int(unary_bits),
        "rice_rem_bits": int(rem_bits),
        "rice_pad_bits": int(pad_bits),
        "k_min": int(k_flat.min()),
        "k_max": int(k_flat.max()),
        "k_mean": float(k_flat.mean()),
        "ks": ks,
    }
    return out, info


def decode_int_residuals_rice(buf: bytes, C: int, T: int) -> np.ndarray:
    flags = buf[0]
    part_log2 = buf[1]
    separate_warmup = bool(flags & 1)
    part_len = 1 << part_log2
    pos = 2

    if separate_warmup:
        warmup = np.frombuffer(buf, dtype="<i2", offset=pos, count=C).copy()
        pos += 2 * C
    else:
        warmup = np.zeros(C, dtype=np.int16)

    n_parts = (T + part_len - 1) // part_len
    n_k = C * n_parts
    n_k_bytes = (n_k + 1) // 2
    k_packed = buf[pos : pos + n_k_bytes]
    pos += n_k_bytes

    k_flat = np.empty(n_k, dtype=np.uint8)
    for i in range(n_k):
        byte_val = k_packed[i >> 1]
        k_flat[i] = (byte_val >> 4) if ((i & 1) == 0) else (byte_val & 0x0F)
    ks = k_flat.reshape(C, n_parts)

    bitbuf = np.frombuffer(buf, dtype=np.uint8, offset=pos)
    d, bit_pos = _rice_decode_numba(bitbuf, ks, C, T, part_len, separate_warmup, warmup)
    consumed_bytes = (int(bit_pos) + 7) // 8
    assert consumed_bytes == len(bitbuf), f"Trailing/missing Rice bytes: consumed {consumed_bytes} vs {len(bitbuf)}"
    # Verify trailing padding bits are zero
    rem_pad = (8 - (int(bit_pos) & 7)) & 7
    if rem_pad > 0:
        last_byte = int(bitbuf[consumed_bytes - 1])
        assert (last_byte & ((1 << rem_pad) - 1)) == 0, "Non-zero Rice padding bits!"
    return d


# ---------------------------------------------------------------------------
# 2. Zero-Test-Tuning Rice Cost-Aware Segment Cost Functions (CA1 & CA2)
# ---------------------------------------------------------------------------

@njit
def _rice_segment_costs_local(x, cand_lags, seg_len, part_len, separate_warmup):
    """
    CA1: Exact local Rice minimum-k bit cost per (segment, channel, candidate_lag).
    When seg_len > part_len (e.g. seg_len=4096, part_len=256), evaluates sum of min_{k=0..15}
    across the exact 256-sample partitions (100% exact Rice bit cost for seg_len=4096!).
    When seg_len <= part_len (e.g. 32 or 128), evaluates min_{k=0..15} over the segment samples.
    """
    C, T = x.shape
    M = len(cand_lags)
    K = (T + seg_len - 1) // seg_len
    costs = np.zeros((K, C, M), dtype=np.int64)
    u_buf = np.empty(part_len, dtype=np.uint32)
    for k_seg in range(K):
        t0 = k_seg * seg_len
        t1 = min(T, t0 + seg_len)
        for c in range(C):
            for m_idx in range(M):
                L = int(cand_lags[m_idx])
                seg_tot = np.int64(0)
                sub_start = t0
                while sub_start < t1:
                    part_end = ((sub_start // part_len) + 1) * part_len
                    sub_end = min(t1, part_end)
                    eff_start = sub_start
                    if separate_warmup and eff_start == 0:
                        eff_start = 1
                    n_s = sub_end - eff_start
                    if n_s > 0:
                        # Compute ZigZag residuals ONCE into u_buf[0:n_s]
                        for idx in range(n_s):
                            t = eff_start + idx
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
                            u_buf[idx] = np.uint32((diff << 1) ^ (diff >> 31))
                        best_b = np.int64(1 << 60)
                        for rk in range(16):
                            q_sum = np.int64(0)
                            urk = np.uint32(rk)
                            for idx in range(n_s):
                                q_sum += np.int64(u_buf[idx] >> urk)
                            tot = q_sum + np.int64(n_s) * np.int64(1 + rk)
                            if tot < best_b:
                                best_b = tot
                        seg_tot += best_b
                    sub_start = sub_end
                costs[k_seg, c, m_idx] = seg_tot
    return costs


@njit
def _rice_segment_costs_given_k(x, cand_lags, seg_len, ks_part, part_len, separate_warmup):
    """
    CA2 step: Given fixed 256-sample partition parameters ks_part (C, n_parts),
    compute exact additive Rice bit cost per (segment, channel, candidate_lag).
    """
    C, T = x.shape
    M = len(cand_lags)
    K = (T + seg_len - 1) // seg_len
    costs = np.zeros((K, C, M), dtype=np.int64)
    for k_seg in range(K):
        t0 = k_seg * seg_len
        t1 = min(T, t0 + seg_len)
        for c in range(C):
            for m_idx in range(M):
                L = int(cand_lags[m_idx])
                tot = np.int64(0)
                eff_start = t0
                if separate_warmup and eff_start == 0:
                    eff_start = 1
                for t in range(eff_start, t1):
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
                    u = np.uint32((diff << 1) ^ (diff >> 31))
                    rk = int(ks_part[c, t // part_len])
                    tot += np.int64(u >> np.uint32(rk)) + np.int64(1 + rk)
                costs[k_seg, c, m_idx] = tot
    return costs


# ---------------------------------------------------------------------------
# 3. Full-Billed SLI2 Block Encoder/Decoder Supporting Rice-256 & R02 Backends
# ---------------------------------------------------------------------------

def build_shared_path(
    x: np.ndarray,
    seg_len: int,
    lag_min: int,
    lag_max: int,
    selector_mode: str = "r02",
    dp_c: float = 6.0,
    dp_j: float = 15.0,
    separate_warmup: bool = True,
):
    """
    Build shared lag path sh_path of shape (K,) int32 using:
      - 'r02': exact R02 _int_segment_costs + _viterbi_lag_path(dp_c=6.0, dp_j=15.0)
      - 'ca1_local_rice': local exact Rice min-k segment cost + frozen dp=(6.0, 15.0)
      - 'ca2_partk_cd': CA1 init + 2 deterministic partition-k coordinate-descent passes + frozen dp=(6.0, 15.0)
    """
    C, T = x.shape
    K = (T + seg_len - 1) // seg_len
    L_cap = min(lag_max, T - 1)
    per = np.arange(min(lag_min, L_cap), L_cap + 1, dtype=np.int32)
    prefix = np.array([0, 1], dtype=np.int32)
    cand = np.unique(np.concatenate([prefix, per]))

    if selector_mode == "r02":
        costs = r02._int_segment_costs(x, cand, seg_len)
        sh_path = _viterbi_lag_path(costs.sum(axis=1), cand, dp_c, dp_j)
        return sh_path, cand
    elif selector_mode == "ca1_local_rice":
        costs = _rice_segment_costs_local(x, cand, seg_len, 256, separate_warmup)
        sh_path = _viterbi_lag_path(costs.sum(axis=1), cand, dp_c, dp_j)
        return sh_path, cand
    elif selector_mode == "ca2_partk_cd":
        # Start from CA1 path
        costs0 = _rice_segment_costs_local(x, cand, seg_len, 256, separate_warmup)
        sh_path = _viterbi_lag_path(costs0.sum(axis=1), cand, dp_c, dp_j)
        if seg_len >= 256:
            # At seg_len=4096, CA1 is already exact over 256-sample partitions
            return sh_path, cand
        # 2 deterministic passes of partition-k coordinate descent (zero test tuning)
        for _ in range(2):
            lag_table = np.broadcast_to(sh_path.reshape(1, K), (C, K)).copy()
            d_cur = r02._apply_int_lag_predictor(x, lag_table, seg_len)
            ks_cur, _, _, _, _, _ = _rice_encode_numba(d_cur, 256, separate_warmup)
            costs_k = _rice_segment_costs_given_k(x, cand, seg_len, ks_cur, 256, separate_warmup)
            new_path = _viterbi_lag_path(costs_k.sum(axis=1), cand, dp_c, dp_j)
            if np.array_equal(new_path, sh_path):
                break
            sh_path = new_path
        return sh_path, cand
    else:
        raise ValueError(f"Unknown selector_mode: {selector_mode}")


def encode_int_block_rice_from_residuals(
    d_i16: np.ndarray,
    method_id: int,
    seg_len: int,
    side_bytes: bytes,
    separate_warmup: bool = True,
):
    C, T = d_i16.shape
    ent_id = ENT_RICE_256 if separate_warmup else ENT_RICE_256_NOWARM
    res_bytes, rinfo = encode_int_residuals_rice(d_i16, part_log2=8, separate_warmup=separate_warmup)
    header = struct.pack("<4sBBHIHI", r02.MAGIC_INT, method_id, ent_id, C, T, seg_len, len(side_bytes))
    blob = header + side_bytes + res_bytes
    bd = {
        "raw_bytes": int(d_i16.nbytes),
        "total_bytes": int(len(blob)),
        "header_bytes": int(len(header)),
        "side_bytes": int(len(side_bytes)),
        "residual_bytes": int(len(res_bytes)),
        "res_subhdr_bytes": rinfo["res_subhdr_bytes"],
        "res_warmup_bytes": rinfo["res_warmup_bytes"],
        "res_k_bytes": rinfo["res_k_bytes"],
        "res_bitstream_bytes": rinfo["res_bitstream_bytes"],
        "rice_unary_bits": rinfo["rice_unary_bits"],
        "rice_rem_bits": rinfo["rice_rem_bits"],
        "rice_pad_bits": rinfo["rice_pad_bits"],
        "k_mean": rinfo["k_mean"],
        "k_min": rinfo["k_min"],
        "k_max": rinfo["k_max"],
    }
    return blob, bd


def encode_shared_rice_with_fb(
    x: np.ndarray,
    seg_len: int,
    lag_min: int,
    lag_max: int,
    selector_mode: str = "r02",
    separate_warmup: bool = True,
    precomputed_d1=None,
    precomputed_d2=None,
):
    """
    Encode shared-path block with Rice-256 residual backend and R02-identical d1/d2 fallback (+1B selector).
    Returns both pre-fallback blob/stats and post-fallback blob/stats, plus path diagnostics.
    """
    C, T = x.shape
    K = (T + seg_len - 1) // seg_len
    sh_path, cand = build_shared_path(
        x, seg_len=seg_len, lag_min=lag_min, lag_max=lag_max,
        selector_mode=selector_mode, dp_c=6.0, dp_j=15.0, separate_warmup=separate_warmup,
    )
    # Candidate membership check
    assert ((sh_path <= 1) | ((sh_path >= lag_min) & (sh_path <= lag_max))).all()

    lag_table = np.broadcast_to(sh_path.reshape(1, K), (C, K)).copy()
    side_bytes = r02.encode_paths_u16_smart(sh_path.reshape(1, K), joint=False)
    d_prim = r02._apply_int_lag_predictor(x, lag_table, seg_len)
    blob_prim, bd_prim = encode_int_block_rice_from_residuals(
        d_prim, r02.INT_M_SHARED_VAR, seg_len, side_bytes, separate_warmup=separate_warmup
    )

    if precomputed_d1 is None:
        d1 = r02._encode_delta1_i16(x)
        blob_d1, bd_d1 = encode_int_block_rice_from_residuals(d1, r02.INT_M_DELTA1, 32, b"", separate_warmup=separate_warmup)
    else:
        blob_d1, bd_d1 = precomputed_d1

    if precomputed_d2 is None:
        d2 = r02._encode_delta2_i16(x)
        blob_d2, bd_d2 = encode_int_block_rice_from_residuals(d2, r02.INT_M_DELTA2, 32, b"", separate_warmup=separate_warmup)
    else:
        blob_d2, bd_d2 = precomputed_d2

    # Identical R02 fallback comparison rule (strict `<` in order primary -> d1 -> d2)
    best_code = 0xE0
    best_blob = blob_prim
    best_bd = bd_prim
    fell_back = 0

    if len(blob_d1) < len(best_blob):
        best_code = 0xE1
        best_blob = blob_d1
        best_bd = bd_d1
        fell_back = 1

    if len(blob_d2) < len(best_blob):
        best_code = 0xE2
        best_blob = blob_d2
        best_bd = bd_d2
        fell_back = 2

    final_blob = bytes([best_code]) + best_blob
    path_stats = {
        "n_seg_total": int(K),
        "n_seg_lag0": int((sh_path == 0).sum()),
        "n_seg_lag1": int((sh_path == 1).sum()),
        "n_seg_long": int((sh_path > 1).sum()),
        "n_switches": int((sh_path[1:] != sh_path[:-1]).sum()) if K > 1 else 0,
        "path_mode": int(side_bytes[0]) if len(side_bytes) > 0 else -1,
    }
    return {
        "blob_prim": blob_prim,
        "bd_prim": bd_prim,
        "blob_final": final_blob,
        "bd_final": {
            **best_bd,
            "selector_bytes": 1,
            "total_bytes": int(len(final_blob)),
            "fell_back": fell_back,
            "sel_code": best_code,
            "d1_bytes": int(len(blob_d1)),
            "d2_bytes": int(len(blob_d2)),
        },
        "path_stats": path_stats,
        "sh_path": sh_path,
    }


def decode_int_block_r12(blob: bytes) -> np.ndarray:
    """Standalone bit-exact decoder for SLI2 blocks with R02 backends or Rice-256 backends (ent_id 5/6)."""
    if blob[0] in (0xE0, 0xE1, 0xE2):
        return decode_int_block_r12(blob[1:])
    magic, method_id, ent_id, C, T, seg_len, side_len = struct.unpack("<4sBBHIHI", blob[:18])
    assert magic == r02.MAGIC_INT, f"Bad magic: {magic!r}"
    side_bytes = blob[18 : 18 + side_len]
    res_bytes = blob[18 + side_len :]

    if ent_id in (ENT_RICE_256, ENT_RICE_256_NOWARM):
        d = decode_int_residuals_rice(res_bytes, C, T)
    else:
        d = r02.decode_int_residuals(res_bytes, C, T, ent_id)

    if method_id == r02.INT_M_RAW:
        return d
    elif method_id == r02.INT_M_DELTA1:
        return r02._decode_delta1_i16(d)
    elif method_id == r02.INT_M_DELTA2:
        return r02._decode_delta2_i16(d)

    K = (T + seg_len - 1) // seg_len
    if method_id == r02.INT_M_FIXED_PER:
        best_L = struct.unpack("<H", side_bytes)[0]
        lag_table = np.full((C, K), best_L, dtype=np.int32)
    elif method_id in (r02.INT_M_INDEP_VAR, r02.INT_M_INDEP_JOINT):
        lag_table = r02.decode_paths_u16_smart(side_bytes, C, K, joint=(method_id == r02.INT_M_INDEP_JOINT))
    elif method_id == r02.INT_M_SHARED_VAR:
        sh = r02.decode_paths_u16_smart(side_bytes, 1, K, joint=False)
        lag_table = np.broadcast_to(sh, (C, K)).copy()
    else:
        raise ValueError(f"Unknown method_id: {method_id}")
    return r02._invert_int_lag_predictor(d, lag_table, seg_len)

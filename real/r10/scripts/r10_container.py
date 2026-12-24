"""
R10 Prototype Self-Describing Random-Access Container (`R10P` v1).

PROTOTYPE NOTICE:
  This is a minimal research prototype container (NOT a standard database file format
  like Apache Parquet). It isolates physical residual layout effects while keeping the
  R08 S_binary predictor path and fallback decisions strictly fixed between A and B.

Layouts implemented:
  1: A_shared_joint  - Fixed R08 S_binary path & fallback; 3-col residuals jointly coded
  2: B_shared_split  - Fixed R08 S_binary path & fallback; shared path stored once + 3-col
                       independently addressable & decodable residuals
  3: C_indep_binary  - Per-column independent binary {0,1} predictor + per-col {d1,d2}
                       fallback + per-column independently addressable path & residual
  4: D1_col_indep    - Simple per-column independent 1st-order diff (d1)
  5: D1D2_blk_split  - Simple block-level {d1,d2} choice + 3-col independently addressable residuals
  6: D1D2_col_indep  - Simple per-column {d1,d2} choice + 3-col independently addressable residuals

All decoding APIs accept ONLY (file_obj, cols, block_range/row_range); zero external
indices are ever passed or hardcoded.
"""

from __future__ import annotations

import io
import os
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO, Sequence

import numpy as np

# Ensure single-threaded math/numba before importing numba-backed R02 modules
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

REAL_DIR = Path(__file__).resolve().parents[2]
R01_SCRIPTS = REAL_DIR / "scripts"
R02_SCRIPTS = REAL_DIR / "r02" / "scripts"
for _p in (str(R01_SCRIPTS), str(R02_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import task3_eval_mitbih as r02  # noqa: E402
from slc_codecs import _viterbi_lag_path  # noqa: E402

MAGIC = b"R10P"
VERSION = 1
ENT_BITLEN_HUFF = r02.ENT_BITLEN_HUFF  # 0
DTYPE_INT16 = 1

LAYOUT_A = 1
LAYOUT_B = 2
LAYOUT_C = 3
LAYOUT_D1_COL = 4
LAYOUT_D1D2_BLK = 5
LAYOUT_D1D2_COL = 6

LAYOUT_ID_TO_NAME = {
    LAYOUT_A: "A_shared_joint",
    LAYOUT_B: "B_shared_split",
    LAYOUT_C: "C_indep_binary",
    LAYOUT_D1_COL: "D1_col_indep",
    LAYOUT_D1D2_BLK: "D1D2_blk_split",
    LAYOUT_D1D2_COL: "D1D2_col_indep",
}
LAYOUT_NAME_TO_ID = {v: k for k, v in LAYOUT_ID_TO_NAME.items()}
ALL_LAYOUT_NAMES = [
    "A_shared_joint",
    "B_shared_split",
    "C_indep_binary",
    "D1_col_indep",
    "D1D2_blk_split",
    "D1D2_col_indep",
]

MODE_BINARY_PATH = 0xE0
MODE_D1 = 0xE1
MODE_D2 = 0xE2

# Fixed 32-byte global header:
# magic(4s), version(B), layout_id(B), ent_id(B), dtype_code(B),
# n_cols(H), seg_len(H), block_len(I), n_blocks(I), total_rows(I),
# dir_offset(I), dir_size(I)
GLOBAL_HEADER_FMT = "<4sBBBBHHIIIII"
GLOBAL_HEADER_SIZE = struct.calcsize(GLOBAL_HEADER_FMT)
assert GLOBAL_HEADER_SIZE == 32

# Per-block directory entry struct formats (for n_cols = 3)
DIR_FMT_A = "<IBHI"          # offset(4), block_mode(1), path_len(2), res_len(4) = 11 B
DIR_FMT_B = "<IBHIII"        # offset(4), block_mode(1), path_len(2), col_res_len[3](12) = 19 B
DIR_FMT_C = "<I3B3H3I"       # offset(4), col_mode[3](3), col_path_len[3](6), col_res_len[3](12) = 25 B
DIR_FMT_D1_COL = "<I3I"      # offset(4), col_res_len[3](12) = 16 B
DIR_FMT_D1D2_BLK = "<IB3I"   # offset(4), block_mode(1), col_res_len[3](12) = 17 B
DIR_FMT_D1D2_COL = "<I3B3I"  # offset(4), col_mode[3](3), col_res_len[3](12) = 19 B

DIR_FMT_BY_LAYOUT = {
    LAYOUT_A: DIR_FMT_A,
    LAYOUT_B: DIR_FMT_B,
    LAYOUT_C: DIR_FMT_C,
    LAYOUT_D1_COL: DIR_FMT_D1_COL,
    LAYOUT_D1D2_BLK: DIR_FMT_D1D2_BLK,
    LAYOUT_D1D2_COL: DIR_FMT_D1D2_COL,
}

# Number of mode/flag bytes inside each block's directory entry
DIR_MODE_BYTES_BY_LAYOUT = {
    LAYOUT_A: 1,
    LAYOUT_B: 1,
    LAYOUT_C: 3,
    LAYOUT_D1_COL: 0,
    LAYOUT_D1D2_BLK: 1,
    LAYOUT_D1D2_COL: 3,
}

CAND_BINARY = np.array([0, 1], dtype=np.int32)
DEFAULT_COL_NAMES = ("x_acceleration", "y_acceleration", "z_acceleration")
SEG_LEN_DEFAULT = 32
DP_C_DEFAULT = 6.0
DP_J_DEFAULT = 15.0


# ---------------------------------------------------------------------------
# 1. Exact Byte Breakdown Helpers
# ---------------------------------------------------------------------------

def parse_res_stream_breakdown(res_bytes: bytes) -> dict[str, int]:
    """
    Decompose an R02 ENT_BITLEN_HUFF residual blob with 0 unaccounted bytes:
      [huff_len u32 (4B)] [huff_bl (mode + table + bitstream)] [bitpacked payload]
    """
    n = len(res_bytes)
    assert n >= 5, f"Residual stream too short: {n}"
    huff_len = struct.unpack("<I", res_bytes[:4])[0]
    assert 4 + huff_len <= n, f"Invalid huff_len={huff_len} in {n}-byte blob"
    huff_mode = res_bytes[4]
    if huff_mode == 0:
        huff_table_bytes = 1
        huff_bitstream_bytes = huff_len - 1
    elif huff_mode == 1:
        assert huff_len == 2
        huff_table_bytes = 2
        huff_bitstream_bytes = 0
    elif huff_mode == 2:
        n_active = res_bytes[5]
        huff_table_bytes = 2 + 2 * n_active
        huff_bitstream_bytes = huff_len - huff_table_bytes
    elif huff_mode == 3:
        huff_table_bytes = 257
        huff_bitstream_bytes = huff_len - 257
    else:
        raise ValueError(f"Unknown huff_mode: {huff_mode}")
    assert huff_bitstream_bytes >= 0
    payload_bytes = n - 4 - huff_len
    assert payload_bytes >= 0
    assert 4 + huff_table_bytes + huff_bitstream_bytes + payload_bytes == n
    return {
        "total_res_bytes": n,
        "huff_len_field_bytes": 4,
        "huff_mode": huff_mode,
        "huff_table_bytes": huff_table_bytes,
        "huff_bitstream_bytes": huff_bitstream_bytes,
        "payload_bytes": payload_bytes,
    }


def merge_intervals_extent(ranges: Sequence[tuple[int, int]]) -> int:
    """Compute exact union length (unique covered bytes) of half-open [a, b) intervals."""
    last = 0
    total = 0
    for a, b in sorted(ranges):
        if b > a:
            start = last if last > a else a
            if b > start:
                total += b - start
                last = b
    return total


def intervals_overlap_bytes(
    ranges_a: Sequence[tuple[int, int]],
    ranges_b: Sequence[tuple[int, int]],
) -> int:
    """Compute exact byte overlap between two sets of half-open [start, end) intervals."""
    # Merge each set first for exact union-intersection measurement
    def _merge(rs):
        out = []
        for a, b in sorted(rs):
            if b <= a:
                continue
            if out and a <= out[-1][1]:
                if b > out[-1][1]:
                    out[-1] = (out[-1][0], b)
            else:
                out.append((a, b))
        return out

    ma = _merge(ranges_a)
    mb = _merge(ranges_b)
    i = j = 0
    ov = 0
    while i < len(ma) and j < len(mb):
        a0, a1 = ma[i]
        b0, b1 = mb[j]
        lo = a0 if a0 > b0 else b0
        hi = a1 if a1 < b1 else b1
        if hi > lo:
            ov += hi - lo
        if a1 < b1:
            i += 1
        else:
            j += 1
    return ov


# ---------------------------------------------------------------------------
# 2. Explicit Read / Seek Tracing File Wrapper (Used ONLY in Verification/Trace Stage)
# ---------------------------------------------------------------------------

class TracingFile:
    """
    File-like proxy that explicitly logs every read(n) byte interval [pos, pos+len)
    and every seek(offset, whence) call. Never used inside timing loops.
    """

    def __init__(self, raw_file: BinaryIO):
        self._f = raw_file
        self.read_ranges: list[tuple[int, int]] = []
        self.seeks: list[tuple[int, int, int, int]] = []  # (old_pos, offset, whence, new_pos)

    def tell(self) -> int:
        return self._f.tell()

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        old_pos = self._f.tell()
        new_pos = self._f.seek(offset, whence)
        self.seeks.append((old_pos, offset, whence, new_pos))
        return new_pos

    def read(self, n: int = -1) -> bytes:
        pos = self._f.tell()
        data = self._f.read(n)
        self.read_ranges.append((pos, pos + len(data)))
        return data

    def readinto(self, b) -> int:
        pos = self._f.tell()
        n = self._f.readinto(b)
        if n is not None:
            self.read_ranges.append((pos, pos + n))
        return n

    def clear_trace(self) -> None:
        self.read_ranges.clear()
        self.seeks.clear()

    def summary(self) -> dict[str, int]:
        logical = sum(b - a for a, b in self.read_ranges)
        unique = merge_intervals_extent(self.read_ranges)
        return {
            "n_reads": len(self.read_ranges),
            "n_seeks": len(self.seeks),
            "logical_requested_bytes": logical,
            "unique_covered_bytes": unique,
        }


# ---------------------------------------------------------------------------
# 3. Fixed R08 S_binary Shared Path Computation & Per-Block Encoders
# ---------------------------------------------------------------------------

def compute_fixed_r08_s_binary_block(
    x: np.ndarray,
    seg_len: int = SEG_LEN_DEFAULT,
    dp_c: float = DP_C_DEFAULT,
    dp_j: float = DP_J_DEFAULT,
) -> dict[str, Any]:
    """
    Compute the EXACT R08 S_binary predictor path, fallback decision, residuals,
    and joint residual bytes. Guaranteed 100% identical to R08 `stage3_eval_all.py`.
    """
    assert x.ndim == 2 and x.shape[0] == 3 and x.dtype == np.int16
    C, T = x.shape
    K = (T + seg_len - 1) // seg_len

    # Primary: shared binary {0, 1} Viterbi path
    costs = r02._int_segment_costs(x, CAND_BINARY, seg_len)  # (K, C, 2)
    sh_path = _viterbi_lag_path(costs.sum(axis=1), CAND_BINARY, dp_c, dp_j)  # (K,)
    lag_table = np.broadcast_to(sh_path.reshape(1, K), (C, K)).copy()
    path_bytes_prim = r02.encode_paths_u16_smart(sh_path.reshape(1, K), joint=False)
    d_prim = r02._apply_int_lag_predictor(x, lag_table, seg_len)
    res_prim = r02.encode_int_residuals(d_prim, ENT_BITLEN_HUFF)
    len_prim = len(path_bytes_prim) + len(res_prim)

    # Fallback d1
    d_d1 = r02._encode_delta1_i16(x)
    res_d1 = r02.encode_int_residuals(d_d1, ENT_BITLEN_HUFF)
    len_d1 = len(res_d1)

    # Fallback d2
    d_d2 = r02._encode_delta2_i16(x)
    res_d2 = r02.encode_int_residuals(d_d2, ENT_BITLEN_HUFF)
    len_d2 = len(res_d2)

    # Exact R08 encode_int_block_fb selection order (18B SLI2 header cancels identically)
    best_code = MODE_BINARY_PATH
    best_len = len_prim
    best_path = path_bytes_prim
    best_d = d_prim
    best_res_joint = res_prim
    best_sh_path = sh_path

    if len_d1 < best_len:
        best_code = MODE_D1
        best_len = len_d1
        best_path = b""
        best_d = d_d1
        best_res_joint = res_d1
        best_sh_path = None

    if len_d2 < best_len:
        best_code = MODE_D2
        best_len = len_d2
        best_path = b""
        best_d = d_d2
        best_res_joint = res_d2
        best_sh_path = None

    return {
        "block_mode": best_code,
        "path_bytes": best_path,
        "sh_path": best_sh_path,
        "residuals": best_d,           # (3, T) int16
        "joint_res_bytes": best_res_joint,
        "r08_equiv_total_bytes": 1 + 18 + len(best_path) + len(best_res_joint),
    }


def _encode_block_c_indep_binary(
    x: np.ndarray,
    seg_len: int = SEG_LEN_DEFAULT,
    dp_c: float = DP_C_DEFAULT,
    dp_j: float = DP_J_DEFAULT,
) -> dict[str, Any]:
    """Layout C: per-column independent binary {0,1} predictor + per-column {d1,d2} fallback."""
    C, T = x.shape
    K = (T + seg_len - 1) // seg_len
    col_modes = []
    col_paths = []
    col_res = []
    for c in range(C):
        xc = np.ascontiguousarray(x[c:c + 1, :], dtype=np.int16)
        costs_c = r02._int_segment_costs(xc, CAND_BINARY, seg_len)  # (K, 1, 2)
        p_c = _viterbi_lag_path(costs_c[:, 0, :], CAND_BINARY, dp_c, dp_j)  # (K,)
        path_b = r02.encode_paths_u16_smart(p_c.reshape(1, K), joint=False)
        d_prim = r02._apply_int_lag_predictor(xc, p_c.reshape(1, K), seg_len)
        res_prim = r02.encode_int_residuals(d_prim, ENT_BITLEN_HUFF)

        d_d1 = r02._encode_delta1_i16(xc)
        res_d1 = r02.encode_int_residuals(d_d1, ENT_BITLEN_HUFF)

        d_d2 = r02._encode_delta2_i16(xc)
        res_d2 = r02.encode_int_residuals(d_d2, ENT_BITLEN_HUFF)

        best_m = MODE_BINARY_PATH
        best_p = path_b
        best_r = res_prim
        best_len = len(path_b) + len(res_prim)

        if len(res_d1) < best_len:
            best_m = MODE_D1
            best_p = b""
            best_r = res_d1
            best_len = len(res_d1)

        if len(res_d2) < best_len:
            best_m = MODE_D2
            best_p = b""
            best_r = res_d2
            best_len = len(res_d2)

        col_modes.append(best_m)
        col_paths.append(best_p)
        col_res.append(best_r)

    return {
        "col_modes": tuple(col_modes),
        "col_paths": tuple(col_paths),
        "col_res": tuple(col_res),
    }


def _encode_block_d1_only_split(x: np.ndarray) -> list[bytes]:
    """Compute per-column independent d1 residual streams ONLY (no unused d2 work)."""
    C = x.shape[0]
    res_d1 = []
    for c in range(C):
        xc = np.ascontiguousarray(x[c:c + 1, :], dtype=np.int16)
        res_d1.append(r02.encode_int_residuals(r02._encode_delta1_i16(xc), ENT_BITLEN_HUFF))
    return res_d1


def _encode_block_d1_d2_split(x: np.ndarray) -> tuple[list[bytes], list[bytes]]:
    """Compute per-column independent d1 and d2 residual streams."""
    C = x.shape[0]
    res_d1 = []
    res_d2 = []
    for c in range(C):
        xc = np.ascontiguousarray(x[c:c + 1, :], dtype=np.int16)
        res_d1.append(r02.encode_int_residuals(r02._encode_delta1_i16(xc), ENT_BITLEN_HUFF))
        res_d2.append(r02.encode_int_residuals(r02._encode_delta2_i16(xc), ENT_BITLEN_HUFF))
    return res_d1, res_d2


# ---------------------------------------------------------------------------
# 4. Subject File Serializer (Produces Complete Self-Describing R10P Binary)
# ---------------------------------------------------------------------------

def _pack_col_schema(col_names: Sequence[str]) -> bytes:
    parts = []
    for name in col_names:
        nb = name.encode("utf-8")
        assert len(nb) <= 255
        parts.append(bytes([len(nb)]) + nb)
    return b"".join(parts)


def serialize_subject_file(
    blocks: Sequence[np.ndarray],
    layout_name: str,
    col_names: Sequence[str] = DEFAULT_COL_NAMES,
    seg_len: int = SEG_LEN_DEFAULT,
    dp_c: float = DP_C_DEFAULT,
    dp_j: float = DP_J_DEFAULT,
    precomputed_s_binary: Sequence[dict[str, Any]] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """
    Serialize one subject's sequence of (3, 4096) int16 blocks into a complete
    self-describing random-access R10P v1 binary blob, returning (blob, detailed_audit).
    """
    layout_id = LAYOUT_NAME_TO_ID[layout_name]
    n_blocks = len(blocks)
    assert n_blocks > 0
    n_cols, block_len = blocks[0].shape
    assert n_cols == 3 and len(col_names) == 3
    total_rows = sum(int(b.shape[1]) for b in blocks)

    schema_bytes = _pack_col_schema(col_names)
    dir_offset = GLOBAL_HEADER_SIZE + len(schema_bytes)
    dir_fmt = DIR_FMT_BY_LAYOUT[layout_id]
    dir_entry_size = struct.calcsize(dir_fmt)
    dir_size = n_blocks * dir_entry_size
    data_start = dir_offset + dir_size

    dir_entries_bytes = []
    block_payloads = []
    per_block_audit = []
    cur_offset = data_start

    for bi, x in enumerate(blocks):
        assert x.shape[0] == n_cols and x.dtype == np.int16
        mode_flag_bytes = DIR_MODE_BYTES_BY_LAYOUT[layout_id]
        dir_offset_len_bytes = dir_entry_size - mode_flag_bytes

        if layout_id == LAYOUT_A:
            sb = precomputed_s_binary[bi] if precomputed_s_binary is not None else compute_fixed_r08_s_binary_block(
                x, seg_len=seg_len, dp_c=dp_c, dp_j=dp_j
            )
            bmode = sb["block_mode"]
            pbytes = sb["path_bytes"]
            rbytes = sb["joint_res_bytes"]
            bdata = pbytes + rbytes
            dir_entries_bytes.append(struct.pack(dir_fmt, cur_offset, bmode, len(pbytes), len(rbytes)))
            block_payloads.append(bdata)

            rbd = parse_res_stream_breakdown(rbytes)
            per_block_audit.append({
                "block_idx": bi,
                "block_offset": cur_offset,
                "block_data_bytes": len(bdata),
                "dir_entry_bytes": dir_entry_size,
                "dir_offset_len_bytes": dir_offset_len_bytes,
                "dir_mode_flag_bytes": mode_flag_bytes,
                "block_mode": bmode,
                "col_modes": f"{bmode},{bmode},{bmode}",
                "path_bytes": len(pbytes),
                "col0_path_bytes": len(pbytes),
                "col1_path_bytes": 0,
                "col2_path_bytes": 0,
                "total_res_bytes": len(rbytes),
                "col0_res_bytes": -1,  # joint encoded
                "col1_res_bytes": -1,
                "col2_res_bytes": -1,
                "huff_len_field_bytes": rbd["huff_len_field_bytes"],
                "huff_table_bytes": rbd["huff_table_bytes"],
                "huff_bitstream_bytes": rbd["huff_bitstream_bytes"],
                "payload_bytes": rbd["payload_bytes"],
                "r08_equiv_total_bytes": sb["r08_equiv_total_bytes"],
            })
            cur_offset += len(bdata)

        elif layout_id == LAYOUT_B:
            sb = precomputed_s_binary[bi] if precomputed_s_binary is not None else compute_fixed_r08_s_binary_block(
                x, seg_len=seg_len, dp_c=dp_c, dp_j=dp_j
            )
            bmode = sb["block_mode"]
            pbytes = sb["path_bytes"]
            d_win = sb["residuals"]  # EXACT SAME residuals as Layout A!
            col_res = [
                r02.encode_int_residuals(np.ascontiguousarray(d_win[c:c + 1, :]), ENT_BITLEN_HUFF)
                for c in range(n_cols)
            ]
            bdata = pbytes + col_res[0] + col_res[1] + col_res[2]
            dir_entries_bytes.append(
                struct.pack(dir_fmt, cur_offset, bmode, len(pbytes), len(col_res[0]), len(col_res[1]), len(col_res[2]))
            )
            block_payloads.append(bdata)

            rbds = [parse_res_stream_breakdown(cr) for cr in col_res]
            per_block_audit.append({
                "block_idx": bi,
                "block_offset": cur_offset,
                "block_data_bytes": len(bdata),
                "dir_entry_bytes": dir_entry_size,
                "dir_offset_len_bytes": dir_offset_len_bytes,
                "dir_mode_flag_bytes": mode_flag_bytes,
                "block_mode": bmode,
                "col_modes": f"{bmode},{bmode},{bmode}",
                "path_bytes": len(pbytes),
                "col0_path_bytes": len(pbytes),
                "col1_path_bytes": 0,
                "col2_path_bytes": 0,
                "total_res_bytes": sum(len(cr) for cr in col_res),
                "col0_res_bytes": len(col_res[0]),
                "col1_res_bytes": len(col_res[1]),
                "col2_res_bytes": len(col_res[2]),
                "huff_len_field_bytes": sum(r["huff_len_field_bytes"] for r in rbds),
                "huff_table_bytes": sum(r["huff_table_bytes"] for r in rbds),
                "huff_bitstream_bytes": sum(r["huff_bitstream_bytes"] for r in rbds),
                "payload_bytes": sum(r["payload_bytes"] for r in rbds),
                "r08_equiv_total_bytes": sb["r08_equiv_total_bytes"],
            })
            cur_offset += len(bdata)

        elif layout_id == LAYOUT_C:
            enc = _encode_block_c_indep_binary(x, seg_len=seg_len, dp_c=dp_c, dp_j=dp_j)
            cm = enc["col_modes"]
            cp = enc["col_paths"]
            cr = enc["col_res"]
            bdata = cp[0] + cr[0] + cp[1] + cr[1] + cp[2] + cr[2]
            dir_entries_bytes.append(
                struct.pack(
                    dir_fmt,
                    cur_offset,
                    cm[0], cm[1], cm[2],
                    len(cp[0]), len(cp[1]), len(cp[2]),
                    len(cr[0]), len(cr[1]), len(cr[2]),
                )
            )
            block_payloads.append(bdata)

            rbds = [parse_res_stream_breakdown(r) for r in cr]
            per_block_audit.append({
                "block_idx": bi,
                "block_offset": cur_offset,
                "block_data_bytes": len(bdata),
                "dir_entry_bytes": dir_entry_size,
                "dir_offset_len_bytes": dir_offset_len_bytes,
                "dir_mode_flag_bytes": mode_flag_bytes,
                "block_mode": -1,
                "col_modes": f"{cm[0]},{cm[1]},{cm[2]}",
                "path_bytes": sum(len(p) for p in cp),
                "col0_path_bytes": len(cp[0]),
                "col1_path_bytes": len(cp[1]),
                "col2_path_bytes": len(cp[2]),
                "total_res_bytes": sum(len(r) for r in cr),
                "col0_res_bytes": len(cr[0]),
                "col1_res_bytes": len(cr[1]),
                "col2_res_bytes": len(cr[2]),
                "huff_len_field_bytes": sum(r["huff_len_field_bytes"] for r in rbds),
                "huff_table_bytes": sum(r["huff_table_bytes"] for r in rbds),
                "huff_bitstream_bytes": sum(r["huff_bitstream_bytes"] for r in rbds),
                "payload_bytes": sum(r["payload_bytes"] for r in rbds),
                "r08_equiv_total_bytes": -1,
            })
            cur_offset += len(bdata)

        elif layout_id in (LAYOUT_D1_COL, LAYOUT_D1D2_BLK, LAYOUT_D1D2_COL):
            if layout_id == LAYOUT_D1_COL:
                bmode = MODE_D1
                cm = (MODE_D1, MODE_D1, MODE_D1)
                cr = _encode_block_d1_only_split(x)
                bdata = cr[0] + cr[1] + cr[2]
                dir_entries_bytes.append(struct.pack(dir_fmt, cur_offset, len(cr[0]), len(cr[1]), len(cr[2])))
            elif layout_id == LAYOUT_D1D2_BLK:
                res_d1, res_d2 = _encode_block_d1_d2_split(x)
                if sum(len(r) for r in res_d1) <= sum(len(r) for r in res_d2):
                    bmode = MODE_D1
                    cr = res_d1
                else:
                    bmode = MODE_D2
                    cr = res_d2
                cm = (bmode, bmode, bmode)
                bdata = cr[0] + cr[1] + cr[2]
                dir_entries_bytes.append(
                    struct.pack(dir_fmt, cur_offset, bmode, len(cr[0]), len(cr[1]), len(cr[2]))
                )
            else:  # LAYOUT_D1D2_COL
                res_d1, res_d2 = _encode_block_d1_d2_split(x)
                bmode = -1
                cm_list = []
                cr = []
                for c in range(n_cols):
                    if len(res_d1[c]) <= len(res_d2[c]):
                        cm_list.append(MODE_D1)
                        cr.append(res_d1[c])
                    else:
                        cm_list.append(MODE_D2)
                        cr.append(res_d2[c])
                cm = tuple(cm_list)
                bdata = cr[0] + cr[1] + cr[2]
                dir_entries_bytes.append(
                    struct.pack(
                        dir_fmt, cur_offset, cm[0], cm[1], cm[2], len(cr[0]), len(cr[1]), len(cr[2])
                    )
                )

            block_payloads.append(bdata)
            rbds = [parse_res_stream_breakdown(r) for r in cr]
            per_block_audit.append({
                "block_idx": bi,
                "block_offset": cur_offset,
                "block_data_bytes": len(bdata),
                "dir_entry_bytes": dir_entry_size,
                "dir_offset_len_bytes": dir_offset_len_bytes,
                "dir_mode_flag_bytes": mode_flag_bytes,
                "block_mode": bmode,
                "col_modes": f"{cm[0]},{cm[1]},{cm[2]}",
                "path_bytes": 0,
                "col0_path_bytes": 0,
                "col1_path_bytes": 0,
                "col2_path_bytes": 0,
                "total_res_bytes": sum(len(r) for r in cr),
                "col0_res_bytes": len(cr[0]),
                "col1_res_bytes": len(cr[1]),
                "col2_res_bytes": len(cr[2]),
                "huff_len_field_bytes": sum(r["huff_len_field_bytes"] for r in rbds),
                "huff_table_bytes": sum(r["huff_table_bytes"] for r in rbds),
                "huff_bitstream_bytes": sum(r["huff_bitstream_bytes"] for r in rbds),
                "payload_bytes": sum(r["payload_bytes"] for r in rbds),
                "r08_equiv_total_bytes": -1,
            })
            cur_offset += len(bdata)
        else:
            raise ValueError(f"Unsupported layout_id: {layout_id}")

    header_bytes = struct.pack(
        GLOBAL_HEADER_FMT,
        MAGIC,
        VERSION,
        layout_id,
        ENT_BITLEN_HUFF,
        DTYPE_INT16,
        n_cols,
        seg_len,
        block_len,
        n_blocks,
        total_rows,
        dir_offset,
        dir_size,
    )
    dir_blob = b"".join(dir_entries_bytes)
    assert len(dir_blob) == dir_size
    blob = header_bytes + schema_bytes + dir_blob + b"".join(block_payloads)
    assert len(blob) == cur_offset

    # Verify exact global additive accounting
    sum_block_data = sum(b["block_data_bytes"] for b in per_block_audit)
    sum_dir_offlen = sum(b["dir_offset_len_bytes"] for b in per_block_audit)
    sum_dir_flags = sum(b["dir_mode_flag_bytes"] for b in per_block_audit)
    sum_path = sum(b["path_bytes"] for b in per_block_audit)
    sum_hlen = sum(b["huff_len_field_bytes"] for b in per_block_audit)
    sum_htbl = sum(b["huff_table_bytes"] for b in per_block_audit)
    sum_hbit = sum(b["huff_bitstream_bytes"] for b in per_block_audit)
    sum_pay = sum(b["payload_bytes"] for b in per_block_audit)

    assert len(blob) == (GLOBAL_HEADER_SIZE + len(schema_bytes) + dir_size + sum_block_data)
    assert dir_size == (sum_dir_offlen + sum_dir_flags)
    assert sum_block_data == (sum_path + sum_hlen + sum_htbl + sum_hbit + sum_pay)

    audit = {
        "layout_name": layout_name,
        "layout_id": layout_id,
        "n_cols": n_cols,
        "n_blocks": n_blocks,
        "total_rows": total_rows,
        "file_size_bytes": len(blob),
        "global_header_bytes": GLOBAL_HEADER_SIZE,
        "schema_bytes": len(schema_bytes),
        "global_desc_bytes": GLOBAL_HEADER_SIZE + len(schema_bytes),
        "dir_bytes": dir_size,
        "dir_offset_len_bytes": sum_dir_offlen,
        "dir_mode_flag_bytes": sum_dir_flags,
        "block_data_bytes": sum_block_data,
        "path_bytes": sum_path,
        "total_res_bytes": sum_hlen + sum_htbl + sum_hbit + sum_pay,
        "huff_len_field_bytes": sum_hlen,
        "huff_table_bytes": sum_htbl,
        "huff_bitstream_bytes": sum_hbit,
        "payload_bytes": sum_pay,
        "per_block": per_block_audit,
    }
    return blob, audit


# ---------------------------------------------------------------------------
# 5. Standalone Random-Access Decoder (Accepts ONLY file_obj, cols, range)
# ---------------------------------------------------------------------------

def _read_at(file_obj: Any, offset: int, length: int) -> bytes:
    if length == 0:
        return b""
    if file_obj.tell() != offset:
        file_obj.seek(offset)
    data = file_obj.read(length)
    if len(data) != length:
        raise IOError(f"Short read at offset={offset}: expected {length}, got {len(data)}")
    return data


class R10Reader:
    """
    Self-contained random-access reader for R10P v1 files.
    Reads ONLY from `file_obj` (global header, schema, block directory).
    Zero external indices or metadata are accepted.
    """

    def __init__(self, file_obj: Any):
        self._f = file_obj
        self._f.seek(0)
        hdr = self._f.read(GLOBAL_HEADER_SIZE)
        if len(hdr) != GLOBAL_HEADER_SIZE:
            raise ValueError("Truncated R10P global header")
        (
            magic,
            version,
            layout_id,
            ent_id,
            dtype_code,
            n_cols,
            seg_len,
            block_len,
            n_blocks,
            total_rows,
            dir_offset,
            dir_size,
        ) = struct.unpack(GLOBAL_HEADER_FMT, hdr)

        if magic != MAGIC or version != VERSION:
            raise ValueError(f"Unsupported R10P file: magic={magic!r}, version={version}")
        if ent_id != ENT_BITLEN_HUFF or dtype_code != DTYPE_INT16:
            raise ValueError(f"Unsupported ent_id={ent_id} or dtype_code={dtype_code}")

        self.layout_id = layout_id
        self.layout_name = LAYOUT_ID_TO_NAME[layout_id]
        self.ent_id = ent_id
        self.n_cols = n_cols
        self.seg_len = seg_len
        self.block_len = block_len
        self.n_blocks = n_blocks
        self.total_rows = total_rows
        self.dir_offset = dir_offset
        self.dir_size = dir_size

        # Read schema + block offset directory in one contiguous read from cursor=32
        meta_len = (dir_offset - GLOBAL_HEADER_SIZE) + dir_size
        meta_buf = self._f.read(meta_len)
        if len(meta_buf) != meta_len:
            raise IOError("Truncated R10P schema/directory")

        # Parse column names from schema section
        pos = 0
        schema_end = dir_offset - GLOBAL_HEADER_SIZE
        col_names = []
        for _ in range(n_cols):
            nlen = meta_buf[pos]
            pos += 1
            col_names.append(meta_buf[pos:pos + nlen].decode("utf-8"))
            pos += nlen
        assert pos == schema_end
        self.col_names = tuple(col_names)
        self._col_name_to_idx = {name: i for i, name in enumerate(self.col_names)}

        # Parse block directory
        dir_fmt = DIR_FMT_BY_LAYOUT[layout_id]
        entry_sz = struct.calcsize(dir_fmt)
        assert dir_size == n_blocks * entry_sz
        dir_view = memoryview(meta_buf)[schema_end:]
        self.dir_entries = [
            struct.unpack_from(dir_fmt, dir_view, bi * entry_sz)
            for bi in range(n_blocks)
        ]

    def get_block_layout_intervals(self, block_idx: int) -> dict[str, tuple[int, int]]:
        """
        Inspect exact physical byte intervals [start, end) of path & per-col residuals
        inside a block (used ONLY by audit/verification to assert zero cross-column overlap).
        """
        e = self.dir_entries[block_idx]
        lid = self.layout_id
        if lid == LAYOUT_A:
            off, _, plen, rlen = e
            return {
                "shared_path": (off, off + plen),
                "joint_res": (off + plen, off + plen + rlen),
            }
        elif lid == LAYOUT_B:
            off, _, plen, r0, r1, r2 = e
            c0 = off + plen
            c1 = c0 + r0
            c2 = c1 + r1
            return {
                "shared_path": (off, c0),
                "col0_res": (c0, c1),
                "col1_res": (c1, c2),
                "col2_res": (c2, c2 + r2),
            }
        elif lid == LAYOUT_C:
            off, _, _, _, p0, p1, p2, r0, r1, r2 = e
            pos = off
            out = {}
            for ci, (pl, rl) in enumerate(((p0, r0), (p1, r1), (p2, r2))):
                out[f"col{ci}_path"] = (pos, pos + pl)
                pos += pl
                out[f"col{ci}_res"] = (pos, pos + rl)
                pos += rl
            return out
        elif lid == LAYOUT_D1_COL:
            off, r0, r1, r2 = e
            return {
                "col0_res": (off, off + r0),
                "col1_res": (off + r0, off + r0 + r1),
                "col2_res": (off + r0 + r1, off + r0 + r1 + r2),
            }
        elif lid == LAYOUT_D1D2_BLK:
            off, _, r0, r1, r2 = e
            return {
                "col0_res": (off, off + r0),
                "col1_res": (off + r0, off + r0 + r1),
                "col2_res": (off + r0 + r1, off + r0 + r1 + r2),
            }
        elif lid == LAYOUT_D1D2_COL:
            off, _, _, _, r0, r1, r2 = e
            return {
                "col0_res": (off, off + r0),
                "col1_res": (off + r0, off + r0 + r1),
                "col2_res": (off + r0 + r1, off + r0 + r1 + r2),
            }
        raise ValueError(f"Unknown layout_id: {lid}")

    def _resolve_cols(self, cols: Sequence[int | str] | None) -> list[int]:
        if cols is None:
            return list(range(self.n_cols))
        out = []
        for c in cols:
            if isinstance(c, str):
                idx = self._col_name_to_idx[c]
            else:
                idx = int(c)
                if idx < 0 or idx >= self.n_cols:
                    raise IndexError(f"Column index out of range: {idx}")
            out.append(idx)
        if not out:
            raise ValueError("cols must be non-empty")
        return out

    def _block_rows(self, bi: int) -> int:
        rem = self.total_rows - bi * self.block_len
        return self.block_len if rem >= self.block_len else rem

    def _invert_single_col(self, d_1t: np.ndarray, mode: int, path_arr: np.ndarray | None) -> np.ndarray:
        if mode == MODE_D1:
            return r02._decode_delta1_i16(d_1t)
        elif mode == MODE_D2:
            return r02._decode_delta2_i16(d_1t)
        elif mode == MODE_BINARY_PATH:
            assert path_arr is not None
            return r02._invert_int_lag_predictor(d_1t, path_arr, self.seg_len)
        raise ValueError(f"Unknown predictor mode: {mode}")

    def _read_block(self, bi: int, col_indices: list[int]) -> np.ndarray:
        T_b = self._block_rows(bi)
        K_b = (T_b + self.seg_len - 1) // self.seg_len
        lid = self.layout_id
        e = self.dir_entries[bi]
        f = self._f
        n_sel = len(col_indices)
        is_all_in_order = (n_sel == self.n_cols and col_indices == [0, 1, 2])

        if lid == LAYOUT_A:
            off, bmode, plen, rlen = e
            raw = _read_at(f, off, plen + rlen)
            pbytes = raw[:plen]
            rbytes = raw[plen:]
            d_all = r02.decode_int_residuals(rbytes, self.n_cols, T_b, self.ent_id)
            if is_all_in_order:
                if bmode == MODE_D1:
                    return r02._decode_delta1_i16(d_all)
                elif bmode == MODE_D2:
                    return r02._decode_delta2_i16(d_all)
                else:
                    sh = r02.decode_paths_u16_smart(pbytes, 1, K_b, joint=False)
                    lt = np.broadcast_to(sh, (self.n_cols, K_b)).copy()
                    return r02._invert_int_lag_predictor(d_all, lt, self.seg_len)
            else:
                sh = r02.decode_paths_u16_smart(pbytes, 1, K_b, joint=False) if bmode == MODE_BINARY_PATH else None
                out = np.empty((n_sel, T_b), dtype=np.int16)
                for oi, c in enumerate(col_indices):
                    d_c = np.ascontiguousarray(d_all[c:c + 1, :])
                    out[oi] = self._invert_single_col(d_c, bmode, sh)[0]
                return out

        elif lid == LAYOUT_B:
            off, bmode, plen, r0, r1, r2 = e
            lens = (r0, r1, r2)
            offs = (off + plen, off + plen + r0, off + plen + r0 + r1)

            if is_all_in_order:
                total_len = plen + r0 + r1 + r2
                raw = _read_at(f, off, total_len)
                pbytes = raw[:plen]
                sh = r02.decode_paths_u16_smart(pbytes, 1, K_b, joint=False) if bmode == MODE_BINARY_PATH else None
                out = np.empty((3, T_b), dtype=np.int16)
                pos = plen
                for c in range(3):
                    rbytes = raw[pos:pos + lens[c]]
                    pos += lens[c]
                    d_c = r02.decode_int_residuals(rbytes, 1, T_b, self.ent_id)
                    out[c] = self._invert_single_col(d_c, bmode, sh)[0]
                return out

            # Partial / single-column read: NEVER touch unread columns' residuals!
            unique_cols_sorted = sorted(set(col_indices))
            sh = None
            col_bufs: dict[int, bytes] = {}

            if bmode == MODE_BINARY_PATH:
                if unique_cols_sorted[0] == 0:
                    # Shared path and col 0 residual are physically contiguous
                    # Coalesce contiguous prefix [path, col0, ...] if multiple contiguous cols selected
                    span_end = offs[0] + lens[0]
                    contig_cols = [0]
                    for next_c in unique_cols_sorted[1:]:
                        if next_c == contig_cols[-1] + 1:
                            contig_cols.append(next_c)
                            span_end = offs[next_c] + lens[next_c]
                        else:
                            break
                    raw = _read_at(f, off, span_end - off)
                    sh = r02.decode_paths_u16_smart(raw[:plen], 1, K_b, joint=False)
                    pos = plen
                    for c in contig_cols:
                        col_bufs[c] = raw[pos:pos + lens[c]]
                        pos += lens[c]
                    rem_cols = [c for c in unique_cols_sorted if c not in col_bufs]
                else:
                    # Read shared path ONLY, then seek to requested column(s)
                    pbytes = _read_at(f, off, plen)
                    sh = r02.decode_paths_u16_smart(pbytes, 1, K_b, joint=False)
                    rem_cols = unique_cols_sorted
            else:
                # d1 / d2 fallback: path_len == 0, read ONLY requested column(s)
                rem_cols = unique_cols_sorted

            # Read remaining requested columns, coalescing adjacent requested columns only
            i = 0
            while i < len(rem_cols):
                c_start = rem_cols[i]
                j = i
                while j + 1 < len(rem_cols) and rem_cols[j + 1] == rem_cols[j] + 1:
                    j += 1
                c_end = rem_cols[j]
                span_start = offs[c_start]
                span_len = (offs[c_end] + lens[c_end]) - span_start
                raw = _read_at(f, span_start, span_len)
                pos = 0
                for c in range(c_start, c_end + 1):
                    col_bufs[c] = raw[pos:pos + lens[c]]
                    pos += lens[c]
                i = j + 1

            out = np.empty((n_sel, T_b), dtype=np.int16)
            decoded_cache: dict[int, np.ndarray] = {}
            for oi, c in enumerate(col_indices):
                if c not in decoded_cache:
                    d_c = r02.decode_int_residuals(col_bufs[c], 1, T_b, self.ent_id)
                    decoded_cache[c] = self._invert_single_col(d_c, bmode, sh)[0]
                out[oi] = decoded_cache[c]
            return out

        elif lid == LAYOUT_C:
            off, m0, m1, m2, p0, p1, p2, r0, r1, r2 = e
            modes = (m0, m1, m2)
            plens = (p0, p1, p2)
            rlens = (r0, r1, r2)
            clens = (p0 + r0, p1 + r1, p2 + r2)
            coffs = (off, off + clens[0], off + clens[0] + clens[1])

            if is_all_in_order:
                raw = _read_at(f, off, clens[0] + clens[1] + clens[2])
                out = np.empty((3, T_b), dtype=np.int16)
                pos = 0
                for c in range(3):
                    pb = raw[pos:pos + plens[c]]
                    pos += plens[c]
                    rb = raw[pos:pos + rlens[c]]
                    pos += rlens[c]
                    pa = r02.decode_paths_u16_smart(pb, 1, K_b, joint=False) if modes[c] == MODE_BINARY_PATH else None
                    d_c = r02.decode_int_residuals(rb, 1, T_b, self.ent_id)
                    out[c] = self._invert_single_col(d_c, modes[c], pa)[0]
                return out

            unique_cols_sorted = sorted(set(col_indices))
            col_bufs = {}
            i = 0
            while i < len(unique_cols_sorted):
                c_start = unique_cols_sorted[i]
                j = i
                while j + 1 < len(unique_cols_sorted) and unique_cols_sorted[j + 1] == unique_cols_sorted[j] + 1:
                    j += 1
                c_end = unique_cols_sorted[j]
                span_start = coffs[c_start]
                span_len = (coffs[c_end] + clens[c_end]) - span_start
                raw = _read_at(f, span_start, span_len)
                pos = 0
                for c in range(c_start, c_end + 1):
                    col_bufs[c] = raw[pos:pos + clens[c]]
                    pos += clens[c]
                i = j + 1

            out = np.empty((n_sel, T_b), dtype=np.int16)
            decoded_cache = {}
            for oi, c in enumerate(col_indices):
                if c not in decoded_cache:
                    cb = col_bufs[c]
                    pb = cb[:plens[c]]
                    rb = cb[plens[c]:]
                    pa = r02.decode_paths_u16_smart(pb, 1, K_b, joint=False) if modes[c] == MODE_BINARY_PATH else None
                    d_c = r02.decode_int_residuals(rb, 1, T_b, self.ent_id)
                    decoded_cache[c] = self._invert_single_col(d_c, modes[c], pa)[0]
                out[oi] = decoded_cache[c]
            return out

        elif lid in (LAYOUT_D1_COL, LAYOUT_D1D2_BLK, LAYOUT_D1D2_COL):
            if lid == LAYOUT_D1_COL:
                off, r0, r1, r2 = e
                modes = (MODE_D1, MODE_D1, MODE_D1)
            elif lid == LAYOUT_D1D2_BLK:
                off, bm, r0, r1, r2 = e
                modes = (bm, bm, bm)
            else:
                off, m0, m1, m2, r0, r1, r2 = e
                modes = (m0, m1, m2)
            lens = (r0, r1, r2)
            offs = (off, off + r0, off + r0 + r1)

            if is_all_in_order:
                raw = _read_at(f, off, r0 + r1 + r2)
                out = np.empty((3, T_b), dtype=np.int16)
                pos = 0
                for c in range(3):
                    rb = raw[pos:pos + lens[c]]
                    pos += lens[c]
                    d_c = r02.decode_int_residuals(rb, 1, T_b, self.ent_id)
                    out[c] = self._invert_single_col(d_c, modes[c], None)[0]
                return out

            unique_cols_sorted = sorted(set(col_indices))
            col_bufs = {}
            i = 0
            while i < len(unique_cols_sorted):
                c_start = unique_cols_sorted[i]
                j = i
                while j + 1 < len(unique_cols_sorted) and unique_cols_sorted[j + 1] == unique_cols_sorted[j] + 1:
                    j += 1
                c_end = unique_cols_sorted[j]
                span_start = offs[c_start]
                span_len = (offs[c_end] + lens[c_end]) - span_start
                raw = _read_at(f, span_start, span_len)
                pos = 0
                for c in range(c_start, c_end + 1):
                    col_bufs[c] = raw[pos:pos + lens[c]]
                    pos += lens[c]
                i = j + 1

            out = np.empty((n_sel, T_b), dtype=np.int16)
            decoded_cache = {}
            for oi, c in enumerate(col_indices):
                if c not in decoded_cache:
                    d_c = r02.decode_int_residuals(col_bufs[c], 1, T_b, self.ent_id)
                    decoded_cache[c] = self._invert_single_col(d_c, modes[c], None)[0]
                out[oi] = decoded_cache[c]
            return out

        raise ValueError(f"Unsupported layout_id: {lid}")

    def read(
        self,
        cols: Sequence[int | str] | None = None,
        block_range: tuple[int, int] | None = None,
        row_range: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """
        Decode selected columns and block/row range using ONLY internal file directory.
        Returns int16 array of shape (len(cols), n_rows_returned).
        """
        if block_range is not None and row_range is not None:
            raise ValueError("Specify at most one of block_range or row_range")

        col_indices = self._resolve_cols(cols)

        if row_range is not None:
            r0, r1 = int(row_range[0]), int(row_range[1])
            if not (0 <= r0 <= r1 <= self.total_rows):
                raise ValueError(f"Invalid row_range {(r0, r1)} for total_rows={self.total_rows}")
            if r0 == r1:
                return np.empty((len(col_indices), 0), dtype=np.int16)
            b0 = r0 // self.block_len
            b1 = (r1 + self.block_len - 1) // self.block_len
            slice_start = r0 - b0 * self.block_len
            slice_end = r1 - b0 * self.block_len
        elif block_range is not None:
            b0, b1 = int(block_range[0]), int(block_range[1])
            if not (0 <= b0 <= b1 <= self.n_blocks):
                raise ValueError(f"Invalid block_range {(b0, b1)} for n_blocks={self.n_blocks}")
            if b0 == b1:
                return np.empty((len(col_indices), 0), dtype=np.int16)
            slice_start = None
            slice_end = None
        else:
            b0, b1 = 0, self.n_blocks
            slice_start = None
            slice_end = None

        if b1 - b0 == 1:
            arr = self._read_block(b0, col_indices)
        else:
            total_blk_rows = sum(self._block_rows(bi) for bi in range(b0, b1))
            arr = np.empty((len(col_indices), total_blk_rows), dtype=np.int16)
            pos = 0
            for bi in range(b0, b1):
                blk = self._read_block(bi, col_indices)
                t_b = blk.shape[1]
                arr[:, pos:pos + t_b] = blk
                pos += t_b

        if slice_start is not None:
            return np.ascontiguousarray(arr[:, slice_start:slice_end])
        return arr


def decode_r10_file(
    file_obj: Any,
    cols: Sequence[int | str] | None = None,
    block_range: tuple[int, int] | None = None,
    row_range: tuple[int, int] | None = None,
) -> np.ndarray:
    """
    Cold one-shot standalone decoder: accepts ONLY (file_obj, cols, range).
    Reads global description + block offset directory from file_obj, then decodes.
    """
    reader = R10Reader(file_obj)
    return reader.read(cols=cols, block_range=block_range, row_range=row_range)

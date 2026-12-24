"""
R11 Self-Describing Random-Access Container (`R10P` v1 block-interleaved & v2 columnar).

Strictly controlled spatial layout experiment:
  - v1 (version=1): R10 original block-interleaved files (read-only from real/r10/files/).
  - v2 (version=2): Exact byte-for-byte repacking of the SAME compressed slices into
    contiguous columnar regions with IDENTICAL global header (32B), schema (45B), and
    per-block directory entry width (zero added metadata, zero external indices).

Supported v2 columnar rearrangements:
  - B_shared_col  (layout_id=2, version=2, dir=19 B/blk):
      [shared_path_0..N-1] [x_res_0..N-1] [y_res_0..N-1] [z_res_0..N-1]
  - C_indep_col   (layout_id=3, version=2, dir=25 B/blk):
      [col0: (p0_0||r0_0)..(p0_{N-1}||r0_{N-1})] [col1: ...] [col2: ...]
  - D1D2_col_col  (layout_id=6, version=2, dir=19 B/blk):
      [x_res_0..N-1] [y_res_0..N-1] [z_res_0..N-1]

All page metrics are simulated from 0-based file offsets (NOT physical block-device I/O).
"""

from __future__ import annotations

import io
import os
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np

R11_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R11_DIR.parent
R10_SCRIPTS = REAL_DIR / "r10" / "scripts"
R02_SCRIPTS = REAL_DIR / "r02" / "scripts"
R01_SCRIPTS = REAL_DIR / "scripts"
for _p in (str(R10_SCRIPTS), str(R02_SCRIPTS), str(R01_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r10_container as r10  # noqa: E402
import task3_eval_mitbih as r02  # noqa: E402

MAGIC = r10.MAGIC  # b"R10P"
VERSION_V1 = 1
VERSION_V2 = 2
ENT_BITLEN_HUFF = r10.ENT_BITLEN_HUFF
DTYPE_INT16 = r10.DTYPE_INT16

LAYOUT_A = r10.LAYOUT_A
LAYOUT_B = r10.LAYOUT_B
LAYOUT_C = r10.LAYOUT_C
LAYOUT_D1_COL = r10.LAYOUT_D1_COL
LAYOUT_D1D2_BLK = r10.LAYOUT_D1D2_BLK
LAYOUT_D1D2_COL = r10.LAYOUT_D1D2_COL

MODE_BINARY_PATH = r10.MODE_BINARY_PATH
MODE_D1 = r10.MODE_D1
MODE_D2 = r10.MODE_D2

GLOBAL_HEADER_FMT = r10.GLOBAL_HEADER_FMT
GLOBAL_HEADER_SIZE = r10.GLOBAL_HEADER_SIZE
DIR_FMT_BY_LAYOUT = r10.DIR_FMT_BY_LAYOUT

V2_SUPPORTED_LAYOUTS = (LAYOUT_B, LAYOUT_C, LAYOUT_D1D2_COL)

V2_LAYOUT_NAMES = {
    LAYOUT_B: "B_shared_col",
    LAYOUT_C: "C_indep_col",
    LAYOUT_D1D2_COL: "D1D2_col_col",
}

V1_TO_V2_PAIR = [
    ("B_shared_split", "B_shared_col", LAYOUT_B),
    ("C_indep_binary", "C_indep_col", LAYOUT_C),
    ("D1D2_col_indep", "D1D2_col_col", LAYOUT_D1D2_COL),
]

PRIMARY_LAYOUTS = [
    ("A_shared_joint", "r10", "A_shared_joint", ".r10p"),
    ("B_shared_split", "r10", "B_shared_split", ".r10p"),
    ("B_shared_col", "r11", "B_shared_col", ".r11p"),
    ("C_indep_binary", "r10", "C_indep_binary", ".r10p"),
    ("C_indep_col", "r11", "C_indep_col", ".r11p"),
    ("D1D2_col_indep", "r10", "D1D2_col_indep", ".r10p"),
    ("D1D2_col_col", "r11", "D1D2_col_col", ".r11p"),
]

PAGE_SIZES = (512, 4096, 16384, 65536)


# ---------------------------------------------------------------------------
# 1. Span, Contiguous Run, and Simulated Aligned-Page Metrics
# ---------------------------------------------------------------------------

def merge_spans(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge adjacent/overlapping half-open byte intervals [a, b)."""
    out: list[tuple[int, int]] = []
    for a, b in sorted(spans):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def count_seq_runs(spans: Sequence[tuple[int, int]]) -> int:
    """Count contiguous read runs in execution order (non-adjacent transitions + 1)."""
    runs = 0
    prev_end: int | None = None
    for a, b in spans:
        if b <= a:
            continue
        if prev_end is None or a != prev_end:
            runs += 1
        prev_end = b
    return runs


def page_metrics(spans: Sequence[tuple[int, int]], page_size: int) -> tuple[int, int]:
    """
    Simulated aligned-page model starting from file offset 0 (NOT device-measured I/O).
    Returns (unique_touched_pages, contiguous_page_runs).
    """
    pages = sorted({
        p
        for a, b in spans
        if b > a
        for p in range(a // page_size, (b - 1) // page_size + 1)
    })
    if not pages:
        return 0, 0
    runs = 1
    for i in range(1, len(pages)):
        if pages[i] != pages[i - 1] + 1:
            runs += 1
    return len(pages), runs


def summarize_trace(spans: Sequence[tuple[int, int]], n_seeks: int) -> dict[str, int]:
    merged = merge_spans(spans)
    logical = sum(b - a for a, b in spans if b > a)
    unique = sum(b - a for a, b in merged)
    out = {
        "read_calls": sum(1 for a, b in spans if b > a),
        "seek_calls": n_seeks,
        "requested_bytes": logical,
        "unique_bytes": unique,
        "byte_runs": len(merged),
        "seq_runs": count_seq_runs(spans),
    }
    for ps in PAGE_SIZES:
        up, pr = page_metrics(spans, ps)
        out[f"p{ps}"] = up
        out[f"pruns{ps}"] = pr
    return out


# ---------------------------------------------------------------------------
# 2. Tracing File Wrappers (Disk & BytesIO; NEVER used inside timing loops)
# ---------------------------------------------------------------------------

class TracingFile:
    """Wraps any real binary file object and logs every read span and seek call."""

    def __init__(self, raw_file: BinaryIO):
        self._f = raw_file
        self.spans: list[tuple[int, int]] = []
        self.seeks: list[tuple[int, int, int, int]] = []

    def tell(self) -> int:
        return self._f.tell()

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        old_pos = self._f.tell()
        new_pos = self._f.seek(offset, whence)
        self.seeks.append((old_pos, offset, whence, new_pos))
        return new_pos

    def read(self, n: int = -1) -> bytes:
        start = self._f.tell()
        b = self._f.read(n)
        if b:
            self.spans.append((start, start + len(b)))
        return b

    def readinto(self, b) -> int:
        start = self._f.tell()
        n = self._f.readinto(b)
        if n:
            self.spans.append((start, start + n))
        return n

    def clear_trace(self) -> None:
        self.spans.clear()
        self.seeks.clear()


class SpanBytesIO(io.BytesIO):
    """In-memory BytesIO subclass matching audit/layout_pages.py Source + seek counting."""

    def __init__(self, blob: bytes):
        super().__init__(blob)
        self.spans: list[tuple[int, int]] = []
        self.seeks: list[tuple[int, int, int, int]] = []

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        old_pos = super().tell()
        new_pos = super().seek(offset, whence)
        self.seeks.append((old_pos, offset, whence, new_pos))
        return new_pos

    def read(self, n: int = -1) -> bytes:
        start = super().tell()
        b = super().read(n)
        if b:
            self.spans.append((start, start + len(b)))
        return b

    def readinto(self, b) -> int:
        start = super().tell()
        n = super().readinto(b)
        if n:
            self.spans.append((start, start + n))
        return n

    def clear_trace(self) -> None:
        self.spans.clear()
        self.seeks.clear()


# ---------------------------------------------------------------------------
# 3. Lossless v1 -> v2 Columnar Byte Repacker (Zero Re-Encoding!)
# ---------------------------------------------------------------------------

def repack_v1_to_v2(v1_blob: bytes) -> tuple[bytes, dict[str, Any]]:
    """
    Directly rearrange the EXACT compressed byte slices of an R10P v1 file into
    an R10P v2 columnar file with IDENTICAL header width, schema width, directory
    entry width, and total file size.
    """
    hdr = struct.unpack(GLOBAL_HEADER_FMT, v1_blob[:GLOBAL_HEADER_SIZE])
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
    ) = hdr
    if magic != MAGIC or version != VERSION_V1:
        raise ValueError(f"Expected R10P v1 blob, got magic={magic!r}, version={version}")
    if layout_id not in V2_SUPPORTED_LAYOUTS:
        raise ValueError(f"Layout id {layout_id} not supported for v2 columnar repack")
    assert n_cols == 3

    schema_bytes = v1_blob[GLOBAL_HEADER_SIZE:dir_offset]
    dir_fmt = DIR_FMT_BY_LAYOUT[layout_id]
    entry_sz = struct.calcsize(dir_fmt)
    assert dir_size == n_blocks * entry_sz
    data_start = dir_offset + dir_size

    v1_entries = [
        struct.unpack_from(dir_fmt, v1_blob, dir_offset + bi * entry_sz)
        for bi in range(n_blocks)
    ]

    v2_dir_parts: list[bytes] = []

    if layout_id == LAYOUT_B:
        paths: list[bytes] = []
        cols: list[list[bytes]] = [[], [], []]
        path_cur = data_start
        for off, bmode, plen, r0, r1, r2 in v1_entries:
            p_b = v1_blob[off : off + plen]
            c0_b = v1_blob[off + plen : off + plen + r0]
            c1_b = v1_blob[off + plen + r0 : off + plen + r0 + r1]
            c2_b = v1_blob[off + plen + r0 + r1 : off + plen + r0 + r1 + r2]
            assert len(p_b) == plen and len(c0_b) == r0 and len(c1_b) == r1 and len(c2_b) == r2
            paths.append(p_b)
            cols[0].append(c0_b)
            cols[1].append(c1_b)
            cols[2].append(c2_b)
            # Keep EXACT same 19B directory format; first u32 stores path_offset[bi]
            v2_dir_parts.append(struct.pack(dir_fmt, path_cur, bmode, plen, r0, r1, r2))
            path_cur += plen

        path_region = b"".join(paths)
        col_regions = [b"".join(cols[c]) for c in range(3)]
        data_blob = path_region + col_regions[0] + col_regions[1] + col_regions[2]
        region_bounds = {
            "shared_path": (data_start, data_start + len(path_region)),
            "col0": (data_start + len(path_region), data_start + len(path_region) + len(col_regions[0])),
            "col1": (
                data_start + len(path_region) + len(col_regions[0]),
                data_start + len(path_region) + len(col_regions[0]) + len(col_regions[1]),
            ),
            "col2": (
                data_start + len(path_region) + len(col_regions[0]) + len(col_regions[1]),
                data_start + len(data_blob),
            ),
        }

    elif layout_id == LAYOUT_C:
        col_chunks: list[list[bytes]] = [[], [], []]
        c0_cur = data_start
        for off, m0, m1, m2, p0, p1, p2, r0, r1, r2 in v1_entries:
            pos = off
            plens = (p0, p1, p2)
            rlens = (r0, r1, r2)
            for c in range(3):
                clen = plens[c] + rlens[c]
                chunk = v1_blob[pos : pos + clen]
                assert len(chunk) == clen
                col_chunks[c].append(chunk)
                pos += clen
            # Keep EXACT same 25B directory format; first u32 stores col0_offset[bi]
            v2_dir_parts.append(struct.pack(dir_fmt, c0_cur, m0, m1, m2, p0, p1, p2, r0, r1, r2))
            c0_cur += p0 + r0

        col_regions = [b"".join(col_chunks[c]) for c in range(3)]
        data_blob = col_regions[0] + col_regions[1] + col_regions[2]
        region_bounds = {
            "col0": (data_start, data_start + len(col_regions[0])),
            "col1": (data_start + len(col_regions[0]), data_start + len(col_regions[0]) + len(col_regions[1])),
            "col2": (data_start + len(col_regions[0]) + len(col_regions[1]), data_start + len(data_blob)),
        }

    elif layout_id == LAYOUT_D1D2_COL:
        cols = [[], [], []]
        c0_cur = data_start
        for off, m0, m1, m2, r0, r1, r2 in v1_entries:
            c0_b = v1_blob[off : off + r0]
            c1_b = v1_blob[off + r0 : off + r0 + r1]
            c2_b = v1_blob[off + r0 + r1 : off + r0 + r1 + r2]
            assert len(c0_b) == r0 and len(c1_b) == r1 and len(c2_b) == r2
            cols[0].append(c0_b)
            cols[1].append(c1_b)
            cols[2].append(c2_b)
            # Keep EXACT same 19B directory format; first u32 stores col0_offset[bi]
            v2_dir_parts.append(struct.pack(dir_fmt, c0_cur, m0, m1, m2, r0, r1, r2))
            c0_cur += r0

        col_regions = [b"".join(cols[c]) for c in range(3)]
        data_blob = col_regions[0] + col_regions[1] + col_regions[2]
        region_bounds = {
            "col0": (data_start, data_start + len(col_regions[0])),
            "col1": (data_start + len(col_regions[0]), data_start + len(col_regions[0]) + len(col_regions[1])),
            "col2": (data_start + len(col_regions[0]) + len(col_regions[1]), data_start + len(data_blob)),
        }
    else:
        raise ValueError(f"Unsupported layout_id={layout_id}")

    v2_hdr = struct.pack(
        GLOBAL_HEADER_FMT,
        magic,
        VERSION_V2,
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
    )
    v2_dir = b"".join(v2_dir_parts)
    assert len(v2_dir) == dir_size
    v2_blob = v2_hdr + schema_bytes + v2_dir + data_blob
    assert len(v2_blob) == len(v1_blob), f"Size mismatch: v2={len(v2_blob)} vs v1={len(v1_blob)}"
    assert v2_hdr[:4] == v1_blob[:4] and v2_hdr[5:] == v1_blob[5:GLOBAL_HEADER_SIZE]

    info = {
        "layout_id": layout_id,
        "layout_name_v2": V2_LAYOUT_NAMES[layout_id],
        "n_blocks": n_blocks,
        "file_size_bytes": len(v2_blob),
        "dir_offset": dir_offset,
        "dir_size": dir_size,
        "dir_entry_width": entry_sz,
        "region_bounds": region_bounds,
    }
    return v2_blob, info


# ---------------------------------------------------------------------------
# 4. Self-Describing R11Reader (Supports BOTH R10P v1 and R10P v2)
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


class R11Reader:
    """
    Self-contained random-access reader supporting both R10P v1 (block-interleaved,
    100% identical read behavior to R10Reader) and R10P v2 (columnar contiguous regions).

    Accepts ONLY `file_obj`; reads header + schema + directory from offset 0.
    Zero external indices or free metadata are ever used.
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

        if magic != MAGIC or version not in (VERSION_V1, VERSION_V2):
            raise ValueError(f"Unsupported R10P file: magic={magic!r}, version={version}")
        if ent_id != ENT_BITLEN_HUFF or dtype_code != DTYPE_INT16:
            raise ValueError(f"Unsupported ent_id={ent_id} or dtype_code={dtype_code}")

        self.version = version
        self.layout_id = layout_id
        self.layout_name = (
            r10.LAYOUT_ID_TO_NAME[layout_id] if version == VERSION_V1 else V2_LAYOUT_NAMES[layout_id]
        )
        self.ent_id = ent_id
        self.n_cols = n_cols
        self.seg_len = seg_len
        self.block_len = block_len
        self.n_blocks = n_blocks
        self.total_rows = total_rows
        self.dir_offset = dir_offset
        self.dir_size = dir_size
        self.data_start = dir_offset + dir_size

        # Read schema + directory in one contiguous read from cursor=32 (exact same as R10Reader)
        meta_len = (dir_offset - GLOBAL_HEADER_SIZE) + dir_size
        meta_buf = self._f.read(meta_len)
        if len(meta_buf) != meta_len:
            raise IOError("Truncated R10P schema/directory")

        pos = 0
        schema_end = dir_offset - GLOBAL_HEADER_SIZE
        col_names = []
        for _ in range(n_cols):
            nlen = meta_buf[pos]
            pos += 1
            col_names.append(meta_buf[pos : pos + nlen].decode("utf-8"))
            pos += nlen
        assert pos == schema_end
        self.col_names = tuple(col_names)
        self._col_name_to_idx = {name: i for i, name in enumerate(self.col_names)}

        dir_fmt = DIR_FMT_BY_LAYOUT[layout_id]
        entry_sz = struct.calcsize(dir_fmt)
        assert dir_size == n_blocks * entry_sz
        dir_view = memoryview(meta_buf)[schema_end:]
        self.dir_entries = [
            struct.unpack_from(dir_fmt, dir_view, bi * entry_sz)
            for bi in range(n_blocks)
        ]

        # For v2 columnar layout, derive exact per-block offsets strictly from the in-file directory
        if version == VERSION_V2:
            self._init_v2_offsets()

    def _init_v2_offsets(self) -> None:
        nb = self.n_blocks
        lid = self.layout_id
        cur = self.data_start

        if lid == LAYOUT_B:
            path_offs = [0] * (nb + 1)
            for bi, e in enumerate(self.dir_entries):
                stored_off, _, plen, _, _, _ = e
                assert stored_off == cur, f"Corrupt v2 B path_offset at block {bi}: {stored_off} != {cur}"
                path_offs[bi] = cur
                cur += plen
            path_offs[nb] = cur

            col_offs = [[0] * (nb + 1) for _ in range(3)]
            for c in range(3):
                for bi, e in enumerate(self.dir_entries):
                    col_offs[c][bi] = cur
                    cur += e[3 + c]
                col_offs[c][nb] = cur
            self._v2_path_offs = path_offs
            self._v2_col_offs = col_offs

        elif lid == LAYOUT_C:
            col_offs = [[0] * (nb + 1) for _ in range(3)]
            for c in range(3):
                for bi, e in enumerate(self.dir_entries):
                    if c == 0:
                        assert e[0] == cur, f"Corrupt v2 C col0_offset at block {bi}: {e[0]} != {cur}"
                    col_offs[c][bi] = cur
                    cur += e[4 + c] + e[7 + c]
                col_offs[c][nb] = cur
            self._v2_path_offs = None
            self._v2_col_offs = col_offs

        elif lid == LAYOUT_D1D2_COL:
            col_offs = [[0] * (nb + 1) for _ in range(3)]
            for c in range(3):
                for bi, e in enumerate(self.dir_entries):
                    if c == 0:
                        assert e[0] == cur, f"Corrupt v2 D1D2_col col0_offset at block {bi}: {e[0]} != {cur}"
                    col_offs[c][bi] = cur
                    cur += e[4 + c]
                col_offs[c][nb] = cur
            self._v2_path_offs = None
            self._v2_col_offs = col_offs
        else:
            raise ValueError(f"Unsupported v2 layout_id={lid}")

    def get_block_layout_intervals(self, block_idx: int) -> dict[str, tuple[int, int]]:
        """
        Inspect exact physical byte intervals [start, end) of each stream for block_idx.
        Used strictly for hash/overlap auditing (never used as external decode metadata).
        """
        e = self.dir_entries[block_idx]
        lid = self.layout_id
        if self.version == VERSION_V1:
            if lid == LAYOUT_A:
                off, _, plen, rlen = e
                return {"shared_path": (off, off + plen), "joint_res": (off + plen, off + plen + rlen)}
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
        else:
            if lid == LAYOUT_B:
                po = self._v2_path_offs
                co = self._v2_col_offs
                return {
                    "shared_path": (po[block_idx], po[block_idx + 1]),
                    "col0_res": (co[0][block_idx], co[0][block_idx + 1]),
                    "col1_res": (co[1][block_idx], co[1][block_idx + 1]),
                    "col2_res": (co[2][block_idx], co[2][block_idx + 1]),
                }
            elif lid == LAYOUT_C:
                _, _, _, _, p0, p1, p2, r0, r1, r2 = e
                plens = (p0, p1, p2)
                rlens = (r0, r1, r2)
                co = self._v2_col_offs
                out = {}
                for ci in range(3):
                    s = co[ci][block_idx]
                    out[f"col{ci}_path"] = (s, s + plens[ci])
                    out[f"col{ci}_res"] = (s + plens[ci], s + plens[ci] + rlens[ci])
                return out
            elif lid == LAYOUT_D1D2_COL:
                co = self._v2_col_offs
                return {
                    "col0_res": (co[0][block_idx], co[0][block_idx + 1]),
                    "col1_res": (co[1][block_idx], co[1][block_idx + 1]),
                    "col2_res": (co[2][block_idx], co[2][block_idx + 1]),
                }
        raise ValueError(f"Unsupported version={self.version}, layout_id={lid}")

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

    # --- v1 per-block reader (exact behavioral parity with R10Reader) ---
    def _read_block_v1(self, bi: int, col_indices: list[int]) -> np.ndarray:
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
                    d_c = np.ascontiguousarray(d_all[c : c + 1, :])
                    out[oi] = self._invert_single_col(d_c, bmode, sh)[0]
                return out

        elif lid == LAYOUT_B:
            off, bmode, plen, r0, r1, r2 = e
            lens = (r0, r1, r2)
            offs = (off + plen, off + plen + r0, off + plen + r0 + r1)

            if is_all_in_order:
                raw = _read_at(f, off, plen + r0 + r1 + r2)
                pbytes = raw[:plen]
                sh = r02.decode_paths_u16_smart(pbytes, 1, K_b, joint=False) if bmode == MODE_BINARY_PATH else None
                out = np.empty((3, T_b), dtype=np.int16)
                pos = plen
                for c in range(3):
                    rbytes = raw[pos : pos + lens[c]]
                    pos += lens[c]
                    d_c = r02.decode_int_residuals(rbytes, 1, T_b, self.ent_id)
                    out[c] = self._invert_single_col(d_c, bmode, sh)[0]
                return out

            unique_cols_sorted = sorted(set(col_indices))
            sh = None
            col_bufs: dict[int, bytes] = {}

            if bmode == MODE_BINARY_PATH:
                if unique_cols_sorted[0] == 0:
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
                        col_bufs[c] = raw[pos : pos + lens[c]]
                        pos += lens[c]
                    rem_cols = [c for c in unique_cols_sorted if c not in col_bufs]
                else:
                    pbytes = _read_at(f, off, plen)
                    sh = r02.decode_paths_u16_smart(pbytes, 1, K_b, joint=False)
                    rem_cols = unique_cols_sorted
            else:
                rem_cols = unique_cols_sorted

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
                    col_bufs[c] = raw[pos : pos + lens[c]]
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
                    pb = raw[pos : pos + plens[c]]
                    pos += plens[c]
                    rb = raw[pos : pos + rlens[c]]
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
                    col_bufs[c] = raw[pos : pos + clens[c]]
                    pos += clens[c]
                i = j + 1

            out = np.empty((n_sel, T_b), dtype=np.int16)
            decoded_cache = {}
            for oi, c in enumerate(col_indices):
                if c not in decoded_cache:
                    cb = col_bufs[c]
                    pb = cb[: plens[c]]
                    rb = cb[plens[c] :]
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
                    rb = raw[pos : pos + lens[c]]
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
                    col_bufs[c] = raw[pos : pos + lens[c]]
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

        raise ValueError(f"Unsupported v1 layout_id={lid}")

    # --- v2 columnar range reader (reads ONLY needed contiguous regions, exact coalescing) ---
    def _read_range_v2(self, b0: int, b1: int, col_indices: list[int]) -> np.ndarray:
        lid = self.layout_id
        f = self._f
        unique_cols_sorted = sorted(set(col_indices))

        # Collect exact non-empty needed spans in strictly ascending file-offset order
        needed: list[tuple[str | int, int, int]] = []
        if lid == LAYOUT_B:
            p_start = self._v2_path_offs[b0]
            p_end = self._v2_path_offs[b1]
            if p_end > p_start:
                needed.append(("path", p_start, p_end))
        for c in unique_cols_sorted:
            c_start = self._v2_col_offs[c][b0]
            c_end = self._v2_col_offs[c][b1]
            if c_end > c_start:
                needed.append((c, c_start, c_end))

        # Coalesce ONLY strictly adjacent spans (prev_end == cur_start); NEVER read unread gaps
        fetched: dict[str | int, bytes] = {}
        i = 0
        n_need = len(needed)
        while i < n_need:
            j = i
            while j + 1 < n_need and needed[j + 1][1] == needed[j][2]:
                j += 1
            span_start = needed[i][1]
            span_end = needed[j][2]
            raw = _read_at(f, span_start, span_end - span_start)
            if i == j:
                fetched[needed[i][0]] = raw
            else:
                for k in range(i, j + 1):
                    tag, s, e = needed[k]
                    fetched[tag] = raw[s - span_start : e - span_start]
            i = j + 1

        total_blk_rows = sum(self._block_rows(bi) for bi in range(b0, b1))
        out = np.empty((len(col_indices), total_blk_rows), dtype=np.int16)

        if lid == LAYOUT_B:
            path_buf = fetched.get("path", b"")
            p_base = self._v2_path_offs[b0]
            row_pos = 0
            for bi in range(b0, b1):
                T_b = self._block_rows(bi)
                K_b = (T_b + self.seg_len - 1) // self.seg_len
                bmode = self.dir_entries[bi][1]
                if bmode == MODE_BINARY_PATH:
                    ps = self._v2_path_offs[bi] - p_base
                    pe = self._v2_path_offs[bi + 1] - p_base
                    sh = r02.decode_paths_u16_smart(path_buf[ps:pe], 1, K_b, joint=False)
                else:
                    sh = None

                decoded_cache: dict[int, np.ndarray] = {}
                for oi, c in enumerate(col_indices):
                    if c not in decoded_cache:
                        c_base = self._v2_col_offs[c][b0]
                        cs = self._v2_col_offs[c][bi] - c_base
                        ce = self._v2_col_offs[c][bi + 1] - c_base
                        d_c = r02.decode_int_residuals(fetched[c][cs:ce], 1, T_b, self.ent_id)
                        decoded_cache[c] = self._invert_single_col(d_c, bmode, sh)[0]
                    out[oi, row_pos : row_pos + T_b] = decoded_cache[c]
                row_pos += T_b
            return out

        elif lid == LAYOUT_C:
            row_pos = 0
            for bi in range(b0, b1):
                T_b = self._block_rows(bi)
                K_b = (T_b + self.seg_len - 1) // self.seg_len
                e = self.dir_entries[bi]
                decoded_cache = {}
                for oi, c in enumerate(col_indices):
                    if c not in decoded_cache:
                        c_base = self._v2_col_offs[c][b0]
                        cs = self._v2_col_offs[c][bi] - c_base
                        ce = self._v2_col_offs[c][bi + 1] - c_base
                        cmode = e[1 + c]
                        plen = e[4 + c]
                        chunk = fetched[c][cs:ce]
                        pb = chunk[:plen]
                        rb = chunk[plen:]
                        pa = r02.decode_paths_u16_smart(pb, 1, K_b, joint=False) if cmode == MODE_BINARY_PATH else None
                        d_c = r02.decode_int_residuals(rb, 1, T_b, self.ent_id)
                        decoded_cache[c] = self._invert_single_col(d_c, cmode, pa)[0]
                    out[oi, row_pos : row_pos + T_b] = decoded_cache[c]
                row_pos += T_b
            return out

        elif lid == LAYOUT_D1D2_COL:
            row_pos = 0
            for bi in range(b0, b1):
                T_b = self._block_rows(bi)
                e = self.dir_entries[bi]
                decoded_cache = {}
                for oi, c in enumerate(col_indices):
                    if c not in decoded_cache:
                        c_base = self._v2_col_offs[c][b0]
                        cs = self._v2_col_offs[c][bi] - c_base
                        ce = self._v2_col_offs[c][bi + 1] - c_base
                        cmode = e[1 + c]
                        d_c = r02.decode_int_residuals(fetched[c][cs:ce], 1, T_b, self.ent_id)
                        decoded_cache[c] = self._invert_single_col(d_c, cmode, None)[0]
                    out[oi, row_pos : row_pos + T_b] = decoded_cache[c]
                row_pos += T_b
            return out

        raise ValueError(f"Unsupported v2 layout_id={lid}")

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

        if self.version == VERSION_V2:
            arr = self._read_range_v2(b0, b1, col_indices)
        else:
            if b1 - b0 == 1:
                arr = self._read_block_v1(b0, col_indices)
            else:
                total_blk_rows = sum(self._block_rows(bi) for bi in range(b0, b1))
                arr = np.empty((len(col_indices), total_blk_rows), dtype=np.int16)
                pos = 0
                for bi in range(b0, b1):
                    blk = self._read_block_v1(bi, col_indices)
                    t_b = blk.shape[1]
                    arr[:, pos : pos + t_b] = blk
                    pos += t_b

        if slice_start is not None:
            return np.ascontiguousarray(arr[:, slice_start:slice_end])
        return arr


def decode_r11_file(
    file_obj: Any,
    cols: Sequence[int | str] | None = None,
    block_range: tuple[int, int] | None = None,
    row_range: tuple[int, int] | None = None,
) -> np.ndarray:
    """Cold one-shot standalone decoder: reads header + schema + directory from offset 0, then decodes."""
    reader = R11Reader(file_obj)
    return reader.read(cols=cols, block_range=block_range, row_range=row_range)

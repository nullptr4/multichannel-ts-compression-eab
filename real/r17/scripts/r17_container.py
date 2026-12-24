"""
R17 Shared-FLAC-Header Experimental Container Format (`R17SHF01`).

NOTE: This is strictly an experimental independently-addressable container format.
It does NOT claim to be readable directly as a standard `.flac` file by standard FLAC players.
All decoding relies SOLELY on bytes stored inside the `.r17c` file (fixed header, file-level
common FLAC decoding header, byte-offset directory, and hit subblock payload bytes), with
ZERO reliance on original data or out-of-band metadata.

Binary layout (little-endian):
  [0 .. 80)                        : 80-byte fixed file header (`<8sIIIIIIIIIIQQQQ`)
      magic              : 8s  = b"R17SHF01"
      version            : u32 = 1
      strategy_id        : u32 (0=flac_l8, 1=strategy_a, 2=strategy_b)
      channels           : u32 (2=ECG, 3=chest)
      sample_rate        : u32 (360=ECG, 52=chest)
      parent_T           : u32 = 4096
      sub_T              : u32 in {512, 1024, 2048, 4096}
      n_parent_blocks    : u32 (96=ECG, 462=chest)
      n_subblocks        : u32 = n_parent_blocks * (parent_T // sub_T)
      common_hdr_bytes   : u32 = len(common_flac_hdr) (42 bytes: fLaC + last-block STREAMINFO)
      flac_flags         : u32 = 0 (bit 0 = 0: per-block MD5 unprovided; frame CRC-8/16 preserved)
      common_hdr_offset  : u64 = 80
      dir_offset         : u64 = 80 + common_hdr_bytes
      payload_offset     : u64 = dir_offset + 8 * (n_subblocks + 1)
      total_file_bytes   : u64 = payload_offset + sum(len(blob_i))
  [80 .. dir_offset)               : File-level common FLAC decoding header (42 B, genuinely written & billed)
  [dir_offset .. payload_offset)   : Explicit byte offset table (directory)
      (n_subblocks + 1) uint64 absolute byte offsets:
      subblock i spans [offsets[i], offsets[i+1]), in parent-major order:
      global_idx = parent_idx * (parent_T // sub_T) + sub_idx
  [payload_offset .. EOF)          : Contiguous independently-addressable subblock payloads
      - strategy_id == 0 (flac_l8): raw FLAC frame bytes (0B outer mode tag)
      - strategy_id in (1, 2): 1B outer mode tag + selected payload
          (0x03 -> raw FLAC frame bytes; 0x01/0x04 -> Huffman SLI2; 0x02/0x05 -> Rice-256 SLI2)
"""

import io
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

R17_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R17_DIR.parent

sys.path.insert(0, str(REAL_DIR / "r15" / "scripts"))
import r15_codecs as r15

MAGIC = b"R17SHF01"
VERSION = 1
HEADER_FMT = "<8sIIIIIIIIIIQQQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 80

STRATEGY_NAME_TO_ID = {
    "flac_l8": 0,
    "strategy_a": 1,
    "strategy_b": 2,
}
STRATEGY_ID_TO_NAME = {v: k for k, v in STRATEGY_NAME_TO_ID.items()}


def _make_crc16_table() -> Tuple[int, ...]:
    tbl = []
    for i in range(256):
        crc = i << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x8005) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
        tbl.append(crc)
    return tuple(tbl)


_CRC16_TABLE = _make_crc16_table()


def crc16_flac(data: bytes) -> int:
    """Compute standard FLAC frame footer CRC-16 (poly 0x8005, init 0x0000, big-endian)."""
    crc = 0
    tbl = _CRC16_TABLE
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ tbl[((crc >> 8) ^ b) & 0xFF]
    return crc


def parse_standalone_flac_block(raw: bytes) -> Dict:
    """
    Parse a standalone FLAC stream into its metadata blocks and raw frame bytes.
    Preserves raw FLAC frames (including frame header CRC-8 and frame footer CRC-16) verbatim.
    """
    if len(raw) < 42 or raw[:4] != b"fLaC":
        raise ValueError("Missing fLaC magic or truncated FLAC stream")

    pos = 4
    block_types = []
    streaminfo_body = None
    vorbis_comment_body = None
    padding_bytes = 0
    other_metadata = []

    while True:
        if pos + 4 > len(raw):
            raise ValueError("Truncated FLAC metadata block header")
        hdr = raw[pos]
        is_last = (hdr >> 7) & 1
        btype = hdr & 0x7F
        blen = int.from_bytes(raw[pos + 1 : pos + 4], "big")
        if pos + 4 + blen > len(raw):
            raise ValueError("Truncated FLAC metadata block body")
        body = raw[pos + 4 : pos + 4 + blen]
        block_types.append((btype, blen))
        if btype == 0:
            if blen != 34:
                raise ValueError(f"Unexpected STREAMINFO length {blen}")
            streaminfo_body = body
        elif btype == 1:
            padding_bytes += 4 + blen
        elif btype == 4:
            vorbis_comment_body = body
        else:
            other_metadata.append((btype, blen))
        pos += 4 + blen
        if is_last:
            break

    if streaminfo_body is None:
        raise ValueError("FLAC stream missing STREAMINFO block")

    min_bs = int.from_bytes(streaminfo_body[0:2], "big")
    max_bs = int.from_bytes(streaminfo_body[2:4], "big")
    min_fs = int.from_bytes(streaminfo_body[4:7], "big")
    max_fs = int.from_bytes(streaminfo_body[7:10], "big")
    packed = int.from_bytes(streaminfo_body[10:18], "big")
    sr = (packed >> 44) & 0xFFFFF
    ch = ((packed >> 41) & 0x7) + 1
    bps = ((packed >> 36) & 0x1F) + 1
    total_samples = packed & 0xFFFFFFFFF
    md5 = streaminfo_body[18:34]

    frame_bytes = raw[pos:]
    if len(frame_bytes) < 6:
        raise ValueError("Truncated FLAC frame data")
    sync = (frame_bytes[0] << 8) | frame_bytes[1]
    if sync not in (0xFFF8, 0xFFF9):
        raise ValueError(f"Invalid FLAC frame sync 0x{sync:04x} at offset {pos}")

    # Verify single-frame CRC-16 footer when min_fs == max_fs == len(frame_bytes)
    single_frame_exact = (min_fs == max_fs == len(frame_bytes))
    crc16_stored = int.from_bytes(frame_bytes[-2:], "big")
    crc16_calc = crc16_flac(frame_bytes[:-2]) if single_frame_exact else None
    crc16_ok = (crc16_calc == crc16_stored) if single_frame_exact else None

    return {
        "header_bytes": pos,
        "frame_bytes_len": len(frame_bytes),
        "frame_bytes": frame_bytes,
        "block_types": block_types,
        "streaminfo_body": streaminfo_body,
        "min_blocksize": min_bs,
        "max_blocksize": max_bs,
        "min_framesize": min_fs,
        "max_framesize": max_fs,
        "sample_rate": sr,
        "channels": ch,
        "bits_per_sample": bps,
        "total_samples": total_samples,
        "md5": md5,
        "md5_nonzero": any(md5),
        "vorbis_comment_bytes": (4 + len(vorbis_comment_body)) if vorbis_comment_body is not None else 0,
        "vorbis_comment_body": vorbis_comment_body,
        "padding_bytes": padding_bytes,
        "other_metadata": other_metadata,
        "frame_sync": sync,
        "single_frame_exact": single_frame_exact,
        "crc16_ok": crc16_ok,
    }


def build_common_flac_header(
    min_blocksize: int,
    max_blocksize: int,
    sample_rate: int,
    channels: int,
    bits_per_sample: int,
    total_samples: int,
) -> bytes:
    """
    Build the 42-byte file-level common FLAC decoding header:
      - 4B magic: b"fLaC"
      - 4B metadata header: is_last=1, type=0 (STREAMINFO), length=34
      - 34B STREAMINFO body:
          min_framesize = 0 (unknown per FLAC spec)
          max_framesize = 0 (unknown per FLAC spec)
          md5 = 0x00 * 16 (unprovided per FLAC spec — per-block MD5 explicitly lost)
          optional tags (VORBIS_COMMENT, PADDING) omitted.
    """
    assert 16 <= min_blocksize <= 65535
    assert 16 <= max_blocksize <= 65535
    assert 1 <= channels <= 8
    assert 4 <= bits_per_sample <= 32
    assert 0 <= sample_rate < (1 << 20)
    assert 0 <= total_samples < (1 << 36)

    packed = (
        ((sample_rate & 0xFFFFF) << 44)
        | (((channels - 1) & 0x7) << 41)
        | (((bits_per_sample - 1) & 0x1F) << 36)
        | (total_samples & 0xFFFFFFFFF)
    )
    body = (
        min_blocksize.to_bytes(2, "big")
        + max_blocksize.to_bytes(2, "big")
        + (0).to_bytes(3, "big")  # min_framesize = unknown
        + (0).to_bytes(3, "big")  # max_framesize = unknown
        + packed.to_bytes(8, "big")
        + (b"\x00" * 16)          # MD5 = unprovided
    )
    assert len(body) == 34
    hdr = b"fLaC" + bytes([0x80, 0x00, 0x00, 34]) + body
    assert len(hdr) == 42
    return hdr


def write_r17_container_file(
    path: Path,
    strategy_name: str,
    channels: int,
    sample_rate: int,
    parent_T: int,
    sub_T: int,
    n_parent_blocks: int,
    common_flac_hdr: bytes,
    blobs: List[bytes],
    flac_flags: int = 0,
) -> Dict[str, int]:
    """Write a real independently-addressable R17SHF01 file and verify structure & disk length."""
    assert strategy_name in STRATEGY_NAME_TO_ID
    assert parent_T % sub_T == 0
    assert len(common_flac_hdr) == 42 and common_flac_hdr[:4] == b"fLaC"
    subs_per_parent = parent_T // sub_T
    n_subblocks = n_parent_blocks * subs_per_parent
    assert len(blobs) == n_subblocks, f"Expected {n_subblocks} blobs, got {len(blobs)}"

    common_hdr_offset = HEADER_SIZE
    common_hdr_bytes = len(common_flac_hdr)
    dir_offset = common_hdr_offset + common_hdr_bytes
    dir_bytes = 8 * (n_subblocks + 1)
    payload_offset = dir_offset + dir_bytes

    offsets = np.empty(n_subblocks + 1, dtype="<u8")
    cur = payload_offset
    offsets[0] = cur
    for i, b in enumerate(blobs):
        assert len(b) > 0, f"Empty blob at subblock {i}"
        cur += len(b)
        offsets[i + 1] = cur
    total_file_bytes = cur
    payload_bytes = total_file_bytes - payload_offset

    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        STRATEGY_NAME_TO_ID[strategy_name],
        channels,
        sample_rate,
        parent_T,
        sub_T,
        n_parent_blocks,
        n_subblocks,
        common_hdr_bytes,
        flac_flags,
        common_hdr_offset,
        dir_offset,
        payload_offset,
        total_file_bytes,
    )
    assert len(header) == HEADER_SIZE

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(common_flac_hdr)
        f.write(offsets.tobytes())
        for b in blobs:
            f.write(b)

    # Read-back structural verification from disk
    meta, disk_common_hdr, disk_offsets = read_r17_container_header_and_dir(path)
    actual_size = os.path.getsize(path)
    assert actual_size == total_file_bytes, f"Disk size {actual_size} != header {total_file_bytes}"
    assert meta["total_file_bytes"] == actual_size
    assert disk_common_hdr == common_flac_hdr
    assert int(disk_offsets[0]) == payload_offset
    assert int(disk_offsets[-1]) == actual_size
    assert np.all(disk_offsets[1:] > disk_offsets[:-1]), "Offsets not strictly increasing"
    assert int(disk_offsets[-1] - disk_offsets[0]) == payload_bytes

    return {
        "header_bytes": HEADER_SIZE,
        "common_hdr_bytes": common_hdr_bytes,
        "dir_bytes": dir_bytes,
        "meta_overhead_bytes": HEADER_SIZE + common_hdr_bytes + dir_bytes,
        "payload_bytes": payload_bytes,
        "total_file_bytes": total_file_bytes,
        "n_subblocks": n_subblocks,
    }


def read_r17_container_header_and_dir(path: Path) -> Tuple[Dict, bytes, np.ndarray]:
    """Read and validate the 80B header, file-level common FLAC header, and uint64 byte offset table."""
    actual_size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw_hdr = f.read(HEADER_SIZE)
        if len(raw_hdr) != HEADER_SIZE:
            raise ValueError(f"Truncated header in {path}")
        (
            magic,
            version,
            strategy_id,
            channels,
            sample_rate,
            parent_T,
            sub_T,
            n_parent_blocks,
            n_subblocks,
            common_hdr_bytes,
            flac_flags,
            common_hdr_offset,
            dir_offset,
            payload_offset,
            total_file_bytes,
        ) = struct.unpack(HEADER_FMT, raw_hdr)

        if magic != MAGIC:
            raise ValueError(f"Bad magic in {path}: {magic!r}")
        if version != VERSION:
            raise ValueError(f"Unsupported version {version} in {path}")
        if strategy_id not in STRATEGY_ID_TO_NAME:
            raise ValueError(f"Unknown strategy_id {strategy_id} in {path}")
        if parent_T % sub_T != 0 or n_subblocks != n_parent_blocks * (parent_T // sub_T):
            raise ValueError(f"Inconsistent block geometry in {path}")
        if common_hdr_offset != HEADER_SIZE or common_hdr_bytes < 42:
            raise ValueError(f"Invalid common_flac_hdr layout in {path}")
        expected_dir_offset = common_hdr_offset + common_hdr_bytes
        expected_payload_offset = expected_dir_offset + 8 * (n_subblocks + 1)
        if dir_offset != expected_dir_offset or payload_offset != expected_payload_offset:
            raise ValueError(f"Inconsistent offsets in {path}")
        if total_file_bytes != actual_size:
            raise ValueError(f"File length mismatch in {path}: header={total_file_bytes}, os={actual_size}")

        f.seek(common_hdr_offset)
        common_flac_hdr = f.read(common_hdr_bytes)
        if len(common_flac_hdr) != common_hdr_bytes or common_flac_hdr[:4] != b"fLaC":
            raise ValueError(f"Invalid common_flac_hdr in {path}")

        f.seek(dir_offset)
        dir_raw = f.read(8 * (n_subblocks + 1))
        if len(dir_raw) != 8 * (n_subblocks + 1):
            raise ValueError(f"Truncated directory in {path}")
        offsets = np.frombuffer(dir_raw, dtype="<u8").copy()

    if int(offsets[0]) != payload_offset or int(offsets[-1]) != actual_size:
        raise ValueError(f"Offset table endpoints mismatch in {path}")
    if not np.all(offsets[1:] > offsets[:-1]):
        raise ValueError(f"Non-monotonic offsets in {path}")

    meta = {
        "strategy_id": strategy_id,
        "strategy_name": STRATEGY_ID_TO_NAME[strategy_id],
        "channels": channels,
        "sample_rate": sample_rate,
        "parent_T": parent_T,
        "sub_T": sub_T,
        "subs_per_parent": parent_T // sub_T,
        "n_parent_blocks": n_parent_blocks,
        "n_subblocks": n_subblocks,
        "header_bytes": HEADER_SIZE,
        "common_hdr_offset": common_hdr_offset,
        "common_hdr_bytes": common_hdr_bytes,
        "flac_flags": flac_flags,
        "dir_offset": dir_offset,
        "dir_bytes": 8 * (n_subblocks + 1),
        "meta_overhead_bytes": payload_offset,
        "payload_offset": payload_offset,
        "payload_bytes": actual_size - payload_offset,
        "total_file_bytes": actual_size,
    }
    return meta, common_flac_hdr, offsets


def decode_shared_flac_frame(frame_bytes: bytes, common_flac_hdr: bytes) -> np.ndarray:
    """
    Decode raw FLAC frame bytes strictly using the in-file common FLAC header + hit frame bytes.
    Returns C-contiguous (C, T) int16 array.
    """
    y_tc, _sr_out = sf.read(io.BytesIO(common_flac_hdr + frame_bytes), dtype="int16", always_2d=True)
    return np.ascontiguousarray(y_tc.T, dtype=np.int16)


def decode_r17_subblock(blob: bytes, strategy_name: str, common_flac_hdr: bytes) -> np.ndarray:
    """
    Independently decode one subblock payload from an R17SHF01 file using ONLY:
      - `blob` (hit subblock payload read from file),
      - `strategy_name` (from file header),
      - `common_flac_hdr` (from file).
    """
    if strategy_name == "flac_l8":
        return decode_shared_flac_frame(blob, common_flac_hdr)
    if len(blob) < 2:
        raise ValueError("Truncated strategy subblock")
    mode = blob[0]
    if mode == r15.MODE_FLAC_L8:
        return decode_shared_flac_frame(blob[1:], common_flac_hdr)
    return r15.decode_strategy_block(blob)

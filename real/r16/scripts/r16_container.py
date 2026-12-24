"""
R16 Self-Describing Independent Subblock Container Format (`R16BLK01`).

All paths are resolved relative to the caller; pure stdlib + numpy.
Binary layout (little-endian):
  [0 .. 64)                      : 64-byte fixed file header
      magic            : 8s  = b"R16BLK01"
      version          : u32 = 1
      strategy_id      : u32 (0=flac_l8, 1=strategy_a, 2=strategy_b)
      channels         : u32 (2=ECG, 3=chest)
      sample_rate      : u32 (360=ECG, 52=chest)
      parent_T         : u32 = 4096
      sub_T            : u32 in {512, 1024, 2048, 4096}
      n_parent_blocks  : u32 (96=ECG, 462=chest)
      n_subblocks      : u32 = n_parent_blocks * (parent_T // sub_T)
      dir_offset       : u64 = 64
      payload_offset   : u64 = 64 + 8 * (n_subblocks + 1)
      total_file_bytes : u64 = payload_offset + sum(len(blob_i))
  [64 .. payload_offset)         : Explicit byte offset table (directory)
      (n_subblocks + 1) uint64 absolute byte offsets:
      subblock i spans [offsets[i], offsets[i+1]), in parent-major order:
      global_idx = parent_idx * (parent_T // sub_T) + sub_idx
  [payload_offset .. EOF)        : Contiguous independently-decodable subblock payloads
"""

import os
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

MAGIC = b"R16BLK01"
VERSION = 1
HEADER_FMT = "<8sIIIIIIIIQQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 64

STRATEGY_NAME_TO_ID = {
    "flac_l8": 0,
    "strategy_a": 1,
    "strategy_b": 2,
}
STRATEGY_ID_TO_NAME = {v: k for k, v in STRATEGY_NAME_TO_ID.items()}


def write_container_file(
    path: Path,
    strategy_name: str,
    channels: int,
    sample_rate: int,
    parent_T: int,
    sub_T: int,
    n_parent_blocks: int,
    blobs: List[bytes],
) -> Dict[str, int]:
    """Write a real standalone R16BLK01 file and verify total length and offsets on disk."""
    assert strategy_name in STRATEGY_NAME_TO_ID
    assert parent_T % sub_T == 0
    subs_per_parent = parent_T // sub_T
    n_subblocks = n_parent_blocks * subs_per_parent
    assert len(blobs) == n_subblocks, f"Expected {n_subblocks} blobs, got {len(blobs)}"

    dir_offset = HEADER_SIZE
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
        dir_offset,
        payload_offset,
        total_file_bytes,
    )
    assert len(header) == HEADER_SIZE

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(offsets.tobytes())
        for b in blobs:
            f.write(b)

    # Read-back structural verification from disk
    meta, disk_offsets = read_container_header_and_dir(path)
    actual_size = os.path.getsize(path)
    assert actual_size == total_file_bytes, f"Disk size {actual_size} != header {total_file_bytes}"
    assert meta["total_file_bytes"] == actual_size
    assert int(disk_offsets[0]) == payload_offset
    assert int(disk_offsets[-1]) == actual_size
    assert np.all(disk_offsets[1:] > disk_offsets[:-1]), "Offsets not strictly increasing"
    assert int(disk_offsets[-1] - disk_offsets[0]) == payload_bytes

    return {
        "header_bytes": HEADER_SIZE,
        "dir_bytes": dir_bytes,
        "meta_overhead_bytes": HEADER_SIZE + dir_bytes,
        "payload_bytes": payload_bytes,
        "total_file_bytes": total_file_bytes,
        "n_subblocks": n_subblocks,
    }


def read_container_header_and_dir(path: Path) -> Tuple[Dict[str, int], np.ndarray]:
    """Read and validate the 64B header and uint64 byte offset table from disk."""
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
        expected_payload_offset = HEADER_SIZE + 8 * (n_subblocks + 1)
        if dir_offset != HEADER_SIZE or payload_offset != expected_payload_offset:
            raise ValueError(f"Inconsistent offsets in {path}")
        if total_file_bytes != actual_size:
            raise ValueError(f"File length mismatch in {path}: header={total_file_bytes}, os={actual_size}")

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
        "dir_bytes": 8 * (n_subblocks + 1),
        "meta_overhead_bytes": payload_offset,
        "payload_offset": payload_offset,
        "payload_bytes": actual_size - payload_offset,
        "total_file_bytes": actual_size,
    }
    return meta, offsets

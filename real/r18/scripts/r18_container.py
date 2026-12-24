"""
R18 Symmetric 2x2 Encapsulation Counterfactual Container Format (`R18SYM01`).

Supports both new R18 cells where non-FLAC fixed SLI2 metadata is lifted to file level:
  - F0_S1 (`flac_mode = 0`, `sli2_mode = 1`): Independent 86 B FLAC per block + Compact 2 B SLI2 per block
  - F1_S1 (`flac_mode = 1`, `sli2_mode = 1`): Shared file-level 42 B FLAC header + Compact 2 B SLI2 per block

NOTE: This is strictly a controlled experimental container format.
All decoding relies SOLELY on bytes stored inside the `.r18c` file (fixed header, file-level
shared FLAC header when flac_mode==1, file-level shared 12 B SLI2 config, byte-offset directory,
and hit subblock payload bytes), with ZERO reliance on original data or out-of-band metadata.

Binary layout (little-endian):
  [0 .. 96)                                 : 96-byte fixed file header (`<8sIIIIIIIIIIIIQQQQQ`)
      magic                 : 8s  = b"R18SYM01"
      version               : u32 = 1
      strategy_id           : u32 (0=flac_l8, 1=strategy_a, 2=strategy_b)
      flac_mode             : u32 (0=flac_indep_86B, 1=flac_shared_42B)
      sli2_mode             : u32 (1=sli2_compact_2B)
      channels              : u32 (2=ECG, 3=chest)
      sample_rate           : u32 (360=ECG, 52=chest)
      parent_T              : u32 = 4096
      sub_T                 : u32 in {512, 1024, 2048, 4096}
      n_parent_blocks       : u32 (96=ECG, 462=chest)
      n_subblocks           : u32 = n_parent_blocks * (parent_T // sub_T)
      common_flac_hdr_bytes : u32 (0 when flac_mode==0; 42 when flac_mode==1)
      sli2_cfg_bytes        : u32 = 12
      common_flac_hdr_offset: u64 = 96
      sli2_cfg_offset       : u64 = 96 + common_flac_hdr_bytes
      dir_offset            : u64 = sli2_cfg_offset + sli2_cfg_bytes
      payload_offset        : u64 = dir_offset + 8 * (n_subblocks + 1)
      total_file_bytes      : u64 = payload_offset + sum(len(blob_i))
  [96 .. sli2_cfg_offset)                   : File-level common FLAC decoding header (0 B or 42 B)
  [sli2_cfg_offset .. dir_offset)           : File-level shared SLI2 config (12 B, `<4sHIH`):
      sli2_magic            : 4s  = b"SLI2"
      sli2_channels         : u16 = C
      sli2_T                : u32 = sub_T
      sli2_seg_len          : u16 = 32
  [dir_offset .. payload_offset)            : Explicit byte offset table (`(n_subblocks + 1) * uint64`)
  [payload_offset .. EOF)                   : Contiguous independently-addressable subblock payloads
      Every subblock (FLAC and non-FLAC alike) begins with a uniform 1 B outer selector:
        - 0x03 : flac_l8 -> followed by standalone 86B-header FLAC stream (F0_S1) or raw FLAC frame (F1_S1)
        - (cand_code << 2) | fb_state (12 non-FLAC codes) -> followed by fixed 2 B uint16 LE `side_len`
          + original `side_bytes` + original `res_bytes` (exact -17 B vs original 1B fb + 18B SLI2 header).
"""

import io
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

R18_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R18_DIR.parent

sys.path.insert(0, str(REAL_DIR / "r15" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r12" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))

import r15_codecs as r15
import rice_codec as rc
import task3_eval_mitbih as r02

MAGIC = b"R18SYM01"
VERSION = 1
HEADER_FMT = "<8sIIIIIIIIIIIIQQQQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 96

SLI2_CFG_FMT = "<4sHIH"
SLI2_CFG_SIZE = struct.calcsize(SLI2_CFG_FMT)
assert SLI2_CFG_SIZE == 12

STRATEGY_NAME_TO_ID = {
    "flac_l8": 0,
    "strategy_a": 1,
    "strategy_b": 2,
}
STRATEGY_ID_TO_NAME = {v: k for k, v in STRATEGY_NAME_TO_ID.items()}

FLAC_MODE_INDEP_86B = 0
FLAC_MODE_SHARED_42B = 1
SLI2_MODE_COMPACT_2B = 1

# ---------------------------------------------------------------------------
# Unified 1-Byte Outer Selector Table (Shared by ALL candidates: FLAC + 4 non-FLAC x 3 fb)
# ---------------------------------------------------------------------------
SEL_FLAC_L8 = 0x03

NON_FLAC_CAND_SPECS = {
    "huff_bin_32": {"cand_code": 1, "scope": "local", "ent_id": r02.ENT_BITLEN_HUFF, "r15_mode": r15.MODE_HUFF_BIN},
    "rice_bin_32": {"cand_code": 2, "scope": "local", "ent_id": rc.ENT_RICE_256, "r15_mode": r15.MODE_RICE_BIN},
    "huff_exp_32": {"cand_code": 4, "scope": "expanded", "ent_id": r02.ENT_BITLEN_HUFF, "r15_mode": r15.MODE_HUFF_EXP},
    "rice_exp_32": {"cand_code": 5, "scope": "expanded", "ent_id": rc.ENT_RICE_256, "r15_mode": r15.MODE_RICE_EXP},
}

FB_STATE_SPECS = {
    0: {"fb_code": 0xE0, "method_id": r02.INT_M_SHARED_VAR, "fb_name": "primary"},
    1: {"fb_code": 0xE1, "method_id": r02.INT_M_DELTA1, "fb_name": "delta1"},
    2: {"fb_code": 0xE2, "method_id": r02.INT_M_DELTA2, "fb_name": "delta2"},
}

OUTER_SELECTOR_TABLE: Dict[int, Dict] = {
    SEL_FLAC_L8: {
        "is_flac": True,
        "candidate": "flac_l8",
        "scope": "flac",
        "ent_id": None,
        "r15_mode": r15.MODE_FLAC_L8,
        "fb_state": None,
        "fb_code": None,
        "method_id": None,
        "fb_name": "flac",
    }
}

CAND_FB_TO_SELECTOR: Dict[Tuple[str, int], int] = {}

for _cname, _cspec in NON_FLAC_CAND_SPECS.items():
    for _fb_state, _fspec in FB_STATE_SPECS.items():
        _sel = (_cspec["cand_code"] << 2) | _fb_state
        assert _sel not in OUTER_SELECTOR_TABLE and 0 <= _sel <= 255
        OUTER_SELECTOR_TABLE[_sel] = {
            "is_flac": False,
            "candidate": _cname,
            "scope": _cspec["scope"],
            "ent_id": _cspec["ent_id"],
            "r15_mode": _cspec["r15_mode"],
            "fb_state": _fb_state,
            "fb_code": _fspec["fb_code"],
            "method_id": _fspec["method_id"],
            "fb_name": _fspec["fb_name"],
        }
        CAND_FB_TO_SELECTOR[(_cname, _fb_state)] = _sel


def build_sli2_file_config(channels: int, sub_T: int, seg_len: int = r15.SEG_LEN) -> bytes:
    """Build the 12-byte file-level shared SLI2 config block (`<4sHIH`)."""
    cfg = struct.pack(SLI2_CFG_FMT, r02.MAGIC_INT, channels, sub_T, seg_len)
    assert len(cfg) == SLI2_CFG_SIZE
    return cfg


def parse_sli2_file_config(cfg: bytes) -> Dict[str, int]:
    """Parse and validate the 12-byte file-level shared SLI2 config block."""
    if len(cfg) != SLI2_CFG_SIZE:
        raise ValueError(f"Invalid sli2_cfg size: {len(cfg)}")
    sli2_magic, C, T, seg_len = struct.unpack(SLI2_CFG_FMT, cfg)
    if sli2_magic != r02.MAGIC_INT:
        raise ValueError(f"Invalid sli2_magic in file config: {sli2_magic!r}")
    return {"magic": sli2_magic, "C": C, "T": T, "seg_len": seg_len}


def pack_compact_non_flac_candidate(
    orig_cand_blob: bytes,
    candidate_name: str,
    expected_C: int,
    expected_T: int,
    expected_seg_len: int = r15.SEG_LEN,
) -> Tuple[int, bytes, Dict[str, int]]:
    """
    Convert an original R15 non-FLAC candidate blob (`1B fb_code + 18B SLI2 header + side + res`)
    into its R18 compact form (`outer_selector_byte`, `2B side_len + side + res`), verifying:
      - Exact match of all lifted file-level fields (`SLI2`, `C`, `T`, `seg_len`)
      - Exact correspondence of `fb_code <-> method_id` and `candidate_name <-> ent_id`
      - `side_len` fits in uint16 (`0 <= side_len <= 65535`)
      - Exact length reduction: `len(compact_inner) == len(orig_cand_blob) - 17`
    Returns `(outer_selector, compact_inner_bytes, audit_dict)`.
    """
    if len(orig_cand_blob) < 19:
        raise ValueError(f"Truncated non-FLAC candidate blob: len={len(orig_cand_blob)}")

    fb_code = orig_cand_blob[0]
    if fb_code not in (0xE0, 0xE1, 0xE2):
        raise ValueError(f"Unexpected fallback byte 0x{fb_code:02x}")
    fb_state = fb_code - 0xE0

    magic, method_id, ent_id, C, T, seg_len, side_len = struct.unpack("<4sBBHIHI", orig_cand_blob[1:19])
    if magic != r02.MAGIC_INT:
        raise ValueError(f"Bad SLI2 magic: {magic!r}")
    if C != expected_C or T != expected_T or seg_len != expected_seg_len:
        raise ValueError(
            f"Non-uniform SLI2 header fields: got (C={C}, T={T}, seg_len={seg_len}), "
            f"expected ({expected_C}, {expected_T}, {expected_seg_len})"
        )

    cspec = NON_FLAC_CAND_SPECS[candidate_name]
    fspec = FB_STATE_SPECS[fb_state]
    if ent_id != cspec["ent_id"]:
        raise ValueError(f"ent_id mismatch for {candidate_name}: got {ent_id}, expected {cspec['ent_id']}")
    if method_id != fspec["method_id"]:
        raise ValueError(f"method_id mismatch for fb_code 0x{fb_code:02x}: got {method_id}, expected {fspec['method_id']}")
    if not (0 <= side_len <= 0xFFFF):
        raise ValueError(f"side_len={side_len} overflows 2-byte uint16!")
    if fb_state in (1, 2) and side_len != 0:
        raise ValueError(f"Expected side_len=0 for fallback state {fb_state}, got {side_len}")

    body = orig_cand_blob[19:]
    if len(body) < side_len:
        raise ValueError(f"Body len {len(body)} < side_len {side_len}")

    outer_sel = CAND_FB_TO_SELECTOR[(candidate_name, fb_state)]
    compact_inner = struct.pack("<H", side_len) + body
    assert len(compact_inner) == len(orig_cand_blob) - 17

    return outer_sel, compact_inner, {
        "fb_state": fb_state,
        "fb_code": fb_code,
        "method_id": method_id,
        "ent_id": ent_id,
        "side_len": side_len,
        "res_len": len(body) - side_len,
        "orig_len": len(orig_cand_blob),
        "compact_inner_len": len(compact_inner),
        "delta_bytes": len(compact_inner) - len(orig_cand_blob),
    }


def reconstruct_original_non_flac_blob(stored_subblock_blob: bytes, sli2_cfg: bytes) -> Tuple[int, bytes]:
    """
    Reconstruct the EXACT original R15/R16 non-FLAC blob (`1B r15_outer_mode`, `1B fb + 18B SLI2 + side + res`)
    purely from the stored `.r18c` subblock blob and the file-level `sli2_cfg` bytes.
    """
    if len(stored_subblock_blob) < 3:
        raise ValueError("Truncated compact non-FLAC subblock blob")
    sel = stored_subblock_blob[0]
    spec = OUTER_SELECTOR_TABLE.get(sel)
    if spec is None or spec["is_flac"]:
        raise ValueError(f"Selector 0x{sel:02x} is not a compact non-FLAC entry")

    cfg = parse_sli2_file_config(sli2_cfg)
    side_len = struct.unpack("<H", stored_subblock_blob[1:3])[0]
    body = stored_subblock_blob[3:]
    if len(body) < side_len:
        raise ValueError(f"Truncated compact non-FLAC body: {len(body)} < side_len {side_len}")

    orig_header = struct.pack(
        "<4sBBHIHI",
        cfg["magic"],
        spec["method_id"],
        spec["ent_id"],
        cfg["C"],
        cfg["T"],
        cfg["seg_len"],
        side_len,
    )
    orig_cand_blob = bytes([spec["fb_code"]]) + orig_header + body
    return spec["r15_mode"], orig_cand_blob


def decode_r18_subblock(
    stored_blob: bytes,
    flac_mode: int,
    common_flac_hdr: bytes,
    sli2_cfg: bytes,
) -> np.ndarray:
    """
    Independently decode one subblock from an R18SYM01 file strictly using:
      - `stored_blob` (hit subblock payload read from disk),
      - `flac_mode`, `common_flac_hdr`, `sli2_cfg` (read from the same file's header/config).
    Returns C-contiguous (C, T) int16 array.
    """
    if len(stored_blob) < 2:
        raise ValueError("Truncated R18 subblock blob")
    sel = stored_blob[0]
    spec = OUTER_SELECTOR_TABLE.get(sel)
    if spec is None:
        raise ValueError(f"Unknown R18 outer selector: 0x{sel:02x}")

    if spec["is_flac"]:
        flac_payload = stored_blob[1:]
        if flac_mode == FLAC_MODE_INDEP_86B:
            return r15.decode_flac_l8_block(flac_payload)
        elif flac_mode == FLAC_MODE_SHARED_42B:
            y_tc, _sr_out = sf.read(io.BytesIO(common_flac_hdr + flac_payload), dtype="int16", always_2d=True)
            return np.ascontiguousarray(y_tc.T, dtype=np.int16)
        else:
            raise ValueError(f"Unknown flac_mode: {flac_mode}")

    # Compact non-FLAC subblock: decode directly from file-level sli2_cfg + 1B selector + 2B side_len
    if len(stored_blob) < 3:
        raise ValueError("Truncated compact non-FLAC subblock")
    cfg = parse_sli2_file_config(sli2_cfg)
    C = cfg["C"]
    T = cfg["T"]
    seg_len = cfg["seg_len"]
    side_len = struct.unpack("<H", stored_blob[1:3])[0]
    side_bytes = stored_blob[3 : 3 + side_len]
    res_bytes = stored_blob[3 + side_len :]

    ent_id = spec["ent_id"]
    method_id = spec["method_id"]

    if ent_id == rc.ENT_RICE_256:
        d = rc.decode_int_residuals_rice(res_bytes, C, T)
    elif ent_id == r02.ENT_BITLEN_HUFF:
        d = r02.decode_int_residuals(res_bytes, C, T, ent_id)
    else:
        raise ValueError(f"Unsupported ent_id: {ent_id}")

    if method_id == r02.INT_M_DELTA1:
        return np.ascontiguousarray(r02._decode_delta1_i16(d), dtype=np.int16)
    elif method_id == r02.INT_M_DELTA2:
        return np.ascontiguousarray(r02._decode_delta2_i16(d), dtype=np.int16)
    elif method_id == r02.INT_M_SHARED_VAR:
        K = (T + seg_len - 1) // seg_len
        sh = r02.decode_paths_u16_smart(side_bytes, 1, K, joint=False)
        lag_table = np.broadcast_to(sh, (C, K)).copy()
        return np.ascontiguousarray(r02._invert_int_lag_predictor(d, lag_table, seg_len), dtype=np.int16)
    else:
        raise ValueError(f"Unsupported method_id: {method_id}")


def write_r18_container_file(
    path: Path,
    strategy_name: str,
    flac_mode: int,
    channels: int,
    sample_rate: int,
    parent_T: int,
    sub_T: int,
    n_parent_blocks: int,
    common_flac_hdr: bytes,
    sli2_cfg: bytes,
    blobs: List[bytes],
    sli2_mode: int = SLI2_MODE_COMPACT_2B,
) -> Dict[str, int]:
    """Write a real independently-addressable R18SYM01 file and verify structure & disk length."""
    assert strategy_name in STRATEGY_NAME_TO_ID
    assert flac_mode in (FLAC_MODE_INDEP_86B, FLAC_MODE_SHARED_42B)
    assert sli2_mode == SLI2_MODE_COMPACT_2B
    assert parent_T % sub_T == 0
    if flac_mode == FLAC_MODE_INDEP_86B:
        assert len(common_flac_hdr) == 0
    else:
        assert len(common_flac_hdr) == 42 and common_flac_hdr[:4] == b"fLaC"
    assert len(sli2_cfg) == SLI2_CFG_SIZE

    subs_per_parent = parent_T // sub_T
    n_subblocks = n_parent_blocks * subs_per_parent
    assert len(blobs) == n_subblocks, f"Expected {n_subblocks} blobs, got {len(blobs)}"

    common_flac_hdr_offset = HEADER_SIZE
    common_flac_hdr_bytes = len(common_flac_hdr)
    sli2_cfg_offset = common_flac_hdr_offset + common_flac_hdr_bytes
    sli2_cfg_bytes = len(sli2_cfg)
    dir_offset = sli2_cfg_offset + sli2_cfg_bytes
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
        flac_mode,
        sli2_mode,
        channels,
        sample_rate,
        parent_T,
        sub_T,
        n_parent_blocks,
        n_subblocks,
        common_flac_hdr_bytes,
        sli2_cfg_bytes,
        common_flac_hdr_offset,
        sli2_cfg_offset,
        dir_offset,
        payload_offset,
        total_file_bytes,
    )
    assert len(header) == HEADER_SIZE

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        if common_flac_hdr_bytes > 0:
            f.write(common_flac_hdr)
        f.write(sli2_cfg)
        f.write(offsets.tobytes())
        for b in blobs:
            f.write(b)

    # Read-back structural verification from disk
    meta, disk_flac_hdr, disk_sli2_cfg, disk_offsets = read_r18_container_header_and_dir(path)
    actual_size = os.path.getsize(path)
    assert actual_size == total_file_bytes, f"Disk size {actual_size} != header {total_file_bytes}"
    assert meta["total_file_bytes"] == actual_size
    assert disk_flac_hdr == common_flac_hdr
    assert disk_sli2_cfg == sli2_cfg
    assert int(disk_offsets[0]) == payload_offset
    assert int(disk_offsets[-1]) == actual_size
    assert np.all(disk_offsets[1:] > disk_offsets[:-1]), "Offsets not strictly increasing"
    assert int(disk_offsets[-1] - disk_offsets[0]) == payload_bytes

    return {
        "header_bytes": HEADER_SIZE,
        "common_flac_hdr_bytes": common_flac_hdr_bytes,
        "sli2_cfg_bytes": sli2_cfg_bytes,
        "dir_bytes": dir_bytes,
        "meta_overhead_bytes": HEADER_SIZE + common_flac_hdr_bytes + sli2_cfg_bytes + dir_bytes,
        "payload_bytes": payload_bytes,
        "total_file_bytes": total_file_bytes,
        "n_subblocks": n_subblocks,
    }


def read_r18_container_header_and_dir(path: Path) -> Tuple[Dict, bytes, bytes, np.ndarray]:
    """Read and validate the 96B header, file-level configs, and uint64 byte offset table from disk."""
    actual_size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw_hdr = f.read(HEADER_SIZE)
        if len(raw_hdr) != HEADER_SIZE:
            raise ValueError(f"Truncated header in {path}")
        (
            magic,
            version,
            strategy_id,
            flac_mode,
            sli2_mode,
            channels,
            sample_rate,
            parent_T,
            sub_T,
            n_parent_blocks,
            n_subblocks,
            common_flac_hdr_bytes,
            sli2_cfg_bytes,
            common_flac_hdr_offset,
            sli2_cfg_offset,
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
        if flac_mode not in (FLAC_MODE_INDEP_86B, FLAC_MODE_SHARED_42B):
            raise ValueError(f"Unknown flac_mode {flac_mode} in {path}")
        if sli2_mode != SLI2_MODE_COMPACT_2B:
            raise ValueError(f"Unknown sli2_mode {sli2_mode} in {path}")
        if parent_T % sub_T != 0 or n_subblocks != n_parent_blocks * (parent_T // sub_T):
            raise ValueError(f"Inconsistent block geometry in {path}")
        if flac_mode == FLAC_MODE_INDEP_86B and common_flac_hdr_bytes != 0:
            raise ValueError(f"Expected 0B common FLAC hdr for flac_mode=0 in {path}")
        if flac_mode == FLAC_MODE_SHARED_42B and common_flac_hdr_bytes != 42:
            raise ValueError(f"Expected 42B common FLAC hdr for flac_mode=1 in {path}")
        if sli2_cfg_bytes != SLI2_CFG_SIZE:
            raise ValueError(f"Expected {SLI2_CFG_SIZE}B sli2_cfg in {path}")

        expected_sli2_cfg_offset = HEADER_SIZE + common_flac_hdr_bytes
        expected_dir_offset = expected_sli2_cfg_offset + sli2_cfg_bytes
        expected_payload_offset = expected_dir_offset + 8 * (n_subblocks + 1)
        if (
            common_flac_hdr_offset != HEADER_SIZE
            or sli2_cfg_offset != expected_sli2_cfg_offset
            or dir_offset != expected_dir_offset
            or payload_offset != expected_payload_offset
        ):
            raise ValueError(f"Inconsistent offsets in {path}")
        if total_file_bytes != actual_size:
            raise ValueError(f"File length mismatch in {path}: header={total_file_bytes}, os={actual_size}")

        f.seek(common_flac_hdr_offset)
        common_flac_hdr = f.read(common_flac_hdr_bytes) if common_flac_hdr_bytes > 0 else b""
        if len(common_flac_hdr) != common_flac_hdr_bytes:
            raise ValueError(f"Truncated common_flac_hdr in {path}")
        if common_flac_hdr_bytes > 0 and common_flac_hdr[:4] != b"fLaC":
            raise ValueError(f"Invalid common_flac_hdr in {path}")

        f.seek(sli2_cfg_offset)
        sli2_cfg = f.read(sli2_cfg_bytes)
        cfg_parsed = parse_sli2_file_config(sli2_cfg)
        if cfg_parsed["C"] != channels or cfg_parsed["T"] != sub_T:
            raise ValueError(f"sli2_cfg geometry mismatch in {path}")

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
        "flac_mode": flac_mode,
        "sli2_mode": sli2_mode,
        "cell_id": "F0_S1" if flac_mode == FLAC_MODE_INDEP_86B else "F1_S1",
        "channels": channels,
        "sample_rate": sample_rate,
        "parent_T": parent_T,
        "sub_T": sub_T,
        "subs_per_parent": parent_T // sub_T,
        "n_parent_blocks": n_parent_blocks,
        "n_subblocks": n_subblocks,
        "header_bytes": HEADER_SIZE,
        "common_flac_hdr_offset": common_flac_hdr_offset,
        "common_flac_hdr_bytes": common_flac_hdr_bytes,
        "sli2_cfg_offset": sli2_cfg_offset,
        "sli2_cfg_bytes": sli2_cfg_bytes,
        "file_config_bytes": HEADER_SIZE + common_flac_hdr_bytes + sli2_cfg_bytes,
        "dir_offset": dir_offset,
        "dir_bytes": 8 * (n_subblocks + 1),
        "meta_overhead_bytes": payload_offset,
        "payload_offset": payload_offset,
        "payload_bytes": actual_size - payload_offset,
        "total_file_bytes": actual_size,
    }
    return meta, common_flac_hdr, sli2_cfg, offsets

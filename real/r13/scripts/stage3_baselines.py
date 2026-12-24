"""
R13 Stage 3: Baseline Comparisons on the exact same UCI 235 4096-sample blocks.
Compares (ALL full-billed self-describing streams with 100% bit-exact decode assertions):
  1. Uncompressed raw int16 (24,576 B/block)
  2. Raw + bitlen_huff (R02 INT_M_RAW) & Raw + zstd(3)
  3. Simple D1 + bitlen_huff (R02 INT_M_DELTA1) & D1 + zstd(3)
  4. Simple D2 + bitlen_huff (R02 INT_M_DELTA2)
  5. Block-level min(D1, D2) + 1B selector (bitlen_huff)
  6. Per-column Run-Length Encoding (RLE):
      - col_rle_varint : pure per-column RLE (ZigZag-ULEB128 value + ULEB128(run_len-1), 10B self-describing header)
      - col_rle_huff   : per-column RLE + bitlen_huff on run values and run lengths (16B self-describing header)
  7. Real lossless FLAC via soundfile (libsndfile / libFLAC, PCM_16, nominal 1 Hz metadata, zero resampling):
      - Per-4096-block 3ch FLAC (level 5 default & level 8 max)
      - Per-4096-block per-column 1ch mono FLAC (level 5 & level 8)
      - Per-continuous-segment 3ch FLAC & per-column 1ch FLAC (amortized container header, no cross-gap stitching)
"""

import csv
import io
import json
import os
import struct
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np
from numba import njit
import soundfile as sf

R13_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R13_DIR.parent
DATA_DIR = R13_DIR / "data"
RESULTS_DIR = R13_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "scripts"))
import task3_eval_mitbih as r02
from slc_codecs import _pack_bitlen_payload_u32, _unpack_bitlen_payload_u32, huff_encode_u8, huff_decode_u8


# ---------------------------------------------------------------------------
# 1. Per-Column Run-Length Encoding (Bit-Exact, Self-Describing)
# ---------------------------------------------------------------------------

@njit
def _rle_extract_col(row):
    """Extract runs (vals int16, lens_m1 uint16) for a 1D int16 array of length T <= 65536."""
    T = len(row)
    vals = np.empty(T, dtype=np.int16)
    lens_m1 = np.empty(T, dtype=np.uint16)
    n_runs = 0
    cur = row[0]
    cnt = 1
    for t in range(1, T):
        v = row[t]
        if v == cur:
            cnt += 1
        else:
            vals[n_runs] = cur
            lens_m1[n_runs] = np.uint16(cnt - 1)
            n_runs += 1
            cur = v
            cnt = 1
    vals[n_runs] = cur
    lens_m1[n_runs] = np.uint16(cnt - 1)
    n_runs += 1
    return vals[:n_runs], lens_m1[:n_runs]


@njit
def _rle_reconstruct_col(vals, lens_m1, T):
    out = np.empty(T, dtype=np.int16)
    pos = 0
    for i in range(len(vals)):
        v = vals[i]
        cnt = int(lens_m1[i]) + 1
        for _ in range(cnt):
            out[pos] = v
            pos += 1
    assert pos == T
    return out


@njit
def _encode_col_rle_varint_numba(x):
    """Encode (C, T) int16 into packed byte buffer of per-column ZigZag(val) + ULEB128(run_len-1)."""
    C, T = x.shape
    # Max worst-case 6 bytes per sample
    buf = np.empty(C * T * 6, dtype=np.uint8)
    pos = 0
    run_counts = np.empty(C, dtype=np.uint16)
    for c in range(C):
        vals, lens_m1 = _rle_extract_col(x[c])
        nr = len(vals)
        run_counts[c] = np.uint16(nr)
        for i in range(nr):
            s = np.int32(vals[i])
            u = np.uint32((s << 1) ^ (s >> 31))
            while u >= np.uint32(0x80):
                buf[pos] = np.uint8((u & np.uint32(0x7F)) | np.uint32(0x80))
                pos += 1
                u >>= np.uint32(7)
            buf[pos] = np.uint8(u)
            pos += 1

            r = np.uint32(lens_m1[i])
            while r >= np.uint32(0x80):
                buf[pos] = np.uint8((r & np.uint32(0x7F)) | np.uint32(0x80))
                pos += 1
                r >>= np.uint32(7)
            buf[pos] = np.uint8(r)
            pos += 1
    return buf[:pos], run_counts


@njit
def _decode_col_rle_varint_numba(buf, C, T):
    out = np.empty((C, T), dtype=np.int16)
    pos = 0
    n = len(buf)
    for c in range(C):
        t = 0
        while t < T:
            u = np.uint32(0)
            shift = np.uint32(0)
            while True:
                b = np.uint32(buf[pos])
                pos += 1
                u |= (b & np.uint32(0x7F)) << shift
                if (b & np.uint32(0x80)) == 0:
                    break
                shift += np.uint32(7)
            v = np.int16(np.int32((u >> np.uint32(1)) ^ np.uint32(-np.int32(u & np.uint32(1)))))

            r = np.uint32(0)
            shift = np.uint32(0)
            while True:
                b = np.uint32(buf[pos])
                pos += 1
                r |= (b & np.uint32(0x7F)) << shift
                if (b & np.uint32(0x80)) == 0:
                    break
                shift += np.uint32(7)
            cnt = int(r) + 1
            for _ in range(cnt):
                out[c, t] = v
                t += 1
    assert pos == n
    return out


def encode_col_rle_varint(x: np.ndarray) -> tuple[bytes, np.ndarray]:
    C, T = x.shape
    payload, run_counts = _encode_col_rle_varint_numba(x)
    # 10-byte header: magic(4) + C(2) + T(4)
    hdr = struct.pack("<4sHI", b"RLE1", C, T)
    return hdr + payload.tobytes(), run_counts


def decode_col_rle_varint(blob: bytes) -> np.ndarray:
    magic, C, T = struct.unpack("<4sHI", blob[:10])
    assert magic == b"RLE1"
    buf = np.frombuffer(blob, dtype=np.uint8, offset=10)
    return _decode_col_rle_varint_numba(buf, C, T)


def _encode_u32_bitlen_huff(u_arr: np.ndarray) -> bytes:
    u_c = np.ascontiguousarray(u_arr, dtype=np.uint32)
    blens, payload = _pack_bitlen_payload_u32(u_c)
    huff_bl = huff_encode_u8(blens)
    return struct.pack("<I", len(huff_bl)) + huff_bl + payload.tobytes()


def _decode_u32_bitlen_huff(buf: bytes, n_items: int) -> np.ndarray:
    hlen = struct.unpack("<I", buf[:4])[0]
    blens = huff_decode_u8(buf[4 : 4 + hlen], n_items)
    payload = np.frombuffer(buf, dtype=np.uint8, offset=4 + hlen)
    return _unpack_bitlen_payload_u32(blens, payload)


def encode_col_rle_huff(x: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Per-column RLE + R02 bitlen_huff entropy coding on run values and (run_len - 1)."""
    C, T = x.shape
    all_vals = []
    all_lens = []
    run_counts = np.empty(C, dtype=np.uint16)
    for c in range(C):
        vals, lens_m1 = _rle_extract_col(x[c])
        run_counts[c] = np.uint16(len(vals))
        all_vals.append(vals)
        all_lens.append(lens_m1)
    v_cat = np.concatenate(all_vals).astype(np.int32)
    v_zz = ((v_cat << 1) ^ (v_cat >> 31)).astype(np.uint32)
    l_cat = np.concatenate(all_lens).astype(np.uint32)

    b_vals = _encode_u32_bitlen_huff(v_zz)
    b_lens = _encode_u32_bitlen_huff(l_cat)
    # Self-describing header: magic(4) + C(2) + T(4) + run_counts(2*C) + len(b_vals)(4)
    hdr = struct.pack("<4sHI", b"RLE2", C, T) + run_counts.tobytes() + struct.pack("<I", len(b_vals))
    return hdr + b_vals + b_lens, run_counts


def decode_col_rle_huff(blob: bytes) -> np.ndarray:
    magic, C, T = struct.unpack("<4sHI", blob[:10])
    assert magic == b"RLE2"
    pos = 10
    run_counts = np.frombuffer(blob, dtype=np.uint16, offset=pos, count=C)
    pos += 2 * C
    n_tot = int(np.sum(run_counts))
    v_len = struct.unpack("<I", blob[pos : pos + 4])[0]
    pos += 4
    v_zz = _decode_u32_bitlen_huff(blob[pos : pos + v_len], n_tot)
    pos += v_len
    l_u32 = _decode_u32_bitlen_huff(blob[pos:], n_tot)
    v_i16 = ((v_zz >> np.uint32(1)).astype(np.int32) ^ -(v_zz & np.uint32(1)).astype(np.int32)).astype(np.int16)
    l_u16 = l_u32.astype(np.uint16)
    out = np.empty((C, T), dtype=np.int16)
    off = 0
    for c in range(C):
        nr = int(run_counts[c])
        out[c] = _rle_reconstruct_col(v_i16[off : off + nr], l_u16[off : off + nr], T)
        off += nr
    return out


# ---------------------------------------------------------------------------
# 2. Real FLAC Helpers (soundfile / libsndfile / libFLAC)
# ---------------------------------------------------------------------------

def parse_flac_header_bytes(raw: bytes) -> int:
    assert raw[:4] == b"fLaC"
    pos = 4
    while True:
        hdr = raw[pos]
        is_last = (hdr >> 7) & 1
        blen = int.from_bytes(raw[pos + 1 : pos + 4], "big")
        pos += 4 + blen
        if is_last:
            break
    return pos


def flac_encode(x_tc: np.ndarray, comp_level) -> bytes:
    buf = io.BytesIO()
    if comp_level is None:
        sf.write(buf, x_tc, 1, format="FLAC", subtype="PCM_16")
    else:
        sf.write(buf, x_tc, 1, format="FLAC", subtype="PCM_16", compression_level=comp_level)
    return buf.getvalue()


def flac_decode(raw: bytes) -> np.ndarray:
    y, sr = sf.read(io.BytesIO(raw), dtype="int16", always_2d=True)
    assert sr == 1
    return y


def main():
    t0 = time.perf_counter()
    print("=== R13 Stage 3: Baseline Comparisons (D1, D2, Raw, RLE, FLAC) ===", flush=True)

    npz = np.load(DATA_DIR / "blocks_int16.npz")
    blocks = npz["blocks"]
    n_blocks, C, T = blocks.shape
    assert C == 3 and T == 4096 and blocks.dtype == np.int16

    with open(DATA_DIR / "blocks_index.csv", "r", encoding="utf-8") as f:
        meta_rows = list(csv.DictReader(f))
    assert len(meta_rows) == n_blocks

    # Warmup JIT
    x0 = np.ascontiguousarray(blocks[0], dtype=np.int16)
    for mid in (r02.INT_M_RAW, r02.INT_M_DELTA1, r02.INT_M_DELTA2):
        b, _ = r02.encode_int_block(x0, mid, r02.ENT_BITLEN_HUFF)
        assert r02.verify_int_exact(x0, r02.decode_int_block(b))
    b_r1, _ = encode_col_rle_varint(x0)
    assert r02.verify_int_exact(x0, decode_col_rle_varint(b_r1))
    b_r2, _ = encode_col_rle_huff(x0)
    assert r02.verify_int_exact(x0, decode_col_rle_huff(b_r2))
    b_fl = flac_encode(np.ascontiguousarray(x0.T), None)
    assert r02.verify_int_exact(x0, flac_decode(b_fl).T)
    print(f"[INFO] Warmup & bit-exact sanity passed ({time.perf_counter()-t0:.2f}s).", flush=True)

    per_block_rows = []
    seg_blocks = {}
    assertions_passed = 0

    for bi in range(n_blocks):
        x = np.ascontiguousarray(blocks[bi], dtype=np.int16)
        x_tc = np.ascontiguousarray(x.T, dtype=np.int16)
        m = meta_rows[bi]
        seg_id = int(m["segment_id"])
        seg_blocks.setdefault(seg_id, []).append(x_tc)

        row = {
            "block_idx": bi,
            "segment_id": seg_id,
            "season": m["season"],
            "year": int(m["year"]),
            "start_time": m["start_time"],
            "raw_uncompressed_bytes": int(x.nbytes),
        }

        # R02 simple predictors
        for label, mid, eid in [
            ("raw_bitlen_huff", r02.INT_M_RAW, r02.ENT_BITLEN_HUFF),
            ("raw_zstd3", r02.INT_M_RAW, r02.ENT_ZSTD),
            ("d1_bitlen_huff", r02.INT_M_DELTA1, r02.ENT_BITLEN_HUFF),
            ("d1_zstd3", r02.INT_M_DELTA1, r02.ENT_ZSTD),
            ("d2_bitlen_huff", r02.INT_M_DELTA2, r02.ENT_BITLEN_HUFF),
        ]:
            te0 = time.perf_counter_ns()
            b, _ = r02.encode_int_block(x, mid, eid)
            te1 = time.perf_counter_ns()
            td0 = time.perf_counter_ns()
            y = r02.decode_int_block(b)
            td1 = time.perf_counter_ns()
            assert r02.verify_int_exact(x, y), f"Mismatch {label} blk={bi}"
            assertions_passed += 1
            row[f"{label}_bytes"] = len(b)
            row[f"{label}_enc_ms"] = round((te1 - te0) / 1e6, 4)
            row[f"{label}_dec_ms"] = round((td1 - td0) / 1e6, 4)

        row["d1_d2_best_fb_bytes"] = 1 + min(row["d1_bitlen_huff_bytes"], row["d2_bitlen_huff_bytes"])

        # Per-column RLE (varint & huff)
        te0 = time.perf_counter_ns()
        b_r1, rc1 = encode_col_rle_varint(x)
        te1 = time.perf_counter_ns()
        td0 = time.perf_counter_ns()
        y_r1 = decode_col_rle_varint(b_r1)
        td1 = time.perf_counter_ns()
        assert r02.verify_int_exact(x, y_r1), f"Mismatch col_rle_varint blk={bi}"
        assertions_passed += 1
        row["col_rle_varint_bytes"] = len(b_r1)
        row["col_rle_varint_enc_ms"] = round((te1 - te0) / 1e6, 4)
        row["col_rle_varint_dec_ms"] = round((td1 - td0) / 1e6, 4)
        row["n_runs_total"] = int(np.sum(rc1))
        row["n_runs_sm1"] = int(rc1[0])
        row["n_runs_sm2"] = int(rc1[1])
        row["n_runs_sm3"] = int(rc1[2])

        te0 = time.perf_counter_ns()
        b_r2, _ = encode_col_rle_huff(x)
        te1 = time.perf_counter_ns()
        td0 = time.perf_counter_ns()
        y_r2 = decode_col_rle_huff(b_r2)
        td1 = time.perf_counter_ns()
        assert r02.verify_int_exact(x, y_r2), f"Mismatch col_rle_huff blk={bi}"
        assertions_passed += 1
        row["col_rle_huff_bytes"] = len(b_r2)
        row["col_rle_huff_enc_ms"] = round((te1 - te0) / 1e6, 4)
        row["col_rle_huff_dec_ms"] = round((td1 - td0) / 1e6, 4)

        # Real FLAC per-4096-block (3ch & per-column 1ch, lvl5 & lvl8)
        for lvl_name, clvl in [("lvl5", None), ("lvl8", 1.0)]:
            te0 = time.perf_counter_ns()
            b_f3 = flac_encode(x_tc, clvl)
            te1 = time.perf_counter_ns()
            td0 = time.perf_counter_ns()
            y_f3 = flac_decode(b_f3)
            td1 = time.perf_counter_ns()
            assert y_f3.shape == x_tc.shape and y_f3.dtype == x_tc.dtype and y_f3.tobytes() == x_tc.tobytes()
            assertions_passed += 1
            hdr3 = parse_flac_header_bytes(b_f3)
            row[f"flac_blk_3ch_{lvl_name}_bytes"] = len(b_f3)
            row[f"flac_blk_3ch_{lvl_name}_hdr_bytes"] = hdr3
            row[f"flac_blk_3ch_{lvl_name}_enc_ms"] = round((te1 - te0) / 1e6, 4)
            row[f"flac_blk_3ch_{lvl_name}_dec_ms"] = round((td1 - td0) / 1e6, 4)

            tot_m = 0
            hdr_m = 0
            em_ns = 0
            dm_ns = 0
            for c in range(C):
                col_tc = np.ascontiguousarray(x_tc[:, c : c + 1], dtype=np.int16)
                tce0 = time.perf_counter_ns()
                b_fm = flac_encode(col_tc, clvl)
                tce1 = time.perf_counter_ns()
                tcd0 = time.perf_counter_ns()
                y_fm = flac_decode(b_fm)
                tcd1 = time.perf_counter_ns()
                assert y_fm.shape == col_tc.shape and y_fm.dtype == col_tc.dtype and y_fm.tobytes() == col_tc.tobytes()
                assertions_passed += 1
                tot_m += len(b_fm)
                hdr_m += parse_flac_header_bytes(b_fm)
                em_ns += (tce1 - tce0)
                dm_ns += (tcd1 - tcd0)
            row[f"flac_blk_mono_{lvl_name}_bytes"] = tot_m
            row[f"flac_blk_mono_{lvl_name}_hdr_bytes"] = hdr_m
            row[f"flac_blk_mono_{lvl_name}_enc_ms"] = round(em_ns / 1e6, 4)
            row[f"flac_blk_mono_{lvl_name}_dec_ms"] = round(dm_ns / 1e6, 4)

        per_block_rows.append(row)

    # Continuous-segment FLAC (amortizes container header without stitching across missing gaps!)
    seg_flac_rows = []
    for seg_id in sorted(seg_blocks.keys()):
        arr_tc = np.ascontiguousarray(np.vstack(seg_blocks[seg_id]), dtype=np.int16)
        srow = {"segment_id": seg_id, "n_blocks": len(seg_blocks[seg_id]), "n_samples": int(arr_tc.shape[0])}
        for lvl_name, clvl in [("lvl5", None), ("lvl8", 1.0)]:
            te0 = time.perf_counter_ns()
            b3 = flac_encode(arr_tc, clvl)
            te1 = time.perf_counter_ns()
            td0 = time.perf_counter_ns()
            y3 = flac_decode(b3)
            td1 = time.perf_counter_ns()
            assert y3.shape == arr_tc.shape and y3.tobytes() == arr_tc.tobytes()
            assertions_passed += 1
            srow[f"flac_seg_3ch_{lvl_name}_bytes"] = len(b3)
            srow[f"flac_seg_3ch_{lvl_name}_hdr_bytes"] = parse_flac_header_bytes(b3)
            srow[f"flac_seg_3ch_{lvl_name}_enc_ms"] = round((te1 - te0) / 1e6, 4)
            srow[f"flac_seg_3ch_{lvl_name}_dec_ms"] = round((td1 - td0) / 1e6, 4)

            tot_m = 0
            hdr_m = 0
            em_ns = 0
            dm_ns = 0
            for c in range(C):
                col_tc = np.ascontiguousarray(arr_tc[:, c : c + 1], dtype=np.int16)
                tce0 = time.perf_counter_ns()
                bm = flac_encode(col_tc, clvl)
                tce1 = time.perf_counter_ns()
                tcd0 = time.perf_counter_ns()
                ym = flac_decode(bm)
                tcd1 = time.perf_counter_ns()
                assert ym.shape == col_tc.shape and ym.tobytes() == col_tc.tobytes()
                assertions_passed += 1
                tot_m += len(bm)
                hdr_m += parse_flac_header_bytes(bm)
                em_ns += (tce1 - tce0)
                dm_ns += (tcd1 - tcd0)
            srow[f"flac_seg_mono_{lvl_name}_bytes"] = tot_m
            srow[f"flac_seg_mono_{lvl_name}_hdr_bytes"] = hdr_m
            srow[f"flac_seg_mono_{lvl_name}_enc_ms"] = round(em_ns / 1e6, 4)
            srow[f"flac_seg_mono_{lvl_name}_dec_ms"] = round(dm_ns / 1e6, 4)
        seg_flac_rows.append(srow)

    # Save CSVs
    blk_csv = RESULTS_DIR / "baselines_per_block.csv"
    with open(blk_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_block_rows[0].keys()))
        w.writeheader()
        w.writerows(per_block_rows)

    seg_csv = RESULTS_DIR / "baselines_flac_per_segment.csv"
    with open(seg_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(seg_flac_rows[0].keys()))
        w.writeheader()
        w.writerows(seg_flac_rows)

    # Summary JSON
    raw_tot = int(blocks.nbytes)
    n_vals = int(blocks.size)
    methods_block = [
        "raw_uncompressed", "raw_bitlen_huff", "raw_zstd3",
        "d1_bitlen_huff", "d1_zstd3", "d2_bitlen_huff", "d1_d2_best_fb",
        "col_rle_varint", "col_rle_huff",
        "flac_blk_3ch_lvl5", "flac_blk_3ch_lvl8",
        "flac_blk_mono_lvl5", "flac_blk_mono_lvl8",
    ]
    summary = {
        "n_blocks": n_blocks,
        "n_segments_with_blocks": len(seg_flac_rows),
        "raw_bytes_total": raw_tot,
        "n_values_total": n_vals,
        "assertions_passed": assertions_passed,
        "soundfile_version": sf.__version__,
        "libsndfile_version": sf.__libsndfile_version__,
        "flac_nominal_sample_rate_hz": 1,
        "block_baselines": {},
        "segment_flac_baselines": {},
    }
    for mname in methods_block:
        tot_b = sum(r[f"{mname}_bytes"] for r in per_block_rows)
        entry = {
            "total_bytes": int(tot_b),
            "bits_per_val": round(8.0 * tot_b / n_vals, 4),
            "compression_ratio": round(raw_tot / tot_b, 4),
        }
        if f"{mname}_enc_ms" in per_block_rows[0]:
            entry["total_enc_s"] = round(sum(r[f"{mname}_enc_ms"] for r in per_block_rows) / 1000.0, 4)
            entry["total_dec_s"] = round(sum(r[f"{mname}_dec_ms"] for r in per_block_rows) / 1000.0, 4)
        if f"{mname}_hdr_bytes" in per_block_rows[0]:
            entry["total_hdr_bytes"] = int(sum(r[f"{mname}_hdr_bytes"] for r in per_block_rows))
        summary["block_baselines"][mname] = entry
        print(f"[BASELINE] {mname:22s}: {tot_b:10,d} B ({entry['bits_per_val']:6.4f} b/val, {entry['compression_ratio']:6.2f}x)", flush=True)

    for sname in ["flac_seg_3ch_lvl5", "flac_seg_3ch_lvl8", "flac_seg_mono_lvl5", "flac_seg_mono_lvl8"]:
        tot_b = sum(r[f"{sname}_bytes"] for r in seg_flac_rows)
        hdr_b = sum(r[f"{sname}_hdr_bytes"] for r in seg_flac_rows)
        enc_s = sum(r[f"{sname}_enc_ms"] for r in seg_flac_rows) / 1000.0
        dec_s = sum(r[f"{sname}_dec_ms"] for r in seg_flac_rows) / 1000.0
        entry = {
            "total_bytes": int(tot_b),
            "total_hdr_bytes": int(hdr_b),
            "bits_per_val": round(8.0 * tot_b / n_vals, 4),
            "compression_ratio": round(raw_tot / tot_b, 4),
            "total_enc_s": round(enc_s, 4),
            "total_dec_s": round(dec_s, 4),
        }
        summary["segment_flac_baselines"][sname] = entry
        print(f"[SEG-FLAC] {sname:22s}: {tot_b:10,d} B ({entry['bits_per_val']:6.4f} b/val, {entry['compression_ratio']:6.2f}x, hdr={hdr_b} B)", flush=True)

    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    (RESULTS_DIR / "baselines_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Stage 3 finished in {summary['elapsed_seconds']}s, {assertions_passed:,} bit-exact assertions passed.", flush=True)


if __name__ == "__main__":
    main()

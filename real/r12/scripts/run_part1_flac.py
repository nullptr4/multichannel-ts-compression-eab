"""
R12 Part 1: Strong Practical Lossless Baseline (Real FLAC)
Evaluates MIT-BIH 200/203/205 (96 blocks, 2ch, 360 Hz) and UCI287 all 15 subjects (462 blocks, 3ch, 52 Hz),
exact same 96+462 int16 blocks as audit/factorial.py (preserving original axis order & native int16 values).

Granularities (ALL include full per-stream FLAC container headers):
  1. per_subject_stream     : 1 multi-channel FLAC stream per subject (C=2 ECG, C=3 Chest)
  2. per_column_stream      : 1 mono FLAC stream per (subject, channel)
  3. per_4096_block_stream  : 1 multi-channel FLAC stream per 4096-sample block (C=2 ECG, C=3 Chest)
  4. per_4096_col_mono      : (supplementary) 1 mono FLAC stream per (4096-sample block, channel)

Encoders:
  - Primary: soundfile (libsndfile + linked libFLAC) at native 360 Hz / 52 Hz, PCM_16,
             default (compression_level=None -> libFLAC level 5) & max (compression_level=1.0 -> level 8),
             with 5 repeated encode/decode timing runs after warmup + 100% bit-exact verification.
  - Cross-check: imageio_ffmpeg (FFmpeg 7.1 native flac encoder, levels 5 & 8) on per_subject & per_column
             streams at native 360 Hz / 52 Hz, verifying container headers, padding, and bit-exact readback.
"""

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import imageio_ffmpeg as iff
import numpy as np
import soundfile as sf

R12_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R12_DIR.parent
ROOT_DIR = REAL_DIR.parent
RESULTS_DIR = R12_DIR / "results"
LOGS_DIR = R12_DIR / "logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
import task3_eval_mitbih as r02


def load_exact_factorial_blocks():
    """Load the exact same 96 ECG + 462 Chest blocks as audit/factorial.py."""
    data = {"ECG": {}, "chest": {}}
    # ECG: MIT-BIH 200, 203, 205 (32 blocks each, C=2, T=4096, int16, 360 Hz)
    for b in r02.load_blocks_from_records([{"record": str(i)} for i in [200, 203, 205]], 4096, 32):
        sid = int(b["subject"])
        x = np.ascontiguousarray(b["x"], dtype=np.int16)
        assert x.shape == (2, 4096) and x.dtype == np.int16
        data["ECG"].setdefault(sid, []).append((int(b["block_idx"]), x))

    # Chest: UCI287 all 15 subjects (462 blocks total, C=3, T=4096, int16, 52 Hz)
    with zipfile.ZipFile(REAL_DIR / "r08" / "data" / "uci_287_raw.zip") as z:
        for sid in range(1, 16):
            p, = [n for n in z.namelist() if Path(n).name == f"{sid}.csv"]
            with z.open(p) as f:
                x = np.loadtxt(f, dtype=np.int16, delimiter=",", usecols=(1, 2, 3)).T
            nb = x.shape[1] // 4096
            for j in range(nb):
                blk = np.ascontiguousarray(x[:, 4096 * j : 4096 * (j + 1)], dtype=np.int16)
                assert blk.shape == (3, 4096) and blk.dtype == np.int16
                data["chest"].setdefault(sid, []).append((j, blk))

    n_ecg = sum(len(v) for v in data["ECG"].values())
    n_chest = sum(len(v) for v in data["chest"].values())
    assert n_ecg == 96, f"Expected 96 ECG blocks, got {n_ecg}"
    assert n_chest == 462, f"Expected 462 chest blocks, got {n_chest}"
    return data


def parse_flac_container(raw: bytes) -> dict:
    """Parse FLAC magic, all metadata blocks, STREAMINFO, VORBIS_COMMENT vendor, and first frame header."""
    assert raw[:4] == b"fLaC", "Invalid FLAC magic"
    pos = 4
    blocks = []
    streaminfo = {}
    vendor_str = None
    padding_bytes = 0
    while True:
        hdr = raw[pos]
        is_last = (hdr >> 7) & 1
        btype = hdr & 0x7F
        blen = int.from_bytes(raw[pos + 1 : pos + 4], "big")
        body = raw[pos + 4 : pos + 4 + blen]
        blocks.append({"type": btype, "payload_bytes": blen, "block_total_bytes": 4 + blen})
        if btype == 0:
            min_bs = int.from_bytes(body[0:2], "big")
            max_bs = int.from_bytes(body[2:4], "big")
            min_fs = int.from_bytes(body[4:7], "big")
            max_fs = int.from_bytes(body[7:10], "big")
            packed = int.from_bytes(body[10:18], "big")
            sr = (packed >> 44) & 0xFFFFF
            ch = ((packed >> 41) & 0x7) + 1
            bps = ((packed >> 36) & 0x1F) + 1
            nsamp = packed & 0xFFFFFFFFF
            md5_hex = body[18:34].hex()
            streaminfo = {
                "min_blocksize": min_bs,
                "max_blocksize": max_bs,
                "min_framesize": min_fs,
                "max_framesize": max_fs,
                "sample_rate": sr,
                "channels": ch,
                "bits_per_sample": bps,
                "total_samples": nsamp,
                "md5": md5_hex,
            }
        elif btype == 1:
            padding_bytes += 4 + blen
        elif btype == 4 and blen >= 4:
            vlen = int.from_bytes(body[0:4], "little")
            vendor_str = body[4 : 4 + vlen].decode("utf-8", errors="replace")
        pos += 4 + blen
        if is_last:
            break

    # First FLAC frame header inspection (sync code 0xFFF8 / 0xFFF9)
    frame_info = {}
    if pos + 4 <= len(raw):
        sync = (raw[pos] << 8) | raw[pos + 1]
        b2 = raw[pos + 2]
        b3 = raw[pos + 3]
        ch_assign = (b3 >> 4) & 0x0F
        ch_assign_name = {
            0: "1ch_mono",
            1: "2ch_indep",
            2: "3ch_indep",
            8: "left_side_stereo",
            9: "right_side_stereo",
            10: "mid_side_stereo",
        }.get(ch_assign, f"code_{ch_assign}")
        frame_info = {
            "sync_hex": hex(sync),
            "bs_code": (b2 >> 4) & 0x0F,
            "sr_code": b2 & 0x0F,
            "channel_assignment_code": ch_assign,
            "channel_assignment": ch_assign_name,
        }

    return {
        "total_bytes": len(raw),
        "header_bytes": pos,
        "padding_bytes": padding_bytes,
        "frame_bytes": len(raw) - pos,
        "metadata_blocks": blocks,
        "streaminfo": streaminfo,
        "vendor": vendor_str,
        "first_frame": frame_info,
    }


def sf_encode_flac(x_tc: np.ndarray, sr: int, comp_level):
    """Encode (T, C) int16 array to in-memory FLAC bytes via soundfile (libsndfile/libFLAC)."""
    buf = io.BytesIO()
    if comp_level is None:
        sf.write(buf, x_tc, sr, format="FLAC", subtype="PCM_16")
    else:
        sf.write(buf, x_tc, sr, format="FLAC", subtype="PCM_16", compression_level=comp_level)
    return buf.getvalue()


def sf_decode_flac(raw: bytes):
    """Decode FLAC bytes to (T, C) int16 array via soundfile."""
    y, sr_out = sf.read(io.BytesIO(raw), dtype="int16", always_2d=True)
    return y, sr_out


def ffmpeg_encode_flac_file(ffmpeg_exe: str, x_tc: np.ndarray, sr: int, level: int, tmp_path: Path) -> bytes:
    """Encode (T, C) int16 array to a seekable FLAC file via FFmpeg native flac encoder, return bytes."""
    ch = x_tc.shape[1]
    cmd = [
        ffmpeg_exe,
        "-v", "error",
        "-f", "s16le",
        "-ar", str(sr),
        "-ac", str(ch),
        "-i", "pipe:0",
        "-c:a", "flac",
        "-compression_level", str(level),
        "-y",
        str(tmp_path),
    ]
    p = subprocess.run(cmd, input=np.ascontiguousarray(x_tc, dtype="<i2").tobytes(), capture_output=True)
    assert p.returncode == 0, f"ffmpeg failed: {p.stderr.decode(errors='replace')}"
    return tmp_path.read_bytes()


def main():
    t0 = time.perf_counter()
    print("=== R12 Part 1: Real Lossless FLAC Baseline ===", flush=True)
    print(f"Python: {sys.version.split()[0]} | NumPy: {np.__version__} | soundfile: {sf.__version__} | libsndfile: {sf.__libsndfile_version__}", flush=True)
    ffmpeg_exe = iff.get_ffmpeg_exe()
    ff_ver = subprocess.run([ffmpeg_exe, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    print(f"FFmpeg: {ff_ver}", flush=True)

    data = load_exact_factorial_blocks()

    # Compute exact dataset input hashes
    input_hashes = {}
    for ds in ["ECG", "chest"]:
        h = hashlib.sha256()
        n_blk = 0
        n_vals = 0
        for sid in sorted(data[ds].keys()):
            for bidx, x in data[ds][sid]:
                h.update(x.tobytes())
                n_blk += 1
                n_vals += x.size
        input_hashes[ds] = {"n_blocks": n_blk, "n_vals": n_vals, "raw_bytes": n_vals * 2, "sha256": h.hexdigest()}
        print(f"Loaded {ds}: {n_blk} blocks, {n_vals:,} int16 vals ({n_vals*2:,} B), sha256={h.hexdigest()[:16]}...", flush=True)

    DS_META = {
        "ECG": {"sr": 360, "C": 2, "cols": ["MLII", "V1"]},
        "chest": {"sr": 52, "C": 3, "cols": ["x", "y", "z"]},
    }
    SF_LEVELS = [
        ("sf_default_L5", None),
        ("sf_max_L8", 1.0),
    ]

    # Build stream collections for all 4 granularities
    # Each item: (meta_dict, x_tc)
    streams_by_ds_gran = {}
    for ds in ["ECG", "chest"]:
        sr = DS_META[ds]["sr"]
        C = DS_META[ds]["C"]
        cols = DS_META[ds]["cols"]
        subj_list = []
        col_list = []
        blk_list = []
        blk_col_list = []
        for sid in sorted(data[ds].keys()):
            blks = data[ds][sid]
            # Concatenate exact blocks along time axis: shape (C, N_b * 4096) -> transpose to (T, C)
            cat_ct = np.concatenate([x for _, x in blks], axis=1)
            cat_tc = np.ascontiguousarray(cat_ct.T, dtype=np.int16)
            assert cat_tc.shape == (len(blks) * 4096, C)
            subj_list.append(({"dataset": ds, "subject": sid, "n_blocks": len(blks), "T": cat_tc.shape[0], "C": C, "sr": sr}, cat_tc))
            for ci in range(C):
                c_tc = np.ascontiguousarray(cat_tc[:, ci : ci + 1], dtype=np.int16)
                col_list.append(({"dataset": ds, "subject": sid, "col_idx": ci, "col_name": cols[ci], "n_blocks": len(blks), "T": c_tc.shape[0], "C": 1, "sr": sr}, c_tc))
            for bidx, x in blks:
                x_tc = np.ascontiguousarray(x.T, dtype=np.int16)
                blk_list.append(({"dataset": ds, "subject": sid, "block": bidx, "T": 4096, "C": C, "sr": sr}, x_tc))
                for ci in range(C):
                    bc_tc = np.ascontiguousarray(x_tc[:, ci : ci + 1], dtype=np.int16)
                    blk_col_list.append(({"dataset": ds, "subject": sid, "block": bidx, "col_idx": ci, "col_name": cols[ci], "T": 4096, "C": 1, "sr": sr}, bc_tc))
        streams_by_ds_gran[ds] = {
            "per_subject_stream": subj_list,
            "per_column_stream": col_list,
            "per_4096_block_stream": blk_list,
            "per_4096_col_mono": blk_col_list,
        }

    # --- 1. Primary Soundfile FLAC Evaluation + Bit-Exact Verification + Repeated Timing ---
    per_subj_rows = []
    per_col_rows = []
    per_blk_rows = []
    per_blk_col_rows = []
    summary = {"encoder_env": {"python": sys.version, "numpy": np.__version__, "soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__, "ffmpeg": ff_ver}, "input_hashes": input_hashes, "soundfile": {}, "ffmpeg_crosscheck": {}}
    timing_records = {}
    total_sf_bitexact = 0
    total_ff_bitexact = 0

    N_REPS = 5

    for ds in ["ECG", "chest"]:
        sr = DS_META[ds]["sr"]
        summary["soundfile"][ds] = {}
        timing_records[ds] = {}
        for gran in ["per_subject_stream", "per_column_stream", "per_4096_block_stream", "per_4096_col_mono"]:
            items = streams_by_ds_gran[ds][gran]
            summary["soundfile"][ds][gran] = {}
            timing_records[ds][gran] = {}
            raw_bytes_total = sum(x.nbytes for _, x in items)
            n_vals_total = sum(x.size for _, x in items)

            for lvl_name, cl_val in SF_LEVELS:
                # Pass 0 (warmup + full metadata + strict bit-exact verification)
                encoded_blobs = []
                tot_bytes = 0
                hdr_bytes = 0
                pad_bytes = 0
                frm_bytes = 0
                sample_info = None
                ch_assign_counts = {}

                for meta, x_tc in items:
                    raw = sf_encode_flac(x_tc, sr, cl_val)
                    y_tc, sr_out = sf_decode_flac(raw)
                    assert sr_out == sr, f"Sample rate mismatch: {sr_out} vs {sr}"
                    assert y_tc.dtype == np.int16 and y_tc.shape == x_tc.shape and y_tc.tobytes() == x_tc.tobytes(), (
                        f"FLAC bit-exact FAILED on {ds} {gran} {lvl_name} {meta}"
                    )
                    total_sf_bitexact += 1
                    info = parse_flac_container(raw)
                    assert info["streaminfo"]["sample_rate"] == sr
                    assert info["streaminfo"]["channels"] == x_tc.shape[1]
                    assert info["streaminfo"]["bits_per_sample"] == 16
                    assert info["streaminfo"]["total_samples"] == x_tc.shape[0]
                    if sample_info is None:
                        sample_info = info
                    ca = info["first_frame"].get("channel_assignment", "unknown")
                    ch_assign_counts[ca] = ch_assign_counts.get(ca, 0) + 1

                    tot_bytes += info["total_bytes"]
                    hdr_bytes += info["header_bytes"]
                    pad_bytes += info["padding_bytes"]
                    frm_bytes += info["frame_bytes"]
                    encoded_blobs.append(raw)

                    row_common = {
                        "encoder": lvl_name,
                        "dataset": ds,
                        "subject": meta["subject"],
                        "sr": sr,
                        "T": meta["T"],
                        "C": meta["C"],
                        "raw_bytes": int(x_tc.nbytes),
                        "total_bytes": info["total_bytes"],
                        "header_bytes": info["header_bytes"],
                        "padding_bytes": info["padding_bytes"],
                        "frame_bytes": info["frame_bytes"],
                        "bits_per_val": round(8.0 * info["total_bytes"] / x_tc.size, 6),
                        "min_bs": info["streaminfo"]["min_blocksize"],
                        "max_bs": info["streaminfo"]["max_blocksize"],
                        "first_frame_ch_assign": ca,
                    }
                    if gran == "per_subject_stream":
                        row_common["n_blocks"] = meta["n_blocks"]
                        per_subj_rows.append(row_common)
                    elif gran == "per_column_stream":
                        row_common["col_idx"] = meta["col_idx"]
                        row_common["col_name"] = meta["col_name"]
                        row_common["n_blocks"] = meta["n_blocks"]
                        per_col_rows.append(row_common)
                    elif gran == "per_4096_block_stream":
                        row_common["block"] = meta["block"]
                        per_blk_rows.append(row_common)
                    elif gran == "per_4096_col_mono":
                        row_common["block"] = meta["block"]
                        row_common["col_idx"] = meta["col_idx"]
                        row_common["col_name"] = meta["col_name"]
                        per_blk_col_rows.append(row_common)

                # Repeated timing: N_REPS full encode passes & N_REPS full decode passes
                enc_wall_ms = []
                enc_cpu_ms = []
                dec_wall_ms = []
                dec_cpu_ms = []
                for _ in range(N_REPS):
                    w0 = time.perf_counter_ns()
                    c0 = time.process_time_ns()
                    for _, x_tc in items:
                        _ = sf_encode_flac(x_tc, sr, cl_val)
                    w1 = time.perf_counter_ns()
                    c1 = time.process_time_ns()
                    enc_wall_ms.append((w1 - w0) / 1e6)
                    enc_cpu_ms.append((c1 - c0) / 1e6)

                for _ in range(N_REPS):
                    w0 = time.perf_counter_ns()
                    c0 = time.process_time_ns()
                    for raw in encoded_blobs:
                        _y, _sr = sf_decode_flac(raw)
                    w1 = time.perf_counter_ns()
                    c1 = time.process_time_ns()
                    dec_wall_ms.append((w1 - w0) / 1e6)
                    dec_cpu_ms.append((c1 - c0) / 1e6)

                raw_mb = raw_bytes_total / (1024 * 1024)
                t_rec = {
                    "n_reps": N_REPS,
                    "n_streams": len(items),
                    "raw_bytes": raw_bytes_total,
                    "enc_wall_ms_runs": [round(v, 3) for v in enc_wall_ms],
                    "enc_wall_ms_median": round(float(np.median(enc_wall_ms)), 3),
                    "enc_wall_ms_mean": round(float(np.mean(enc_wall_ms)), 3),
                    "enc_wall_ms_std": round(float(np.std(enc_wall_ms, ddof=1)), 3),
                    "enc_cpu_ms_median": round(float(np.median(enc_cpu_ms)), 3),
                    "enc_throughput_mb_s_median": round(raw_mb / (float(np.median(enc_wall_ms)) / 1000.0), 3),
                    "dec_wall_ms_runs": [round(v, 3) for v in dec_wall_ms],
                    "dec_wall_ms_median": round(float(np.median(dec_wall_ms)), 3),
                    "dec_wall_ms_mean": round(float(np.mean(dec_wall_ms)), 3),
                    "dec_wall_ms_std": round(float(np.std(dec_wall_ms, ddof=1)), 3),
                    "dec_cpu_ms_median": round(float(np.median(dec_cpu_ms)), 3),
                    "dec_throughput_mb_s_median": round(raw_mb / (float(np.median(dec_wall_ms)) / 1000.0), 3),
                }
                timing_records[ds][gran][lvl_name] = t_rec

                s_rec = {
                    "n_streams": len(items),
                    "n_vals": n_vals_total,
                    "raw_bytes": raw_bytes_total,
                    "total_bytes": tot_bytes,
                    "header_bytes": hdr_bytes,
                    "padding_bytes": pad_bytes,
                    "frame_bytes": frm_bytes,
                    "bits_per_val": round(8.0 * tot_bytes / n_vals_total, 6),
                    "frame_bits_per_val": round(8.0 * frm_bytes / n_vals_total, 6),
                    "ratio_vs_int16": round(raw_bytes_total / tot_bytes, 5),
                    "vendor": sample_info["vendor"],
                    "streaminfo_example": sample_info["streaminfo"],
                    "first_frame_ch_assign_counts": ch_assign_counts,
                    "enc_wall_ms_median": t_rec["enc_wall_ms_median"],
                    "dec_wall_ms_median": t_rec["dec_wall_ms_median"],
                    "enc_mb_s_median": t_rec["enc_throughput_mb_s_median"],
                    "dec_mb_s_median": t_rec["dec_throughput_mb_s_median"],
                }
                summary["soundfile"][ds][gran][lvl_name] = s_rec
                print(
                    f"[SF] {ds:5s} | {gran:22s} | {lvl_name:13s} | "
                    f"total={tot_bytes:8,d}B (hdr={hdr_bytes:6,d}B) | "
                    f"{s_rec['bits_per_val']:.4f} b/val | "
                    f"enc={t_rec['enc_wall_ms_median']:6.1f}ms ({t_rec['enc_throughput_mb_s_median']:6.1f} MB/s) | "
                    f"dec={t_rec['dec_wall_ms_median']:5.1f}ms ({t_rec['dec_throughput_mb_s_median']:6.1f} MB/s)",
                    flush=True,
                )

    # --- 2. Cross-Implementation Verification: FFmpeg 7.1 Native FLAC Encoder ---
    tmp_flac = R12_DIR / "_tmp_ffmpeg_verify.flac"
    try:
        for ds in ["ECG", "chest"]:
            sr = DS_META[ds]["sr"]
            summary["ffmpeg_crosscheck"][ds] = {}
            for gran in ["per_subject_stream", "per_column_stream"]:
                items = streams_by_ds_gran[ds][gran]
                raw_bytes_total = sum(x.nbytes for _, x in items)
                n_vals_total = sum(x.size for _, x in items)
                summary["ffmpeg_crosscheck"][ds][gran] = {}
                for lvl in [5, 8]:
                    lvl_name = f"ffmpeg_L{lvl}"
                    tot_b = hdr_b = pad_b = frm_b = 0
                    sample_info = None
                    w0 = time.perf_counter_ns()
                    for meta, x_tc in items:
                        raw = ffmpeg_encode_flac_file(ffmpeg_exe, x_tc, sr, lvl, tmp_flac)
                        y_tc, sr_out = sf_decode_flac(raw)
                        assert sr_out == sr and y_tc.dtype == np.int16 and y_tc.shape == x_tc.shape and y_tc.tobytes() == x_tc.tobytes(), (
                            f"FFmpeg FLAC bit-exact FAILED on {ds} {gran} L{lvl} {meta}"
                        )
                        total_ff_bitexact += 1
                        info = parse_flac_container(raw)
                        if sample_info is None:
                            sample_info = info
                        tot_b += info["total_bytes"]
                        hdr_b += info["header_bytes"]
                        pad_b += info["padding_bytes"]
                        frm_b += info["frame_bytes"]
                    elapsed_ms = (time.perf_counter_ns() - w0) / 1e6
                    rec = {
                        "n_streams": len(items),
                        "raw_bytes": raw_bytes_total,
                        "total_bytes": tot_b,
                        "header_bytes": hdr_b,
                        "padding_bytes": pad_b,
                        "frame_bytes": frm_b,
                        "total_minus_padding_bytes": tot_b - pad_b,
                        "bits_per_val": round(8.0 * tot_b / n_vals_total, 6),
                        "bits_per_val_no_padding": round(8.0 * (tot_b - pad_b) / n_vals_total, 6),
                        "vendor": sample_info["vendor"],
                        "streaminfo_example": sample_info["streaminfo"],
                        "wall_ms_including_spawn_and_verify": round(elapsed_ms, 2),
                    }
                    summary["ffmpeg_crosscheck"][ds][gran][lvl_name] = rec
                    print(
                        f"[FF] {ds:5s} | {gran:22s} | {lvl_name:13s} | "
                        f"total={tot_b:8,d}B (hdr={hdr_b:6,d}B, pad={pad_b:6,d}B, frm={frm_b:8,d}B) | "
                        f"{rec['bits_per_val']:.4f} b/val (no-pad={rec['bits_per_val_no_padding']:.4f})",
                        flush=True,
                    )
    finally:
        if tmp_flac.exists():
            tmp_flac.unlink()

    summary["bitexact_assertions"] = {
        "soundfile_streams_verified": total_sf_bitexact,
        "ffmpeg_streams_verified": total_ff_bitexact,
        "total_verified": total_sf_bitexact + total_ff_bitexact,
        "failures": 0,
    }
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    # Save CSVs and JSONs
    def write_csv(path: Path, rows: list[dict]):
        if not rows:
            return
        keys = list(rows[0].keys())
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    write_csv(RESULTS_DIR / "flac_per_subject.csv", per_subj_rows)
    write_csv(RESULTS_DIR / "flac_per_column.csv", per_col_rows)
    write_csv(RESULTS_DIR / "flac_per_block.csv", per_blk_rows)
    write_csv(RESULTS_DIR / "flac_per_block_col_mono.csv", per_blk_col_rows)
    (RESULTS_DIR / "flac_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RESULTS_DIR / "flac_timing.json").write_text(json.dumps(timing_records, indent=2), encoding="utf-8")

    print(
        f"Done Part 1 in {summary['elapsed_sec']:.2f}s. "
        f"Bit-exact verified: {total_sf_bitexact} soundfile + {total_ff_bitexact} ffmpeg = {total_sf_bitexact + total_ff_bitexact} streams (0 failures).",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""
R12 Part 1 Supplement: Verify FFmpeg 7.1 FLAC with explicit `-frame_size 4096` (and zero-resampling native sr)
vs default FFmpeg (which dropped blocksize to 192 at 52 Hz / 360 Hz).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import imageio_ffmpeg as iff
import numpy as np

R12_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = R12_DIR / "results"
sys.path.insert(0, str(R12_DIR / "scripts"))
import run_part1_flac as p1


def main():
    ffmpeg_exe = iff.get_ffmpeg_exe()
    data = p1.load_exact_factorial_blocks()
    DS_META = {"ECG": {"sr": 360, "C": 2}, "chest": {"sr": 52, "C": 3}}
    tmp_flac = R12_DIR / "_tmp_ffmpeg_bs4096.flac"
    out = {}
    verified = 0
    try:
        for ds in ["ECG", "chest"]:
            sr = DS_META[ds]["sr"]
            C = DS_META[ds]["C"]
            out[ds] = {}
            for lvl in [5, 8]:
                tot_b = hdr_b = pad_b = frm_b = n_vals = raw_b = 0
                ex_si = None
                for sid in sorted(data[ds].keys()):
                    blks = data[ds][sid]
                    x_tc = np.ascontiguousarray(np.concatenate([x for _, x in blks], axis=1).T, dtype=np.int16)
                    cmd = [
                        ffmpeg_exe, "-v", "error", "-f", "s16le", "-ar", str(sr), "-ac", str(C),
                        "-i", "pipe:0", "-c:a", "flac", "-compression_level", str(lvl),
                        "-frame_size", "4096", "-y", str(tmp_flac),
                    ]
                    p = subprocess.run(cmd, input=x_tc.astype("<i2").tobytes(), capture_output=True)
                    assert p.returncode == 0, p.stderr.decode()
                    raw = tmp_flac.read_bytes()
                    y_tc, sr_out = p1.sf_decode_flac(raw)
                    assert sr_out == sr and y_tc.dtype == np.int16 and y_tc.shape == x_tc.shape and y_tc.tobytes() == x_tc.tobytes()
                    verified += 1
                    info = p1.parse_flac_container(raw)
                    if ex_si is None:
                        ex_si = info["streaminfo"]
                    tot_b += info["total_bytes"]
                    hdr_b += info["header_bytes"]
                    pad_b += info["padding_bytes"]
                    frm_b += info["frame_bytes"]
                    n_vals += x_tc.size
                    raw_b += x_tc.nbytes
                out[ds][f"ffmpeg_bs4096_L{lvl}"] = {
                    "n_streams": len(data[ds]),
                    "raw_bytes": raw_b,
                    "total_bytes": tot_b,
                    "header_bytes": hdr_b,
                    "padding_bytes": pad_b,
                    "frame_bytes": frm_b,
                    "total_minus_padding_bytes": tot_b - pad_b,
                    "bits_per_val": round(8.0 * tot_b / n_vals, 6),
                    "bits_per_val_no_padding": round(8.0 * (tot_b - pad_b) / n_vals, 6),
                    "streaminfo_example": ex_si,
                }
                print(
                    f"[FF bs=4096] {ds:5s} L{lvl}: total={tot_b:8,d}B (pad={pad_b:6,d}B, frm={frm_b:8,d}B) | "
                    f"{8*tot_b/n_vals:.4f} b/val (no-pad={8*(tot_b-pad_b)/n_vals:.4f})",
                    flush=True,
                )
    finally:
        if tmp_flac.exists():
            tmp_flac.unlink()
    out["verified_streams"] = verified
    (RESULTS_DIR / "flac_ffmpeg_bs4096_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

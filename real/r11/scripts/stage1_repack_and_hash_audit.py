"""
R11 Stage 1: Lossless byte-level repacking of R10 v1 files into R11 v2 columnar files
(B_shared_col, C_indep_col, D1D2_col_col) and exhaustive per-subject, per-block,
per-column SHA-256 compressed-slice identity audit.

Reads ONLY from real/r10/files/ (read-only).
Writes ONLY under real/r11/.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

R11_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R11_DIR.parent
R10_FILES_DIR = REAL_DIR / "r10" / "files"
R08_MANIFEST_PATH = REAL_DIR / "r08" / "results" / "blocks_manifest.json"
R11_FILES_DIR = R11_DIR / "files"
RESULTS_DIR = R11_DIR / "results"
SCRIPTS_DIR = R11_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import r11_container as r11


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    R11_FILES_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(R08_MANIFEST_PATH.read_text(encoding="utf-8"))
    per_subj_expected = {int(k): int(v) for k, v in manifest["per_subject_block_counts"].items()}
    assert sum(per_subj_expected.values()) == 462

    per_slice_rows: list[dict] = []
    per_subject_rows: list[dict] = []
    summary_pairs: dict[str, dict] = {}

    for v1_name, v2_name, lid in r11.V1_TO_V2_PAIR:
        out_dir = R11_FILES_DIR / v2_name
        out_dir.mkdir(parents=True, exist_ok=True)

        total_v1_bytes = 0
        total_v2_bytes = 0
        total_dir_bytes = 0
        total_slices_checked = 0
        total_nonempty_slices = 0

        for sid in range(1, 16):
            exp_nb = per_subj_expected[sid]
            v1_path = R10_FILES_DIR / v1_name / f"subj_{sid:02d}.r10p"
            v1_blob = v1_path.read_bytes()

            v2_blob, info = r11.repack_v1_to_v2(v1_blob)
            v2_path = out_dir / f"subj_{sid:02d}.r11p"
            v2_path.write_bytes(v2_blob)
            # Re-read from disk to verify real serialized artifact
            v2_disk = v2_path.read_bytes()
            assert v2_disk == v2_blob
            assert len(v2_disk) == len(v1_blob)

            # Parse both via self-describing R11Reader (zero external index)
            rdr_v1 = r11.R11Reader(io.BytesIO(v1_blob))
            rdr_v2 = r11.R11Reader(io.BytesIO(v2_disk))
            assert rdr_v1.n_blocks == exp_nb and rdr_v2.n_blocks == exp_nb
            assert rdr_v1.dir_offset == rdr_v2.dir_offset
            assert rdr_v1.dir_size == rdr_v2.dir_size
            assert rdr_v1.col_names == rdr_v2.col_names

            subj_slices = 0
            for bi in range(exp_nb):
                ivs1 = rdr_v1.get_block_layout_intervals(bi)
                ivs2 = rdr_v2.get_block_layout_intervals(bi)
                assert list(ivs1.keys()) == list(ivs2.keys())
                for stream_name in ivs1:
                    a1, b1 = ivs1[stream_name]
                    a2, b2 = ivs2[stream_name]
                    s1 = v1_blob[a1:b1]
                    s2 = v2_disk[a2:b2]
                    h1 = sha256_hex(s1)
                    h2 = sha256_hex(s2)
                    assert s1 == s2 and h1 == h2, (
                        f"SLICE MISMATCH {v1_name}->{v2_name} subj={sid} blk={bi} stream={stream_name}"
                    )
                    per_slice_rows.append({
                        "v1_layout": v1_name,
                        "v2_layout": v2_name,
                        "subject": sid,
                        "block_idx": bi,
                        "stream": stream_name,
                        "n_bytes": len(s1),
                        "v1_start": a1,
                        "v1_end": b1,
                        "v2_start": a2,
                        "v2_end": b2,
                        "sha256": h1,
                        "exact_match": 1,
                    })
                    total_slices_checked += 1
                    subj_slices += 1
                    if len(s1) > 0:
                        total_nonempty_slices += 1

            total_v1_bytes += len(v1_blob)
            total_v2_bytes += len(v2_disk)
            total_dir_bytes += rdr_v2.dir_size

            per_subject_rows.append({
                "v1_layout": v1_name,
                "v2_layout": v2_name,
                "subject": sid,
                "n_blocks": exp_nb,
                "v1_file_bytes": len(v1_blob),
                "v2_file_bytes": len(v2_disk),
                "size_diff_bytes": len(v2_disk) - len(v1_blob),
                "dir_offset": rdr_v2.dir_offset,
                "dir_size": rdr_v2.dir_size,
                "dir_entry_width": info["dir_entry_width"],
                "slices_verified": subj_slices,
                "v1_file_sha256": sha256_hex(v1_blob),
                "v2_file_sha256": sha256_hex(v2_disk),
            })

        summary_pairs[v2_name] = {
            "v1_layout": v1_name,
            "v2_layout": v2_name,
            "layout_id": lid,
            "n_subjects": 15,
            "n_blocks": 462,
            "total_v1_bytes": total_v1_bytes,
            "total_v2_bytes": total_v2_bytes,
            "size_diff_bytes": total_v2_bytes - total_v1_bytes,
            "total_dir_bytes": total_dir_bytes,
            "total_slices_verified": total_slices_checked,
            "total_nonempty_slices": total_nonempty_slices,
            "mismatches": 0,
        }
        print(
            f"[REPACK OK] {v1_name:16s} -> {v2_name:14s} | "
            f"bytes={total_v2_bytes:,d} (diff=0 B) | dir={total_dir_bytes:,d} B | "
            f"slices_sha256_verified={total_slices_checked:,d} (0 mismatches)",
            flush=True,
        )

    with open(RESULTS_DIR / "slice_hash_per_block.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_slice_rows[0].keys()))
        w.writeheader()
        w.writerows(per_slice_rows)

    with open(RESULTS_DIR / "repack_per_subject.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_subject_rows[0].keys()))
        w.writeheader()
        w.writerows(per_subject_rows)

    summary = {
        "pairs": summary_pairs,
        "total_slices_verified": len(per_slice_rows),
        "total_mismatches": 0,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    (RESULTS_DIR / "slice_hash_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[STAGE 1 COMPLETE] Verified {len(per_slice_rows):,d} compressed slices in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

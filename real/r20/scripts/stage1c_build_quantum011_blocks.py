"""
R20 Stage 1c: Build Exact Lossless 0.11 N Quantum int16 4096-Row Blocks (After Recording 10^2 Hard Stop).

Context (strictly documented in data/data_audit.json and REPORT.md):
  - Pure power-of-10 decimal fixed-point (x100) yields [0, 191,103], which FAILS int16 ([-32768, 32767])
    on 165/165 subjects (hard stop recorded untouched in data/data_audit.json).
  - Exact GCD audit across all 3,696,454 force values in all 165 *_01.txt files proved:
      global GCD(v * 100) == 11 (0 exceptions out of 3,696,454 values across Ga/Ju/Si).
    Every value is an exact integer multiple of the sensor's 0.11 N (11/100 N) quantum:
      q = exact((v * 100) // 11) in [0, 17,373] subset int16,
    with 100% lossless Decimal bijection: Decimal(q) * Decimal('0.11') == raw_decimal (ZERO rounding).
  - Exact SHA-256 deduplication also removes 1 byte-identical duplicate recording:
      JuPt01_01.txt == JuCo26_01.txt (708,608 B, sha256=888d6082218d1e62...).
    JuCo26_01.txt is kept (lexicographically first); JuPt01_01.txt is excluded so no duplicate
    blocks are treated as independent subjects.

Strictly writes ONLY inside real/r20/data/. Pure storage-byte audit; NO clinical labels.

Usage (from repo root <repo_root>):
  python real/r20/scripts/stage1c_build_quantum011_blocks.py
"""

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R20_DIR = SCRIPT_DIR.parent
DATA_DIR = R20_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

BLOCK_T = 4096
NOMINAL_DT = Decimal("0.01")
DT_TOL = Decimal("0.001")
QUANTUM = Decimal("0.11")
ALLOWED_SOURCES = ("Ga", "Ju", "Si")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    files = sorted(RAW_DIR.glob("*_01.txt"))
    assert len(files) == 165, f"Expected 165 *_01.txt files, got {len(files)}"

    # Deterministic SHA-256 deduplication (keep lexicographically first filename per unique content hash)
    seen_hashes = {}
    included_files = []
    excluded_duplicates = []
    for p in files:
        h = sha256_file(p)
        if h in seen_hashes:
            excluded_duplicates.append({
                "excluded_file": p.name,
                "excluded_subject_id": p.name.split("_")[0],
                "duplicate_of_file": seen_hashes[h],
                "duplicate_of_subject_id": seen_hashes[h].split("_")[0],
                "bytes": p.stat().st_size,
                "sha256": h,
            })
        else:
            seen_hashes[h] = p.name
            included_files.append((p, h))

    print(f"[DEDUP] Unique *_01.txt files: {len(included_files)}, excluded exact duplicates: {len(excluded_duplicates)}", flush=True)
    for ex in excluded_duplicates:
        print(f"  Excluded duplicate: {ex['excluded_file']} == {ex['duplicate_of_file']} ({ex['bytes']:,} B, sha256={ex['sha256'][:16]}...)", flush=True)

    all_blocks = []
    blocks_index_rows = []
    subject_audit_rows = []
    dt_hist = Counter()
    source_summary = defaultdict(lambda: {
        "subjects_unique": 0,
        "subjects_with_blocks": 0,
        "subjects_zero_blocks": 0,
        "total_rows": 0,
        "dt_breakpoints": 0,
        "dt_jitter_within_tol": 0,
        "segments_total": 0,
        "blocks_4096": 0,
        "retained_rows": 0,
        "discarded_short_seg_rows": 0,
        "discarded_tail_rows": 0,
        "min_q_i16": None,
        "max_q_i16": None,
    })

    for p, file_sha in included_files:
        fn = p.name
        subj = fn.split("_")[0]
        src = subj[:2]
        assert src in ALLOWED_SOURCES

        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        segments = []
        cur_seg = []
        prev_t = None
        f_breaks = 0
        f_jitter = 0

        for li, line in enumerate(lines):
            toks = line.strip().split()
            assert len(toks) == 19
            t_d = Decimal(toks[0])
            l_d = Decimal(toks[17])
            r_d = Decimal(toks[18])

            l_100 = int(l_d * 100)
            r_100 = int(r_d * 100)
            assert Decimal(l_100) == l_d * 100 and Decimal(r_100) == r_d * 100
            assert l_100 % 11 == 0 and r_100 % 11 == 0, f"Non-multiple of 0.11 at {fn}:{li}"
            l_q = l_100 // 11
            r_q = r_100 // 11
            assert -32768 <= l_q <= 32767 and -32768 <= r_q <= 32767
            # 100% lossless exact Decimal round-trip assertion
            assert Decimal(l_q) * QUANTUM == l_d
            assert Decimal(r_q) * QUANTUM == r_d

            if prev_t is not None:
                dt = t_d - prev_t
                dt_hist[str(dt)] += 1
                if dt <= 0 or abs(dt - NOMINAL_DT) > DT_TOL:
                    f_breaks += 1
                    if cur_seg:
                        segments.append(cur_seg)
                        cur_seg = []
                elif dt != NOMINAL_DT:
                    f_jitter += 1
            cur_seg.append((li, t_d, l_q, r_q))
            prev_t = t_d

        if cur_seg:
            segments.append(cur_seg)

        subj_blocks = 0
        subj_retained = 0
        subj_short = 0
        subj_tail = 0
        f_min = None
        f_max = None

        for seg_idx, seg in enumerate(segments):
            n_seg = len(seg)
            if n_seg < BLOCK_T:
                subj_short += n_seg
                continue
            nb = n_seg // BLOCK_T
            subj_tail += (n_seg - nb * BLOCK_T)
            for bi in range(nb):
                chunk = seg[bi * BLOCK_T : (bi + 1) * BLOCK_T]
                arr_l = np.array([c[2] for c in chunk], dtype=np.int16)
                arr_r = np.array([c[3] for c in chunk], dtype=np.int16)
                x = np.ascontiguousarray(np.vstack([arr_l, arr_r]), dtype=np.int16)
                assert x.shape == (2, BLOCK_T) and x.dtype == np.int16
                gidx = len(all_blocks)
                all_blocks.append(x)
                bmin, bmax = int(x.min()), int(x.max())
                f_min = bmin if f_min is None else min(f_min, bmin)
                f_max = bmax if f_max is None else max(f_max, bmax)
                blocks_index_rows.append({
                    "block_global_idx": gidx,
                    "source": src,
                    "subject_id": subj,
                    "subject_block_idx": subj_blocks,
                    "seg_idx": seg_idx,
                    "start_row_0based": chunk[0][0],
                    "end_row_0based": chunk[-1][0],
                    "start_time": str(chunk[0][1]),
                    "end_time": str(chunk[-1][1]),
                    "min_L_q011": int(arr_l.min()),
                    "max_L_q011": int(arr_l.max()),
                    "min_R_q011": int(arr_r.min()),
                    "max_R_q011": int(arr_r.max()),
                    "block_sha256": sha256_bytes(x.tobytes()),
                })
                subj_blocks += 1
                subj_retained += BLOCK_T

        subject_audit_rows.append({
            "source": src,
            "subject_id": subj,
            "filename": fn,
            "file_bytes": p.stat().st_size,
            "sha256": file_sha,
            "total_rows": len(lines),
            "dt_breakpoints": f_breaks,
            "dt_jitter_within_tol": f_jitter,
            "n_segments": len(segments),
            "n_blocks_4096": subj_blocks,
            "retained_rows": subj_retained,
            "discarded_short_seg_rows": subj_short,
            "discarded_tail_rows": subj_tail,
            "retained_min_q011": f_min if f_min is not None else "",
            "retained_max_q011": f_max if f_max is not None else "",
        })

        ss = source_summary[src]
        ss["subjects_unique"] += 1
        if subj_blocks > 0:
            ss["subjects_with_blocks"] += 1
        else:
            ss["subjects_zero_blocks"] += 1
        ss["total_rows"] += len(lines)
        ss["dt_breakpoints"] += f_breaks
        ss["dt_jitter_within_tol"] += f_jitter
        ss["segments_total"] += len(segments)
        ss["blocks_4096"] += subj_blocks
        ss["retained_rows"] += subj_retained
        ss["discarded_short_seg_rows"] += subj_short
        ss["discarded_tail_rows"] += subj_tail
        if f_min is not None:
            ss["min_q_i16"] = f_min if ss["min_q_i16"] is None else min(ss["min_q_i16"], f_min)
            ss["max_q_i16"] = f_max if ss["max_q_i16"] is None else max(ss["max_q_i16"], f_max)

    X = np.stack(all_blocks, axis=0)
    assert X.dtype == np.int16 and X.shape[1:] == (2, BLOCK_T)

    # Assert ZERO duplicate 4096-row blocks across the entire corpus
    blk_hashes = [r["block_sha256"] for r in blocks_index_rows]
    assert len(set(blk_hashes)) == len(blk_hashes), "Duplicate 4096-row block detected!"

    # Residual int16 wraparound audit
    X64 = X.astype(np.int64)
    d1_64 = X64[:, :, 1:] - X64[:, :, :-1]
    d2_64 = X64[:, :, 2:] - 2 * X64[:, :, 1:-1] + X64[:, :, :-2]
    d1_wrap = int(((d1_64 < -32768) | (d1_64 > 32767)).sum())
    d2_wrap = int(((d2_64 < -32768) | (d2_64 > 32767)).sum())
    long_wrap = 0
    for L in range(38, 130):
        dl = X64[:, :, L:] - X64[:, :, :-L]
        long_wrap += int(((dl < -32768) | (dl > 32767)).sum())

    npz_path = DATA_DIR / "blocks_int16.npz"
    np.savez(
        npz_path,
        X=X,
        block_global_idx=np.array([r["block_global_idx"] for r in blocks_index_rows], dtype=np.int32),
        source=np.array([r["source"] for r in blocks_index_rows]),
        subject_id=np.array([r["subject_id"] for r in blocks_index_rows]),
        subject_block_idx=np.array([r["subject_block_idx"] for r in blocks_index_rows], dtype=np.int32),
        quantum_num=np.int32(11),
        quantum_den=np.int32(100),
    )

    def write_csv(path: Path, rows: list):
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(DATA_DIR / "subject_audit.csv", subject_audit_rows)
    write_csv(DATA_DIR / "blocks_index.csv", blocks_index_rows)

    overall = {
        k: sum(source_summary[s][k] for s in ALLOWED_SOURCES)
        for k in (
            "subjects_unique", "subjects_with_blocks", "subjects_zero_blocks",
            "total_rows", "dt_breakpoints", "dt_jitter_within_tol",
            "segments_total", "blocks_4096", "retained_rows",
            "discarded_short_seg_rows", "discarded_tail_rows",
        )
    }
    overall["min_q_i16"] = int(X.min())
    overall["max_q_i16"] = int(X.max())
    overall["coverage_pct"] = 100.0 * overall["retained_rows"] / overall["total_rows"]
    for s in ALLOWED_SOURCES:
        ss = source_summary[s]
        ss["coverage_pct"] = 100.0 * ss["retained_rows"] / ss["total_rows"]

    audit_obj = {
        "status": "PASS_EXACT_LOSSLESS_QUANTUM_0.11N_INT16",
        "pure_power_of_10_gate_status": "FAILED_INT16_OVERFLOW_191103_SEE_data_audit.json",
        "representation": {
            "type": "exact_lossless_rational_quantum_int16",
            "quantum_newtons": "0.11",
            "quantum_num": 11,
            "quantum_den": 100,
            "formula": "q_int16 = exact((v * 100) // 11); exact inverse v = Decimal(q_int16) * Decimal('0.11')",
            "rounding_applied": False,
            "exact_bijection_verified_all_samples": True,
            "global_q_min": int(X.min()),
            "global_q_max": int(X.max()),
        },
        "excluded_duplicates": excluded_duplicates,
        "zero_block_subjects": [
            {"source": r["source"], "subject_id": r["subject_id"], "total_rows": r["total_rows"]}
            for r in subject_audit_rows if r["n_blocks_4096"] == 0
        ],
        "timestamp_audit": {
            "dt_counts": sorted(dt_hist.items(), key=lambda kv: (-kv[1], kv[0])),
            "total_dt_breakpoints": overall["dt_breakpoints"],
            "total_dt_jitter_within_tol": overall["dt_jitter_within_tol"],
        },
        "residual_wraparound_audit": {
            "d1_int16_wrap_count": d1_wrap,
            "d2_int16_wrap_count": d2_wrap,
            "all_lags_38_to_129_int16_wrap_count": long_wrap,
        },
        "overall_coverage": overall,
        "by_source_coverage": {s: source_summary[s] for s in ALLOWED_SOURCES},
        "unique_block_sha256_verified": True,
        "blocks_shape": list(X.shape),
        "blocks_raw_bytes_total": int(X.nbytes),
        "blocks_npz_sha256": sha256_file(npz_path),
        "blocks_raw_payload_sha256": sha256_bytes(X.tobytes()),
    }
    (DATA_DIR / "data_audit_quantum011.json").write_text(json.dumps(audit_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Stage 1c Summary (Exact Lossless 0.11 N Quantum int16) ===", flush=True)
    print(f"Blocks: {X.shape[0]} blocks of (2, 4096) int16 ({X.nbytes:,} raw B), range=[{int(X.min())}, {int(X.max())}], unique_sha256=100%", flush=True)
    print(f"Subjects: {overall['subjects_unique']} unique ({overall['subjects_with_blocks']} active, {overall['subjects_zero_blocks']} with <4096 rows), coverage={overall['coverage_pct']:.2f}%", flush=True)
    for s in ALLOWED_SOURCES:
        ss = source_summary[s]
        print(f"  {s}: {ss['subjects_unique']} unique ({ss['subjects_with_blocks']} active), {ss['blocks_4096']} blocks, retained={ss['retained_rows']:,}/{ss['total_rows']:,} ({ss['coverage_pct']:.2f}%), q_range=[{ss['min_q_i16']}, {ss['max_q_i16']}]", flush=True)
    print(f"Residual int16 wraparound: d1={d1_wrap}, d2={d2_wrap}, lags_38_129={long_wrap}", flush=True)


if __name__ == "__main__":
    main()

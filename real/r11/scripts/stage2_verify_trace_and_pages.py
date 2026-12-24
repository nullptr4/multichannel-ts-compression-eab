"""
R11 Stage 2:
  1. Exhaustive bit-exact verification against R08 UCI 287 raw data across all 7 layouts
     (A_shared_joint, B_shared_split, B_shared_col, C_indep_binary, C_indep_col,
      D1D2_col_indep, D1D2_col_col), all 15 subjects, all 462 blocks, and seeded random
     cross-block row slices.
  2. Exact 360-row cross-check against Codex `audit/layout_pages.csv` (all 6 R10 v1 layouts).
  3. Real serialized file reader tracing (disk TracingFile + parity-checked SpanBytesIO) for:
       - open_only (header + schema + directory)
       - Full scan (*): cold (with directory open) & warm (pre-opened directory)
       - Single-column scan (x, y, z): cold & warm
       - Single-block 3-column (*): cold & warm across ALL 462 blocks + 15 mid blocks
       - Single-block single-column (x, y, z): cold & warm across ALL 462 blocks + 15 mid blocks
  4. Simulated aligned-page model starting at offset 0 per file (512 / 4096 / 16384 / 65536 B):
     unique touched pages (p512..p65536), byte-level contiguous read runs (byte_runs),
     execution-order contiguous runs (seq_runs), and page-level contiguous runs (pruns512..65536).
     Explicitly modeled from reader requests — NOT physical device-measured I/O.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

R11_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R11_DIR.parent
ROOT_DIR = REAL_DIR.parent
R08_DIR = REAL_DIR / "r08"
R10_DIR = REAL_DIR / "r10"
RESULTS_DIR = R11_DIR / "results"
SCRIPTS_DIR = R11_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(R10_DIR / "scripts"))

import r10_container as r10  # noqa: E402
import r11_container as r11  # noqa: E402

R08_ZIP_PATH = R08_DIR / "data" / "uci_287_raw.zip"
R08_CSV_DIR = R08_DIR / "data" / "extracted" / "Activity Recognition from Single Chest-Mounted Accelerometer"
R08_MANIFEST_PATH = R08_DIR / "results" / "blocks_manifest.json"
CODEX_CSV_PATH = ROOT_DIR / "audit" / "layout_pages.csv"

BLOCK_LEN = 4096
SEED = 287

PROJECTIONS = [
    ("*", [0, 1, 2]),
    ("x", [0]),
    ("y", [1]),
    ("z", [2]),
]


def load_ground_truth_and_verify_r08(per_subj_expected: dict[int, int]) -> dict[int, np.ndarray]:
    """Load raw UCI 287 from zip (as in audit/layout_pages.py) and verify parity with extracted CSVs."""
    gt: dict[int, np.ndarray] = {}
    with zipfile.ZipFile(R08_ZIP_PATH) as z:
        for sid in range(1, 16):
            exp_nb = per_subj_expected[sid]
            n_keep = exp_nb * BLOCK_LEN
            fname, = [n for n in z.namelist() if Path(n).name == f"{sid}.csv" and "__MACOSX" not in n]
            with z.open(fname) as f:
                arr_zip = np.loadtxt(f, delimiter=",", usecols=(1, 2, 3), dtype=np.int16).T
            assert arr_zip.shape[1] // BLOCK_LEN == exp_nb
            arr_zip = np.ascontiguousarray(arr_zip[:, :n_keep])

            # Cross-check against extracted CSV used in R08/R10
            xs, ys, zs = [], [], []
            with open(R08_CSV_DIR / f"{sid}.csv", "r", encoding="utf-8") as cf:
                for row in csv.reader(cf):
                    if not row:
                        continue
                    xs.append(int(row[1]))
                    ys.append(int(row[2]))
                    zs.append(int(row[3]))
            arr_csv = np.ascontiguousarray(np.vstack([
                np.array(xs[:n_keep], dtype=np.int16),
                np.array(ys[:n_keep], dtype=np.int16),
                np.array(zs[:n_keep], dtype=np.int16),
            ]))
            assert arr_zip.tobytes() == arr_csv.tobytes(), f"R08 zip vs csv mismatch on subject {sid}"
            gt[sid] = arr_zip
    return gt


def get_layout_file_path(src_root: str, folder: str, ext: str, sid: int) -> Path:
    base = R10_DIR / "files" if src_root == "r10" else R11_DIR / "files"
    return base / folder / f"subj_{sid:02d}{ext}"


def run_codex_crosscheck(gt_by_subj: dict[int, np.ndarray]) -> dict:
    """Reproduce all 360 rows of audit/layout_pages.csv using R11Reader on R10 v1 files."""
    codex_rows = list(csv.DictReader(CODEX_CSV_PATH.open("r", encoding="utf-8")))
    assert len(codex_rows) == 360
    codex_map = {
        (r["layout"], int(r["subject"]), r["projection"]): {
            "size": int(r["size"]),
            "requested": int(r["requested"]),
            "calls": int(r["calls"]),
            "p512": int(r["p512"]),
            "p4096": int(r["p4096"]),
            "p16384": int(r["p16384"]),
            "p65536": int(r["p65536"]),
        }
        for r in codex_rows
    }

    detail_rows = []
    mismatches = 0
    for lname in r10.ALL_LAYOUT_NAMES:
        for sid in range(1, 16):
            fpath = R10_DIR / "files" / lname / f"subj_{sid:02d}.r10p"
            blob = fpath.read_bytes()
            orig = gt_by_subj[sid]
            for pname, cols in PROJECTIONS:
                src = r11.SpanBytesIO(blob)
                reader = r11.R11Reader(src)
                got = reader.read(cols=cols)
                assert got.dtype == np.int16 and np.array_equal(got, orig[cols])
                st = r11.summarize_trace(src.spans, len(src.seeks))
                ref = codex_map[(lname, sid, pname)]
                ours = {
                    "size": len(blob),
                    "requested": st["requested_bytes"],
                    "calls": st["read_calls"],
                    "p512": st["p512"],
                    "p4096": st["p4096"],
                    "p16384": st["p16384"],
                    "p65536": st["p65536"],
                }
                row_ok = int(ours == ref)
                if not row_ok:
                    mismatches += 1
                detail_rows.append({
                    "layout": lname,
                    "subject": sid,
                    "projection": pname,
                    "exact_match": row_ok,
                    **{f"ours_{k}": v for k, v in ours.items()},
                    **{f"codex_{k}": v for k, v in ref.items()},
                })

    assert len(detail_rows) == 360 and mismatches == 0, f"Codex crosscheck mismatches: {mismatches}"
    with open(RESULTS_DIR / "codex_crosscheck_detail.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        w.writeheader()
        w.writerows(detail_rows)

    summary = {
        "codex_file": str(CODEX_CSV_PATH),
        "rows_checked": len(detail_rows),
        "mismatches": mismatches,
        "all_exact_match": True,
    }
    (RESULTS_DIR / "codex_crosscheck.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[CODEX CROSS-CHECK] 360/360 rows match audit/layout_pages.csv with 0 mismatches!", flush=True)
    return summary


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(R08_MANIFEST_PATH.read_text(encoding="utf-8"))
    per_subj_expected = {int(k): int(v) for k, v in manifest["per_subject_block_counts"].items()}
    gt_by_subj = load_ground_truth_and_verify_r08(per_subj_expected)
    print(f"[INFO] Loaded & cross-verified R08 raw data for 15 subjects (462 blocks) in {time.time() - t0:.2f}s", flush=True)

    # 1. Exact Codex cross-check across all 6 R10 v1 layouts (360 rows)
    codex_summary = run_codex_crosscheck(gt_by_subj)

    # Extract fixed R08 S_binary block modes (0xE0 / 0xE1 / 0xE2) from R10 B_shared_split for mode stratification
    b_block_modes: dict[tuple[int, int], int] = {}
    for sid in range(1, 16):
        b_path = R10_DIR / "files" / "B_shared_split" / f"subj_{sid:02d}.r10p"
        with open(b_path, "rb") as f:
            rdr = r11.R11Reader(f)
            for bi, e in enumerate(rdr.dir_entries):
                b_block_modes[(sid, bi)] = int(e[1])

    rng = np.random.default_rng(SEED)

    per_subject_rows: list[dict] = []
    per_block_rows: list[dict] = []

    counts = {
        "full_scan_bitexact": 0,
        "mid_block_disk_bitexact": 0,
        "all_462_block_cold_bitexact": 0,
        "all_462_block_warm_bitexact": 0,
        "random_row_slice_bitexact": 0,
        "zero_other_col_res_overlap": 0,
        "zero_other_col_path_overlap": 0,
        "zero_other_block_overlap": 0,
        "b_shared_path_exact": 0,
        "disk_vs_bytesio_span_parity": 0,
        "seq_runs_eq_byte_runs": 0,
    }

    # For v1 vs v2 exact requested_bytes parity verification
    bytes_by_layout_mode_proj: dict[tuple[str, str, str], int] = {}

    for lname, src_root, folder, ext in r11.PRIMARY_LAYOUTS:
        tl = time.time()
        is_split = (lname != "A_shared_joint")
        is_b = lname.startswith("B_")
        is_c = lname.startswith("C_")

        for sid in range(1, 16):
            orig = gt_by_subj[sid]
            nb = per_subj_expected[sid]
            mid_b = nb // 2
            fpath = get_layout_file_path(src_root, folder, ext, sid)
            blob = fpath.read_bytes()
            fsize = len(blob)

            # A. Real disk open_only trace
            with open(fpath, "rb") as raw_f:
                tf = r11.TracingFile(raw_f)
                reader = r11.R11Reader(tf)
                open_st = r11.summarize_trace(tf.spans, len(tf.seeks))
                assert open_st["requested_bytes"] == open_st["unique_bytes"] == reader.data_start
                assert open_st["seq_runs"] == open_st["byte_runs"] == 1
                counts["seq_runs_eq_byte_runs"] += 1
                blk_ivs = [reader.get_block_layout_intervals(bi) for bi in range(nb)]

            per_subject_rows.append({
                "layout": lname,
                "subject": sid,
                "n_blocks": nb,
                "file_size_bytes": fsize,
                "access_mode": "open_only",
                "projection": "meta",
                **open_st,
            })

            # B. Real disk cold_full & warm_full scans (*, x, y, z) + [x, z] check
            for pname, cols in PROJECTIONS + [("xz", [0, 2])]:
                exp = np.ascontiguousarray(orig[cols, :])

                # Cold full on real disk file
                with open(fpath, "rb") as raw_f:
                    tf = r11.TracingFile(raw_f)
                    rec_cold = r11.decode_r11_file(tf, cols=cols)
                    cold_spans = list(tf.spans)
                    cold_st = r11.summarize_trace(cold_spans, len(tf.seeks))
                assert rec_cold.dtype == np.int16 and rec_cold.shape == exp.shape and rec_cold.tobytes() == exp.tobytes()
                counts["full_scan_bitexact"] += 1
                assert cold_st["seq_runs"] == cold_st["byte_runs"]
                counts["seq_runs_eq_byte_runs"] += 1

                # Verify SpanBytesIO parity with real disk TracingFile
                src_mem = r11.SpanBytesIO(blob)
                _ = r11.decode_r11_file(src_mem, cols=cols)
                assert src_mem.spans == cold_spans and len(src_mem.seeks) == cold_st["seek_calls"]
                counts["disk_vs_bytesio_span_parity"] += 1

                # Warm full on real disk file (directory pre-opened)
                with open(fpath, "rb") as raw_f:
                    tf = r11.TracingFile(raw_f)
                    reader = r11.R11Reader(tf)
                    tf.clear_trace()
                    rec_warm = reader.read(cols=cols)
                    warm_spans = list(tf.spans)
                    warm_st = r11.summarize_trace(warm_spans, len(tf.seeks))
                assert rec_warm.dtype == np.int16 and rec_warm.shape == exp.shape and rec_warm.tobytes() == exp.tobytes()
                counts["full_scan_bitexact"] += 1
                assert warm_st["seq_runs"] == warm_st["byte_runs"]
                counts["seq_runs_eq_byte_runs"] += 1

                # Exact additive byte identity: cold == open + warm
                assert cold_st["requested_bytes"] == open_st["requested_bytes"] + warm_st["requested_bytes"]
                assert cold_st["unique_bytes"] == open_st["unique_bytes"] + warm_st["unique_bytes"]

                # Zero cross-column overlap assertions on single-col reads
                if len(cols) == 1 and is_split:
                    c = cols[0]
                    other_res = [blk_ivs[bi][f"col{oc}_res"] for bi in range(nb) for oc in (0, 1, 2) if oc != c]
                    assert r10.intervals_overlap_bytes(cold_spans, other_res) == 0
                    counts["zero_other_col_res_overlap"] += 1
                    if is_c:
                        other_p = [blk_ivs[bi][f"col{oc}_path"] for bi in range(nb) for oc in (0, 1, 2) if oc != c]
                        assert r10.intervals_overlap_bytes(cold_spans, other_p) == 0
                        counts["zero_other_col_path_overlap"] += 1
                    if is_b:
                        sp_ivs = [blk_ivs[bi]["shared_path"] for bi in range(nb)]
                        assert r10.intervals_overlap_bytes(warm_spans, sp_ivs) == sum(b - a for a, b in sp_ivs)
                        counts["b_shared_path_exact"] += 1

                if pname != "xz":
                    per_subject_rows.append({
                        "layout": lname, "subject": sid, "n_blocks": nb, "file_size_bytes": fsize,
                        "access_mode": "cold_full", "projection": pname, **cold_st,
                    })
                    per_subject_rows.append({
                        "layout": lname, "subject": sid, "n_blocks": nb, "file_size_bytes": fsize,
                        "access_mode": "warm_full", "projection": pname, **warm_st,
                    })

            # C. Real disk cold_mid_block & warm_mid_block + disk-vs-BytesIO parity
            mid_disk_spans_cold: dict[str, list[tuple[int, int]]] = {}
            mid_disk_spans_warm: dict[str, list[tuple[int, int]]] = {}
            for pname, cols in PROJECTIONS:
                exp_mid = np.ascontiguousarray(orig[cols, mid_b * BLOCK_LEN : (mid_b + 1) * BLOCK_LEN])
                with open(fpath, "rb") as raw_f:
                    tf = r11.TracingFile(raw_f)
                    rec_cm = r11.decode_r11_file(tf, cols=cols, block_range=(mid_b, mid_b + 1))
                    cm_spans = list(tf.spans)
                    cm_st = r11.summarize_trace(cm_spans, len(tf.seeks))
                assert rec_cm.dtype == np.int16 and rec_cm.tobytes() == exp_mid.tobytes()
                counts["mid_block_disk_bitexact"] += 1
                mid_disk_spans_cold[pname] = cm_spans
                per_subject_rows.append({
                    "layout": lname, "subject": sid, "n_blocks": nb, "file_size_bytes": fsize,
                    "access_mode": "cold_mid_block", "projection": pname, **cm_st,
                })

                with open(fpath, "rb") as raw_f:
                    tf = r11.TracingFile(raw_f)
                    reader = r11.R11Reader(tf)
                    raw_f.seek(0)
                    tf.clear_trace()
                    rec_wm = reader.read(cols=cols, block_range=(mid_b, mid_b + 1))
                    wm_spans = list(tf.spans)
                    wm_st = r11.summarize_trace(wm_spans, len(tf.seeks))
                assert rec_wm.dtype == np.int16 and rec_wm.tobytes() == exp_mid.tobytes()
                counts["mid_block_disk_bitexact"] += 1
                mid_disk_spans_warm[pname] = wm_spans
                per_subject_rows.append({
                    "layout": lname, "subject": sid, "n_blocks": nb, "file_size_bytes": fsize,
                    "access_mode": "warm_mid_block", "projection": pname, **wm_st,
                })

            # D. Exhaustive ALL-BLOCKS independent cold & warm single-block trace (462 blocks x 4 projections)
            # Precompute exact intervals of all streams for zero-other-block assertion
            all_blk_iv_lists = [list(blk_ivs[bi].values()) for bi in range(nb)]
            src_warm = r11.SpanBytesIO(blob)
            rdr_warm = r11.R11Reader(src_warm)

            for pname, cols in PROJECTIONS:
                acc_cold = {k: 0 for k in (
                    "read_calls", "seek_calls", "requested_bytes", "unique_bytes",
                    "byte_runs", "seq_runs", "p512", "pruns512", "p4096", "pruns4096",
                    "p16384", "pruns16384", "p65536", "pruns65536",
                )}
                acc_warm = dict(acc_cold)

                for bi in range(nb):
                    exp_b = np.ascontiguousarray(orig[cols, bi * BLOCK_LEN : (bi + 1) * BLOCK_LEN])
                    bmode_ref = b_block_modes[(sid, bi)]

                    # 1) Independent cold single-block request starting from offset 0
                    src_cb = r11.SpanBytesIO(blob)
                    rec_cb = r11.decode_r11_file(src_cb, cols=cols, block_range=(bi, bi + 1))
                    assert rec_cb.dtype == np.int16 and rec_cb.tobytes() == exp_b.tobytes()
                    counts["all_462_block_cold_bitexact"] += 1
                    cb_spans = list(src_cb.spans)
                    cb_st = r11.summarize_trace(cb_spans, len(src_cb.seeks))
                    assert cb_st["seq_runs"] == cb_st["byte_runs"]
                    counts["seq_runs_eq_byte_runs"] += 1
                    if bi == mid_b:
                        assert cb_spans == mid_disk_spans_cold[pname]
                        counts["disk_vs_bytesio_span_parity"] += 1

                    # 2) Independent warm single-block request (directory pre-opened, reset cursor to 0)
                    io.BytesIO.seek(src_warm, 0)
                    src_warm.clear_trace()
                    rec_wb = rdr_warm.read(cols=cols, block_range=(bi, bi + 1))
                    assert rec_wb.dtype == np.int16 and rec_wb.tobytes() == exp_b.tobytes()
                    counts["all_462_block_warm_bitexact"] += 1
                    wb_spans = list(src_warm.spans)
                    wb_st = r11.summarize_trace(wb_spans, len(src_warm.seeks))
                    assert wb_st["seq_runs"] == wb_st["byte_runs"]
                    counts["seq_runs_eq_byte_runs"] += 1
                    if bi == mid_b:
                        assert wb_spans == mid_disk_spans_warm[pname]
                        counts["disk_vs_bytesio_span_parity"] += 1

                    assert cb_st["requested_bytes"] == open_st["requested_bytes"] + wb_st["requested_bytes"]
                    assert cb_st["unique_bytes"] == open_st["unique_bytes"] + wb_st["unique_bytes"]

                    # Assert warm single-block read touches ONLY intervals belonging to block bi
                    # (total bytes in block bi's intervals overlapping wb_spans == wb_st["unique_bytes"])
                    ov_own = r10.intervals_overlap_bytes(wb_spans, all_blk_iv_lists[bi])
                    assert ov_own == wb_st["unique_bytes"], (
                        f"Out-of-block bytes read! {lname} s={sid} b={bi} p={pname}: own={ov_own} vs uniq={wb_st['unique_bytes']}"
                    )
                    counts["zero_other_block_overlap"] += 1

                    if len(cols) == 1 and is_split:
                        c = cols[0]
                        other_res_b = [blk_ivs[bi][f"col{oc}_res"] for oc in (0, 1, 2) if oc != c]
                        assert r10.intervals_overlap_bytes(wb_spans, other_res_b) == 0
                        counts["zero_other_col_res_overlap"] += 1
                        if is_c:
                            other_p_b = [blk_ivs[bi][f"col{oc}_path"] for oc in (0, 1, 2) if oc != c]
                            assert r10.intervals_overlap_bytes(wb_spans, other_p_b) == 0
                            counts["zero_other_col_path_overlap"] += 1
                        if is_b:
                            sp_iv = blk_ivs[bi]["shared_path"]
                            assert r10.intervals_overlap_bytes(wb_spans, [sp_iv]) == (sp_iv[1] - sp_iv[0])
                            counts["b_shared_path_exact"] += 1

                    for k in acc_cold:
                        acc_cold[k] += cb_st[k]
                        acc_warm[k] += wb_st[k]

                    per_block_rows.append({
                        "layout": lname, "subject": sid, "block_idx": bi, "r08_block_mode": bmode_ref,
                        "access_mode": "cold_block", "projection": pname, **cb_st,
                    })
                    per_block_rows.append({
                        "layout": lname, "subject": sid, "block_idx": bi, "r08_block_mode": bmode_ref,
                        "access_mode": "warm_block", "projection": pname, **wb_st,
                    })

                per_subject_rows.append({
                    "layout": lname, "subject": sid, "n_blocks": nb, "file_size_bytes": fsize,
                    "access_mode": "cold_all_blocks_sum", "projection": pname, **acc_cold,
                })
                per_subject_rows.append({
                    "layout": lname, "subject": sid, "n_blocks": nb, "file_size_bytes": fsize,
                    "access_mode": "warm_all_blocks_sum", "projection": pname, **acc_warm,
                })

            # E. Seeded random cross-block row_range checks (20 per subject + explicit (4050, 4150) [2, 0])
            total_r = nb * BLOCK_LEN
            # Explicit check matching audit/layout_pages.py
            src_warm.clear_trace()
            y_chk = rdr_warm.read(cols=[2, 0], row_range=(4050, 4150))
            assert y_chk.dtype == np.int16 and np.array_equal(y_chk, orig[[2, 0], 4050:4150])
            counts["random_row_slice_bitexact"] += 1

            col_choices = [[0], [1], [2], [0, 2], [2, 0], [0, 1, 2]]
            for _ in range(20):
                r0 = int(rng.integers(0, total_r - 1))
                max_span = min(total_r - r0, BLOCK_LEN * 3)
                r1 = r0 + int(rng.integers(1, max_span + 1))
                csel = col_choices[int(rng.integers(0, len(col_choices)))]
                src_warm.clear_trace()
                rec_rr = rdr_warm.read(cols=csel, row_range=(r0, r1))
                exp_rr = np.ascontiguousarray(orig[csel, r0:r1])
                assert rec_rr.dtype == np.int16 and rec_rr.tobytes() == exp_rr.tobytes()
                counts["random_row_slice_bitexact"] += 1
                if len(csel) == 1 and is_split:
                    c = csel[0]
                    other_res_all = [blk_ivs[bi][f"col{oc}_res"] for bi in range(nb) for oc in (0, 1, 2) if oc != c]
                    assert r10.intervals_overlap_bytes(src_warm.spans, other_res_all) == 0
                    counts["zero_other_col_res_overlap"] += 1

        print(f"[STAGE 2 OK] {lname:16s} | 15 subjs, 462 blocks (cold+warm), random slices passed ({time.time() - tl:.2f}s)", flush=True)

    # Save raw CSVs
    with open(RESULTS_DIR / "trace_per_subject.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_subject_rows[0].keys()))
        w.writeheader()
        w.writerows(per_subject_rows)

    with open(RESULTS_DIR / "trace_per_block.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_block_rows[0].keys()))
        w.writeheader()
        w.writerows(per_block_rows)

    # Aggregate trace_summary.csv (including single-column 3-col averages `1col_avg`)
    metric_keys = [
        "read_calls", "seek_calls", "requested_bytes", "unique_bytes",
        "byte_runs", "seq_runs", "p512", "pruns512", "p4096", "pruns4096",
        "p16384", "pruns16384", "p65536", "pruns65536",
    ]
    summary_rows = []
    modes = [
        ("open_only", ["meta"], 15),
        ("cold_full", ["*", "x", "y", "z"], 15),
        ("warm_full", ["*", "x", "y", "z"], 15),
        ("cold_mid_block", ["*", "x", "y", "z"], 15),
        ("warm_mid_block", ["*", "x", "y", "z"], 15),
        ("cold_all_blocks_sum", ["*", "x", "y", "z"], 462),
        ("warm_all_blocks_sum", ["*", "x", "y", "z"], 462),
    ]

    for lname, _, _, _ in r11.PRIMARY_LAYOUTS:
        for am, projs, n_ops in modes:
            proj_totals: dict[str, dict[str, float]] = {}
            for pname in projs:
                sub = [
                    r for r in per_subject_rows
                    if r["layout"] == lname and r["access_mode"] == am and r["projection"] == pname
                ]
                assert len(sub) == 15
                tot_file = sum(r["file_size_bytes"] for r in sub)
                tots = {k: sum(r[k] for r in sub) for k in metric_keys}
                proj_totals[pname] = tots
                bytes_by_layout_mode_proj[(lname, am, pname)] = tots["requested_bytes"]
                summary_rows.append({
                    "layout": lname,
                    "access_mode": am,
                    "projection": pname,
                    "n_ops": n_ops,
                    "total_file_bytes": tot_file,
                    **{f"sum_{k}": tots[k] for k in metric_keys},
                    **{f"mean_per_op_{k}": round(tots[k] / n_ops, 4) for k in metric_keys},
                })
            # Add 3-column average row `1col_avg`
            if "x" in proj_totals:
                tot_file = sum(
                    r["file_size_bytes"] for r in per_subject_rows
                    if r["layout"] == lname and r["access_mode"] == am and r["projection"] == "x"
                )
                avg_tots = {k: sum(proj_totals[c][k] for c in ("x", "y", "z")) / 3.0 for k in metric_keys}
                summary_rows.append({
                    "layout": lname,
                    "access_mode": am,
                    "projection": "1col_avg",
                    "n_ops": n_ops,
                    "total_file_bytes": tot_file,
                    **{f"sum_{k}": round(avg_tots[k], 4) for k in metric_keys},
                    **{f"mean_per_op_{k}": round(avg_tots[k] / n_ops, 4) for k in metric_keys},
                })

    # Verify v1 vs v2 exact requested_bytes equality across every workload & projection!
    for v1_name, v2_name, _ in r11.V1_TO_V2_PAIR:
        for am, projs, _ in modes:
            for pname in projs:
                b1 = bytes_by_layout_mode_proj[(v1_name, am, pname)]
                b2 = bytes_by_layout_mode_proj[(v2_name, am, pname)]
                assert b1 == b2, f"Byte parity violated {v1_name} vs {v2_name} ({am}, {pname}): {b1} != {b2}"

    with open(RESULTS_DIR / "trace_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # Block-mode stratified breakdown (0xE0 96 blocks vs d1/d2 366 blocks) for single-block cold & warm
    mode_rows = []
    for lname, _, _, _ in r11.PRIMARY_LAYOUTS:
        for am in ("cold_block", "warm_block"):
            for grp_name, mode_filter in (("all_462", {0xE0, 0xE1, 0xE2}), ("mode_0xE0_96", {0xE0}), ("mode_d1d2_366", {0xE1, 0xE2})):
                for pname in ("*", "1col_avg"):
                    if pname == "*":
                        sub = [
                            r for r in per_block_rows
                            if r["layout"] == lname and r["access_mode"] == am
                            and r["projection"] == "*" and r["r08_block_mode"] in mode_filter
                        ]
                        n_b = len(sub)
                        vals = {k: sum(r[k] for r in sub) / n_b for k in metric_keys}
                    else:
                        sub = [
                            r for r in per_block_rows
                            if r["layout"] == lname and r["access_mode"] == am
                            and r["projection"] in ("x", "y", "z") and r["r08_block_mode"] in mode_filter
                        ]
                        n_b = len(sub) // 3
                        vals = {k: sum(r[k] for r in sub) / len(sub) for k in metric_keys}
                    mode_rows.append({
                        "layout": lname,
                        "access_mode": am,
                        "block_group": grp_name,
                        "n_blocks": n_b,
                        "projection": pname,
                        **{f"mean_{k}": round(vals[k], 4) for k in metric_keys},
                    })

    with open(RESULTS_DIR / "trace_block_mode_breakdown.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mode_rows[0].keys()))
        w.writeheader()
        w.writerows(mode_rows)

    total_bitexact = (
        counts["full_scan_bitexact"]
        + counts["mid_block_disk_bitexact"]
        + counts["all_462_block_cold_bitexact"]
        + counts["all_462_block_warm_bitexact"]
        + counts["random_row_slice_bitexact"]
    )
    ver_summary = {
        "seed": SEED,
        "codex_crosscheck": codex_summary,
        "assertions": counts,
        "total_bitexact_assertions": total_bitexact,
        "v1_vs_v2_requested_bytes_exact_parity": True,
        "all_passed": True,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (RESULTS_DIR / "verification_summary.json").write_text(json.dumps(ver_summary, indent=2), encoding="utf-8")

    # Quick console summary
    by_k = {(r["layout"], r["access_mode"], r["projection"]): r for r in summary_rows}
    print(f"\n=== STAGE 2 SUMMARY ({total_bitexact:,d} bit-exact assertions, 0 failures) ===", flush=True)
    print("\n--- COLD FULL SCAN (*) vs COLD SINGLE-COL AVG (1col_avg) [15-file totals] ---", flush=True)
    for lname, _, _, _ in r11.PRIMARY_LAYOUTS:
        f_r = by_k[(lname, "cold_full", "*")]
        s_r = by_k[(lname, "cold_full", "1col_avg")]
        print(
            f"  {lname:15s} | full: req={f_r['sum_requested_bytes']:9.0f} runs={f_r['sum_byte_runs']:5.0f} "
            f"p512={f_r['sum_p512']:6.0f} p4k={f_r['sum_p4096']:5.0f} p16k={f_r['sum_p16384']:5.0f} p64k={f_r['sum_p65536']:4.0f} | "
            f"1col: req={s_r['sum_requested_bytes']:9.1f} runs={s_r['sum_byte_runs']:5.1f} "
            f"p512={s_r['sum_p512']:6.1f} p4k={s_r['sum_p4096']:6.2f} p16k={s_r['sum_p16384']:6.2f} p64k={s_r['sum_p65536']:5.2f}",
            flush=True,
        )
    print("\n--- WARM SINGLE-BLOCK (ALL 462 BLOCKS MEAN PER BLOCK) ---", flush=True)
    for lname, _, _, _ in r11.PRIMARY_LAYOUTS:
        b3 = by_k[(lname, "warm_all_blocks_sum", "*")]
        b1 = by_k[(lname, "warm_all_blocks_sum", "1col_avg")]
        print(
            f"  {lname:15s} | blk 3col: req={b3['mean_per_op_requested_bytes']:7.1f} runs={b3['mean_per_op_byte_runs']:4.2f} "
            f"p512={b3['mean_per_op_p512']:5.2f} p4k={b3['mean_per_op_p4096']:4.2f} p16k={b3['mean_per_op_p16384']:4.2f} p64k={b3['mean_per_op_p65536']:4.2f} | "
            f"blk 1col: req={b1['mean_per_op_requested_bytes']:7.1f} runs={b1['mean_per_op_byte_runs']:4.2f} "
            f"p512={b1['mean_per_op_p512']:5.2f} p4k={b1['mean_per_op_p4096']:4.2f} p16k={b1['mean_per_op_p16384']:4.2f} p64k={b1['mean_per_op_p65536']:4.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

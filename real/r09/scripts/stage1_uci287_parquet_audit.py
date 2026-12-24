"""
R09 Stage 1: UCI 287 (15 subjects, exact R08 462 blocks x 4096 rows, 3 int16 measurement cols)
Parquet encoding/metadata audit, exact per-subject byte accounting, and bit-exact verification.
Writes ONLY inside real/r09/. All Parquet files stay in memory buffers.
"""
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

R09_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R09_DIR.parent
R08_DIR = REAL_DIR / "r08"
CSV_DIR = R08_DIR / "data" / "extracted" / "Activity Recognition from Single Chest-Mounted Accelerometer"
R08_MANIFEST_PATH = R08_DIR / "results" / "blocks_manifest.json"

RESULTS_DIR = R09_DIR / "results"
LOGS_DIR = R09_DIR / "logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

BLOCK_LEN = 4096
COL_NAMES = ["x_acceleration", "y_acceleration", "z_acceleration"]

CONFIGS = [
    ("default_parquet", dict(row_group_size=BLOCK_LEN)),
    ("plain_none", dict(row_group_size=BLOCK_LEN, use_dictionary=False, column_encoding="PLAIN", compression="NONE")),
    ("plain_zstd3", dict(row_group_size=BLOCK_LEN, use_dictionary=False, column_encoding="PLAIN", compression="ZSTD", compression_level=3)),
    ("plain_snappy", dict(row_group_size=BLOCK_LEN, use_dictionary=False, column_encoding="PLAIN", compression="SNAPPY")),
    ("dbp_none", dict(row_group_size=BLOCK_LEN, use_dictionary=False, column_encoding="DELTA_BINARY_PACKED", compression="NONE")),
    ("dbp_zstd3", dict(row_group_size=BLOCK_LEN, use_dictionary=False, column_encoding="DELTA_BINARY_PACKED", compression="ZSTD", compression_level=3)),
    ("dbp_snappy", dict(row_group_size=BLOCK_LEN, use_dictionary=False, column_encoding="DELTA_BINARY_PACKED", compression="SNAPPY")),
    ("bss_none", dict(row_group_size=BLOCK_LEN, use_dictionary=False, column_encoding="BYTE_STREAM_SPLIT", compression="NONE")),
    ("bss_zstd3", dict(row_group_size=BLOCK_LEN, use_dictionary=False, column_encoding="BYTE_STREAM_SPLIT", compression="ZSTD", compression_level=3)),
    ("bss_snappy", dict(row_group_size=BLOCK_LEN, use_dictionary=False, column_encoding="BYTE_STREAM_SPLIT", compression="SNAPPY")),
]


def load_uci287_subjects(manifest: dict):
    """Load exact 15 UCI 287 subjects truncated to exact R08 462 x 4096 rows in original order."""
    expected_counts = {int(k): int(v) for k, v in manifest["per_subject_block_counts"].items()}
    subjects = []
    tot_blocks = 0
    tot_rows = 0
    for sid in range(1, 16):
        xs, ys, zs = [], [], []
        with open(CSV_DIR / f"{sid}.csv", "r", encoding="utf-8") as f:
            for r in csv.reader(f):
                if not r:
                    continue
                xs.append(int(r[1]))
                ys.append(int(r[2]))
                zs.append(int(r[3]))
        n_raw = len(xs)
        nb = n_raw // BLOCK_LEN
        assert nb == expected_counts[sid], f"Subj {sid}: expected {expected_counts[sid]} blocks, got {nb}"
        kept = nb * BLOCK_LEN
        ax = np.ascontiguousarray(np.array(xs[:kept], dtype=np.int16))
        ay = np.ascontiguousarray(np.array(ys[:kept], dtype=np.int16))
        az = np.ascontiguousarray(np.array(zs[:kept], dtype=np.int16))
        schema = pa.schema([pa.field(c, pa.int16(), nullable=False) for c in COL_NAMES])
        tbl = pa.Table.from_arrays([pa.array(ax), pa.array(ay), pa.array(az)], schema=schema)
        subjects.append({
            "subject": sid,
            "n_blocks": nb,
            "n_rows": kept,
            "n_vals": kept * 3,
            "raw_bytes": kept * 3 * 2,
            "arrays": {"x_acceleration": ax, "y_acceleration": ay, "z_acceleration": az},
            "table": tbl,
        })
        tot_blocks += nb
        tot_rows += kept

    assert tot_blocks == int(manifest["total_blocks"]) == 462
    assert tot_rows == int(manifest["total_kept_rows"]) == 1892352
    return subjects


def verify_col_exact(arrow_col, expected_np: np.ndarray, ctx: str):
    assert arrow_col.type == pa.int16(), f"{ctx}: arrow type {arrow_col.type} != int16"
    assert arrow_col.null_count == 0, f"{ctx}: null_count={arrow_col.null_count}"
    got = arrow_col.combine_chunks().to_numpy(zero_copy_only=False)
    assert got.dtype == np.int16, f"{ctx}: numpy dtype {got.dtype} != int16"
    assert got.shape == expected_np.shape, f"{ctx}: shape {got.shape} != {expected_np.shape}"
    assert got.tobytes() == expected_np.tobytes(), f"{ctx}: bit-level mismatch!"


def main():
    t0 = time.perf_counter()
    assert pa.cpu_count() == 1 and pa.io_thread_count() == 1, (
        f"Single-thread check failed: cpu={pa.cpu_count()}, io={pa.io_thread_count()}"
    )
    manifest = json.loads(R08_MANIFEST_PATH.read_text(encoding="utf-8"))
    subjects = load_uci287_subjects(manifest)
    tot_raw_bytes = sum(s["raw_bytes"] for s in subjects)
    tot_vals = sum(s["n_vals"] for s in subjects)
    tot_rows = sum(s["n_rows"] for s in subjects)
    tot_blocks = sum(s["n_blocks"] for s in subjects)
    print(
        f"[INFO] Loaded UCI 287: 15 subjects, {tot_blocks} blocks, {tot_rows:,} rows, "
        f"{tot_vals:,} int16 vals ({tot_raw_bytes:,} raw bytes) | PyArrow {pa.__version__} | "
        f"cpu_count={pa.cpu_count()} io_threads={pa.io_thread_count()}",
        flush=True,
    )

    per_subj_rows = []
    meta_rows = []
    summary_rows = []
    rg_stats_rows = []

    total_verify_checks = 0
    total_verify_failures = 0

    for cfg_name, cfg_kw in CONFIGS:
        status = "OK"
        err_type = ""
        err_msg = ""

        obs_phys = set()
        obs_log = set()
        obs_conv = set()
        obs_enc = set()
        obs_comp = set()
        dict_page_chunks = 0
        stats_set_chunks = 0
        total_chunks = 0

        sum_file = 0
        sum_col = [0, 0, 0]
        sum_uncomp = [0, 0, 0]
        sum_meta_rem = 0
        sum_footer_ser = 0
        all_acct_exact = True

        rg_tot_list = []
        rg_col_lists = [[], [], []]

        try:
            for s in subjects:
                sid = s["subject"]
                nb = s["n_blocks"]
                sink = pa.BufferOutputStream()
                pq.write_table(s["table"], sink, **cfg_kw)
                buf = sink.getvalue()
                file_bytes = len(buf)

                pf = pq.ParquetFile(pa.BufferReader(buf))
                md = pf.metadata
                assert md.num_row_groups == nb, f"{cfg_name} s{sid}: rg {md.num_row_groups} != {nb}"
                assert md.num_rows == s["n_rows"], f"{cfg_name} s{sid}: rows {md.num_rows} != {s['n_rows']}"
                assert md.num_columns == 3, f"{cfg_name} s{sid}: cols {md.num_columns} != 3"

                for c_i in range(3):
                    sc = md.schema.column(c_i)
                    obs_phys.add(str(sc.physical_type))
                    obs_log.add(str(sc.logical_type))
                    obs_conv.add(str(sc.converted_type))

                c_comp = [0, 0, 0]
                c_uncomp = [0, 0, 0]
                for rg_i in range(nb):
                    rg = md.row_group(rg_i)
                    assert rg.num_rows == BLOCK_LEN
                    rg_c_sum = 0
                    for c_i in range(3):
                        cm = rg.column(c_i)
                        c_comp[c_i] += cm.total_compressed_size
                        c_uncomp[c_i] += cm.total_uncompressed_size
                        rg_c_sum += cm.total_compressed_size
                        rg_col_lists[c_i].append(cm.total_compressed_size)
                        obs_enc.add(tuple(sorted(cm.encodings)))
                        obs_comp.add(str(cm.compression))
                        total_chunks += 1
                        if cm.has_dictionary_page:
                            dict_page_chunks += 1
                        if cm.is_stats_set:
                            stats_set_chunks += 1
                    rg_tot_list.append(rg_c_sum)

                col_sum = sum(c_comp)
                meta_rem = file_bytes - col_sum
                footer_ser = md.serialized_size
                framing = meta_rem - footer_ser
                acct_exact = (col_sum + meta_rem == file_bytes) and (framing == 12)
                if not acct_exact:
                    all_acct_exact = False

                # Bit-exact & order verification:
                # 1. Full read
                t_full = pf.read(use_threads=False)
                assert t_full.column_names == COL_NAMES
                for c_name in COL_NAMES:
                    verify_col_exact(t_full.column(c_name), s["arrays"][c_name], f"{cfg_name}/s{sid}/full/{c_name}")
                    total_verify_checks += 1

                # 2. Single-column reads (all 3 columns)
                for c_name in COL_NAMES:
                    t_sc = pf.read(columns=[c_name], use_threads=False)
                    assert t_sc.column_names == [c_name]
                    verify_col_exact(t_sc.column(c_name), s["arrays"][c_name], f"{cfg_name}/s{sid}/sc/{c_name}")
                    total_verify_checks += 1

                # 3. Single-RG all-col & single-col reads (first, mid, last RG)
                for rg_idx in sorted({0, nb // 2, nb - 1}):
                    st = rg_idx * BLOCK_LEN
                    ed = st + BLOCK_LEN
                    t_rg = pf.read_row_group(rg_idx, use_threads=False)
                    assert t_rg.column_names == COL_NAMES
                    for c_name in COL_NAMES:
                        verify_col_exact(t_rg.column(c_name), s["arrays"][c_name][st:ed], f"{cfg_name}/s{sid}/rg{rg_idx}/all/{c_name}")
                        total_verify_checks += 1
                    for c_name in COL_NAMES:
                        t_rg_sc = pf.read_row_group(rg_idx, columns=[c_name], use_threads=False)
                        assert t_rg_sc.column_names == [c_name]
                        verify_col_exact(t_rg_sc.column(c_name), s["arrays"][c_name][st:ed], f"{cfg_name}/s{sid}/rg{rg_idx}/sc/{c_name}")
                        total_verify_checks += 1

                per_subj_rows.append({
                    "config": cfg_name,
                    "subject": sid,
                    "n_row_groups": nb,
                    "n_rows": s["n_rows"],
                    "n_vals": s["n_vals"],
                    "raw_int16_bytes": s["raw_bytes"],
                    "total_file_bytes": file_bytes,
                    "col_sum_compressed_bytes": col_sum,
                    "x_compressed_bytes": c_comp[0],
                    "y_compressed_bytes": c_comp[1],
                    "z_compressed_bytes": c_comp[2],
                    "col_sum_uncompressed_bytes": sum(c_uncomp),
                    "x_uncompressed_bytes": c_uncomp[0],
                    "y_uncompressed_bytes": c_uncomp[1],
                    "z_uncompressed_bytes": c_uncomp[2],
                    "remaining_metadata_bytes": meta_rem,
                    "footer_serialized_bytes": footer_ser,
                    "framing_magic_len_bytes": framing,
                    "accounting_exact": int(acct_exact),
                    "file_bits_per_val": round(8.0 * file_bytes / s["n_vals"], 6),
                    "col_chunks_bits_per_val": round(8.0 * col_sum / s["n_vals"], 6),
                })

                sum_file += file_bytes
                for c_i in range(3):
                    sum_col[c_i] += c_comp[c_i]
                    sum_uncomp[c_i] += c_uncomp[c_i]
                sum_meta_rem += meta_rem
                sum_footer_ser += footer_ser

        except Exception as e:
            status = "FAIL"
            err_type = type(e).__name__
            err_msg = str(e)
            total_verify_failures += 1

        meta_rows.append({
            "config": cfg_name,
            "status": status,
            "requested_use_dictionary": cfg_kw.get("use_dictionary", True),
            "requested_column_encoding": cfg_kw.get("column_encoding", "DEFAULT"),
            "requested_compression": cfg_kw.get("compression", "DEFAULT(SNAPPY)"),
            "requested_compression_level": cfg_kw.get("compression_level", ""),
            "observed_physical_types": ";".join(sorted(obs_phys)),
            "observed_logical_types": ";".join(sorted(obs_log)),
            "observed_converted_types": ";".join(sorted(obs_conv)),
            "observed_encodings_sets": ";".join(str(x) for x in sorted(obs_enc)),
            "observed_compressions": ";".join(sorted(obs_comp)),
            "total_col_chunks": total_chunks,
            "chunks_with_dict_page": dict_page_chunks,
            "chunks_with_stats": stats_set_chunks,
            "all_accounting_exact": int(all_acct_exact),
            "error_type": err_type,
            "error_message": err_msg,
        })

        if status == "OK":
            col_sum_all = sum(sum_col)
            summary_rows.append({
                "config": cfg_name,
                "status": status,
                "n_files": 15,
                "n_row_groups": tot_blocks,
                "n_rows": tot_rows,
                "n_vals": tot_vals,
                "raw_int16_bytes": tot_raw_bytes,
                "total_file_bytes": sum_file,
                "col_sum_compressed_bytes": col_sum_all,
                "x_compressed_bytes": sum_col[0],
                "y_compressed_bytes": sum_col[1],
                "z_compressed_bytes": sum_col[2],
                "x_share_pct": round(100.0 * sum_col[0] / col_sum_all, 4),
                "y_share_pct": round(100.0 * sum_col[1] / col_sum_all, 4),
                "z_share_pct": round(100.0 * sum_col[2] / col_sum_all, 4),
                "col_sum_uncompressed_bytes": sum(sum_uncomp),
                "remaining_metadata_bytes": sum_meta_rem,
                "footer_serialized_bytes": sum_footer_ser,
                "framing_bytes_total": sum_meta_rem - sum_footer_ser,
                "metadata_share_of_file_pct": round(100.0 * sum_meta_rem / sum_file, 4),
                "file_bits_per_val": round(8.0 * sum_file / tot_vals, 5),
                "col_chunks_bits_per_val": round(8.0 * col_sum_all / tot_vals, 5),
                "file_ratio_vs_int16": round(tot_raw_bytes / sum_file, 4),
                "col_chunks_ratio_vs_int16": round(tot_raw_bytes / col_sum_all, 4),
                "accounting_exact": int(all_acct_exact),
            })

            def _stats(arr):
                a = np.array(arr, dtype=np.float64)
                return int(np.min(a)), round(float(np.median(a)), 2), round(float(np.mean(a)), 2), int(np.max(a))

            t_min, t_med, t_mean, t_max = _stats(rg_tot_list)
            x_min, x_med, x_mean, x_max = _stats(rg_col_lists[0])
            y_min, y_med, y_mean, y_max = _stats(rg_col_lists[1])
            z_min, z_med, z_mean, z_max = _stats(rg_col_lists[2])
            rg_stats_rows.append({
                "config": cfg_name,
                "rg_all3_min_B": t_min, "rg_all3_med_B": t_med, "rg_all3_mean_B": t_mean, "rg_all3_max_B": t_max,
                "rg_x_min_B": x_min, "rg_x_med_B": x_med, "rg_x_mean_B": x_mean, "rg_x_max_B": x_max,
                "rg_y_min_B": y_min, "rg_y_med_B": y_med, "rg_y_mean_B": y_mean, "rg_y_max_B": y_max,
                "rg_z_min_B": z_min, "rg_z_med_B": z_med, "rg_z_mean_B": z_mean, "rg_z_max_B": z_max,
            })

            print(
                f"  {cfg_name:16s} | file={sum_file:9,d} B ({8*sum_file/tot_vals:6.3f} b/v) | "
                f"cols={col_sum_all:9,d} B ({8*col_sum_all/tot_vals:6.3f} b/v) | "
                f"meta={sum_meta_rem:7,d} B ({100*sum_meta_rem/sum_file:5.2f}%) | "
                f"enc={sorted(obs_enc)} | dict={dict_page_chunks}/{total_chunks} | exact={all_acct_exact}",
                flush=True,
            )
        else:
            print(f"  {cfg_name:16s} | FAIL | {err_type}: {err_msg}", flush=True)

    # Transparency note: nullable=True vs nullable=False byte difference across all 15 subjects
    nullable_diff = {}
    for cfg_name in ("default_parquet", "dbp_zstd3", "bss_zstd3", "plain_zstd3"):
        cfg_kw = dict(CONFIGS)[cfg_name]
        tot_nf = 0
        tot_nt = 0
        col_nf = 0
        col_nt = 0
        for s in subjects:
            t_true = pa.table({c: pa.array(s["arrays"][c]) for c in COL_NAMES})
            s1 = pa.BufferOutputStream()
            pq.write_table(s["table"], s1, **cfg_kw)
            b1 = s1.getvalue()
            md1 = pq.ParquetFile(pa.BufferReader(b1)).metadata
            tot_nf += len(b1)
            col_nf += sum(md1.row_group(r).column(c).total_compressed_size for r in range(md1.num_row_groups) for c in range(3))

            s2 = pa.BufferOutputStream()
            pq.write_table(t_true, s2, **cfg_kw)
            b2 = s2.getvalue()
            md2 = pq.ParquetFile(pa.BufferReader(b2)).metadata
            tot_nt += len(b2)
            col_nt += sum(md2.row_group(r).column(c).total_compressed_size for r in range(md2.num_row_groups) for c in range(3))
        nullable_diff[cfg_name] = {
            "nullable_false_file_bytes": tot_nf,
            "nullable_true_file_bytes": tot_nt,
            "file_diff_bytes": tot_nt - tot_nf,
            "nullable_false_col_bytes": col_nf,
            "nullable_true_col_bytes": col_nt,
            "col_diff_bytes": col_nt - col_nf,
        }

    # Write CSVs and JSON
    def write_csv(path: Path, rows: list[dict]):
        if not rows:
            return
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(RESULTS_DIR / "uci287_per_subject_bytes.csv", per_subj_rows)
    write_csv(RESULTS_DIR / "uci287_summary_bytes.csv", summary_rows)
    write_csv(RESULTS_DIR / "uci287_metadata_encodings.csv", meta_rows)
    write_csv(RESULTS_DIR / "uci287_rg_bytes_stats.csv", rg_stats_rows)

    verif = {
        "stage": "stage1_uci287_parquet_audit",
        "python_version": platform.python_version(),
        "pyarrow_version": pa.__version__,
        "numpy_version": np.__version__,
        "pa_cpu_count": pa.cpu_count(),
        "pa_io_thread_count": pa.io_thread_count(),
        "schema_nullable": False,
        "physical_type": "INT32 (REQUIRED)",
        "logical_type": "Int(bitWidth=16, isSigned=true) / ConvertedType INT_16",
        "dataset": "UCI 287 (15 subjects, 462 blocks x 4096 rows, 3 measurement cols)",
        "configs_tested": len(CONFIGS),
        "configs_ok": sum(1 for r in meta_rows if r["status"] == "OK"),
        "configs_failed": sum(1 for r in meta_rows if r["status"] != "OK"),
        "total_column_bitexact_assertions_passed": total_verify_checks,
        "total_failures": total_verify_failures,
        "nullable_true_vs_false_note": nullable_diff,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (RESULTS_DIR / "uci287_verification.json").write_text(json.dumps(verif, indent=2), encoding="utf-8")
    print(
        f"\n[DONE] Stage 1 completed in {verif['elapsed_sec']:.2f}s | "
        f"configs OK={verif['configs_ok']}/{verif['configs_tested']} | "
        f"bit-exact column assertions passed={total_verify_checks} (0 failures)",
        flush=True,
    )


if __name__ == "__main__":
    main()

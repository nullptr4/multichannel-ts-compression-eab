"""
R25 Stage 1: Real Bit-Packed Path Serialization & Bit-Exact Decoding Verification.

Strictly writes ONLY inside real/r25/ (relative paths, offline-package compatible).
Single-threaded local CPU only. Zero downloads, zero installs, zero external requests.

Phases:
  --phase s32       : Stage 0 codec audit + Priority S=32 on Chest (462), ECG-41 (1,312),
                      and Supplemental Original 3 ECG Test Records (200/203/205, 96 blocks).
  --phase remaining : Remaining 9 intervals [8, 16, 64, 128, 256, 512, 1024, 2048, 4096]
                      on Chest (462) and ECG-41 (1,312).
  --phase all       : Runs both s32 and remaining, merges all 10 intervals, and verifies
                      100% block-by-block alignment with R22 (17,740 rows) & ecg_control (96 rows).

Usage (from repo or offline-package root):
  python -X utf8 real/r25/scripts/run_r25_packed_paths.py --phase s32
  python -X utf8 real/r25/scripts/run_r25_packed_paths.py --phase all
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import struct
import sys
import time
import zipfile
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numba
numba.set_num_threads(1)
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
R25_DIR = SCRIPT_DIR.parent
REAL_DIR = R25_DIR.parent
ROOT_DIR = REAL_DIR.parent
RESULTS_DIR = R25_DIR / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
LOGS_DIR = R25_DIR / "logs"

for d in (RESULTS_DIR, CKPT_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

for p in (
    str(SCRIPT_DIR),
    str(REAL_DIR / "r15" / "scripts"),
    str(REAL_DIR / "r02" / "scripts"),
    str(REAL_DIR / "scripts"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import task3_eval_mitbih as r02
from task3_download_mitbih import sha256_file, verify_wfdb_record
from slc_codecs import _viterbi_lag_path
import r25_packed_codec as rc25

BLOCK_T = 4096
DP_C = 6.0
DP_J = 15.0

ALL_SEGS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
PRIORITY_SEGS = [32]
REMAINING_SEGS = [8, 16, 64, 128, 256, 512, 1024, 2048, 4096]

EXPECTED_ECG41_SHA256 = "af67b88cb8c32660396ec4ae9723b42253362817c6cc08157e7363f5f638ba4f"
EXPECTED_CHEST_SHA256 = "4b24cd72a3279997d096f051e0e5fff34a2e6f4b0202baecbb68976237812628"
ORIG_ECG3_RECORDS = ["200", "203", "205"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------
# Data Loaders (Strictly Read-Only, Exact R22 & R02/audit Order)
# ---------------------------------------------------------------------------

def load_chest_r22():
    """Load exact R22/R15 15-subject 462-block UCI 287 chest workload."""
    uci_zip = REAL_DIR / "r08" / "data" / "uci_287_raw.zip"
    items = []
    h = hashlib.sha256()
    gidx = 0
    with zipfile.ZipFile(uci_zip) as z:
        for sid in range(1, 16):
            p, = [n for n in z.namelist() if Path(n).name == f"{sid}.csv"]
            with z.open(p) as f:
                arr = np.loadtxt(f, dtype=np.int16, delimiter=",", usecols=(1, 2, 3)).T
            nb = arr.shape[1] // BLOCK_T
            for j in range(nb):
                x = np.ascontiguousarray(arr[:, BLOCK_T * j : BLOCK_T * (j + 1)], dtype=np.int16)
                assert x.shape == (3, BLOCK_T) and x.dtype == np.int16
                raw_b = x.tobytes()
                h.update(raw_b)
                items.append({
                    "dataset": "chest",
                    "dataset_config_id": rc25.PACKED_MODE_SPECS[rc25.MODE_PACK_IDX_CHEST]["dataset_config_id"],
                    "pack_mode": rc25.MODE_PACK_IDX_CHEST,
                    "cand_exp": rc25.CAND_CHEST_EXP,
                    "unit_id": str(sid),
                    "block_global_idx": gidx,
                    "unit_block_idx": j,
                    "start_sample": BLOCK_T * j,
                    "x": x,
                    "raw_sha256": sha256_bytes(raw_b),
                })
                gidx += 1
    assert len(items) == 462
    sha = h.hexdigest()
    assert sha == EXPECTED_CHEST_SHA256, f"Chest SHA mismatch: {sha} != {EXPECTED_CHEST_SHA256}"
    return items, sha


def load_ecg41_r22():
    """Load exact R22/R21 41-record 1,312-block held-out MIT-BIH ECG workload."""
    npz_path = REAL_DIR / "r21" / "data" / "blocks_int16.npz"
    npz = np.load(npz_path, allow_pickle=False)
    X = np.ascontiguousarray(npz["X"], dtype=np.int16)
    records = [str(r) for r in npz["record"]]
    rec_blk_idxs = [int(i) for i in npz["record_block_idx"]]
    start_samples = [int(i) for i in npz["start_sample"]]

    assert X.shape == (1312, 2, BLOCK_T)
    sha = hashlib.sha256(X.tobytes()).hexdigest()
    assert sha == EXPECTED_ECG41_SHA256, f"ECG-41 SHA mismatch: {sha} != {EXPECTED_ECG41_SHA256}"

    items = []
    for idx in range(len(records)):
        x = np.ascontiguousarray(X[idx], dtype=np.int16)
        items.append({
            "dataset": "ECG",
            "dataset_config_id": rc25.PACKED_MODE_SPECS[rc25.MODE_PACK_IDX_ECG]["dataset_config_id"],
            "pack_mode": rc25.MODE_PACK_IDX_ECG,
            "cand_exp": rc25.CAND_ECG_EXP,
            "unit_id": records[idx],
            "block_global_idx": idx,
            "unit_block_idx": rec_blk_idxs[idx],
            "start_sample": start_samples[idx],
            "x": x,
            "raw_sha256": sha256_bytes(x.tobytes()),
        })
    return items, sha


def load_ecg3_orig():
    """
    Load exact 3 original MIT-BIH ECG test records (200, 203, 205), 32 blocks each = 96 blocks,
    matching audit/ecg_control.py & R02/R15 bit-for-bit, verifying official SHA256SUMS & WFDB checksums.
    """
    mitdb_dir = REAL_DIR / "r02" / "data" / "mitdb"
    sha_map = {}
    with (mitdb_dir / "SHA256SUMS.txt").open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                sha_map[parts[1]] = parts[0]

    file_checks = {}
    items = []
    h = hashlib.sha256()
    gidx = 0
    for rec in ORIG_ECG3_RECORDS:
        for ext in (".hea", ".dat"):
            fname = f"{rec}{ext}"
            fpath = mitdb_dir / fname
            actual_sha = sha256_file(str(fpath))
            expected_sha = sha_map[fname]
            assert actual_sha == expected_sha, f"Official SHA256 mismatch for {fname}: {actual_sha} != {expected_sha}"
            file_checks[fname] = actual_sha

        _, sig = verify_wfdb_record(str(mitdb_dir / f"{rec}.hea"), str(mitdb_dir / f"{rec}.dat"))
        T_tot = sig.shape[1]
        n_blocks = 32
        stride = (T_tot - BLOCK_T) // (n_blocks - 1)
        assert stride >= BLOCK_T
        for bi in range(n_blocks):
            st = bi * stride
            x = np.ascontiguousarray(sig[:, st : st + BLOCK_T], dtype=np.int16)
            assert x.shape == (2, BLOCK_T) and x.dtype == np.int16
            raw_b = x.tobytes()
            h.update(raw_b)
            items.append({
                "dataset": "ECG3_orig",
                "dataset_config_id": rc25.PACKED_MODE_SPECS[rc25.MODE_PACK_IDX_ECG]["dataset_config_id"],
                "pack_mode": rc25.MODE_PACK_IDX_ECG,
                "cand_exp": rc25.CAND_ECG_EXP,
                "unit_id": rec,
                "block_global_idx": gidx,
                "unit_block_idx": bi,
                "start_sample": st,
                "x": x,
                "raw_sha256": sha256_bytes(raw_b),
            })
            gidx += 1
    assert len(items) == 96
    return items, h.hexdigest(), file_checks


# ---------------------------------------------------------------------------
# Stage 0: Codec Unit Tests, Bit-Packing Parity & Hierarchical Cost Parity
# ---------------------------------------------------------------------------

def run_codec_and_parity_audit(chest_items, ecg41_items, log):
    log("--- Stage 0: Bit-Packed Codec Audit, Zero-Pad Rejection & Hierarchical Cost Parity ---")
    rng = np.random.default_rng(20261225)
    mode_audit = {}

    for mode_id, spec in rc25.PACKED_MODE_SPECS.items():
        bits = spec["bits_per_decision"]
        table = spec["candidates"]
        M = spec["n_candidates"]
        interval_checks = {}
        for S in ALL_SEGS:
            K = BLOCK_T // S
            cases = {
                "all_min": np.full(K, table[0], dtype=np.int32),
                "all_max": np.full(K, table[-1], dtype=np.int32),
                "alt_ends": np.array([table[-1] if (k & 1) else table[0] for k in range(K)], dtype=np.int32),
                "cyclic": np.array([table[k % M] for k in range(K)], dtype=np.int32),
                "random": table[rng.integers(0, M, size=K)].astype(np.int32),
            }
            expected_len = 1 + (K * bits + 7) // 8
            for cname, path in cases.items():
                # 1. Numba pack vs pure-Python reference pack byte-for-byte parity
                idx = spec["lag_to_idx"][path]
                py_payload = rc25.pack_indices_lsb_py(idx, bits)
                side_pack = rc25.encode_packed_path_only(path, mode_id)
                assert len(side_pack) == expected_len
                assert side_pack[0] == mode_id
                assert side_pack[1:] == py_payload, f"Numba vs Python pack mismatch mode={mode_id} S={S} {cname}"

                # 2. Pure-Python unpack and Numba R25 decode parity
                py_idx = rc25.unpack_indices_lsb_py(side_pack[1:], K, bits)
                assert np.array_equal(idx, py_idx)
                dec_path = rc25.decode_path_r25(side_pack, K)
                assert np.array_equal(path, dec_path)

            # 3. Trailing non-zero padding bit rejection test (whenever K*bits not multiple of 8)
            rem_tail = (K * bits) & 7
            pad_rejected = None
            if rem_tail != 0:
                good = bytearray(rc25.encode_packed_path_only(cases["all_min"], mode_id))
                good[-1] |= (1 << rem_tail)
                try:
                    rc25.decode_path_r25(bytes(good), K)
                    raise AssertionError(f"Non-zero padding bit NOT rejected for mode=0x{mode_id:02x} K={K}")
                except ValueError:
                    pad_rejected = True
            interval_checks[str(S)] = {
                "K": K,
                "packed_bytes": expected_len,
                "tail_pad_bits": (8 - rem_tail) if rem_tail != 0 else 0,
                "nonzero_pad_rejected": pad_rejected,
            }
        mode_audit[f"0x{mode_id:02x}"] = {
            "mode_id": mode_id,
            "dataset_config_id": spec["dataset_config_id"],
            "n_candidates": M,
            "bits_per_decision": bits,
            "intervals": interval_checks,
        }

    # Tie-breaking verification: if len(side_pack) == len(side_old), must keep side_old!
    # Also verify hierarchical cost aggregation from S=8 vs direct _int_segment_costs(S) on real blocks.
    sample_blocks = [
        chest_items[0],
        chest_items[200],
        ecg41_items[0],
        ecg41_items[1210],
    ]
    parity_ok = 0
    for it in sample_blocks:
        x = it["x"]
        cand = it["cand_exp"]
        c8 = r02._int_segment_costs(x, cand, 8).sum(axis=1)
        for S in ALL_SEGS:
            K = BLOCK_T // S
            agg = np.ascontiguousarray(c8.reshape(K, S // 8, -1).sum(axis=1))
            direct = r02._int_segment_costs(x, cand, S).sum(axis=1)
            assert np.array_equal(agg, direct)
            parity_ok += 1

    audit = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "numba_threads": int(numba.get_num_threads()),
        "packed_modes": mode_audit,
        "hierarchical_parity_points_passed": parity_ok,
        "status": "PASS",
    }
    audit_path = RESULTS_DIR / "r25_codec_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[AUDIT] Stage 0 passed (all 3 packed modes x 10 intervals + pad rejection + {parity_ok} parity checks) -> {audit_path}")
    return audit


# ---------------------------------------------------------------------------
# Per-Block Real Serialization & Bit-Exact Decoding
# ---------------------------------------------------------------------------

def evaluate_block_intervals(item: dict, seg_lens: list):
    """
    For one block across `seg_lens`, actually serialize and bit-exact decode ALL 8 bitstreams:
      {bin, exp} x {old (R22), new (R25 with bit-packed option)} x {pre_fb, post_fb}.
    Never infers lengths without creating and decoding the actual bytes.
    """
    x = item["x"]
    C, T = x.shape
    cand_exp = item["cand_exp"]
    pack_mode = item["pack_mode"]

    # Shared fixed-difference fallback residuals (invariant across seg_len)
    d1 = r02._encode_delta1_i16(x)
    d2 = r02._encode_delta2_i16(x)
    res_d1 = r02.encode_int_residuals(d1, r02.ENT_BITLEN_HUFF)
    res_d2 = r02.encode_int_residuals(d2, r02.ENT_BITLEN_HUFF)

    # Exact fine-grid cost scan at base_seg = min(seg_lens)
    base_seg = min(seg_lens)
    costs_base_sum = r02._int_segment_costs(x, cand_exp, base_seg).sum(axis=1)

    rows = []
    n_decodes = 0
    for seg_len in seg_lens:
        K = T // seg_len
        factor = seg_len // base_seg
        if factor == 1:
            costs_exp_sum = costs_base_sum
        else:
            costs_exp_sum = np.ascontiguousarray(costs_base_sum.reshape(K, factor, -1).sum(axis=1))
        costs_bin_sum = np.ascontiguousarray(costs_exp_sum[:, :2])

        sh_bin = _viterbi_lag_path(costs_bin_sum, rc25.CAND_BIN, DP_C, DP_J)
        sh_exp = _viterbi_lag_path(costs_exp_sum, cand_exp, DP_C, DP_J)
        same_path = bool(np.array_equal(sh_bin, sh_exp))

        # Exact R22 fallback blobs carrying this seg_len in the 18B header
        hdr_d1 = struct.pack("<4sBBHIHI", r02.MAGIC_INT, r02.INT_M_DELTA1, r02.ENT_BITLEN_HUFF, C, T, seg_len, 0)
        hdr_d2 = struct.pack("<4sBBHIHI", r02.MAGIC_INT, r02.INT_M_DELTA2, r02.ENT_BITLEN_HUFF, C, T, seg_len, 0)
        blob_d1 = hdr_d1 + res_d1
        blob_d2 = hdr_d2 + res_d2

        # --- Local 2-order (`bin`) ---
        b_path = rc25.encode_path_old_and_new(sh_bin, pack_mode)
        d_bin = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_bin.reshape(1, K), (C, K)).copy(), seg_len)
        res_bin = r02.encode_int_residuals(d_bin, r02.ENT_BITLEN_HUFF)

        blob_bin_old_pre = rc25.pack_sli2_shared_huff(C, T, seg_len, b_path["side_old"], res_bin)
        blob_bin_new_pre = rc25.pack_sli2_shared_huff(C, T, seg_len, b_path["side_new"], res_bin)
        blob_bin_old_post, bin_old_fb = rc25.select_with_fb(blob_bin_old_pre, blob_d1, blob_d2)
        blob_bin_new_post, bin_new_fb = rc25.select_with_fb(blob_bin_new_pre, blob_d1, blob_d2)

        tag = f"{item['dataset']}:{item['unit_id']}:{item['unit_block_idx']}:S{seg_len}"
        rc25.assert_raw_bytes_exact(x, rc25.decode_int_block_r25(blob_bin_old_pre), f"{tag}:bin_old_pre")
        rc25.assert_raw_bytes_exact(x, rc25.decode_int_block_r25(blob_bin_old_post), f"{tag}:bin_old_post")
        rc25.assert_raw_bytes_exact(x, rc25.decode_int_block_r25(blob_bin_new_pre), f"{tag}:bin_new_pre")
        rc25.assert_raw_bytes_exact(x, rc25.decode_int_block_r25(blob_bin_new_post), f"{tag}:bin_new_post")
        n_decodes += 4

        # --- Expanded (`exp`) ---
        # Always construct & verify exp path explicitly (even when n_long == 0 -> uses 1-bit mode 0x10!)
        e_path = rc25.encode_path_old_and_new(sh_exp, pack_mode)
        if same_path:
            res_exp = res_bin
            assert e_path["side_old"] == b_path["side_old"]
            assert e_path["side_pack"] == b_path["side_pack"]
            assert e_path["side_new"] == b_path["side_new"]
        else:
            d_exp = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_exp.reshape(1, K), (C, K)).copy(), seg_len)
            res_exp = r02.encode_int_residuals(d_exp, r02.ENT_BITLEN_HUFF)

        blob_exp_old_pre = rc25.pack_sli2_shared_huff(C, T, seg_len, e_path["side_old"], res_exp)
        blob_exp_new_pre = rc25.pack_sli2_shared_huff(C, T, seg_len, e_path["side_new"], res_exp)
        blob_exp_old_post, exp_old_fb = rc25.select_with_fb(blob_exp_old_pre, blob_d1, blob_d2)
        blob_exp_new_post, exp_new_fb = rc25.select_with_fb(blob_exp_new_pre, blob_d1, blob_d2)

        rc25.assert_raw_bytes_exact(x, rc25.decode_int_block_r25(blob_exp_old_pre), f"{tag}:exp_old_pre")
        rc25.assert_raw_bytes_exact(x, rc25.decode_int_block_r25(blob_exp_old_post), f"{tag}:exp_old_post")
        rc25.assert_raw_bytes_exact(x, rc25.decode_int_block_r25(blob_exp_new_pre), f"{tag}:exp_new_pre")
        rc25.assert_raw_bytes_exact(x, rc25.decode_int_block_r25(blob_exp_new_post), f"{tag}:exp_new_post")
        n_decodes += 4

        # Exact byte accounting assertions
        assert len(blob_bin_old_pre) == 18 + len(b_path["side_old"]) + len(res_bin)
        assert len(blob_bin_new_pre) == 18 + len(b_path["side_new"]) + len(res_bin)
        assert len(blob_exp_old_pre) == 18 + len(e_path["side_old"]) + len(res_exp)
        assert len(blob_exp_new_pre) == 18 + len(e_path["side_new"]) + len(res_exp)

        bin_old_post_side = len(b_path["side_old"]) if bin_old_fb == 0 else 0
        bin_new_post_side = len(b_path["side_new"]) if bin_new_fb == 0 else 0
        exp_old_post_side = len(e_path["side_old"]) if exp_old_fb == 0 else 0
        exp_new_post_side = len(e_path["side_new"]) if exp_new_fb == 0 else 0

        rows.append({
            "dataset": item["dataset"],
            "dataset_config_id": item["dataset_config_id"],
            "unit_id": item["unit_id"],
            "block_global_idx": item["block_global_idx"],
            "unit_block_idx": item["unit_block_idx"],
            "start_sample": item["start_sample"],
            "C": C,
            "T": T,
            "raw_bytes": int(x.nbytes),
            "seg_len": seg_len,
            "K": K,
            "huff_d1_bytes": len(blob_d1),
            "huff_d2_bytes": len(blob_d2),
            "same_path_bin_exp": int(same_path),
            # bin path & totals
            "bin_path_type": b_path["path_type"],
            "bin_n_long": b_path["n_long"],
            "bin_old_side_bytes": len(b_path["side_old"]),
            "bin_old_side_mode": b_path["old_mode"],
            "bin_pack_cand_bytes": len(b_path["side_pack"]),
            "bin_pack_cand_mode": b_path["pack_mode"],
            "bin_new_pre_side_bytes": len(b_path["side_new"]),
            "bin_new_side_mode": b_path["new_mode"],
            "bin_used_packed": b_path["used_packed"],
            "bin_res_bytes": len(res_bin),
            "bin_old_pre_total_bytes": len(blob_bin_old_pre),
            "bin_old_post_total_bytes": len(blob_bin_old_post),
            "bin_old_post_side_bytes": bin_old_post_side,
            "bin_old_fb_code": bin_old_fb,
            "bin_new_pre_total_bytes": len(blob_bin_new_pre),
            "bin_new_post_total_bytes": len(blob_bin_new_post),
            "bin_new_post_side_bytes": bin_new_post_side,
            "bin_new_fb_code": bin_new_fb,
            # exp path & totals
            "exp_path_type": e_path["path_type"],
            "exp_n_long": e_path["n_long"],
            "exp_old_side_bytes": len(e_path["side_old"]),
            "exp_old_side_mode": e_path["old_mode"],
            "exp_pack_cand_bytes": len(e_path["side_pack"]),
            "exp_pack_cand_mode": e_path["pack_mode"],
            "exp_new_pre_side_bytes": len(e_path["side_new"]),
            "exp_new_side_mode": e_path["new_mode"],
            "exp_used_packed": e_path["used_packed"],
            "exp_res_bytes": len(res_exp),
            "exp_old_pre_total_bytes": len(blob_exp_old_pre),
            "exp_old_post_total_bytes": len(blob_exp_old_post),
            "exp_old_post_side_bytes": exp_old_post_side,
            "exp_old_fb_code": exp_old_fb,
            "exp_new_pre_total_bytes": len(blob_exp_new_pre),
            "exp_new_post_total_bytes": len(blob_exp_new_post),
            "exp_new_post_side_bytes": exp_new_post_side,
            "exp_new_fb_code": exp_new_fb,
            # Checksums (raw block + serialized bitstreams)
            "raw_sha256": item["raw_sha256"],
            "bin_old_post_sha256": sha256_bytes(blob_bin_old_post),
            "bin_new_pre_sha256": sha256_bytes(blob_bin_new_pre),
            "bin_new_post_sha256": sha256_bytes(blob_bin_new_post),
            "exp_old_post_sha256": sha256_bytes(blob_exp_old_post),
            "exp_new_pre_sha256": sha256_bytes(blob_exp_new_pre),
            "exp_new_post_sha256": sha256_bytes(blob_exp_new_post),
            "bit_exact_ok": 1,
        })
    return rows, n_decodes


def run_dataset_phase(dataset_tag: str, items: list, phase_name: str, seg_lens: list, log):
    units_order = []
    by_unit = {}
    for it in items:
        uid = it["unit_id"]
        if uid not in by_unit:
            units_order.append(uid)
            by_unit[uid] = []
        by_unit[uid].append(it)

    all_rows = []
    total_decodes = 0
    t0 = time.perf_counter()
    for ui, uid in enumerate(units_order, 1):
        ckpt_path = CKPT_DIR / f"{dataset_tag}_{phase_name}_unit_{uid}.json"
        if ckpt_path.exists():
            data = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if data.get("seg_lens") == seg_lens and len(data.get("rows", [])) == len(by_unit[uid]) * len(seg_lens):
                all_rows.extend(data["rows"])
                total_decodes += int(data.get("n_decodes", 0))
                continue

        unit_rows = []
        unit_decodes = 0
        for it in by_unit[uid]:
            r, nd = evaluate_block_intervals(it, seg_lens)
            unit_rows.extend(r)
            unit_decodes += nd

        tmp = ckpt_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({
            "dataset_tag": dataset_tag,
            "phase": phase_name,
            "unit_id": uid,
            "seg_lens": seg_lens,
            "n_blocks": len(by_unit[uid]),
            "n_decodes": unit_decodes,
            "rows": unit_rows,
        }), encoding="utf-8")
        tmp.replace(ckpt_path)

        all_rows.extend(unit_rows)
        total_decodes += unit_decodes
        if ui % 5 == 0 or ui == len(units_order):
            el = time.perf_counter() - t0
            log(f"  [{dataset_tag}][{phase_name}] {ui}/{len(units_order)} units done (unit={uid}, {el:.1f}s, decodes={total_decodes:,})")

    return all_rows, total_decodes


# ---------------------------------------------------------------------------
# Strict Alignment Checks Against R22 and audit/ecg_control.csv
# ---------------------------------------------------------------------------

def verify_alignment_r22(dataset_name: str, rows: list, r22_csv_path: Path, log):
    ref = {}
    with r22_csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ref[(int(r["block_global_idx"]), int(r["seg_len"]))] = r

    checked = 0
    for r in rows:
        key = (r["block_global_idx"], r["seg_len"])
        rr = ref[key]
        assert r["unit_id"] == rr["unit_id"]
        assert r["unit_block_idx"] == int(rr["unit_block_idx"])
        assert r["huff_d1_bytes"] == int(rr["huff_d1_bytes"])
        assert r["huff_d2_bytes"] == int(rr["huff_d2_bytes"])
        assert r["same_path_bin_exp"] == int(rr["same_path_bin_exp"])
        assert r["bin_old_side_bytes"] == int(rr["bin_pre_side_bytes"])
        assert r["bin_old_side_mode"] == int(rr["bin_side_mode"])
        assert r["bin_res_bytes"] == int(rr["bin_pre_res_bytes"])
        assert r["bin_old_pre_total_bytes"] == int(rr["bin_pre_total_bytes"])
        assert r["bin_old_post_total_bytes"] == int(rr["bin_post_total_bytes"])
        assert r["bin_old_post_side_bytes"] == int(rr["bin_post_side_bytes"])
        assert r["bin_old_fb_code"] == int(rr["bin_fb_code"])
        assert r["exp_n_long"] == int(rr["exp_n_seg_long"])
        assert r["exp_old_side_bytes"] == int(rr["exp_pre_side_bytes"])
        assert r["exp_old_side_mode"] == int(rr["exp_side_mode"])
        assert r["exp_res_bytes"] == int(rr["exp_pre_res_bytes"])
        assert r["exp_old_pre_total_bytes"] == int(rr["exp_pre_total_bytes"])
        assert r["exp_old_post_total_bytes"] == int(rr["exp_post_total_bytes"])
        assert r["exp_old_post_side_bytes"] == int(rr["exp_post_side_bytes"])
        assert r["exp_old_fb_code"] == int(rr["exp_fb_code"])
        checked += 1

    log(f"[R22 ALIGN {dataset_name}] {checked:,}/{len(rows):,} rows 100% EXACT MATCH with {r22_csv_path.name}")


def verify_alignment_ecg3(rows: list, log):
    ref_path = ROOT_DIR / "audit" / "ecg_control.csv"
    if not ref_path.exists():
        ref_path = ROOT_DIR / "expected" / "ecg_control.csv"
    ref = {}
    with ref_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["mode"] == "shared" and r["record"] in ORIG_ECG3_RECORDS and r["set"] in ("binary", "full"):
                ref[(r["record"], int(r["block"]), r["set"])] = r

    assert len(rows) == 96
    for r in rows:
        rb = ref[(r["unit_id"], r["unit_block_idx"], "binary")]
        re = ref[(r["unit_id"], r["unit_block_idx"], "full")]
        base_min = 1 + min(r["huff_d1_bytes"], r["huff_d2_bytes"])
        assert base_min == int(rb["base"]) == int(re["base"])
        assert r["bin_old_post_total_bytes"] == int(rb["size"])
        assert r["bin_old_post_side_bytes"] == int(rb["side"])
        assert r["exp_old_post_total_bytes"] == int(re["size"])
        assert r["exp_old_post_side_bytes"] == int(re["side"])
        assert r["exp_n_long"] == int(re["used_lags_gt1"])

    old_bin_tot = sum(r["bin_old_post_total_bytes"] for r in rows)
    old_exp_tot = sum(r["exp_old_post_total_bytes"] for r in rows)
    new_bin_tot = sum(r["bin_new_post_total_bytes"] for r in rows)
    new_exp_tot = sum(r["exp_new_post_total_bytes"] for r in rows)
    assert old_bin_tot == 407296 and old_exp_tot == 407317, f"ECG3 old mismatch: {old_bin_tot}, {old_exp_tot}"
    log(
        f"[ECG3 ALIGN] 96/96 blocks 100% EXACT MATCH with {ref_path.name} | "
        f"OLD post: bin={old_bin_tot:,}, exp={old_exp_tot:,}, diff={old_bin_tot - old_exp_tot:+d} B | "
        f"NEW post: bin={new_bin_tot:,}, exp={new_exp_tot:,}, diff={new_bin_tot - new_exp_tot:+d} B"
    )


def write_csv(path: Path, rows: list):
    rows_sorted = sorted(rows, key=lambda r: (r["block_global_idx"], r["seg_len"]))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_sorted[0].keys()))
        w.writeheader()
        w.writerows(rows_sorted)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["s32", "remaining", "all"], default="all")
    args = ap.parse_args()

    t0 = time.perf_counter()
    log_lines = []

    def log(msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log(f"=== R25 Stage 1: Real Bit-Packed Shared Path Serialization (phase={args.phase}) ===")
    log(f"Env: Python={platform.python_version()}, NumPy={np.__version__}, Numba={numba.__version__} (threads={numba.get_num_threads()})")

    chest_items, chest_sha = load_chest_r22()
    ecg41_items, ecg41_sha = load_ecg41_r22()
    ecg3_items, ecg3_sha, ecg3_files = load_ecg3_orig()
    log(f"[DATA] Chest: 462 blks (15 subj), sha256={chest_sha[:16]}...")
    log(f"[DATA] ECG-41: 1,312 blks (41 rec), sha256={ecg41_sha[:16]}...")
    log(f"[DATA] ECG-3 orig (200/203/205): 96 blks (3 rec), sha256={ecg3_sha[:16]}..., 6/6 official SHA256 verified")

    run_codec_and_parity_audit(chest_items, ecg41_items, log)

    r22_chest_csv = REAL_DIR / "r22" / "results" / "r22_chest_per_block_all10.csv"
    r22_ecg_csv = REAL_DIR / "r22" / "results" / "r22_ecg_per_block_all10.csv"

    total_decodes = 0
    chest_s32_rows, ecg41_s32_rows, ecg3_s32_rows = [], [], []
    chest_rem_rows, ecg41_rem_rows = [], []

    if args.phase in ("s32", "all"):
        log("\n--- Phase 's32': Priority S=32 on Chest (462), ECG-41 (1,312), ECG-3 orig (96) ---")
        chest_s32_rows, d1 = run_dataset_phase("chest", chest_items, "s32", PRIORITY_SEGS, log)
        ecg41_s32_rows, d2 = run_dataset_phase("ecg41", ecg41_items, "s32", PRIORITY_SEGS, log)
        ecg3_s32_rows, d3 = run_dataset_phase("ecg3_orig", ecg3_items, "s32", PRIORITY_SEGS, log)
        total_decodes += d1 + d2 + d3

        verify_alignment_r22("chest_s32", chest_s32_rows, r22_chest_csv, log)
        verify_alignment_r22("ecg41_s32", ecg41_s32_rows, r22_ecg_csv, log)
        verify_alignment_ecg3(ecg3_s32_rows, log)

        write_csv(RESULTS_DIR / "r25_chest_s32_per_block.csv", chest_s32_rows)
        write_csv(RESULTS_DIR / "r25_ecg41_s32_per_block.csv", ecg41_s32_rows)
        write_csv(RESULTS_DIR / "r25_ecg3_orig_s32_per_block.csv", ecg3_s32_rows)

        # Print immediate S=32 snapshot
        for tag, rlist in [("Chest S=32", chest_s32_rows), ("ECG-41 S=32", ecg41_s32_rows), ("ECG-3 orig S=32", ecg3_s32_rows)]:
            ob = sum(r["bin_old_post_total_bytes"] for r in rlist)
            oe = sum(r["exp_old_post_total_bytes"] for r in rlist)
            nb = sum(r["bin_new_post_total_bytes"] for r in rlist)
            ne = sum(r["exp_new_post_total_bytes"] for r in rlist)
            o_opt = sum(max(0, r["bin_old_post_total_bytes"] - r["exp_old_post_total_bytes"]) for r in rlist)
            n_opt = sum(max(0, r["bin_new_post_total_bytes"] - r["exp_new_post_total_bytes"]) for r in rlist)
            log(
                f"  [S=32 POST] {tag}: "
                f"OLD bin={ob:,} exp={oe:,} repl={ob-oe:+d} opt={o_opt:+d} | "
                f"NEW bin={nb:,} exp={ne:,} repl={nb-ne:+d} opt={n_opt:+d}"
            )

    if args.phase in ("remaining", "all"):
        log("\n--- Phase 'remaining': 9 intervals [8, 16, 64, 128, 256, 512, 1024, 2048, 4096] ---")
        chest_rem_rows, d4 = run_dataset_phase("chest", chest_items, "remaining", REMAINING_SEGS, log)
        ecg41_rem_rows, d5 = run_dataset_phase("ecg41", ecg41_items, "remaining", REMAINING_SEGS, log)
        total_decodes += d4 + d5

        verify_alignment_r22("chest_rem", chest_rem_rows, r22_chest_csv, log)
        verify_alignment_r22("ecg41_rem", ecg41_rem_rows, r22_ecg_csv, log)

    if args.phase == "all":
        chest_all = chest_s32_rows + chest_rem_rows
        ecg41_all = ecg41_s32_rows + ecg41_rem_rows
        assert len(chest_all) == 462 * 10
        assert len(ecg41_all) == 1312 * 10
        verify_alignment_r22("chest_all10", chest_all, r22_chest_csv, log)
        verify_alignment_r22("ecg41_all10", ecg41_all, r22_ecg_csv, log)
        write_csv(RESULTS_DIR / "r25_chest_per_block_all10.csv", chest_all)
        write_csv(RESULTS_DIR / "r25_ecg41_per_block_all10.csv", ecg41_all)
        log(f"[CSV] Wrote r25_chest_per_block_all10.csv ({len(chest_all):,} rows) and r25_ecg41_per_block_all10.csv ({len(ecg41_all):,} rows)")

    elapsed = time.perf_counter() - t0
    log(f"[DONE] phase={args.phase} finished in {elapsed:.1f}s | total bit-exact decodes={total_decodes:,}")
    log_file = LOGS_DIR / ("run_r25_s32.log" if args.phase == "s32" else "run_r25_all.log")
    log_file.write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

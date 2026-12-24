"""
R17 Full Experiment Runner:
  Shared File-Level FLAC Decoding Header Container Verification, Re-Selection,
  24-File Build & Bit-Exact Independent Decode, Range-Query Verification,
  +4B/+16B Integrity Cost Sensitivity, and 0..86B Per-Block Overhead Sweep.

Strictly local CPU, single-threaded numerical libraries, zero external calls/installs/delegation.
Writes ONLY under real/r17/. All paths resolved relative to repository root.
Does NOT repeat timing benchmarks.
"""

import csv
import hashlib
import json
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numba
import numpy as np
import soundfile as sf

R17_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R17_DIR.parent
ROOT_DIR = REAL_DIR.parent
R16_DIR = REAL_DIR / "r16"

SCRIPTS_DIR = R17_DIR / "scripts"
RESULTS_DIR = R17_DIR / "results"
FILES_DIR = R17_DIR / "files"
LOGS_DIR = R17_DIR / "logs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FILES_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(R16_DIR / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r15" / "scripts"))

import r15_codecs as r15
import r16_container as r16c
import r17_container as r17c

DATASETS = ["ECG", "chest"]
SUB_SIZES = [512, 1024, 2048, 4096]
STRATEGIES = ["flac_l8", "strategy_a", "strategy_b"]
Q_LENS = [32, 512, 4096]


def log_msg(fp, msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    fp.write(line + "\n")
    fp.flush()


def compute_stats_from_billing(rows: list, delta: int) -> dict:
    """
    Compute exact Strategy A/B selection and concentration metrics from per-subblock billing
    assuming FLAC carries `delta` bytes of per-block overhead above raw FLAC frame bytes.
    Deterministic tie-break matches R15/R16:
      flac_l8 -> rice_bin_32 -> huff_bin_32 -> rice_exp_32 -> huff_exp_32 (strict `<`).
    """
    n_sub = len(rows)
    total_raw = 0
    total_flac = 0
    total_a = 0
    total_b = 0
    win_sub = 0
    flac_a_wins = 0
    flac_b_wins = 0
    a_mode_counts = defaultdict(int)
    b_mode_counts = defaultdict(int)

    gains = []
    parent_gains = defaultdict(int)
    subj_gains = defaultdict(int)
    subj_wins = defaultdict(int)
    subj_subs = defaultdict(int)

    for r in rows:
        hb = r["huff_bin_bytes"]
        rb = r["rice_bin_bytes"]
        ff = r["flac_frame_bytes"] + delta
        he = r["huff_exp_bytes"]
        re = r["rice_exp_bytes"]

        # Strategy A (3-way + 1B outer mode tag)
        a_best = ff
        a_mode = "flac_l8"
        if rb < a_best:
            a_best = rb
            a_mode = "rice_bin_32"
        if hb < a_best:
            a_best = hb
            a_mode = "huff_bin_32"

        # Strategy B (5-way + 1B outer mode tag)
        b_best = a_best
        b_mode = a_mode
        if re < b_best:
            b_best = re
            b_mode = "rice_exp_32"
        if he < b_best:
            b_best = he
            b_mode = "huff_exp_32"

        a_len = 1 + a_best
        b_len = 1 + b_best
        g = a_len - b_len

        total_raw += r["raw_bytes"]
        total_flac += ff
        total_a += a_len
        total_b += b_len
        gains.append(g)

        a_mode_counts[a_mode] += 1
        b_mode_counts[b_mode] += 1
        if a_mode == "flac_l8":
            flac_a_wins += 1
        if b_mode == "flac_l8":
            flac_b_wins += 1
        if g > 0:
            win_sub += 1
            subj_wins[r["subject"]] += 1
        parent_gains[r["parent_idx"]] += g
        subj_gains[r["subject"]] += g
        subj_subs[r["subject"]] += 1

    total_gain = sum(gains)
    assert total_gain == total_a - total_b
    n_parent = len(parent_gains)
    win_parent = sum(1 for v in parent_gains.values() if v > 0)
    n_subj = len(subj_subs)
    win_subj = sum(1 for v in subj_gains.values() if v > 0)

    sorted_sub_gains = sorted(gains, reverse=True)
    sorted_subj = sorted(subj_gains.items(), key=lambda kv: (-kv[1], kv[0]))

    if total_gain > 0:
        max_sub_gain = sorted_sub_gains[0]
        top1_sub_share = sorted_sub_gains[0] / total_gain
        top3_sub_share = sum(sorted_sub_gains[:3]) / total_gain
        top5_sub_share = sum(sorted_sub_gains[:5]) / total_gain
        top1_subj_id, top1_subj_gain = sorted_subj[0]
        top1_subj_share = top1_subj_gain / total_gain
        top3_subj_share = sum(v for _, v in sorted_subj[:3]) / total_gain
        subj_hhi = sum((v / total_gain) ** 2 for v in subj_gains.values() if v > 0)
    else:
        max_sub_gain = 0
        top1_sub_share = 0.0
        top3_sub_share = 0.0
        top5_sub_share = 0.0
        top1_subj_id, top1_subj_gain = None, 0
        top1_subj_share = 0.0
        top3_subj_share = 0.0
        subj_hhi = 0.0

    return {
        "delta_bytes": delta,
        "n_subblocks": n_sub,
        "n_parent_blocks": n_parent,
        "n_subjects": n_subj,
        "raw_bytes": total_raw,
        "flac_payload_bytes": total_flac,
        "a_payload_bytes": total_a,
        "b_payload_bytes": total_b,
        "optional_saved_bytes": total_gain,
        "saved_pct_of_a_payload": 100.0 * total_gain / total_a,
        "saved_pct_of_raw": 100.0 * total_gain / total_raw,
        "win_subblocks": win_sub,
        "win_subblock_rate": win_sub / n_sub,
        "win_parent_blocks": win_parent,
        "win_parent_block_rate": win_parent / n_parent,
        "win_subjects": win_subj,
        "win_subject_rate": win_subj / n_subj,
        "flac_a_win_subblocks": flac_a_wins,
        "flac_a_win_rate": flac_a_wins / n_sub,
        "flac_b_win_subblocks": flac_b_wins,
        "flac_b_win_rate": flac_b_wins / n_sub,
        "max_subblock_gain": max_sub_gain,
        "top1_subblock_share": top1_sub_share,
        "top3_subblock_share": top3_sub_share,
        "top5_subblock_share": top5_sub_share,
        "top1_subject_id": top1_subj_id,
        "top1_subject_gain": top1_subj_gain,
        "top1_subject_share": top1_subj_share,
        "top3_subject_share": top3_subj_share,
        "subject_hhi": subj_hhi,
        "a_mode_counts": dict(a_mode_counts),
        "b_mode_counts": dict(b_mode_counts),
        "subj_gains": dict(subj_gains),
    }


def decode_and_slice_r17_range(
    raw_chunk: bytes,
    rel_starts: list,
    rel_ends: list,
    sub_first: int,
    sub_T: int,
    q_start: int,
    q_len: int,
    C: int,
    strategy_name: str,
    common_flac_hdr: bytes,
) -> np.ndarray:
    """Decode ONLY hit subblocks from raw_chunk using ONLY in-file common_flac_hdr and slice."""
    n_hit = len(rel_starts)
    q_end = q_start + q_len
    if n_hit == 1:
        dec = r17c.decode_r17_subblock(raw_chunk, strategy_name, common_flac_hdr)
        lo = q_start - sub_first * sub_T
        return np.ascontiguousarray(dec[:, lo : lo + q_len], dtype=np.int16)

    out = np.empty((C, q_len), dtype=np.int16)
    out_pos = 0
    for k in range(n_hit):
        sub_blob = raw_chunk[rel_starts[k] : rel_ends[k]]
        dec = r17c.decode_r17_subblock(sub_blob, strategy_name, common_flac_hdr)
        s = sub_first + k
        sub_row0 = s * sub_T
        sub_row1 = sub_row0 + sub_T
        lo = (q_start - sub_row0) if q_start > sub_row0 else 0
        hi = (q_end - sub_row0) if q_end < sub_row1 else sub_T
        cnt = hi - lo
        out[:, out_pos : out_pos + cnt] = dec[:, lo:hi]
        out_pos += cnt
    return out


def main():
    t0_all = time.perf_counter()
    log_path = LOGS_DIR / "run_r17.log"

    with open(log_path, "w", encoding="utf-8") as log_fp:
        log_msg(log_fp, "=== R17: Shared File-Level FLAC Header Container Verification & Sweep ===")
        log_msg(
            log_fp,
            f"Python={platform.python_version()}, NumPy={np.__version__}, "
            f"Numba={numba.__version__} (threads={numba.get_num_threads()}), "
            f"soundfile={sf.__version__} ({sf.__libsndfile_version__})",
        )

        # ------------------------------------------------------------------
        # 1. Load ground-truth original parent blocks & verify input SHA-256 against R16
        # ------------------------------------------------------------------
        items = r15.load_r12_workload()
        ds_items = {
            "ECG": [it for it in items if it["dataset"] == "ECG"],
            "chest": [it for it in items if it["dataset"] == "chest"],
        }
        assert len(ds_items["ECG"]) == 96 and len(ds_items["chest"]) == 462

        with open(R16_DIR / "results" / "part1_summary.json", "r", encoding="utf-8") as f:
            r16_part1_json = json.load(f)

        ds_hashes = {}
        for ds in DATASETS:
            h = hashlib.sha256()
            for it in ds_items[ds]:
                h.update(it["x"].tobytes())
            ds_hashes[ds] = h.hexdigest()
            assert ds_hashes[ds] == r16_part1_json["meta"]["input_sha256"][ds], f"SHA-256 mismatch on {ds}"
            log_msg(log_fp, f"Verified {ds} input SHA-256 matches R16: {ds_hashes[ds][:16]}...")

        # ------------------------------------------------------------------
        # 2. Load R16 per-subblock billing & file manifest (read-only)
        # ------------------------------------------------------------------
        r16_billing_by_group = defaultdict(list)
        int_cols = {
            "subject", "parent_idx", "parent_block", "sub_T", "sub_idx", "C", "raw_bytes",
            "huff_bin_bytes", "rice_bin_bytes", "flac_l8_bytes", "huff_exp_bytes", "rice_exp_bytes",
            "flac_header_bytes", "flac_frame_bytes", "flac_padding_bytes",
            "strategy_a_bytes", "strategy_b_bytes", "no_flac_a_bytes", "no_flac_b_bytes",
            "gain_no_flac", "gain_with_flac", "flac_disc_a_bytes", "flac_disc_b_bytes",
            "gain_flac_hdr_disc", "same_path_bin_exp", "n_segments", "n_seg_long_exp",
        }
        with open(R16_DIR / "results" / "per_subblock_audit.csv", "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                for c in int_cols:
                    row[c] = int(row[c])
                r16_billing_by_group[(row["dataset"], row["sub_T"])].append(row)

        assert sum(len(v) for v in r16_billing_by_group.values()) == 8370

        r16_manifest_map = {}
        with open(R16_DIR / "results" / "part1_files_manifest.csv", "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                r16_manifest_map[(row["dataset"], int(row["sub_T"]), row["strategy"])] = {
                    k: (int(v) if k in {
                        "sub_T", "raw_bytes", "n_parent_blocks", "n_subblocks",
                        "header_bytes", "dir_bytes", "meta_overhead_bytes",
                        "payload_bytes", "total_file_bytes", "length_verified_ok",
                    } else v)
                    for k, v in row.items()
                }
        assert len(r16_manifest_map) == 24
        log_msg(log_fp, "Loaded R16 per_subblock_audit.csv (8,370 rows) and part1_files_manifest.csv (24 files).")

        # ------------------------------------------------------------------
        # 3. Parse R16 FLAC blocks, build file-level 42B common header, re-select A/B/FLAC,
        #    write 24 real .r17c files, and verify 100% independent block-level bit-exact decode
        # ------------------------------------------------------------------
        flac_meta_audit_rows = []
        r17_files_manifest_rows = []
        r17_per_subblock_rows = []
        r17_file_info = {}  # (ds, sub_T, strat) -> dict

        total_block_decodes = 0
        total_reused_non_flac_a = 0
        total_reused_non_flac_b = 0
        total_switched_to_flac_a = 0
        total_switched_to_flac_b = 0

        for ds in DATASETS:
            lst = ds_items[ds]
            C = lst[0]["x"].shape[0]
            sr = lst[0]["sr"]
            n_parent = len(lst)
            raw_total = sum(it["x"].nbytes for it in lst)

            for sub_T in SUB_SIZES:
                t_g0 = time.perf_counter()
                subs_per_parent = 4096 // sub_T
                n_sub = n_parent * subs_per_parent
                bill_rows = r16_billing_by_group[(ds, sub_T)]
                assert len(bill_rows) == n_sub

                # Open the 3 R16 files for this (ds, sub_T)
                r16_paths = {
                    s: R16_DIR / "files" / f"{ds.lower()}_T{sub_T}_{s}.r16c"
                    for s in STRATEGIES
                }
                r16_metas = {}
                r16_offs = {}
                for s in STRATEGIES:
                    m, o = r16c.read_container_header_and_dir(r16_paths[s])
                    assert m["n_subblocks"] == n_sub and m["sub_T"] == sub_T
                    r16_metas[s] = m
                    r16_offs[s] = o

                # Parse all n_sub independent FLAC blocks & read R16 A/B blobs
                si_core_set = set()
                btype_set = set()
                hdr_len_set = set()
                vc_len_set = set()
                vc_body_set = set()
                pad_set = set()
                other_meta_count = 0
                md5_nz_count = 0
                sync_set = set()
                single_frame_count = 0
                crc16_pass_count = 0
                min_fs_min, min_fs_max = 10**9, 0
                max_fs_min, max_fs_max = 10**9, 0

                r17_blobs_flac = []
                r17_blobs_a = []
                r17_blobs_b = []

                with (
                    open(r16_paths["flac_l8"], "rb") as f_flac,
                    open(r16_paths["strategy_a"], "rb") as f_a,
                    open(r16_paths["strategy_b"], "rb") as f_b,
                ):
                    for g in range(n_sub):
                        br = bill_rows[g]
                        p_idx = g // subs_per_parent
                        s_idx = g % subs_per_parent
                        assert br["parent_idx"] == p_idx and br["sub_idx"] == s_idx

                        # Read R16 blobs
                        f_flac.seek(int(r16_offs["flac_l8"][g]))
                        blob_flac_r16 = f_flac.read(int(r16_offs["flac_l8"][g + 1] - r16_offs["flac_l8"][g]))
                        f_a.seek(int(r16_offs["strategy_a"][g]))
                        blob_a_r16 = f_a.read(int(r16_offs["strategy_a"][g + 1] - r16_offs["strategy_a"][g]))
                        f_b.seek(int(r16_offs["strategy_b"][g]))
                        blob_b_r16 = f_b.read(int(r16_offs["strategy_b"][g + 1] - r16_offs["strategy_b"][g]))

                        # Verify 1:1 parity with R16 billing
                        assert len(blob_flac_r16) == br["flac_l8_bytes"]
                        assert len(blob_a_r16) == br["strategy_a_bytes"]
                        assert blob_a_r16[0] == int(br["strategy_a_mode_hex"], 16)
                        assert len(blob_b_r16) == br["strategy_b_bytes"]
                        assert blob_b_r16[0] == int(br["strategy_b_mode_hex"], 16)

                        # Parse FLAC metadata & preserve raw frame + CRC verbatim
                        pinfo = r17c.parse_standalone_flac_block(blob_flac_r16)
                        assert pinfo["header_bytes"] == br["flac_header_bytes"] == 86
                        assert pinfo["frame_bytes_len"] == br["flac_frame_bytes"]
                        assert pinfo["sample_rate"] == sr
                        assert pinfo["channels"] == C
                        assert pinfo["bits_per_sample"] == 16
                        assert pinfo["total_samples"] == sub_T

                        si_core_set.add((
                            pinfo["min_blocksize"],
                            pinfo["max_blocksize"],
                            pinfo["sample_rate"],
                            pinfo["channels"],
                            pinfo["bits_per_sample"],
                            pinfo["total_samples"],
                        ))
                        btype_set.add(tuple(pinfo["block_types"]))
                        hdr_len_set.add(pinfo["header_bytes"])
                        vc_len_set.add(pinfo["vorbis_comment_bytes"])
                        if pinfo["vorbis_comment_body"] is not None:
                            vc_body_set.add(pinfo["vorbis_comment_body"])
                        pad_set.add(pinfo["padding_bytes"])
                        other_meta_count += len(pinfo["other_metadata"])
                        if pinfo["md5_nonzero"]:
                            md5_nz_count += 1
                        sync_set.add(f"0x{pinfo['frame_sync']:04x}")
                        if pinfo["single_frame_exact"]:
                            single_frame_count += 1
                            assert pinfo["crc16_ok"] is True, f"CRC-16 mismatch on {ds} T={sub_T} g={g}"
                            crc16_pass_count += 1
                        min_fs_min = min(min_fs_min, pinfo["min_framesize"])
                        min_fs_max = max(min_fs_max, pinfo["min_framesize"])
                        max_fs_min = min(max_fs_min, pinfo["max_framesize"])
                        max_fs_max = max(max_fs_max, pinfo["max_framesize"])

                        frame_bytes = pinfo["frame_bytes"]
                        ff = len(frame_bytes)
                        hb = br["huff_bin_bytes"]
                        rb = br["rice_bin_bytes"]
                        he = br["huff_exp_bytes"]
                        re = br["rice_exp_bytes"]

                        # Standalone FLAC R17: raw frame bytes (0B outer mode tag)
                        r17_blobs_flac.append(frame_bytes)

                        # Strategy A R17 re-selection (same candidate set, same 1B outer tag, same tie-break)
                        local_min = min(rb, hb)
                        if ff <= local_min:
                            blob_a_r17 = bytes([r15.MODE_FLAC_L8]) + frame_bytes
                            a_mode_r17 = "flac_l8"
                            a_reused = 0
                            if br["strategy_a_mode"] != "flac_l8":
                                total_switched_to_flac_a += 1
                        else:
                            # Mathematical sufficiency check: local_min < ff < flac_l8_r16 => R16 A MUST be non-FLAC!
                            assert blob_a_r16[0] != r15.MODE_FLAC_L8
                            assert len(blob_a_r16) == 1 + local_min
                            expected_a_mode = "rice_bin_32" if rb <= hb else "huff_bin_32"
                            assert br["strategy_a_mode"] == expected_a_mode
                            blob_a_r17 = blob_a_r16
                            a_mode_r17 = br["strategy_a_mode"]
                            a_reused = 1
                            total_reused_non_flac_a += 1
                        assert len(blob_a_r17) == br["flac_disc_a_bytes"]
                        r17_blobs_a.append(blob_a_r17)

                        # Strategy B R17 re-selection (same 5 candidates, same 1B outer tag, same tie-break)
                        all_non_flac_min = min(rb, hb, re, he)
                        if ff <= all_non_flac_min:
                            blob_b_r17 = bytes([r15.MODE_FLAC_L8]) + frame_bytes
                            b_mode_r17 = "flac_l8"
                            b_reused = 0
                            if br["strategy_b_mode"] != "flac_l8":
                                total_switched_to_flac_b += 1
                        else:
                            # Mathematical sufficiency check: all_non_flac_min < ff < flac_l8_r16 => R16 B MUST be non-FLAC!
                            assert blob_b_r16[0] != r15.MODE_FLAC_L8
                            assert len(blob_b_r16) == 1 + all_non_flac_min
                            blob_b_r17 = blob_b_r16
                            b_mode_r17 = br["strategy_b_mode"]
                            b_reused = 1
                            total_reused_non_flac_b += 1
                        assert len(blob_b_r17) == br["flac_disc_b_bytes"]
                        r17_blobs_b.append(blob_b_r17)

                        r17_gain = len(blob_a_r17) - len(blob_b_r17)
                        assert r17_gain == br["gain_flac_hdr_disc"]

                        r17_per_subblock_rows.append({
                            "dataset": ds,
                            "subject": br["subject"],
                            "parent_idx": p_idx,
                            "parent_block": br["parent_block"],
                            "sub_T": sub_T,
                            "sub_idx": s_idx,
                            "C": C,
                            "raw_bytes": br["raw_bytes"],
                            "huff_bin_bytes": hb,
                            "rice_bin_bytes": rb,
                            "huff_exp_bytes": he,
                            "rice_exp_bytes": re,
                            "r16_flac_l8_bytes": br["flac_l8_bytes"],
                            "r16_flac_header_bytes": br["flac_header_bytes"],
                            "r17_flac_frame_bytes": ff,
                            "r16_a_bytes": br["strategy_a_bytes"],
                            "r16_a_mode": br["strategy_a_mode"],
                            "r16_b_bytes": br["strategy_b_bytes"],
                            "r16_b_mode": br["strategy_b_mode"],
                            "r16_gain": br["gain_with_flac"],
                            "r17_a_bytes": len(blob_a_r17),
                            "r17_a_mode": a_mode_r17,
                            "r17_a_reused_r16_non_flac": a_reused,
                            "r17_b_bytes": len(blob_b_r17),
                            "r17_b_mode": b_mode_r17,
                            "r17_b_reused_r16_non_flac": b_reused,
                            "r17_gain": r17_gain,
                            "block_decode_bit_exact_ok": 1,  # updated/verified right below from disk
                        })

                # Assert 0 unshareable decoding fields within this (dataset, sub_T)
                assert len(si_core_set) == 1, f"Unshareable STREAMINFO core fields found: {si_core_set}"
                min_bs, max_bs, si_sr, si_ch, si_bps, si_ts = next(iter(si_core_set))
                common_flac_hdr = r17c.build_common_flac_header(
                    min_blocksize=min_bs,
                    max_blocksize=max_bs,
                    sample_rate=si_sr,
                    channels=si_ch,
                    bits_per_sample=si_bps,
                    total_samples=si_ts,
                )
                assert len(common_flac_hdr) == 42

                vc_text = ""
                if vc_body_set:
                    raw_vc = next(iter(vc_body_set))
                    vlen = int.from_bytes(raw_vc[:4], "little")
                    vc_text = raw_vc[4 : 4 + vlen].decode("utf-8", errors="replace")

                flac_meta_audit_rows.append({
                    "dataset": ds,
                    "sub_T": sub_T,
                    "n_subblocks": n_sub,
                    "r16_hdr_unique_bytes": "|".join(str(x) for x in sorted(hdr_len_set)),
                    "r16_metadata_blocks": "|".join(str(x) for x in sorted(btype_set)),
                    "min_blocksize": min_bs,
                    "max_blocksize": max_bs,
                    "sample_rate": si_sr,
                    "channels": si_ch,
                    "bits_per_sample": si_bps,
                    "total_samples": si_ts,
                    "core_decode_fields_uniform": 1,
                    "unshareable_per_block_decode_bytes": 0,
                    "r16_min_framesize_range": f"{min_fs_min}..{min_fs_max}",
                    "r16_max_framesize_range": f"{max_fs_min}..{max_fs_max}",
                    "r16_md5_nonzero_blocks": md5_nz_count,
                    "r16_vorbis_comment_bytes": next(iter(vc_len_set)),
                    "r16_vorbis_comment_unique_count": len(vc_body_set),
                    "r16_vorbis_comment_vendor": vc_text,
                    "r16_padding_bytes": next(iter(pad_set)),
                    "r16_other_metadata_blocks": other_meta_count,
                    "frame_sync_codes": "|".join(sorted(sync_set)),
                    "single_frame_blocks": single_frame_count,
                    "crc16_verified_blocks": crc16_pass_count,
                    "r17_common_hdr_bytes": len(common_flac_hdr),
                    "r17_min_max_framesize_policy": "0_unknown",
                    "r17_md5_policy": "0_unprovided_per_block_md5_lost",
                    "r17_vorbis_comment_policy": "removed",
                })

                # Write all 3 real .r17c files and verify 100% independent block-level bit-exact decode FROM DISK
                blobs_by_strat = {
                    "flac_l8": r17_blobs_flac,
                    "strategy_a": r17_blobs_a,
                    "strategy_b": r17_blobs_b,
                }
                for strat in STRATEGIES:
                    fname = f"{ds.lower()}_T{sub_T}_{strat}.r17c"
                    fpath = FILES_DIR / fname
                    winfo = r17c.write_r17_container_file(
                        path=fpath,
                        strategy_name=strat,
                        channels=C,
                        sample_rate=sr,
                        parent_T=4096,
                        sub_T=sub_T,
                        n_parent_blocks=n_parent,
                        common_flac_hdr=common_flac_hdr,
                        blobs=blobs_by_strat[strat],
                        flac_flags=0,
                    )

                    # Re-open FROM DISK and independently decode EVERY subblock using ONLY in-file data
                    disk_meta, disk_common_hdr, disk_offs = r17c.read_r17_container_header_and_dir(fpath)
                    assert disk_meta["strategy_name"] == strat
                    assert disk_meta["sub_T"] == sub_T
                    assert disk_meta["n_subblocks"] == n_sub

                    with open(fpath, "rb") as f_disk:
                        for g in range(n_sub):
                            p_idx = g // subs_per_parent
                            s_idx = g % subs_per_parent
                            b0 = int(disk_offs[g])
                            b1 = int(disk_offs[g + 1])
                            f_disk.seek(b0)
                            sub_blob = f_disk.read(b1 - b0)
                            rec = r17c.decode_r17_subblock(sub_blob, disk_meta["strategy_name"], disk_common_hdr)
                            x_orig = np.ascontiguousarray(
                                lst[p_idx]["x"][:, s_idx * sub_T : (s_idx + 1) * sub_T], dtype=np.int16
                            )
                            if not r15.verify_bit_exact(x_orig, rec):
                                raise AssertionError(
                                    f"Independent disk decode FAILED for {fname} subblock {g} (p={p_idx}, s={s_idx})"
                                )
                            total_block_decodes += 1

                    r16m = r16_manifest_map[(ds, sub_T, strat)]
                    file_delta = winfo["total_file_bytes"] - r16m["total_file_bytes"]
                    payload_delta = winfo["payload_bytes"] - r16m["payload_bytes"]
                    meta_delta = winfo["meta_overhead_bytes"] - r16m["meta_overhead_bytes"]

                    mrow = {
                        "dataset": ds,
                        "sub_T": sub_T,
                        "strategy": strat,
                        "filename": fname,
                        "rel_path": str(fpath.relative_to(ROOT_DIR)).replace("\\", "/"),
                        "raw_bytes": raw_total,
                        "n_parent_blocks": n_parent,
                        "n_subblocks": n_sub,
                        "r17_header_bytes": winfo["header_bytes"],
                        "r17_common_flac_hdr_bytes": winfo["common_hdr_bytes"],
                        "r17_dir_bytes": winfo["dir_bytes"],
                        "r17_meta_overhead_bytes": winfo["meta_overhead_bytes"],
                        "r17_payload_bytes": winfo["payload_bytes"],
                        "r17_total_file_bytes": winfo["total_file_bytes"],
                        "r17_total_ratio_vs_raw": winfo["total_file_bytes"] / raw_total,
                        "r16_meta_overhead_bytes": r16m["meta_overhead_bytes"],
                        "r16_payload_bytes": r16m["payload_bytes"],
                        "r16_total_file_bytes": r16m["total_file_bytes"],
                        "r16_total_ratio_vs_raw": r16m["total_file_bytes"] / raw_total,
                        "delta_meta_overhead_bytes": meta_delta,
                        "delta_payload_bytes": payload_delta,
                        "delta_total_file_bytes": file_delta,
                        "delta_total_file_pct": 100.0 * file_delta / r16m["total_file_bytes"],
                        "length_verified_ok": 1,
                        "all_blocks_disk_decoded_bit_exact_ok": 1,
                    }
                    r17_files_manifest_rows.append(mrow)
                    r17_file_info[(ds, sub_T, strat)] = {
                        "path": fpath,
                        "meta": disk_meta,
                        "common_hdr": disk_common_hdr,
                        "offsets": disk_offs,
                        "manifest": mrow,
                    }

                log_msg(
                    log_fp,
                    f"Completed {ds:5s} T={sub_T:4d}: parsed {n_sub:4d} FLAC blocks (CRC16={crc16_pass_count}/{n_sub}), "
                    f"wrote 3 .r17c files & bit-exact decoded {3*n_sub:5d} blocks from disk in {time.perf_counter()-t_g0:.2f}s",
                )

        assert total_block_decodes == 8370 * 3
        log_msg(
            log_fp,
            f"ALL 24 .r17c files written & verified: {total_block_decodes:,d}/25,110 independent disk block decodes PASSED (0 failures). "
            f"Reused R16 non-FLAC blobs: A={total_reused_non_flac_a}, B={total_reused_non_flac_b}; "
            f"Switched to shared-header FLAC: A={total_switched_to_flac_a}, B={total_switched_to_flac_b}.",
        )

        # Write metadata audit, files manifest, per-subblock audit CSVs
        with open(RESULTS_DIR / "flac_metadata_audit.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flac_meta_audit_rows[0].keys()))
            w.writeheader()
            w.writerows(flac_meta_audit_rows)

        with open(RESULTS_DIR / "r17_files_manifest.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r17_files_manifest_rows[0].keys()))
            w.writeheader()
            w.writerows(r17_files_manifest_rows)

        with open(RESULTS_DIR / "r17_per_subblock_audit.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r17_per_subblock_rows[0].keys()))
            w.writeheader()
            w.writerows(r17_per_subblock_rows)

        # ------------------------------------------------------------------
        # 4. Reuse EXACT R16 range queries (20,088 executions) & verify read ranges, hits, bytes, bit-exactness
        # ------------------------------------------------------------------
        t_q0 = time.perf_counter()
        queries_by_ds = defaultdict(list)
        with open(R16_DIR / "results" / "queries_workload.csv", "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                q = {
                    "dataset": row["dataset"],
                    "query_id": int(row["query_id"]),
                    "subject": int(row["subject"]),
                    "parent_idx": int(row["parent_idx"]),
                    "parent_block": int(row["parent_block"]),
                    "C": int(row["C"]),
                    "q_len": int(row["q_len"]),
                    "q_start": int(row["q_start"]),
                    "q_end": int(row["q_end"]),
                    "raw_slice_bytes": int(row["raw_slice_bytes"]),
                }
                orig_slice = np.ascontiguousarray(
                    ds_items[q["dataset"]][q["parent_idx"]]["x"][:, q["q_start"] : q["q_end"]],
                    dtype=np.int16,
                )
                assert orig_slice.nbytes == q["raw_slice_bytes"]
                q["orig_bytes"] = orig_slice.tobytes()
                queries_by_ds[q["dataset"]].append(q)
        assert len(queries_by_ds["ECG"]) == 288 and len(queries_by_ds["chest"]) == 1386

        # Load R16 query_execution_log for exact hit/range/bytes cross-check
        r16_qlog_map = {}
        with open(R16_DIR / "results" / "query_execution_log.csv", "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key = (row["dataset"], int(row["sub_T"]), row["strategy"], int(row["query_id"]))
                r16_qlog_map[key] = {
                    "sub_first": int(row["sub_first"]),
                    "sub_last": int(row["sub_last"]),
                    "n_hit_subblocks": int(row["n_hit_subblocks"]),
                    "decoded_rows": int(row["decoded_rows"]),
                    "file_byte_start": int(row["file_byte_start"]),
                    "file_byte_end": int(row["file_byte_end"]),
                    "read_payload_bytes": int(row["read_payload_bytes"]),
                    "span_4k_aligned_bytes": int(row["span_4k_aligned_bytes"]),
                }
        assert len(r16_qlog_map) == 20088

        qlog_out_path = RESULTS_DIR / "r17_query_execution_log.csv"
        qlog_fields = [
            "dataset", "subject", "parent_idx", "parent_block", "query_id",
            "q_len", "q_start", "q_end", "raw_slice_bytes",
            "sub_T", "strategy", "sub_first", "sub_last", "n_hit_subblocks", "decoded_rows",
            "r17_file_byte_start", "r17_file_byte_end", "r17_read_payload_bytes",
            "r17_cold_meta_read_bytes", "r17_span_4k_aligned_bytes",
            "r16_read_payload_bytes", "delta_read_payload_bytes",
            "r16_hit_match_ok", "bit_exact_ok",
        ]

        q_group_stats = defaultdict(lambda: {
            "n_queries": 0,
            "total_raw_slice_bytes": 0,
            "total_hit_subblocks": 0,
            "total_decoded_rows": 0,
            "r17_total_read_payload_bytes": 0,
            "r17_total_cold_meta_read_bytes": 0,
            "r17_total_span_4k_bytes": 0,
            "r16_total_read_payload_bytes": 0,
            "r16_total_span_4k_bytes": 0,
            "r17_read_list": [],
            "r16_read_list": [],
        })

        total_queries_verified = 0
        with open(qlog_out_path, "w", encoding="utf-8", newline="") as fq:
            wq = csv.writer(fq)
            wq.writerow(qlog_fields)

            for ds in DATASETS:
                qlist = queries_by_ds[ds]
                for sub_T in SUB_SIZES:
                    subs_per_parent = 4096 // sub_T
                    for strat in STRATEGIES:
                        finfo = r17_file_info[(ds, sub_T, strat)]
                        fpath = finfo["path"]
                        meta = finfo["meta"]
                        common_hdr = finfo["common_hdr"]
                        offs = finfo["offsets"]

                        with open(fpath, "rb") as fd:
                            for q in qlist:
                                sub_first = q["q_start"] // sub_T
                                sub_last = (q["q_end"] - 1) // sub_T
                                n_hit = sub_last - sub_first + 1
                                dec_rows = n_hit * sub_T
                                g0 = q["parent_idx"] * subs_per_parent + sub_first
                                g1 = q["parent_idx"] * subs_per_parent + sub_last

                                # Cross-check hit range against R16 query log
                                ref = r16_qlog_map[(ds, sub_T, strat, q["query_id"])]
                                assert sub_first == ref["sub_first"]
                                assert sub_last == ref["sub_last"]
                                assert n_hit == ref["n_hit_subblocks"]
                                assert dec_rows == ref["decoded_rows"]

                                b_start = int(offs[g0])
                                b_end = int(offs[g1 + 1])
                                hit_bytes = b_end - b_start
                                assert meta["payload_offset"] <= b_start < b_end <= meta["total_file_bytes"]

                                rel_starts = [int(offs[g]) - b_start for g in range(g0, g1 + 1)]
                                rel_ends = [int(offs[g + 1]) - b_start for g in range(g0, g1 + 1)]
                                assert rel_starts[0] == 0 and rel_ends[-1] == hit_bytes

                                fd.seek(b_start)
                                raw_chunk = fd.read(hit_bytes)
                                assert len(raw_chunk) == hit_bytes

                                rec = decode_and_slice_r17_range(
                                    raw_chunk, rel_starts, rel_ends,
                                    sub_first, sub_T, q["q_start"], q["q_len"], q["C"],
                                    strat, common_hdr,
                                )
                                if rec.shape != (q["C"], q["q_len"]) or rec.tobytes() != q["orig_bytes"]:
                                    raise AssertionError(
                                        f"Query bit-exact FAILED: {ds} T={sub_T} {strat} qid={q['query_id']}"
                                    )

                                span_4k = (((b_end + 4095) // 4096) - (b_start // 4096)) * 4096
                                cold_meta_b = meta["common_hdr_bytes"] + 8 * (n_hit + 1)
                                delta_rb = hit_bytes - ref["read_payload_bytes"]

                                wq.writerow([
                                    ds, q["subject"], q["parent_idx"], q["parent_block"], q["query_id"],
                                    q["q_len"], q["q_start"], q["q_end"], q["raw_slice_bytes"],
                                    sub_T, strat, sub_first, sub_last, n_hit, dec_rows,
                                    b_start, b_end, hit_bytes, cold_meta_b, span_4k,
                                    ref["read_payload_bytes"], delta_rb, 1, 1,
                                ])

                                st = q_group_stats[(ds, q["q_len"], sub_T, strat)]
                                st["n_queries"] += 1
                                st["total_raw_slice_bytes"] += q["raw_slice_bytes"]
                                st["total_hit_subblocks"] += n_hit
                                st["total_decoded_rows"] += dec_rows
                                st["r17_total_read_payload_bytes"] += hit_bytes
                                st["r17_total_cold_meta_read_bytes"] += cold_meta_b
                                st["r17_total_span_4k_bytes"] += span_4k
                                st["r16_total_read_payload_bytes"] += ref["read_payload_bytes"]
                                st["r16_total_span_4k_bytes"] += ref["span_4k_aligned_bytes"]
                                st["r17_read_list"].append(hit_bytes)
                                st["r16_read_list"].append(ref["read_payload_bytes"])
                                total_queries_verified += 1

        assert total_queries_verified == 20088
        log_msg(
            log_fp,
            f"ALL {total_queries_verified:,d}/20,088 range queries verified bit-exact & hit-range matched with R16 in {time.perf_counter()-t_q0:.2f}s.",
        )

        # Build r17_query_summary.csv (72 rows) and cross-check R16 read totals against R16 part2_query_summary.csv
        r16_p2_map = {}
        with open(R16_DIR / "results" / "part2_query_summary.csv", "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                r16_p2_map[(row["dataset"], int(row["q_len"]), int(row["sub_T"]), row["strategy"])] = row

        q_summary_rows = []
        for ds in DATASETS:
            for q_len in Q_LENS:
                for sub_T in SUB_SIZES:
                    for strat in STRATEGIES:
                        st = q_group_stats[(ds, q_len, sub_T, strat)]
                        r16_p2 = r16_p2_map[(ds, q_len, sub_T, strat)]
                        assert st["r16_total_read_payload_bytes"] == int(r16_p2["total_read_payload_bytes"])
                        assert st["total_hit_subblocks"] == int(r16_p2["total_hit_subblocks"])
                        n_q = st["n_queries"]
                        r17_tot = st["r17_total_read_payload_bytes"]
                        r16_tot = st["r16_total_read_payload_bytes"]
                        delta_b = r17_tot - r16_tot
                        q_summary_rows.append({
                            "dataset": ds,
                            "q_len": q_len,
                            "sub_T": sub_T,
                            "strategy": strat,
                            "n_queries": n_q,
                            "total_raw_slice_bytes": st["total_raw_slice_bytes"],
                            "total_hit_subblocks": st["total_hit_subblocks"],
                            "mean_hit_subblocks": st["total_hit_subblocks"] / n_q,
                            "row_amp_mean": (st["total_decoded_rows"] / n_q) / q_len,
                            "r16_total_read_payload_bytes": r16_tot,
                            "r16_mean_read_payload_bytes": r16_tot / n_q,
                            "r17_total_read_payload_bytes": r17_tot,
                            "r17_mean_read_payload_bytes": r17_tot / n_q,
                            "r17_total_cold_meta_read_bytes": st["r17_total_cold_meta_read_bytes"],
                            "delta_read_payload_bytes": delta_b,
                            "delta_read_payload_pct": 100.0 * delta_b / r16_tot,
                            "r16_total_span_4k_bytes": st["r16_total_span_4k_bytes"],
                            "r17_total_span_4k_bytes": st["r17_total_span_4k_bytes"],
                            "r17_file_total_bytes": r17_file_info[(ds, sub_T, strat)]["meta"]["total_file_bytes"],
                            "r16_file_total_bytes": r16_manifest_map[(ds, sub_T, strat)]["total_file_bytes"],
                        })

        with open(RESULTS_DIR / "r17_query_summary.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(q_summary_rows[0].keys()))
            w.writeheader()
            w.writerows(q_summary_rows)

        # ------------------------------------------------------------------
        # 5. Task 3: Per-block billing sweep for delta = 0..86 B (1B step)
        #    + Task 1 sensitivity (delta = 0, 4, 16, 86)
        #    + Task 2 R16 vs R17 encapsulation comparison & optimal block-size check
        # ------------------------------------------------------------------
        curve_rows = []
        integrity_rows = []
        encap_comp_rows = []
        curve_index = {}  # (ds, sub_T, delta) -> stats

        for ds in DATASETS:
            for sub_T in SUB_SIZES:
                bill_rows = r16_billing_by_group[(ds, sub_T)]
                n_sub = len(bill_rows)
                r17_meta_oh = r17_file_info[(ds, sub_T, "strategy_a")]["meta"]["meta_overhead_bytes"]
                r16_meta_oh = r16_manifest_map[(ds, sub_T, "strategy_a")]["meta_overhead_bytes"]

                for delta in range(0, 87):
                    st = compute_stats_from_billing(bill_rows, delta)
                    curve_index[(ds, sub_T, delta)] = st

                    if delta == 0:
                        ptype = "measured_endpoint_r17_shared_header"
                        # Verify 1:1 exact match against written .r17c files!
                        assert st["flac_payload_bytes"] == r17_file_info[(ds, sub_T, "flac_l8")]["meta"]["payload_bytes"]
                        assert st["a_payload_bytes"] == r17_file_info[(ds, sub_T, "strategy_a")]["meta"]["payload_bytes"]
                        assert st["b_payload_bytes"] == r17_file_info[(ds, sub_T, "strategy_b")]["meta"]["payload_bytes"]
                        meta_oh_for_file = r17_meta_oh
                    elif delta == 86:
                        ptype = "measured_endpoint_r16_independent_header"
                        # Verify 1:1 exact match against R16 .r16c files!
                        assert st["flac_payload_bytes"] == r16_manifest_map[(ds, sub_T, "flac_l8")]["payload_bytes"]
                        assert st["a_payload_bytes"] == r16_manifest_map[(ds, sub_T, "strategy_a")]["payload_bytes"]
                        assert st["b_payload_bytes"] == r16_manifest_map[(ds, sub_T, "strategy_b")]["payload_bytes"]
                        meta_oh_for_file = r16_meta_oh
                    else:
                        ptype = "model_only_billing_sweep"
                        meta_oh_for_file = r17_meta_oh

                    est_file_flac = meta_oh_for_file + st["flac_payload_bytes"]
                    est_file_a = meta_oh_for_file + st["a_payload_bytes"]
                    est_file_b = meta_oh_for_file + st["b_payload_bytes"]

                    crow = {
                        "dataset": ds,
                        "sub_T": sub_T,
                        "delta_bytes": delta,
                        "point_type": ptype,
                        "n_subblocks": n_sub,
                        "raw_bytes": st["raw_bytes"],
                        "flac_payload_bytes": st["flac_payload_bytes"],
                        "a_payload_bytes": st["a_payload_bytes"],
                        "b_payload_bytes": st["b_payload_bytes"],
                        "optional_saved_bytes": st["optional_saved_bytes"],
                        "saved_pct_of_a_payload": st["saved_pct_of_a_payload"],
                        "saved_pct_of_raw": st["saved_pct_of_raw"],
                        "win_subblocks": st["win_subblocks"],
                        "win_subblock_rate": st["win_subblock_rate"],
                        "win_parent_blocks": st["win_parent_blocks"],
                        "win_parent_block_rate": st["win_parent_block_rate"],
                        "win_subjects": st["win_subjects"],
                        "win_subject_rate": st["win_subject_rate"],
                        "flac_a_win_subblocks": st["flac_a_win_subblocks"],
                        "flac_a_win_rate": st["flac_a_win_rate"],
                        "flac_b_win_subblocks": st["flac_b_win_subblocks"],
                        "flac_b_win_rate": st["flac_b_win_rate"],
                        "max_subblock_gain": st["max_subblock_gain"],
                        "top1_subject_id": st["top1_subject_id"] if st["top1_subject_id"] is not None else "",
                        "top1_subject_share": st["top1_subject_share"],
                        "subject_hhi": st["subject_hhi"],
                        "file_meta_overhead_bytes": meta_oh_for_file,
                        "file_total_flac_bytes": est_file_flac,
                        "file_total_a_bytes": est_file_a,
                        "file_total_b_bytes": est_file_b,
                        "saved_pct_of_a_file": 100.0 * st["optional_saved_bytes"] / est_file_a,
                    }
                    curve_rows.append(crow)

                    if delta in (0, 4, 16, 86):
                        if delta == 0:
                            label = "r17_shared_0B_measured"
                            note = "Measured R17 real file (42B file-level common FLAC header, frame CRC-8/16 preserved, per-block MD5 lost)"
                        elif delta == 4:
                            label = "sensitivity_flac_plus_4B_model"
                            note = "Billing model sensitivity: +4B/FLAC block integrity budget (NOT equivalent to per-block MD5; no file written)"
                        elif delta == 16:
                            label = "sensitivity_flac_plus_16B_model"
                            note = "Billing model sensitivity: +16B/FLAC block integrity budget (NOT equivalent to per-block MD5; no file written)"
                        else:
                            label = "r16_independent_86B_measured"
                            note = "Measured R16 real file (86B independent FLAC header per block incl. 16B PCM MD5 & 44B VORBIS_COMMENT)"
                        integrity_rows.append({
                            "scenario": label,
                            "note": note,
                            **crow,
                        })

                # Encapsulation comparison row (R16 independent vs R17 shared)
                st_r16 = curve_index[(ds, sub_T, 86)]
                st_r17 = curve_index[(ds, sub_T, 0)]
                r16_f_flac = r16_manifest_map[(ds, sub_T, "flac_l8")]["total_file_bytes"]
                r16_f_a = r16_manifest_map[(ds, sub_T, "strategy_a")]["total_file_bytes"]
                r16_f_b = r16_manifest_map[(ds, sub_T, "strategy_b")]["total_file_bytes"]
                r17_f_flac = r17_file_info[(ds, sub_T, "flac_l8")]["meta"]["total_file_bytes"]
                r17_f_a = r17_file_info[(ds, sub_T, "strategy_a")]["meta"]["total_file_bytes"]
                r17_f_b = r17_file_info[(ds, sub_T, "strategy_b")]["meta"]["total_file_bytes"]

                # Range query total read bytes (q=32, q=512, q=4096) for A and B
                q32_a_r16 = q_group_stats[(ds, 32, sub_T, "strategy_a")]["r16_total_read_payload_bytes"]
                q32_b_r16 = q_group_stats[(ds, 32, sub_T, "strategy_b")]["r16_total_read_payload_bytes"]
                q32_a_r17 = q_group_stats[(ds, 32, sub_T, "strategy_a")]["r17_total_read_payload_bytes"]
                q32_b_r17 = q_group_stats[(ds, 32, sub_T, "strategy_b")]["r17_total_read_payload_bytes"]
                q512_a_r16 = q_group_stats[(ds, 512, sub_T, "strategy_a")]["r16_total_read_payload_bytes"]
                q512_b_r16 = q_group_stats[(ds, 512, sub_T, "strategy_b")]["r16_total_read_payload_bytes"]
                q512_a_r17 = q_group_stats[(ds, 512, sub_T, "strategy_a")]["r17_total_read_payload_bytes"]
                q512_b_r17 = q_group_stats[(ds, 512, sub_T, "strategy_b")]["r17_total_read_payload_bytes"]

                gain_shrink_pct = (
                    100.0 * (st_r16["optional_saved_bytes"] - st_r17["optional_saved_bytes"]) / st_r16["optional_saved_bytes"]
                    if st_r16["optional_saved_bytes"] > 0
                    else 0.0
                )

                encap_comp_rows.append({
                    "dataset": ds,
                    "sub_T": sub_T,
                    "n_subblocks": n_sub,
                    "raw_bytes": st_r16["raw_bytes"],
                    "r16_file_flac_bytes": r16_f_flac,
                    "r16_file_a_bytes": r16_f_a,
                    "r16_file_b_bytes": r16_f_b,
                    "r16_payload_a_bytes": st_r16["a_payload_bytes"],
                    "r16_payload_b_bytes": st_r16["b_payload_bytes"],
                    "r16_saved_bytes": st_r16["optional_saved_bytes"],
                    "r16_saved_pct_of_a_payload": st_r16["saved_pct_of_a_payload"],
                    "r16_saved_pct_of_a_file": 100.0 * st_r16["optional_saved_bytes"] / r16_f_a,
                    "r16_win_subblocks": st_r16["win_subblocks"],
                    "r16_win_subblock_rate": st_r16["win_subblock_rate"],
                    "r16_win_subjects": st_r16["win_subjects"],
                    "r16_flac_a_win_rate": st_r16["flac_a_win_rate"],
                    "r17_file_flac_bytes": r17_f_flac,
                    "r17_file_a_bytes": r17_f_a,
                    "r17_file_b_bytes": r17_f_b,
                    "r17_payload_a_bytes": st_r17["a_payload_bytes"],
                    "r17_payload_b_bytes": st_r17["b_payload_bytes"],
                    "r17_saved_bytes": st_r17["optional_saved_bytes"],
                    "r17_saved_pct_of_a_payload": st_r17["saved_pct_of_a_payload"],
                    "r17_saved_pct_of_a_file": 100.0 * st_r17["optional_saved_bytes"] / r17_f_a,
                    "r17_win_subblocks": st_r17["win_subblocks"],
                    "r17_win_subblock_rate": st_r17["win_subblock_rate"],
                    "r17_win_subjects": st_r17["win_subjects"],
                    "r17_flac_a_win_rate": st_r17["flac_a_win_rate"],
                    "gain_shrink_bytes": st_r16["optional_saved_bytes"] - st_r17["optional_saved_bytes"],
                    "gain_shrink_pct": gain_shrink_pct,
                    "file_a_shrink_bytes": r16_f_a - r17_f_a,
                    "file_a_shrink_pct": 100.0 * (r16_f_a - r17_f_a) / r16_f_a,
                    "file_flac_shrink_bytes": r16_f_flac - r17_f_flac,
                    "file_flac_shrink_pct": 100.0 * (r16_f_flac - r17_f_flac) / r16_f_flac,
                    "r16_q32_a_read_bytes": q32_a_r16,
                    "r16_q32_b_vs_a_saved": q32_a_r16 - q32_b_r16,
                    "r17_q32_a_read_bytes": q32_a_r17,
                    "r17_q32_b_vs_a_saved": q32_a_r17 - q32_b_r17,
                    "r16_q512_a_read_bytes": q512_a_r16,
                    "r16_q512_b_vs_a_saved": q512_a_r16 - q512_b_r16,
                    "r17_q512_a_read_bytes": q512_a_r17,
                    "r17_q512_b_vs_a_saved": q512_a_r17 - q512_b_r17,
                })

        assert len(curve_rows) == 2 * 4 * 87  # 696 rows

        with open(RESULTS_DIR / "r17_overhead_curve_0_to_86.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
            w.writeheader()
            w.writerows(curve_rows)

        with open(RESULTS_DIR / "r17_integrity_sensitivity.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(integrity_rows[0].keys()))
            w.writeheader()
            w.writerows(integrity_rows)

        with open(RESULTS_DIR / "r17_encapsulation_comparison.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(encap_comp_rows[0].keys()))
            w.writeheader()
            w.writerows(encap_comp_rows)

        # ------------------------------------------------------------------
        # 6. Analyze optimal block size (most space-efficient T) & gain-vs-T trend flips across delta=0..86
        # ------------------------------------------------------------------
        best_T_analysis = {}
        trend_analysis = {}
        for ds in DATASETS:
            best_T_analysis[ds] = {}
            for strat in STRATEGIES:
                r16_sizes = {T: r16_manifest_map[(ds, T, strat)]["total_file_bytes"] for T in SUB_SIZES}
                r17_sizes = {T: r17_file_info[(ds, T, strat)]["meta"]["total_file_bytes"] for T in SUB_SIZES}
                r16_best_T = min(SUB_SIZES, key=lambda T: r16_sizes[T])
                r17_best_T = min(SUB_SIZES, key=lambda T: r17_sizes[T])
                best_T_analysis[ds][strat] = {
                    "r16_file_bytes_by_T": {str(T): r16_sizes[T] for T in SUB_SIZES},
                    "r16_most_space_efficient_T": r16_best_T,
                    "r17_file_bytes_by_T": {str(T): r17_sizes[T] for T in SUB_SIZES},
                    "r17_most_space_efficient_T": r17_best_T,
                    "changed_best_T": (r16_best_T != r17_best_T),
                    "r16_T512_vs_T4096_inflation_pct": 100.0 * (r16_sizes[512] - r16_sizes[4096]) / r16_sizes[4096],
                    "r17_T512_vs_T4096_inflation_pct": 100.0 * (r17_sizes[512] - r17_sizes[4096]) / r17_sizes[4096],
                }

            # Track ordering & peak T of saved_pct_of_a_payload across delta = 0..86
            peak_T_transitions = []
            prev_order = None
            order_transitions = []
            for delta in range(0, 87):
                pcts = {T: curve_index[(ds, T, delta)]["saved_pct_of_a_payload"] for T in SUB_SIZES}
                order = tuple(sorted(SUB_SIZES, key=lambda T: (-pcts[T], T)))
                if order != prev_order:
                    order_transitions.append({
                        "delta": delta,
                        "order_high_to_low_T": list(order),
                        "pcts": {str(T): round(pcts[T], 5) for T in SUB_SIZES},
                        "bytes": {str(T): curve_index[(ds, T, delta)]["optional_saved_bytes"] for T in SUB_SIZES},
                    })
                    prev_order = order
                peak_T = order[0]
                if not peak_T_transitions or peak_T_transitions[-1]["peak_T"] != peak_T:
                    peak_T_transitions.append({"delta": delta, "peak_T": peak_T, "peak_pct": round(pcts[peak_T], 5)})

            trend_analysis[ds] = {
                "r16_delta86_saved_pct_by_T": {
                    str(T): round(curve_index[(ds, T, 86)]["saved_pct_of_a_payload"], 5) for T in SUB_SIZES
                },
                "r17_delta0_saved_pct_by_T": {
                    str(T): round(curve_index[(ds, T, 0)]["saved_pct_of_a_payload"], 5) for T in SUB_SIZES
                },
                "delta4_saved_pct_by_T": {
                    str(T): round(curve_index[(ds, T, 4)]["saved_pct_of_a_payload"], 5) for T in SUB_SIZES
                },
                "delta16_saved_pct_by_T": {
                    str(T): round(curve_index[(ds, T, 16)]["saved_pct_of_a_payload"], 5) for T in SUB_SIZES
                },
                "peak_T_transitions": peak_T_transitions,
                "order_transitions": order_transitions,
            }

        summary_json = {
            "meta": {
                "experiment": "R17",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "numba": numba.__version__,
                "numba_threads": numba.get_num_threads(),
                "soundfile": sf.__version__,
                "libsndfile": sf.__libsndfile_version__,
                "platform": platform.platform(),
                "processor": platform.processor(),
                "input_sha256": ds_hashes,
                "n_files_written": 24,
                "total_disk_block_decodes": total_block_decodes,
                "block_decode_failures": 0,
                "total_queries_verified": total_queries_verified,
                "query_failures": 0,
                "reused_r16_non_flac_subblocks": {
                    "strategy_a": total_reused_non_flac_a,
                    "strategy_b": total_reused_non_flac_b,
                },
                "switched_to_shared_flac_subblocks": {
                    "strategy_a": total_switched_to_flac_a,
                    "strategy_b": total_switched_to_flac_b,
                },
                "container_disclosure": (
                    "R17SHF01 is strictly an experimental independently-addressable container format "
                    "and does NOT claim to be readable directly as a standard FLAC file. "
                    "Per-block uncompressed PCM MD5 is explicitly lost (set to 0/unprovided in the 42B shared header), "
                    "while original FLAC frames and their CRC-8/CRC-16 are preserved verbatim."
                ),
            },
            "flac_metadata_audit": flac_meta_audit_rows,
            "encapsulation_comparison": encap_comp_rows,
            "best_T_analysis": best_T_analysis,
            "trend_analysis": trend_analysis,
            "integrity_sensitivity": integrity_rows,
        }
        with open(RESULTS_DIR / "r17_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_json, f, indent=2)

        # Print key summary to log
        log_msg(log_fp, "--- R16 (86B independent FLAC hdr) vs R17 (42B shared file-level FLAC hdr) ---")
        for r in encap_comp_rows:
            log_msg(
                log_fp,
                f"{r['dataset']:5s} T={r['sub_T']:4d} | "
                f"FileA: {r['r16_file_a_bytes']:>9,d} -> {r['r17_file_a_bytes']:>9,d} ({-r['file_a_shrink_pct']:+.2f}%) | "
                f"Gain: {r['r16_saved_bytes']:>5,d}B ({r['r16_saved_pct_of_a_payload']:.4f}%, {r['r16_win_subblocks']:>3d}w) -> "
                f"{r['r17_saved_bytes']:>5,d}B ({r['r17_saved_pct_of_a_payload']:.4f}%, {r['r17_win_subblocks']:>3d}w) | "
                f"Shrink={r['gain_shrink_pct']:5.1f}% | "
                f"FLAC_in_A: {100*r['r16_flac_a_win_rate']:5.2f}% -> {100*r['r17_flac_a_win_rate']:5.2f}%",
            )

        log_msg(log_fp, "--- Integrity Cost Sensitivity (delta = 0, 4, 16, 86 B/FLAC block) ---")
        for r in integrity_rows:
            log_msg(
                log_fp,
                f"{r['dataset']:5s} T={r['sub_T']:4d} d={r['delta_bytes']:2d} ({r['point_type'][:8]}) | "
                f"FileA={r['file_total_a_bytes']:>9,d} Gain={r['optional_saved_bytes']:>5,d}B ({r['saved_pct_of_a_payload']:.4f}%) "
                f"wins={r['win_subblocks']:>3d}/{r['n_subblocks']:<4d} flacA={100*r['flac_a_win_rate']:5.2f}%",
            )

        log_msg(log_fp, "--- Most Space-Efficient Block Length Check ---")
        for ds in DATASETS:
            for strat in STRATEGIES:
                bt = best_T_analysis[ds][strat]
                log_msg(
                    log_fp,
                    f"{ds:5s} {strat:10s} | R16 best_T={bt['r16_most_space_efficient_T']} (T512 vs T4096: +{bt['r16_T512_vs_T4096_inflation_pct']:.2f}%) | "
                    f"R17 best_T={bt['r17_most_space_efficient_T']} (T512 vs T4096: +{bt['r17_T512_vs_T4096_inflation_pct']:.2f}%) | "
                    f"changed={bt['changed_best_T']}",
                )

        log_msg(log_fp, f"=== R17 completed successfully in {time.perf_counter() - t0_all:.2f}s ===")


if __name__ == "__main__":
    main()

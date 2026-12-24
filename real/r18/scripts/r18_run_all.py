"""
R18 Full Experiment Runner:
  Symmetric 2x2 Encapsulation Counterfactual (FLAC 86B/42B x Non-FLAC SLI2 19B/2B).

Strictly local CPU, single-threaded numerical libraries, zero external calls/installs/delegation.
Writes ONLY under real/r18/. All paths resolved relative to repository root.
Does NOT modify any other round. Does NOT repeat timing benchmarks.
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

R18_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R18_DIR.parent
ROOT_DIR = REAL_DIR.parent
R16_DIR = REAL_DIR / "r16"
R17_DIR = REAL_DIR / "r17"

SCRIPTS_DIR = R18_DIR / "scripts"
RESULTS_DIR = R18_DIR / "results"
FILES_DIR = R18_DIR / "files"
LOGS_DIR = R18_DIR / "logs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FILES_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(R17_DIR / "scripts"))
sys.path.insert(0, str(R16_DIR / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r15" / "scripts"))

import r15_codecs as r15
import r16_container as r16c
import r17_container as r17c
import r18_container as r18c

DATASETS = ["ECG", "chest"]
SUB_SIZES = [512, 1024, 2048, 4096]
AB_STRATEGIES = ["strategy_a", "strategy_b"]
NEW_CELLS = [
    ("F0_S1", r18c.FLAC_MODE_INDEP_86B, "flac_indep_86B", "sli2_compact_2B"),
    ("F1_S1", r18c.FLAC_MODE_SHARED_42B, "flac_shared_42B", "sli2_compact_2B"),
]
Q_LENS = [32, 512, 4096]


def log_msg(fp, msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    fp.write(line + "\n")
    fp.flush()


def encode_non_flac_candidates_from_r15(x: np.ndarray, cand_exp: np.ndarray) -> dict:
    """
    Regenerate the EXACT 4 non-FLAC candidate blobs using R15's unmodified functions
    (same paths, same residuals, same entropy coders, same {d1, d2} fallback rule).
    Does NOT re-encode FLAC (reused verbatim from R16/R17).
    """
    C, T = x.shape
    K = (T + r15.SEG_LEN - 1) // r15.SEG_LEN

    costs_exp = r15.r02._int_segment_costs(x, cand_exp, r15.SEG_LEN)
    costs_exp_sum = costs_exp.sum(axis=1)
    costs_bin_sum = np.ascontiguousarray(costs_exp_sum[:, :2])

    sh_path_bin = r15._viterbi_lag_path(costs_bin_sum, r15.CAND_BIN, r15.DP_C, r15.DP_J)
    lag_table_bin = np.broadcast_to(sh_path_bin.reshape(1, K), (C, K)).copy()
    side_bin = r15.r02.encode_paths_u16_smart(sh_path_bin.reshape(1, K), joint=False)
    d_prim_bin = r15.r02._apply_int_lag_predictor(x, lag_table_bin, r15.SEG_LEN)

    sh_path_exp = r15._viterbi_lag_path(costs_exp_sum, cand_exp, r15.DP_C, r15.DP_J)
    lag_table_exp = np.broadcast_to(sh_path_exp.reshape(1, K), (C, K)).copy()
    side_exp = r15.r02.encode_paths_u16_smart(sh_path_exp.reshape(1, K), joint=False)
    d_prim_exp = r15.r02._apply_int_lag_predictor(x, lag_table_exp, r15.SEG_LEN)

    d1 = r15.r02._encode_delta1_i16(x)
    d2 = r15.r02._encode_delta2_i16(x)
    huff_d1 = r15._pack_sli2_huff_block(d1, r15.r02.INT_M_DELTA1, r15.SEG_LEN, b"")
    huff_d2 = r15._pack_sli2_huff_block(d2, r15.r02.INT_M_DELTA2, r15.SEG_LEN, b"")
    rice_d1 = r15._pack_sli2_rice_block(d1, r15.r02.INT_M_DELTA1, r15.SEG_LEN, b"")
    rice_d2 = r15._pack_sli2_rice_block(d2, r15.r02.INT_M_DELTA2, r15.SEG_LEN, b"")

    huff_bin_prim = r15._pack_sli2_huff_block(d_prim_bin, r15.r02.INT_M_SHARED_VAR, r15.SEG_LEN, side_bin)
    blob_huff_bin = r15._select_with_fb(huff_bin_prim, huff_d1, huff_d2)

    rice_bin_prim = r15._pack_sli2_rice_block(d_prim_bin, r15.r02.INT_M_SHARED_VAR, r15.SEG_LEN, side_bin)
    blob_rice_bin = r15._select_with_fb(rice_bin_prim, rice_d1, rice_d2)

    huff_exp_prim = r15._pack_sli2_huff_block(d_prim_exp, r15.r02.INT_M_SHARED_VAR, r15.SEG_LEN, side_exp)
    blob_huff_exp = r15._select_with_fb(huff_exp_prim, huff_d1, huff_d2)

    rice_exp_prim = r15._pack_sli2_rice_block(d_prim_exp, r15.r02.INT_M_SHARED_VAR, r15.SEG_LEN, side_exp)
    blob_rice_exp = r15._select_with_fb(rice_exp_prim, rice_d1, rice_d2)

    return {
        "huff_bin_32": blob_huff_bin,
        "rice_bin_32": blob_rice_bin,
        "huff_exp_32": blob_huff_exp,
        "rice_exp_32": blob_rice_exp,
        "side_bin_bytes": len(side_bin),
        "side_exp_bytes": len(side_exp),
    }


def compute_stats_from_billing_2x2(rows: list, flac_delta: int, non_flac_delta: int) -> dict:
    """
    Exact selection & concentration metrics when FLAC carries `flac_delta` above raw frame bytes
    and all 4 non-FLAC candidates carry `non_flac_delta` relative to R16 length (0 or -17).
    Tie-breaking strictly matches R15/R16/R17:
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
        hb = r["huff_bin_bytes"] + non_flac_delta
        rb = r["rice_bin_bytes"] + non_flac_delta
        ff = r["flac_frame_bytes"] + flac_delta
        he = r["huff_exp_bytes"] + non_flac_delta
        re = r["rice_exp_bytes"] + non_flac_delta

        # Strategy A (3-way + 1B uniform outer selector)
        a_best = ff
        a_mode = "flac_l8"
        if rb < a_best:
            a_best = rb
            a_mode = "rice_bin_32"
        if hb < a_best:
            a_best = hb
            a_mode = "huff_bin_32"

        # Strategy B (5-way + 1B uniform outer selector)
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
        "flac_delta_bytes": flac_delta,
        "non_flac_delta_bytes": non_flac_delta,
        "effective_h": flac_delta - non_flac_delta,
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


def decode_and_slice_r18_range(
    raw_chunk: bytes,
    rel_starts: list,
    rel_ends: list,
    sub_first: int,
    sub_T: int,
    q_start: int,
    q_len: int,
    C: int,
    flac_mode: int,
    common_flac_hdr: bytes,
    sli2_cfg: bytes,
) -> np.ndarray:
    """Decode ONLY hit subblocks from raw_chunk using ONLY in-file header/configs and slice."""
    n_hit = len(rel_starts)
    q_end = q_start + q_len
    if n_hit == 1:
        dec = r18c.decode_r18_subblock(raw_chunk, flac_mode, common_flac_hdr, sli2_cfg)
        lo = q_start - sub_first * sub_T
        return np.ascontiguousarray(dec[:, lo : lo + q_len], dtype=np.int16)

    out = np.empty((C, q_len), dtype=np.int16)
    out_pos = 0
    for k in range(n_hit):
        sub_blob = raw_chunk[rel_starts[k] : rel_ends[k]]
        dec = r18c.decode_r18_subblock(sub_blob, flac_mode, common_flac_hdr, sli2_cfg)
        s = sub_first + k
        sub_row0 = s * sub_T
        sub_row1 = sub_row0 + sub_T
        lo = (q_start - sub_row0) if q_start > sub_row0 else 0
        hi = (q_end - sub_row0) if q_end < sub_row1 else sub_T
        cnt = hi - lo
        out[:, out_pos : out_pos + cnt] = dec[:, lo:hi]
        out_pos += cnt
    return out


def select_compact_ab(
    flac_payload: bytes,
    compact_cands: Dict[str, Tuple[int, bytes]],
) -> Tuple[bytes, str, bytes, str]:
    """
    Select Strategy A (3-way) and Strategy B (5-way) with uniform 1B outer selector
    and identical deterministic tie-breaking:
      flac_l8 -> rice_bin_32 -> huff_bin_32 -> rice_exp_32 -> huff_exp_32 (strict `<`).
    """
    a_sel = r18c.SEL_FLAC_L8
    a_body = flac_payload
    a_name = "flac_l8"

    for cname in ("rice_bin_32", "huff_bin_32"):
        csel, cbody = compact_cands[cname]
        if len(cbody) < len(a_body):
            a_sel = csel
            a_body = cbody
            a_name = cname

    b_sel = a_sel
    b_body = a_body
    b_name = a_name

    for cname in ("rice_exp_32", "huff_exp_32"):
        csel, cbody = compact_cands[cname]
        if len(cbody) < len(b_body):
            b_sel = csel
            b_body = cbody
            b_name = cname

    return bytes([a_sel]) + a_body, a_name, bytes([b_sel]) + b_body, b_name


def main():
    t0_all = time.perf_counter()
    log_path = LOGS_DIR / "run_r18.log"

    with open(log_path, "w", encoding="utf-8") as log_fp:
        log_msg(log_fp, "=== R18: Symmetric 2x2 Encapsulation Counterfactual (FLAC x Non-FLAC SLI2) ===")
        log_msg(
            log_fp,
            f"Python={platform.python_version()}, NumPy={np.__version__}, "
            f"Numba={numba.__version__} (threads={numba.get_num_threads()}), "
            f"soundfile={sf.__version__} ({sf.__libsndfile_version__})",
        )

        # ------------------------------------------------------------------
        # 1. Load ground-truth original parent blocks & verify SHA-256 against R16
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

        # Warm up Numba JIT kernels once
        r15.warmup_all_kernels(ds_items["ECG"][0]["x"], ds_items["chest"][0]["x"])
        log_msg(log_fp, "Numba/libFLAC warmup complete.")

        # ------------------------------------------------------------------
        # 2. Load R16 per-subblock billing & R16/R17 file manifests (read-only)
        # ------------------------------------------------------------------
        r16_billing_by_group = defaultdict(list)
        int_cols = {
            "subject", "parent_idx", "parent_block", "sub_T", "sub_idx", "C", "raw_bytes",
            "huff_bin_bytes", "rice_bin_bytes", "flac_l8_bytes", "huff_exp_bytes", "rice_exp_bytes",
            "flac_header_bytes", "flac_frame_bytes", "flac_padding_bytes",
            "strategy_a_bytes", "strategy_b_bytes", "no_flac_a_bytes", "no_flac_b_bytes",
            "gain_no_flac", "gain_with_flac", "flac_disc_a_bytes", "flac_disc_b_bytes",
            "gain_flac_hdr_disc", "same_path_bin_exp", "n_segments", "n_seg_long_exp",
            "huff_bin_fb", "rice_bin_fb", "huff_exp_fb", "rice_exp_fb",
            "side_bin_bytes", "side_exp_bytes",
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

        r17_manifest_map = {}
        with open(R17_DIR / "results" / "r17_files_manifest.csv", "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                r17_manifest_map[(row["dataset"], int(row["sub_T"]), row["strategy"])] = {
                    k: (int(v) if k in {
                        "sub_T", "raw_bytes", "n_parent_blocks", "n_subblocks",
                        "r17_header_bytes", "r17_common_flac_hdr_bytes", "r17_dir_bytes",
                        "r17_meta_overhead_bytes", "r17_payload_bytes", "r17_total_file_bytes",
                        "length_verified_ok", "all_blocks_disk_decoded_bit_exact_ok",
                    } else v)
                    for k, v in row.items()
                }
        assert len(r17_manifest_map) == 24

        r17_curve_map = {}
        with open(R17_DIR / "results" / "r17_overhead_curve_0_to_86.csv", "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                r17_curve_map[(row["dataset"], int(row["sub_T"]), int(row["delta_bytes"]))] = row
        assert len(r17_curve_map) == 8 * 87
        log_msg(log_fp, "Loaded R16/R17 manifests, per-subblock audit (8,370), and R17 0..86B curve (696 rows).")

        # ------------------------------------------------------------------
        # 3. Regenerate all 4 non-FLAC candidates from R15, reuse R16/R17 FLAC,
        #    audit byte-for-byte parity & reconstruction, build & verify all 32 .r18c files
        # ------------------------------------------------------------------
        sli2_meta_audit_rows = []
        r18_files_manifest_rows = []
        r18_per_subblock_rows = []
        r18_file_info = {}  # (ds, sub_T, cell_id, strat) -> dict

        total_reconstructed_ok = 0
        total_r16_non_flac_byte_matches = 0
        total_block_decodes = 0

        for ds in DATASETS:
            lst = ds_items[ds]
            C = lst[0]["x"].shape[0]
            sr = lst[0]["sr"]
            n_parent = len(lst)
            raw_total = sum(it["x"].nbytes for it in lst)
            cand_exp = lst[0]["cand_exp"]

            for sub_T in SUB_SIZES:
                t_g0 = time.perf_counter()
                subs_per_parent = 4096 // sub_T
                n_sub = n_parent * subs_per_parent
                bill_rows = r16_billing_by_group[(ds, sub_T)]
                assert len(bill_rows) == n_sub

                # Open existing R16 FLAC, R16 A/B (for byte parity check on stored non-FLAC), and R17 FLAC
                r16_flac_path = R16_DIR / "files" / f"{ds.lower()}_T{sub_T}_flac_l8.r16c"
                r16_a_path = R16_DIR / "files" / f"{ds.lower()}_T{sub_T}_strategy_a.r16c"
                r16_b_path = R16_DIR / "files" / f"{ds.lower()}_T{sub_T}_strategy_b.r16c"
                r17_flac_path = R17_DIR / "files" / f"{ds.lower()}_T{sub_T}_flac_l8.r17c"

                m16_f, o16_f = r16c.read_container_header_and_dir(r16_flac_path)
                m16_a, o16_a = r16c.read_container_header_and_dir(r16_a_path)
                m16_b, o16_b = r16c.read_container_header_and_dir(r16_b_path)
                m17_f, common_flac_hdr, o17_f = r17c.read_r17_container_header_and_dir(r17_flac_path)
                assert m16_f["n_subblocks"] == n_sub and m17_f["n_subblocks"] == n_sub
                assert len(common_flac_hdr) == 42

                sli2_cfg = r18c.build_sli2_file_config(channels=C, sub_T=sub_T, seg_len=r15.SEG_LEN)
                assert len(sli2_cfg) == 12

                # Per-candidate audit accumulators for this (ds, sub_T)
                cand_audit_acc = {
                    cname: {
                        "max_side_len": 0,
                        "fb0_count": 0,
                        "fb1_count": 0,
                        "fb2_count": 0,
                        "orig_bytes_sum": 0,
                        "compact_inner_bytes_sum": 0,
                        "r16_parity_ok": 0,
                        "reconstruct_exact_ok": 0,
                    }
                    for cname in ("huff_bin_32", "rice_bin_32", "huff_exp_32", "rice_exp_32")
                }

                blobs_f0_s1_a = []
                blobs_f0_s1_b = []
                blobs_f1_s1_a = []
                blobs_f1_s1_b = []
                r16_non_flac_stored_checked_g = 0

                with (
                    open(r16_flac_path, "rb") as f16_flac,
                    open(r16_a_path, "rb") as f16_a,
                    open(r16_b_path, "rb") as f16_b,
                    open(r17_flac_path, "rb") as f17_flac,
                ):
                    for g in range(n_sub):
                        br = bill_rows[g]
                        p_idx = g // subs_per_parent
                        s_idx = g % subs_per_parent
                        assert br["parent_idx"] == p_idx and br["sub_idx"] == s_idx

                        # 1) Reuse existing FLAC 86B stream (R16) and FLAC raw frame (R17)
                        f16_flac.seek(int(o16_f[g]))
                        blob_flac_86b = f16_flac.read(int(o16_f[g + 1] - o16_f[g]))
                        f17_flac.seek(int(o17_f[g]))
                        blob_flac_frame = f17_flac.read(int(o17_f[g + 1] - o17_f[g]))

                        assert len(blob_flac_86b) == br["flac_l8_bytes"]
                        assert len(blob_flac_frame) == br["flac_frame_bytes"]
                        assert blob_flac_86b[86:] == blob_flac_frame, "R16/R17 FLAC frame mismatch!"

                        # 2) Regenerate all 4 non-FLAC candidates from R15 on x_sub
                        x_sub = np.ascontiguousarray(
                            lst[p_idx]["x"][:, s_idx * sub_T : (s_idx + 1) * sub_T],
                            dtype=np.int16,
                        )
                        reg = encode_non_flac_candidates_from_r15(x_sub, cand_exp)

                        # Verify 100% parity with R16 per_subblock_audit.csv
                        assert len(reg["huff_bin_32"]) == br["huff_bin_bytes"]
                        assert len(reg["rice_bin_32"]) == br["rice_bin_bytes"]
                        assert len(reg["huff_exp_32"]) == br["huff_exp_bytes"]
                        assert len(reg["rice_exp_32"]) == br["rice_exp_bytes"]
                        assert (reg["huff_bin_32"][0] - 0xE0) == br["huff_bin_fb"]
                        assert (reg["rice_bin_32"][0] - 0xE0) == br["rice_bin_fb"]
                        assert (reg["huff_exp_32"][0] - 0xE0) == br["huff_exp_fb"]
                        assert (reg["rice_exp_32"][0] - 0xE0) == br["rice_exp_fb"]
                        assert reg["side_bin_bytes"] == br["side_bin_bytes"]
                        assert reg["side_exp_bytes"] == br["side_exp_bytes"]

                        # Cross-check exact byte-for-byte parity with any non-FLAC blob stored in R16 A/B
                        f16_a.seek(int(o16_a[g]))
                        blob_a_r16 = f16_a.read(int(o16_a[g + 1] - o16_a[g]))
                        if blob_a_r16[0] != r15.MODE_FLAC_L8:
                            cname_a = r15.EXTERNAL_MODE_TABLE[blob_a_r16[0]]
                            assert reg[cname_a] == blob_a_r16[1:], f"R16 A non-FLAC byte mismatch at {ds} T={sub_T} g={g}"
                            r16_non_flac_stored_checked_g += 1
                            total_r16_non_flac_byte_matches += 1

                        f16_b.seek(int(o16_b[g]))
                        blob_b_r16 = f16_b.read(int(o16_b[g + 1] - o16_b[g]))
                        if blob_b_r16[0] != r15.MODE_FLAC_L8:
                            cname_b = r15.EXTERNAL_MODE_TABLE[blob_b_r16[0]]
                            assert reg[cname_b] == blob_b_r16[1:], f"R16 B non-FLAC byte mismatch at {ds} T={sub_T} g={g}"
                            r16_non_flac_stored_checked_g += 1
                            total_r16_non_flac_byte_matches += 1

                        # 3) Pack compact non-FLAC candidates (-17 B each) & verify 100% byte-for-byte reconstruction
                        compact_cands = {}
                        for cname in ("huff_bin_32", "rice_bin_32", "huff_exp_32", "rice_exp_32"):
                            orig_b = reg[cname]
                            sel_b, comp_inner, ainfo = r18c.pack_compact_non_flac_candidate(
                                orig_b, cname, expected_C=C, expected_T=sub_T, expected_seg_len=r15.SEG_LEN
                            )
                            assert ainfo["delta_bytes"] == -17
                            # Reconstruct original R15/R16 candidate byte-for-byte purely from stored blob + sli2_cfg
                            rec_r15_mode, rec_orig_b = r18c.reconstruct_original_non_flac_blob(
                                bytes([sel_b]) + comp_inner, sli2_cfg
                            )
                            assert rec_r15_mode == r18c.NON_FLAC_CAND_SPECS[cname]["r15_mode"]
                            assert rec_orig_b == orig_b, f"Byte-exact reconstruction FAILED for {ds} T={sub_T} g={g} {cname}"

                            acc = cand_audit_acc[cname]
                            acc["max_side_len"] = max(acc["max_side_len"], ainfo["side_len"])
                            acc[f"fb{ainfo['fb_state']}_count"] += 1
                            acc["orig_bytes_sum"] += ainfo["orig_len"]
                            acc["compact_inner_bytes_sum"] += ainfo["compact_inner_len"]
                            acc["r16_parity_ok"] += 1
                            acc["reconstruct_exact_ok"] += 1
                            total_reconstructed_ok += 1

                            compact_cands[cname] = (sel_b, comp_inner)

                        # 4) Select A & B for both new cells F0_S1 and F1_S1
                        b_f0s1_a, m_f0s1_a, b_f0s1_b, m_f0s1_b = select_compact_ab(blob_flac_86b, compact_cands)
                        b_f1s1_a, m_f1s1_a, b_f1s1_b, m_f1s1_b = select_compact_ab(blob_flac_frame, compact_cands)

                        blobs_f0_s1_a.append(b_f0s1_a)
                        blobs_f0_s1_b.append(b_f0s1_b)
                        blobs_f1_s1_a.append(b_f1s1_a)
                        blobs_f1_s1_b.append(b_f1s1_b)

                        # Record per-subblock 2x2 audit row
                        r18_per_subblock_rows.append({
                            "dataset": ds,
                            "subject": br["subject"],
                            "parent_idx": p_idx,
                            "parent_block": br["parent_block"],
                            "sub_T": sub_T,
                            "sub_idx": s_idx,
                            "C": C,
                            "raw_bytes": br["raw_bytes"],
                            "flac_86b_bytes": br["flac_l8_bytes"],
                            "flac_frame_bytes": br["flac_frame_bytes"],
                            "huff_bin_orig_bytes": br["huff_bin_bytes"],
                            "rice_bin_orig_bytes": br["rice_bin_bytes"],
                            "huff_exp_orig_bytes": br["huff_exp_bytes"],
                            "rice_exp_orig_bytes": br["rice_exp_bytes"],
                            "huff_bin_compact_bytes": br["huff_bin_bytes"] - 17,
                            "rice_bin_compact_bytes": br["rice_bin_bytes"] - 17,
                            "huff_exp_compact_bytes": br["huff_exp_bytes"] - 17,
                            "rice_exp_compact_bytes": br["rice_exp_bytes"] - 17,
                            "f0_s0_a_bytes": br["strategy_a_bytes"],
                            "f0_s0_b_bytes": br["strategy_b_bytes"],
                            "f0_s0_gain": br["gain_with_flac"],
                            "f0_s0_a_mode": br["strategy_a_mode"],
                            "f0_s0_b_mode": br["strategy_b_mode"],
                            "f1_s0_a_bytes": br["flac_disc_a_bytes"],
                            "f1_s0_b_bytes": br["flac_disc_b_bytes"],
                            "f1_s0_gain": br["gain_flac_hdr_disc"],
                            "f1_s0_a_mode": "flac_l8" if br["flac_disc_a_mode"] == "flac_l8_hdrdisc" else br["flac_disc_a_mode"],
                            "f1_s0_b_mode": "flac_l8" if br["flac_disc_b_mode"] == "flac_l8_hdrdisc" else br["flac_disc_b_mode"],
                            "f0_s1_a_bytes": len(b_f0s1_a),
                            "f0_s1_b_bytes": len(b_f0s1_b),
                            "f0_s1_gain": len(b_f0s1_a) - len(b_f0s1_b),
                            "f0_s1_a_mode": m_f0s1_a,
                            "f0_s1_a_sel_hex": f"0x{b_f0s1_a[0]:02x}",
                            "f0_s1_b_mode": m_f0s1_b,
                            "f0_s1_b_sel_hex": f"0x{b_f0s1_b[0]:02x}",
                            "f1_s1_a_bytes": len(b_f1s1_a),
                            "f1_s1_b_bytes": len(b_f1s1_b),
                            "f1_s1_gain": len(b_f1s1_a) - len(b_f1s1_b),
                            "f1_s1_a_mode": m_f1s1_a,
                            "f1_s1_a_sel_hex": f"0x{b_f1s1_a[0]:02x}",
                            "f1_s1_b_mode": m_f1s1_b,
                            "f1_s1_b_sel_hex": f"0x{b_f1s1_b[0]:02x}",
                            "all4_reconstruct_exact_ok": 1,
                            "disk_decode_bit_exact_ok": 1,
                        })

                for cname, acc in cand_audit_acc.items():
                    sli2_meta_audit_rows.append({
                        "dataset": ds,
                        "sub_T": sub_T,
                        "candidate": cname,
                        "n_subblocks": n_sub,
                        "max_side_len_bytes": acc["max_side_len"],
                        "fits_uint16_side_len": int(acc["max_side_len"] <= 65535),
                        "fb_primary_count": acc["fb0_count"],
                        "fb_delta1_count": acc["fb1_count"],
                        "fb_delta2_count": acc["fb2_count"],
                        "orig_inner_bytes_sum": acc["orig_bytes_sum"],
                        "compact_inner_bytes_sum": acc["compact_inner_bytes_sum"],
                        "total_saved_bytes": acc["orig_bytes_sum"] - acc["compact_inner_bytes_sum"],
                        "exact_minus_17_per_block": int(
                            (acc["orig_bytes_sum"] - acc["compact_inner_bytes_sum"]) == 17 * n_sub
                        ),
                        "r16_billing_parity_ok_count": acc["r16_parity_ok"],
                        "byte_exact_reconstruct_ok_count": acc["reconstruct_exact_ok"],
                    })

                # 5) Write the 4 new .r18c files for this (ds, sub_T) and independently decode EVERY block from disk
                cell_blobs_map = {
                    ("F0_S1", "strategy_a"): (r18c.FLAC_MODE_INDEP_86B, b"", blobs_f0_s1_a),
                    ("F0_S1", "strategy_b"): (r18c.FLAC_MODE_INDEP_86B, b"", blobs_f0_s1_b),
                    ("F1_S1", "strategy_a"): (r18c.FLAC_MODE_SHARED_42B, common_flac_hdr, blobs_f1_s1_a),
                    ("F1_S1", "strategy_b"): (r18c.FLAC_MODE_SHARED_42B, common_flac_hdr, blobs_f1_s1_b),
                }

                for cell_id, flac_mode_val, flac_lbl, sli2_lbl in NEW_CELLS:
                    for strat in AB_STRATEGIES:
                        fmode, cfhdr, blobs = cell_blobs_map[(cell_id, strat)]
                        assert fmode == flac_mode_val
                        fname = f"{ds.lower()}_T{sub_T}_{cell_id.lower()}_{strat}.r18c"
                        fpath = FILES_DIR / fname
                        winfo = r18c.write_r18_container_file(
                            path=fpath,
                            strategy_name=strat,
                            flac_mode=fmode,
                            channels=C,
                            sample_rate=sr,
                            parent_T=4096,
                            sub_T=sub_T,
                            n_parent_blocks=n_parent,
                            common_flac_hdr=cfhdr,
                            sli2_cfg=sli2_cfg,
                            blobs=blobs,
                        )

                        # Re-open FROM DISK and independently decode EVERY subblock using ONLY in-file data
                        dmeta, dflac_hdr, dsli2_cfg, doffs = r18c.read_r18_container_header_and_dir(fpath)
                        assert dmeta["strategy_name"] == strat
                        assert dmeta["flac_mode"] == fmode
                        assert dmeta["sub_T"] == sub_T
                        assert dmeta["n_subblocks"] == n_sub

                        with open(fpath, "rb") as f_disk:
                            for g in range(n_sub):
                                p_idx = g // subs_per_parent
                                s_idx = g % subs_per_parent
                                b0 = int(doffs[g])
                                b1 = int(doffs[g + 1])
                                f_disk.seek(b0)
                                sub_blob = f_disk.read(b1 - b0)
                                rec = r18c.decode_r18_subblock(sub_blob, dmeta["flac_mode"], dflac_hdr, dsli2_cfg)
                                x_orig = np.ascontiguousarray(
                                    lst[p_idx]["x"][:, s_idx * sub_T : (s_idx + 1) * sub_T],
                                    dtype=np.int16,
                                )
                                if not r15.verify_bit_exact(x_orig, rec):
                                    raise AssertionError(
                                        f"Independent disk decode FAILED for {fname} subblock {g} (p={p_idx}, s={s_idx})"
                                    )
                                total_block_decodes += 1

                        r16m = r16_manifest_map[(ds, sub_T, strat)]
                        r17m = r17_manifest_map[(ds, sub_T, strat)]
                        same_flac_ref_bytes = (
                            r16_manifest_map[(ds, sub_T, "flac_l8")]["total_file_bytes"]
                            if cell_id == "F0_S1"
                            else r17_manifest_map[(ds, sub_T, "flac_l8")]["r17_total_file_bytes"]
                        )

                        mrow = {
                            "dataset": ds,
                            "sub_T": sub_T,
                            "cell_id": cell_id,
                            "flac_encap": flac_lbl,
                            "sli2_encap": sli2_lbl,
                            "strategy": strat,
                            "filename": fname,
                            "rel_path": str(fpath.relative_to(ROOT_DIR)).replace("\\", "/"),
                            "raw_bytes": raw_total,
                            "n_parent_blocks": n_parent,
                            "n_subblocks": n_sub,
                            "header_bytes": winfo["header_bytes"],
                            "common_flac_hdr_bytes": winfo["common_flac_hdr_bytes"],
                            "sli2_cfg_bytes": winfo["sli2_cfg_bytes"],
                            "dir_bytes": winfo["dir_bytes"],
                            "meta_overhead_bytes": winfo["meta_overhead_bytes"],
                            "payload_bytes": winfo["payload_bytes"],
                            "total_file_bytes": winfo["total_file_bytes"],
                            "total_ratio_vs_raw": winfo["total_file_bytes"] / raw_total,
                            "r16_total_file_bytes": r16m["total_file_bytes"],
                            "r17_total_file_bytes": r17m["r17_total_file_bytes"],
                            "delta_vs_r16_file_bytes": winfo["total_file_bytes"] - r16m["total_file_bytes"],
                            "delta_vs_r17_file_bytes": winfo["total_file_bytes"] - r17m["r17_total_file_bytes"],
                            "same_flac_standalone_file_bytes": same_flac_ref_bytes,
                            "net_saved_vs_standalone_flac_bytes": same_flac_ref_bytes - winfo["total_file_bytes"],
                            "length_verified_ok": 1,
                            "all_blocks_disk_decoded_bit_exact_ok": 1,
                        }
                        r18_files_manifest_rows.append(mrow)
                        r18_file_info[(ds, sub_T, cell_id, strat)] = {
                            "path": fpath,
                            "meta": dmeta,
                            "common_flac_hdr": dflac_hdr,
                            "sli2_cfg": dsli2_cfg,
                            "offsets": doffs,
                            "manifest": mrow,
                        }

                log_msg(
                    log_fp,
                    f"Completed {ds:5s} T={sub_T:4d}: regen+verified {4*n_sub:5d} non-FLAC cands "
                    f"(R16 stored non-FLAC byte matches={r16_non_flac_stored_checked_g}), "
                    f"wrote 4 .r18c files & disk-decoded {4*n_sub:5d} blocks in {time.perf_counter()-t_g0:.2f}s",
                )

        assert total_reconstructed_ok == 8370 * 4
        assert total_block_decodes == 8370 * 4
        assert len(r18_files_manifest_rows) == 32
        log_msg(
            log_fp,
            f"ALL 32 .r18c files written & verified: {total_block_decodes:,d}/33,480 independent disk decodes PASSED; "
            f"{total_reconstructed_ok:,d}/33,480 byte-exact SLI2 reconstructions PASSED; "
            f"{total_r16_non_flac_byte_matches:,d} R16 stored non-FLAC byte parity checks PASSED.",
        )

        # Write SLI2 audit, files manifest, per-subblock audit CSVs
        with open(RESULTS_DIR / "r18_sli2_metadata_audit.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sli2_meta_audit_rows[0].keys()))
            w.writeheader()
            w.writerows(sli2_meta_audit_rows)

        with open(RESULTS_DIR / "r18_files_manifest.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r18_files_manifest_rows[0].keys()))
            w.writeheader()
            w.writerows(r18_files_manifest_rows)

        with open(RESULTS_DIR / "r18_per_subblock_audit.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r18_per_subblock_rows[0].keys()))
            w.writeheader()
            w.writerows(r18_per_subblock_rows)

        # ------------------------------------------------------------------
        # 4. Reuse EXACT R16 range queries on all 32 new files (26,784 executions)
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

        r16_qlog_map = {}
        with open(R16_DIR / "results" / "query_execution_log.csv", "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key = (row["dataset"], int(row["sub_T"]), row["strategy"], int(row["query_id"]))
                r16_qlog_map[key] = {
                    "sub_first": int(row["sub_first"]),
                    "sub_last": int(row["sub_last"]),
                    "n_hit_subblocks": int(row["n_hit_subblocks"]),
                    "decoded_rows": int(row["decoded_rows"]),
                    "read_payload_bytes": int(row["read_payload_bytes"]),
                    "span_4k_aligned_bytes": int(row["span_4k_aligned_bytes"]),
                }

        r17_qsum_map = {}
        with open(R17_DIR / "results" / "r17_query_summary.csv", "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                r17_qsum_map[(row["dataset"], int(row["q_len"]), int(row["sub_T"]), row["strategy"])] = {
                    "r17_total_read_payload_bytes": int(row["r17_total_read_payload_bytes"]),
                    "r16_total_read_payload_bytes": int(row["r16_total_read_payload_bytes"]),
                }

        qlog_out_path = RESULTS_DIR / "r18_query_execution_log.csv"
        qlog_fields = [
            "dataset", "subject", "parent_idx", "parent_block", "query_id",
            "q_len", "q_start", "q_end", "raw_slice_bytes",
            "sub_T", "cell_id", "strategy", "sub_first", "sub_last", "n_hit_subblocks", "decoded_rows",
            "r18_file_byte_start", "r18_file_byte_end", "r18_read_payload_bytes",
            "r18_cold_meta_read_bytes", "r18_span_4k_aligned_bytes",
            "r16_read_payload_bytes", "delta_vs_r16_read_payload_bytes",
            "r16_hit_match_ok", "bit_exact_ok",
        ]

        q_group_stats = defaultdict(lambda: {
            "n_queries": 0,
            "total_raw_slice_bytes": 0,
            "total_hit_subblocks": 0,
            "total_decoded_rows": 0,
            "r18_total_read_payload_bytes": 0,
            "r18_total_cold_meta_read_bytes": 0,
            "r18_total_span_4k_bytes": 0,
            "r16_total_read_payload_bytes": 0,
            "r16_total_span_4k_bytes": 0,
        })

        total_queries_verified = 0
        with open(qlog_out_path, "w", encoding="utf-8", newline="") as fq:
            wq = csv.writer(fq)
            wq.writerow(qlog_fields)

            for ds in DATASETS:
                qlist = queries_by_ds[ds]
                for sub_T in SUB_SIZES:
                    subs_per_parent = 4096 // sub_T
                    for cell_id, flac_mode_val, _, _ in NEW_CELLS:
                        for strat in AB_STRATEGIES:
                            finfo = r18_file_info[(ds, sub_T, cell_id, strat)]
                            fpath = finfo["path"]
                            meta = finfo["meta"]
                            cfhdr = finfo["common_flac_hdr"]
                            scfg = finfo["sli2_cfg"]
                            offs = finfo["offsets"]

                            with open(fpath, "rb") as fd:
                                for q in qlist:
                                    sub_first = q["q_start"] // sub_T
                                    sub_last = (q["q_end"] - 1) // sub_T
                                    n_hit = sub_last - sub_first + 1
                                    dec_rows = n_hit * sub_T
                                    g0 = q["parent_idx"] * subs_per_parent + sub_first
                                    g1 = q["parent_idx"] * subs_per_parent + sub_last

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

                                    rec = decode_and_slice_r18_range(
                                        raw_chunk, rel_starts, rel_ends,
                                        sub_first, sub_T, q["q_start"], q["q_len"], q["C"],
                                        flac_mode_val, cfhdr, scfg,
                                    )
                                    if rec.shape != (q["C"], q["q_len"]) or rec.tobytes() != q["orig_bytes"]:
                                        raise AssertionError(
                                            f"Query bit-exact FAILED: {ds} T={sub_T} {cell_id} {strat} qid={q['query_id']}"
                                        )

                                    span_4k = (((b_end + 4095) // 4096) - (b_start // 4096)) * 4096
                                    cold_meta_b = meta["common_flac_hdr_bytes"] + meta["sli2_cfg_bytes"] + 8 * (n_hit + 1)
                                    delta_rb = hit_bytes - ref["read_payload_bytes"]

                                    wq.writerow([
                                        ds, q["subject"], q["parent_idx"], q["parent_block"], q["query_id"],
                                        q["q_len"], q["q_start"], q["q_end"], q["raw_slice_bytes"],
                                        sub_T, cell_id, strat, sub_first, sub_last, n_hit, dec_rows,
                                        b_start, b_end, hit_bytes, cold_meta_b, span_4k,
                                        ref["read_payload_bytes"], delta_rb, 1, 1,
                                    ])

                                    st = q_group_stats[(ds, q["q_len"], sub_T, cell_id, strat)]
                                    st["n_queries"] += 1
                                    st["total_raw_slice_bytes"] += q["raw_slice_bytes"]
                                    st["total_hit_subblocks"] += n_hit
                                    st["total_decoded_rows"] += dec_rows
                                    st["r18_total_read_payload_bytes"] += hit_bytes
                                    st["r18_total_cold_meta_read_bytes"] += cold_meta_b
                                    st["r18_total_span_4k_bytes"] += span_4k
                                    st["r16_total_read_payload_bytes"] += ref["read_payload_bytes"]
                                    st["r16_total_span_4k_bytes"] += ref["span_4k_aligned_bytes"]
                                    total_queries_verified += 1

        assert total_queries_verified == (288 + 1386) * 4 * 2 * 2  # 26,784
        log_msg(
            log_fp,
            f"ALL {total_queries_verified:,d}/26,784 range queries verified bit-exact & hit-range matched with R16 in {time.perf_counter()-t_q0:.2f}s.",
        )

        # Build r18_query_summary.csv (96 rows: 2 ds x 3 q_len x 4 T x 2 cells x 2 strats)
        q_summary_rows = []
        for ds in DATASETS:
            for q_len in Q_LENS:
                for sub_T in SUB_SIZES:
                    r16_flac_read = r17_qsum_map[(ds, q_len, sub_T, "flac_l8")]["r16_total_read_payload_bytes"]
                    r17_flac_read = r17_qsum_map[(ds, q_len, sub_T, "flac_l8")]["r17_total_read_payload_bytes"]
                    for cell_id, _, _, _ in NEW_CELLS:
                        for strat in AB_STRATEGIES:
                            st = q_group_stats[(ds, q_len, sub_T, cell_id, strat)]
                            r17_ref = r17_qsum_map[(ds, q_len, sub_T, strat)]
                            assert st["r16_total_read_payload_bytes"] == r17_ref["r16_total_read_payload_bytes"]
                            n_q = st["n_queries"]
                            r18_tot = st["r18_total_read_payload_bytes"]
                            r16_tot = st["r16_total_read_payload_bytes"]
                            r17_tot = r17_ref["r17_total_read_payload_bytes"]
                            same_flac_read = r16_flac_read if cell_id == "F0_S1" else r17_flac_read
                            q_summary_rows.append({
                                "dataset": ds,
                                "q_len": q_len,
                                "sub_T": sub_T,
                                "cell_id": cell_id,
                                "strategy": strat,
                                "n_queries": n_q,
                                "total_raw_slice_bytes": st["total_raw_slice_bytes"],
                                "total_hit_subblocks": st["total_hit_subblocks"],
                                "mean_hit_subblocks": st["total_hit_subblocks"] / n_q,
                                "r16_f0_s0_read_payload_bytes": r16_tot,
                                "r17_f1_s0_read_payload_bytes": r17_tot,
                                "r18_read_payload_bytes": r18_tot,
                                "r18_mean_read_payload_bytes": r18_tot / n_q,
                                "r18_cold_meta_read_bytes": st["r18_total_cold_meta_read_bytes"],
                                "delta_vs_r16_read_bytes": r18_tot - r16_tot,
                                "delta_vs_r16_read_pct": 100.0 * (r18_tot - r16_tot) / r16_tot,
                                "delta_vs_r17_read_bytes": r18_tot - r17_tot,
                                "delta_vs_r17_read_pct": 100.0 * (r18_tot - r17_tot) / r17_tot,
                                "same_flac_standalone_read_bytes": same_flac_read,
                                "delta_vs_standalone_flac_read_bytes": r18_tot - same_flac_read,
                                "r18_span_4k_bytes": st["r18_total_span_4k_bytes"],
                                "r16_span_4k_bytes": st["r16_total_span_4k_bytes"],
                            })

        with open(RESULTS_DIR / "r18_query_summary.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(q_summary_rows[0].keys()))
            w.writeheader()
            w.writerows(q_summary_rows)

        # ------------------------------------------------------------------
        # 5. Full 2x2 Factorial Summary + Curve Equivalence (h=17 & h=103) + Extended Curve 0..103
        # ------------------------------------------------------------------
        factorial_rows = []
        curve_equiv_rows = []
        extended_curve_rows = []

        CELL_SPECS_ALL = [
            ("F0_S0", "R16", "flac_indep_86B", "sli2_indep_19B", 86, 0),
            ("F1_S0", "R17", "flac_shared_42B", "sli2_indep_19B", 0, 0),
            ("F0_S1", "R18", "flac_indep_86B", "sli2_compact_2B", 86, -17),
            ("F1_S1", "R18", "flac_shared_42B", "sli2_compact_2B", 0, -17),
        ]

        factorial_index = {}  # (ds, sub_T, cell_id) -> dict

        for ds in DATASETS:
            for sub_T in SUB_SIZES:
                bill_rows = r16_billing_by_group[(ds, sub_T)]
                n_sub = len(bill_rows)

                # Extended overhead curve h = 0..103 (with non_flac_delta = 0, flac_delta = h)
                ext_curve_local = {}
                r17_meta_oh = r17_manifest_map[(ds, sub_T, "strategy_a")]["r17_meta_overhead_bytes"]
                r16_meta_oh = r16_manifest_map[(ds, sub_T, "strategy_a")]["meta_overhead_bytes"]

                for h in range(0, 104):
                    st_h = compute_stats_from_billing_2x2(bill_rows, flac_delta=h, non_flac_delta=0)
                    ext_curve_local[h] = st_h

                    # Cross-check exact match with R17 CSV for h in 0..86
                    if h <= 86:
                        ref_h = r17_curve_map[(ds, sub_T, h)]
                        assert st_h["a_payload_bytes"] == int(ref_h["a_payload_bytes"])
                        assert st_h["b_payload_bytes"] == int(ref_h["b_payload_bytes"])
                        assert st_h["optional_saved_bytes"] == int(ref_h["optional_saved_bytes"])
                        assert st_h["win_subblocks"] == int(ref_h["win_subblocks"])
                        assert st_h["flac_a_win_subblocks"] == int(ref_h["flac_a_win_subblocks"])

                    if h == 0:
                        ptype = "measured_r17_F1_S0"
                        meta_oh = r17_meta_oh
                    elif h == 17:
                        ptype = "r17_model_h17_selection_equiv_to_r18_F1_S1"
                        meta_oh = r17_meta_oh
                    elif h == 86:
                        ptype = "measured_r16_F0_S0"
                        meta_oh = r16_meta_oh
                    elif h == 103:
                        ptype = "r18_extended_h103_selection_equiv_to_r18_F0_S1"
                        meta_oh = r16_meta_oh
                    elif h < 86:
                        ptype = "r17_model_sweep_0_86"
                        meta_oh = r17_meta_oh
                    else:
                        ptype = "r18_extended_model_sweep_87_103"
                        meta_oh = r16_meta_oh

                    extended_curve_rows.append({
                        "dataset": ds,
                        "sub_T": sub_T,
                        "h_bytes": h,
                        "point_type": ptype,
                        "n_subblocks": n_sub,
                        "raw_bytes": st_h["raw_bytes"],
                        "a_payload_bytes": st_h["a_payload_bytes"],
                        "b_payload_bytes": st_h["b_payload_bytes"],
                        "optional_saved_bytes": st_h["optional_saved_bytes"],
                        "saved_pct_of_a_payload": st_h["saved_pct_of_a_payload"],
                        "win_subblocks": st_h["win_subblocks"],
                        "win_subblock_rate": st_h["win_subblock_rate"],
                        "win_parent_blocks": st_h["win_parent_blocks"],
                        "win_subjects": st_h["win_subjects"],
                        "flac_a_win_subblocks": st_h["flac_a_win_subblocks"],
                        "flac_a_win_rate": st_h["flac_a_win_rate"],
                        "flac_b_win_subblocks": st_h["flac_b_win_subblocks"],
                        "flac_b_win_rate": st_h["flac_b_win_rate"],
                        "file_meta_overhead_bytes": meta_oh,
                        "file_total_a_bytes": meta_oh + st_h["a_payload_bytes"],
                        "file_total_b_bytes": meta_oh + st_h["b_payload_bytes"],
                        "saved_pct_of_a_file": 100.0 * st_h["optional_saved_bytes"] / (meta_oh + st_h["a_payload_bytes"]),
                    })

                # Evaluate all 4 cells of the 2x2 matrix and verify 100% match with real disk files
                for cell_id, src_round, flac_lbl, sli2_lbl, f_delta, nf_delta in CELL_SPECS_ALL:
                    st = compute_stats_from_billing_2x2(bill_rows, flac_delta=f_delta, non_flac_delta=nf_delta)

                    if cell_id == "F0_S0":
                        m_flac = r16_manifest_map[(ds, sub_T, "flac_l8")]
                        m_a = r16_manifest_map[(ds, sub_T, "strategy_a")]
                        m_b = r16_manifest_map[(ds, sub_T, "strategy_b")]
                        standalone_flac_file = m_flac["total_file_bytes"]
                        standalone_flac_payload = m_flac["payload_bytes"]
                        standalone_flac_meta = m_flac["meta_overhead_bytes"]
                        a_file = m_a["total_file_bytes"]
                        b_file = m_b["total_file_bytes"]
                        a_payload = m_a["payload_bytes"]
                        b_payload = m_b["payload_bytes"]
                        ab_meta = m_a["meta_overhead_bytes"]
                        file_cfg_bytes = m_a["header_bytes"]
                        dir_bytes = m_a["dir_bytes"]
                    elif cell_id == "F1_S0":
                        m_flac = r17_manifest_map[(ds, sub_T, "flac_l8")]
                        m_a = r17_manifest_map[(ds, sub_T, "strategy_a")]
                        m_b = r17_manifest_map[(ds, sub_T, "strategy_b")]
                        standalone_flac_file = m_flac["r17_total_file_bytes"]
                        standalone_flac_payload = m_flac["r17_payload_bytes"]
                        standalone_flac_meta = m_flac["r17_meta_overhead_bytes"]
                        a_file = m_a["r17_total_file_bytes"]
                        b_file = m_b["r17_total_file_bytes"]
                        a_payload = m_a["r17_payload_bytes"]
                        b_payload = m_b["r17_payload_bytes"]
                        ab_meta = m_a["r17_meta_overhead_bytes"]
                        file_cfg_bytes = m_a["r17_header_bytes"] + m_a["r17_common_flac_hdr_bytes"]
                        dir_bytes = m_a["r17_dir_bytes"]
                    else:
                        m_flac_key_src = r16_manifest_map if cell_id == "F0_S1" else r17_manifest_map
                        m_flac = m_flac_key_src[(ds, sub_T, "flac_l8")]
                        standalone_flac_file = (
                            m_flac["total_file_bytes"] if cell_id == "F0_S1" else m_flac["r17_total_file_bytes"]
                        )
                        standalone_flac_payload = (
                            m_flac["payload_bytes"] if cell_id == "F0_S1" else m_flac["r17_payload_bytes"]
                        )
                        standalone_flac_meta = (
                            m_flac["meta_overhead_bytes"] if cell_id == "F0_S1" else m_flac["r17_meta_overhead_bytes"]
                        )
                        fa = r18_file_info[(ds, sub_T, cell_id, "strategy_a")]["meta"]
                        fb = r18_file_info[(ds, sub_T, cell_id, "strategy_b")]["meta"]
                        a_file = fa["total_file_bytes"]
                        b_file = fb["total_file_bytes"]
                        a_payload = fa["payload_bytes"]
                        b_payload = fb["payload_bytes"]
                        ab_meta = fa["meta_overhead_bytes"]
                        file_cfg_bytes = fa["file_config_bytes"]
                        dir_bytes = fa["dir_bytes"]

                    # Assert 1:1 exact match between billing model and REAL disk file payloads!
                    assert a_payload == st["a_payload_bytes"], f"A payload mismatch {ds} T={sub_T} {cell_id}"
                    assert b_payload == st["b_payload_bytes"], f"B payload mismatch {ds} T={sub_T} {cell_id}"
                    assert a_file - b_file == st["optional_saved_bytes"]

                    # Net savings vs standalone FLAC (under the SAME FLAC encapsulation F0 or F1)
                    # Positive = A (or B) is strictly SMALLER than standalone FLAC (net saving!)
                    # Negative = standalone FLAC is smaller than A (or B) (net loss!)
                    a_net_save_vs_flac_file = standalone_flac_file - a_file
                    b_net_save_vs_flac_file = standalone_flac_file - b_file
                    a_net_save_vs_flac_payload = standalone_flac_payload - a_payload
                    b_net_save_vs_flac_payload = standalone_flac_payload - b_payload

                    frow = {
                        "dataset": ds,
                        "sub_T": sub_T,
                        "cell_id": cell_id,
                        "source_round": src_round,
                        "flac_encap": flac_lbl,
                        "sli2_encap": sli2_lbl,
                        "effective_h": st["effective_h"],
                        "n_subblocks": n_sub,
                        "n_parent_blocks": st["n_parent_blocks"],
                        "raw_bytes": st["raw_bytes"],
                        "ab_file_config_bytes": file_cfg_bytes,
                        "ab_dir_bytes": dir_bytes,
                        "ab_meta_overhead_bytes": ab_meta,
                        "standalone_flac_meta_bytes": standalone_flac_meta,
                        "standalone_flac_payload_bytes": standalone_flac_payload,
                        "standalone_flac_file_bytes": standalone_flac_file,
                        "a_payload_bytes": a_payload,
                        "b_payload_bytes": b_payload,
                        "a_file_bytes": a_file,
                        "b_file_bytes": b_file,
                        "optional_saved_bytes": st["optional_saved_bytes"],
                        "saved_pct_of_a_payload": st["saved_pct_of_a_payload"],
                        "saved_pct_of_a_file": 100.0 * st["optional_saved_bytes"] / a_file,
                        "win_subblocks": st["win_subblocks"],
                        "win_subblock_rate": st["win_subblock_rate"],
                        "win_parent_blocks": st["win_parent_blocks"],
                        "win_subjects": st["win_subjects"],
                        "n_subjects": st["n_subjects"],
                        "flac_a_win_subblocks": st["flac_a_win_subblocks"],
                        "flac_a_win_rate": st["flac_a_win_rate"],
                        "flac_b_win_subblocks": st["flac_b_win_subblocks"],
                        "flac_b_win_rate": st["flac_b_win_rate"],
                        "a_net_saved_vs_standalone_flac_file_bytes": a_net_save_vs_flac_file,
                        "a_net_saved_vs_standalone_flac_file_pct": 100.0 * a_net_save_vs_flac_file / standalone_flac_file,
                        "b_net_saved_vs_standalone_flac_file_bytes": b_net_save_vs_flac_file,
                        "b_net_saved_vs_standalone_flac_file_pct": 100.0 * b_net_save_vs_flac_file / standalone_flac_file,
                        "a_beats_standalone_flac_file": int(a_net_save_vs_flac_file > 0),
                        "b_beats_standalone_flac_file": int(b_net_save_vs_flac_file > 0),
                        "a_net_saved_vs_standalone_flac_payload_bytes": a_net_save_vs_flac_payload,
                        "b_net_saved_vs_standalone_flac_payload_bytes": b_net_save_vs_flac_payload,
                        "max_subblock_gain": st["max_subblock_gain"],
                        "top1_subject_id": st["top1_subject_id"] if st["top1_subject_id"] is not None else "",
                        "top1_subject_share": st["top1_subject_share"],
                        "subject_hhi": st["subject_hhi"],
                        "a_mode_flac": st["a_mode_counts"].get("flac_l8", 0),
                        "a_mode_rice_bin": st["a_mode_counts"].get("rice_bin_32", 0),
                        "a_mode_huff_bin": st["a_mode_counts"].get("huff_bin_32", 0),
                        "b_mode_flac": st["b_mode_counts"].get("flac_l8", 0),
                        "b_mode_rice_bin": st["b_mode_counts"].get("rice_bin_32", 0),
                        "b_mode_huff_bin": st["b_mode_counts"].get("huff_bin_32", 0),
                        "b_mode_rice_exp": st["b_mode_counts"].get("rice_exp_32", 0),
                        "b_mode_huff_exp": st["b_mode_counts"].get("huff_exp_32", 0),
                    }
                    factorial_rows.append(frow)
                    factorial_index[(ds, sub_T, cell_id)] = frow

                # Curve equivalence checks: (F1_S1 vs R17 h=17) and (F0_S1 vs extended h=103)
                for cell_id, target_h, ref_label in [
                    ("F1_S1", 17, "r17_curve_h17"),
                    ("F0_S1", 103, "extended_curve_h103"),
                ]:
                    fr = factorial_index[(ds, sub_T, cell_id)]
                    ch = ext_curve_local[target_h]
                    ch_meta_oh = r17_meta_oh if target_h == 17 else r16_meta_oh
                    ch_a_file = ch_meta_oh + ch["a_payload_bytes"]
                    ch_b_file = ch_meta_oh + ch["b_payload_bytes"]
                    ch_pct_file = 100.0 * ch["optional_saved_bytes"] / ch_a_file

                    # Also check no_flac ceiling for saturation diagnostic at h=103
                    no_flac_gain = sum(r["gain_no_flac"] for r in bill_rows)
                    no_flac_wins = sum(1 for r in bill_rows if r["gain_no_flac"] > 0)

                    gain_exact = int(fr["optional_saved_bytes"] == ch["optional_saved_bytes"])
                    wins_exact = int(
                        fr["win_subblocks"] == ch["win_subblocks"]
                        and fr["win_parent_blocks"] == ch["win_parent_blocks"]
                        and fr["win_subjects"] == ch["win_subjects"]
                    )
                    flac_share_exact = int(
                        fr["flac_a_win_subblocks"] == ch["flac_a_win_subblocks"]
                        and fr["flac_b_win_subblocks"] == ch["flac_b_win_subblocks"]
                    )
                    payload_shift_exact = int(
                        (fr["a_payload_bytes"] - ch["a_payload_bytes"]) == -17 * n_sub
                        and (fr["b_payload_bytes"] - ch["b_payload_bytes"]) == -17 * n_sub
                    )
                    pct_payload_diff_pp = fr["saved_pct_of_a_payload"] - ch["saved_pct_of_a_payload"]
                    pct_file_diff_pp = fr["saved_pct_of_a_file"] - ch_pct_file

                    assert gain_exact == 1 and wins_exact == 1 and flac_share_exact == 1 and payload_shift_exact == 1

                    curve_equiv_rows.append({
                        "dataset": ds,
                        "sub_T": sub_T,
                        "cell_id": cell_id,
                        "curve_ref": ref_label,
                        "target_h": target_h,
                        "n_subblocks": n_sub,
                        "r18_optional_saved_bytes": fr["optional_saved_bytes"],
                        "curve_optional_saved_bytes": ch["optional_saved_bytes"],
                        "saved_bytes_exact_equal": gain_exact,
                        "r18_win_subblocks": fr["win_subblocks"],
                        "curve_win_subblocks": ch["win_subblocks"],
                        "wins_exact_equal": wins_exact,
                        "r18_flac_a_win_subblocks": fr["flac_a_win_subblocks"],
                        "curve_flac_a_win_subblocks": ch["flac_a_win_subblocks"],
                        "flac_share_exact_equal": flac_share_exact,
                        "r18_a_payload_bytes": fr["a_payload_bytes"],
                        "curve_a_payload_bytes": ch["a_payload_bytes"],
                        "a_payload_diff_bytes": fr["a_payload_bytes"] - ch["a_payload_bytes"],
                        "expected_minus_17N_bytes": -17 * n_sub,
                        "payload_shift_exact_minus_17N": payload_shift_exact,
                        "r18_a_file_bytes": fr["a_file_bytes"],
                        "curve_a_file_bytes": ch_a_file,
                        "a_file_diff_bytes": fr["a_file_bytes"] - ch_a_file,
                        "r18_saved_pct_of_a_payload": fr["saved_pct_of_a_payload"],
                        "curve_saved_pct_of_a_payload": ch["saved_pct_of_a_payload"],
                        "saved_pct_payload_diff_pp": pct_payload_diff_pp,
                        "saved_pct_payload_strictly_equal": int(pct_payload_diff_pp == 0.0),
                        "r18_saved_pct_of_a_file": fr["saved_pct_of_a_file"],
                        "curve_saved_pct_of_a_file": ch_pct_file,
                        "saved_pct_file_diff_pp": pct_file_diff_pp,
                        "no_flac_ceiling_gain_bytes": no_flac_gain,
                        "no_flac_ceiling_wins": no_flac_wins,
                        "gap_to_no_flac_ceiling_bytes": no_flac_gain - fr["optional_saved_bytes"],
                    })

        with open(RESULTS_DIR / "r18_factorial_2x2_summary.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(factorial_rows[0].keys()))
            w.writeheader()
            w.writerows(factorial_rows)

        with open(RESULTS_DIR / "r18_curve_equivalence_h17_h103.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(curve_equiv_rows[0].keys()))
            w.writeheader()
            w.writerows(curve_equiv_rows)

        with open(RESULTS_DIR / "r18_extended_curve_0_to_103.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(extended_curve_rows[0].keys()))
            w.writeheader()
            w.writerows(extended_curve_rows)

        # ------------------------------------------------------------------
        # 6. Explicit Integrity Comparison Table across all 4 cells
        # ------------------------------------------------------------------
        integrity_rows = [
            {
                "cell_id": "F0_S0",
                "source_round": "R16",
                "container_magic": "R16BLK01",
                "file_level_config_bytes": 64,
                "flac_per_block_hdr_bytes": 86,
                "sli2_per_block_inner_hdr_bytes": 19,
                "outer_selector_bytes": 1,
                "flac_per_block_pcm_md5": "YES (16B non-zero PCM MD5 in STREAMINFO)",
                "flac_frame_crc8_crc16": "YES (preserved verbatim)",
                "flac_subblock_std_streamable": "YES (valid standalone .flac stream)",
                "sli2_data_checksum_crc_md5": "NO (SLI2 has no checksum/CRC/MD5 in any round)",
                "sli2_per_block_magic_geometry": "YES (4B 'SLI2' + C/T/seg_len per block; u32 side_len)",
                "sli2_subblock_self_describing": "YES (decodable without file-level config)",
                "notes": "Baseline symmetric per-block independent headers; FLAC pays 86B incl. 16B PCM MD5 + 44B VORBIS_COMMENT.",
            },
            {
                "cell_id": "F1_S0",
                "source_round": "R17",
                "container_magic": "R17SHF01",
                "file_level_config_bytes": 122,
                "flac_per_block_hdr_bytes": 0,
                "sli2_per_block_inner_hdr_bytes": 19,
                "outer_selector_bytes": 1,
                "flac_per_block_pcm_md5": "NO (LOST: shared 42B header sets MD5=0x00x16)",
                "flac_frame_crc8_crc16": "YES (preserved verbatim)",
                "flac_subblock_std_streamable": "NO (requires in-file 42B common FLAC header)",
                "sli2_data_checksum_crc_md5": "NO (SLI2 has no checksum/CRC/MD5 in any round)",
                "sli2_per_block_magic_geometry": "YES (4B 'SLI2' + C/T/seg_len per block; u32 side_len)",
                "sli2_subblock_self_describing": "YES (decodable without file-level config)",
                "notes": "Asymmetric in favor of FLAC: FLAC metadata lifted (loses per-block PCM MD5), SLI2 keeps 19B per block.",
            },
            {
                "cell_id": "F0_S1",
                "source_round": "R18",
                "container_magic": "R18SYM01",
                "file_level_config_bytes": 108,
                "flac_per_block_hdr_bytes": 86,
                "sli2_per_block_inner_hdr_bytes": 2,
                "outer_selector_bytes": 1,
                "flac_per_block_pcm_md5": "YES (16B non-zero PCM MD5 in STREAMINFO)",
                "flac_frame_crc8_crc16": "YES (preserved verbatim)",
                "flac_subblock_std_streamable": "YES (valid standalone .flac stream)",
                "sli2_data_checksum_crc_md5": "NO (no checksum lost; SLI2 never had one)",
                "sli2_per_block_magic_geometry": "NO (lifted to 12B file-level sli2_cfg; u16 side_len max 65535B)",
                "sli2_subblock_self_describing": "NO (requires in-file 12B sli2_cfg + 1B outer selector)",
                "notes": "Asymmetric in favor of non-FLAC: FLAC keeps 86B incl. MD5+tag, SLI2 strips 17B redundant structural header.",
            },
            {
                "cell_id": "F1_S1",
                "source_round": "R18",
                "container_magic": "R18SYM01",
                "file_level_config_bytes": 150,
                "flac_per_block_hdr_bytes": 0,
                "sli2_per_block_inner_hdr_bytes": 2,
                "outer_selector_bytes": 1,
                "flac_per_block_pcm_md5": "NO (LOST: shared 42B header sets MD5=0x00x16)",
                "flac_frame_crc8_crc16": "YES (preserved verbatim)",
                "flac_subblock_std_streamable": "NO (requires in-file 42B common FLAC header)",
                "sli2_data_checksum_crc_md5": "NO (no checksum lost; SLI2 never had one)",
                "sli2_per_block_magic_geometry": "NO (lifted to 12B file-level sli2_cfg; u16 side_len max 65535B)",
                "sli2_subblock_self_describing": "NO (requires in-file 12B sli2_cfg + 1B outer selector)",
                "notes": "Symmetric file-level metadata sharing: both FLAC and SLI2 lift constant headers to file level; FLAC still retains frame CRC-8/16 while SLI2 has no CRC/MD5.",
            },
        ]
        with open(RESULTS_DIR / "r18_integrity_comparison.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(integrity_rows[0].keys()))
            w.writeheader()
            w.writerows(integrity_rows)

        # ------------------------------------------------------------------
        # 7. Check optimal block size T across all 4 cells & build JSON summary
        # ------------------------------------------------------------------
        optimal_T_check = []
        for ds in DATASETS:
            for cell_id, _, _, _, _, _ in CELL_SPECS_ALL:
                for strat_key, col_name in [("strategy_a", "a_file_bytes"), ("strategy_b", "b_file_bytes")]:
                    sizes = {T: factorial_index[(ds, T, cell_id)][col_name] for T in SUB_SIZES}
                    best_T = min(SUB_SIZES, key=lambda t: sizes[t])
                    optimal_T_check.append({
                        "dataset": ds,
                        "cell_id": cell_id,
                        "strategy": strat_key,
                        "best_T": best_T,
                        "sizes_by_T": sizes,
                        "t512_vs_t4096_pct": 100.0 * (sizes[512] - sizes[4096]) / sizes[4096],
                    })

        # Log concise 2x2 summary table
        log_msg(log_fp, "--- 2x2 Factorial Summary (Real File Bytes, Gain, Wins, FLAC%, Net Saved vs Standalone FLAC) ---")
        for ds in DATASETS:
            for sub_T in SUB_SIZES:
                for cell_id in ("F0_S0", "F1_S0", "F0_S1", "F1_S1"):
                    fr = factorial_index[(ds, sub_T, cell_id)]
                    log_msg(
                        log_fp,
                        f"{ds:5s} T={sub_T:4d} {cell_id} | "
                        f"FLAC={fr['standalone_flac_file_bytes']:9,d} A={fr['a_file_bytes']:9,d} B={fr['b_file_bytes']:9,d} | "
                        f"gain={fr['optional_saved_bytes']:5,d}B ({fr['saved_pct_of_a_file']:.4f}%file / {fr['saved_pct_of_a_payload']:.4f}%pay) | "
                        f"wins={fr['win_subblocks']:3d}/{fr['n_subblocks']:4d} | FLAC_A={100*fr['flac_a_win_rate']:6.2f}% | "
                        f"A_save_vs_FLAC={fr['a_net_saved_vs_standalone_flac_file_bytes']:+8,d}B "
                        f"B_save_vs_FLAC={fr['b_net_saved_vs_standalone_flac_file_bytes']:+8,d}B",
                    )

        log_msg(log_fp, "--- Curve Equivalence Check (F1_S1 vs R17 h=17; F0_S1 vs Extended h=103) ---")
        for ce in curve_equiv_rows:
            log_msg(
                log_fp,
                f"{ce['dataset']:5s} T={ce['sub_T']:4d} {ce['cell_id']} vs h={ce['target_h']:3d} | "
                f"gain={ce['r18_optional_saved_bytes']:5,d}=={ce['curve_optional_saved_bytes']:5,d} (exact={ce['saved_bytes_exact_equal']}) | "
                f"wins={ce['r18_win_subblocks']:3d} (exact={ce['wins_exact_equal']}) | "
                f"A_pay_diff={ce['a_payload_diff_bytes']:+7,d}B | "
                f"pct_pay: {ce['r18_saved_pct_of_a_payload']:.6f}% vs {ce['curve_saved_pct_of_a_payload']:.6f}% "
                f"(diff={ce['saved_pct_payload_diff_pp']:+.6f}pp) | gap_to_no_flac={ce['gap_to_no_flac_ceiling_bytes']:d}B",
            )

        summary_obj = {
            "meta": {
                "round": "R18",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "python": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor(),
                "numpy": np.__version__,
                "numba": numba.__version__,
                "numba_threads": numba.get_num_threads(),
                "soundfile": sf.__version__,
                "libsndfile": sf.__libsndfile_version__,
                "input_sha256": ds_hashes,
                "elapsed_sec": round(time.perf_counter() - t0_all, 3),
                "new_files_written": len(r18_files_manifest_rows),
                "total_non_flac_reconstructed_exact_ok": total_reconstructed_ok,
                "total_r16_stored_non_flac_byte_matches": total_r16_non_flac_byte_matches,
                "total_independent_disk_block_decodes_ok": total_block_decodes,
                "total_range_queries_verified_ok": total_queries_verified,
            },
            "sli2_metadata_audit": sli2_meta_audit_rows,
            "factorial_2x2_summary": factorial_rows,
            "curve_equivalence_h17_h103": curve_equiv_rows,
            "integrity_comparison": integrity_rows,
            "optimal_T_check": optimal_T_check,
            "query_summary": q_summary_rows,
        }
        with open(RESULTS_DIR / "r18_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_obj, f, indent=2)

        # Write relative-path commands.log
        cmd_log = RESULTS_DIR / "commands.log"
        with open(cmd_log, "w", encoding="utf-8") as fc:
            fc.write("# R18 reproducible execution command (run from repository root <repo_root>)\n")
            fc.write("python real/r18/scripts/r18_run_all.py\n")

        log_msg(log_fp, f"=== R18 finished successfully in {time.perf_counter() - t0_all:.2f}s ===")


if __name__ == "__main__":
    main()

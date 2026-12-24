"""
R16 Part 1: Independent Subblock Granularity Audit (512, 1024, 2048, 4096) & Container File Builder.

Strictly local CPU, single-threaded numerical libraries, zero external calls/installs, relative paths only.
Writes ONLY under real/r16/.

What this script does:
  1. Reuses real/r15/scripts/r15_codecs.py to load exact ECG (96 parent blocks, C=2, T=4096, sr=360)
     and chest (462 parent blocks, C=3, T=4096, sr=52) workloads.
  2. Non-overlappingly splits each 4096-row parent block into independent subblocks of
     sub_T in {512, 1024, 2048, 4096} (no cross-parent splitting, no tail trimming), keeping
     exact SEG_LEN=32 and original lag windows ([140, 460] ECG, [20, 67] chest).
  3. Genuinely encodes all 5 candidates, Strategy A, Strategy B, and standalone FLAC L8 on every subblock,
     parses exact FLAC container header bytes per subblock, and verifies 100% bit-exact decoding of
     ALL 5 candidates + Strategy A + Strategy B + standalone FLAC L8.
  4. Verifies sub_T=4096 block-by-block against real/r15/results/per_block_billing.csv AND cross-checks
     against audit/menu_bound.csv (discount=0 and discount=86).
  5. Writes 24 real standalone R16BLK01 binary container files (2 datasets x 4 granularities x 3 strategies)
     with 64B fixed header and explicit uint64 byte offset table, checking total file length on disk.
  6. Outputs complete per-subblock CSV, 3-regime summary (no_flac, with_flac, flac_hdr_discount),
     per-subject breakdown, concentration metrics, raw data sizes, directory overhead, and JSON summary.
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

R16_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R16_DIR.parent
ROOT_DIR = REAL_DIR.parent
SCRIPTS_DIR = R16_DIR / "scripts"
RESULTS_DIR = R16_DIR / "results"
FILES_DIR = R16_DIR / "files"
LOGS_DIR = R16_DIR / "logs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FILES_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(REAL_DIR / "r15" / "scripts"))

import r15_codecs as r15
import r16_container as r16c

SUB_SIZES = [512, 1024, 2048, 4096]
STRATEGIES = ["flac_l8", "strategy_a", "strategy_b"]


def log_msg(fp, msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    fp.write(line + "\n")
    fp.flush()


def parse_flac_header_info(raw: bytes, expected_samples: int, expected_channels: int, expected_sr: int) -> dict:
    """Parse FLAC metadata blocks to determine exact standalone container header length."""
    if raw[:4] != b"fLaC":
        raise ValueError("Missing fLaC magic")
    pos = 4
    padding_bytes = 0
    block_types = []
    streaminfo_samples = None
    streaminfo_ch = None
    streaminfo_sr = None
    while True:
        hdr = raw[pos]
        is_last = (hdr >> 7) & 1
        btype = hdr & 0x7F
        blen = int.from_bytes(raw[pos + 1 : pos + 4], "big")
        body = raw[pos + 4 : pos + 4 + blen]
        block_types.append((btype, 4 + blen))
        if btype == 0:
            packed = int.from_bytes(body[10:18], "big")
            streaminfo_sr = (packed >> 44) & 0xFFFFF
            streaminfo_ch = ((packed >> 41) & 0x7) + 1
            streaminfo_samples = packed & 0xFFFFFFFFF
        elif btype == 1:
            padding_bytes += 4 + blen
        pos += 4 + blen
        if is_last:
            break

    sync = (raw[pos] << 8) | raw[pos + 1]
    if sync not in (0xFFF8, 0xFFF9):
        raise ValueError(f"Invalid FLAC first frame sync 0x{sync:04x} at offset {pos}")
    assert streaminfo_samples == expected_samples, f"FLAC samples {streaminfo_samples} != {expected_samples}"
    assert streaminfo_ch == expected_channels, f"FLAC ch {streaminfo_ch} != {expected_channels}"
    assert streaminfo_sr == expected_sr, f"FLAC sr {streaminfo_sr} != {expected_sr}"

    return {
        "header_bytes": pos,
        "frame_bytes": len(raw) - pos,
        "padding_bytes": padding_bytes,
        "block_types": block_types,
    }


def compute_regime_stats(rows: list, gain_key: str, a_key: str, b_key: str) -> dict:
    """Compute totals, win rates, per-subject breakdown, and concentration metrics for one regime."""
    n_sub = len(rows)
    parent_gains = defaultdict(int)
    subj_gains = defaultdict(int)
    subj_wins = defaultdict(int)
    subj_subs = defaultdict(int)
    subj_a = defaultdict(int)
    subj_b = defaultdict(int)

    gains = []
    total_a = 0
    total_b = 0
    total_raw = 0
    win_sub = 0

    for r in rows:
        g = r[gain_key]
        a = r[a_key]
        b = r[b_key]
        s = r["subject"]
        p = r["parent_idx"]
        gains.append(g)
        total_a += a
        total_b += b
        total_raw += r["raw_bytes"]
        if g > 0:
            win_sub += 1
            subj_wins[s] += 1
        parent_gains[p] += g
        subj_gains[s] += g
        subj_subs[s] += 1
        subj_a[s] += a
        subj_b[s] += b

    total_gain = sum(gains)
    assert total_gain == total_a - total_b, f"Gain sum mismatch: {total_gain} vs {total_a - total_b}"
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
        sub_hhi = sum((g / total_gain) ** 2 for g in gains if g > 0)
        eff_win_subblocks = 1.0 / sub_hhi
        eff_win_subjects = 1.0 / subj_hhi
    else:
        max_sub_gain = 0
        top1_sub_share = 0.0
        top3_sub_share = 0.0
        top5_sub_share = 0.0
        top1_subj_id, top1_subj_gain = None, 0
        top1_subj_share = 0.0
        top3_subj_share = 0.0
        subj_hhi = 0.0
        sub_hhi = 0.0
        eff_win_subblocks = 0.0
        eff_win_subjects = 0.0

    return {
        "n_subblocks": n_sub,
        "n_parent_blocks": n_parent,
        "n_subjects": n_subj,
        "raw_bytes": total_raw,
        "a_bytes": total_a,
        "b_bytes": total_b,
        "optional_saved_bytes": total_gain,
        "saved_pct_of_a": (100.0 * total_gain / total_a) if total_a > 0 else 0.0,
        "saved_pct_of_raw": (100.0 * total_gain / total_raw) if total_raw > 0 else 0.0,
        "a_ratio_vs_raw": total_a / total_raw,
        "b_ratio_vs_raw": total_b / total_raw,
        "win_subblocks": win_sub,
        "win_subblock_rate": win_sub / n_sub,
        "win_parent_blocks": win_parent,
        "win_parent_block_rate": win_parent / n_parent,
        "win_subjects": win_subj,
        "win_subject_rate": win_subj / n_subj,
        "max_subblock_gain": max_sub_gain,
        "top1_subblock_share": top1_sub_share,
        "top3_subblock_share": top3_sub_share,
        "top5_subblock_share": top5_sub_share,
        "top1_subject_id": top1_subj_id,
        "top1_subject_gain": top1_subj_gain,
        "top1_subject_share": top1_subj_share,
        "top3_subject_share": top3_subj_share,
        "subject_hhi": subj_hhi,
        "subblock_hhi": sub_hhi,
        "eff_win_subjects": eff_win_subjects,
        "eff_win_subblocks": eff_win_subblocks,
    }


def main():
    t0_all = time.perf_counter()
    log_path = LOGS_DIR / "run_part1.log"
    with open(log_path, "w", encoding="utf-8") as log_fp:
        log_msg(log_fp, "=== R16 Part 1: Granularity Audit & Container Build ===")
        log_msg(log_fp, f"Python={platform.python_version()}, NumPy={np.__version__}, "
                        f"Numba={numba.__version__} (threads={numba.get_num_threads()}), "
                        f"soundfile={sf.__version__} ({sf.__libsndfile_version__})")

        # 1. Load exact R12/R15 workload
        items = r15.load_r12_workload()
        ds_items = {
            "ECG": [it for it in items if it["dataset"] == "ECG"],
            "chest": [it for it in items if it["dataset"] == "chest"],
        }
        assert len(ds_items["ECG"]) == 96
        assert len(ds_items["chest"]) == 462

        # Input SHA-256 checksums
        ds_hashes = {}
        for ds, lst in ds_items.items():
            h = hashlib.sha256()
            for it in lst:
                h.update(it["x"].tobytes())
            ds_hashes[ds] = h.hexdigest()
            log_msg(log_fp, f"Loaded {ds}: {len(lst)} parent blocks, raw_bytes={sum(it['x'].nbytes for it in lst)}, sha256={ds_hashes[ds][:16]}...")

        # 2. Warmup JIT kernels
        log_msg(log_fp, "Warming up Numba JIT & libFLAC kernels...")
        r15.warmup_all_kernels(ds_items["ECG"][0]["x"], ds_items["chest"][0]["x"])
        log_msg(log_fp, "Warmup complete.")

        # 3. Full audit across all (dataset, sub_T)
        all_rows = []
        # Store blobs per (dataset, sub_T, strategy) in parent-major order to write container files
        container_blobs = {
            (ds, sub_T, strat): []
            for ds in ["ECG", "chest"]
            for sub_T in SUB_SIZES
            for strat in STRATEGIES
        }

        total_decodes = 0
        decode_failures = 0

        for ds in ["ECG", "chest"]:
            lst = ds_items[ds]
            for sub_T in SUB_SIZES:
                t_g0 = time.perf_counter()
                subs_per_parent = 4096 // sub_T
                n_seg = sub_T // r15.SEG_LEN
                cand_exp = lst[0]["cand_exp"]
                assert int(cand_exp.max()) < sub_T, f"Lag {cand_exp.max()} >= sub_T {sub_T}"

                for p_idx, it in enumerate(lst):
                    x_parent = it["x"]
                    sr = it["sr"]
                    subj = it["subject"]
                    blk = it["block"]
                    C = x_parent.shape[0]

                    for s_idx in range(subs_per_parent):
                        x_sub = np.ascontiguousarray(
                            x_parent[:, s_idx * sub_T : (s_idx + 1) * sub_T], dtype=np.int16
                        )
                        assert x_sub.shape == (C, sub_T) and x_sub.dtype == np.int16

                        aud = r15.encode_block_full_audit(x_sub, sr, cand_exp)

                        # Parse exact FLAC standalone header length
                        flac_info = parse_flac_header_info(aud["blob_flac"], sub_T, C, sr)
                        flac_hdr_b = flac_info["header_bytes"]
                        flac_frm_b = flac_info["frame_bytes"]

                        # Bit-exact verification of ALL 5 candidates + Strategy A + Strategy B + Standalone FLAC
                        cands_to_check = [
                            (r15.MODE_HUFF_BIN, aud["blob_huff_bin"]),
                            (r15.MODE_RICE_BIN, aud["blob_rice_bin"]),
                            (r15.MODE_FLAC_L8, aud["blob_flac"]),
                            (r15.MODE_HUFF_EXP, aud["blob_huff_exp"]),
                            (r15.MODE_RICE_EXP, aud["blob_rice_exp"]),
                        ]
                        all5_ok = True
                        for m_id, raw_b in cands_to_check:
                            rec = r15.decode_strategy_block(bytes([m_id]) + raw_b)
                            total_decodes += 1
                            if not r15.verify_bit_exact(x_sub, rec):
                                all5_ok = False
                                decode_failures += 1
                                raise AssertionError(f"Bit-exact failed for {ds} p={p_idx} s={s_idx} T={sub_T} mode=0x{m_id:02x}")

                        rec_a = r15.decode_strategy_block(aud["blob_a"])
                        rec_b = r15.decode_strategy_block(aud["blob_b"])
                        rec_f = r15.decode_flac_l8_block(aud["blob_flac"])
                        total_decodes += 3
                        ab_ok = (
                            r15.verify_bit_exact(x_sub, rec_a)
                            and r15.verify_bit_exact(x_sub, rec_b)
                            and r15.verify_bit_exact(x_sub, rec_f)
                        )
                        if not ab_ok:
                            decode_failures += 1
                            raise AssertionError(f"Strategy A/B/FLAC decode failed for {ds} p={p_idx} s={s_idx} T={sub_T}")

                        # Append blobs for container files
                        container_blobs[(ds, sub_T, "flac_l8")].append(aud["blob_flac"])
                        container_blobs[(ds, sub_T, "strategy_a")].append(aud["blob_a"])
                        container_blobs[(ds, sub_T, "strategy_b")].append(aud["blob_b"])

                        hb = len(aud["blob_huff_bin"])
                        rb = len(aud["blob_rice_bin"])
                        fl = len(aud["blob_flac"])
                        he = len(aud["blob_huff_exp"])
                        re = len(aud["blob_rice_exp"])
                        fl_disc = fl - flac_hdr_b

                        local_min = min(hb, rb)
                        exp_min = min(he, re)

                        # Regime 1: no_flac (+1B outer tag for A/B comparability, payload min also identical delta)
                        a_no_flac = 1 + local_min
                        b_no_flac = 1 + min(local_min, exp_min)
                        gain_no_flac = a_no_flac - b_no_flac
                        assert gain_no_flac == max(0, local_min - exp_min)

                        # Regime 2: with_flac (real Strategy A vs Strategy B)
                        a_with_flac = len(aud["blob_a"])
                        b_with_flac = len(aud["blob_b"])
                        gain_with_flac = a_with_flac - b_with_flac
                        assert a_with_flac == 1 + min(hb, rb, fl)
                        assert b_with_flac == 1 + min(hb, rb, fl, he, re)
                        assert gain_with_flac == max(0, min(hb, rb, fl) - exp_min)

                        # Regime 3: flac_hdr_discount (paper-only sensitivity deducting full standalone FLAC header)
                        a_flac_disc = 1 + min(hb, rb, fl_disc)
                        b_flac_disc = 1 + min(hb, rb, fl_disc, he, re)
                        gain_flac_disc = a_flac_disc - b_flac_disc
                        assert gain_flac_disc == max(0, min(hb, rb, fl_disc) - exp_min)

                        # Determine winners in no_flac and flac_hdr_discount (same deterministic tie-break as R15)
                        no_flac_a_mode = "rice_bin_32" if rb <= hb else "huff_bin_32"
                        if gain_no_flac > 0:
                            no_flac_b_mode = "rice_exp_32" if re <= he else "huff_exp_32"
                        else:
                            no_flac_b_mode = no_flac_a_mode

                        disc_a_len = fl_disc
                        disc_a_mode = "flac_l8_hdrdisc"
                        if rb < disc_a_len:
                            disc_a_len = rb
                            disc_a_mode = "rice_bin_32"
                        if hb < disc_a_len:
                            disc_a_len = hb
                            disc_a_mode = "huff_bin_32"
                        if gain_flac_disc > 0:
                            disc_b_mode = "rice_exp_32" if re <= he else "huff_exp_32"
                        else:
                            disc_b_mode = disc_a_mode

                        row = {
                            "dataset": ds,
                            "subject": subj,
                            "parent_idx": p_idx,
                            "parent_block": blk,
                            "sub_T": sub_T,
                            "sub_idx": s_idx,
                            "C": C,
                            "raw_bytes": int(x_sub.nbytes),
                            "huff_bin_bytes": hb,
                            "rice_bin_bytes": rb,
                            "flac_l8_bytes": fl,
                            "huff_exp_bytes": he,
                            "rice_exp_bytes": re,
                            "flac_header_bytes": flac_hdr_b,
                            "flac_frame_bytes": flac_frm_b,
                            "flac_padding_bytes": flac_info["padding_bytes"],
                            "strategy_a_bytes": a_with_flac,
                            "strategy_a_mode_hex": f"0x{aud['a_mode']:02x}",
                            "strategy_a_mode": r15.EXTERNAL_MODE_TABLE[aud["a_mode"]],
                            "strategy_a_tied": "|".join(aud["a_tied"]),
                            "strategy_b_bytes": b_with_flac,
                            "strategy_b_mode_hex": f"0x{aud['b_mode']:02x}",
                            "strategy_b_mode": r15.EXTERNAL_MODE_TABLE[aud["b_mode"]],
                            "strategy_b_tied": "|".join(aud["b_tied"]),
                            "no_flac_a_bytes": a_no_flac,
                            "no_flac_b_bytes": b_no_flac,
                            "no_flac_a_mode": no_flac_a_mode,
                            "no_flac_b_mode": no_flac_b_mode,
                            "gain_no_flac": gain_no_flac,
                            "gain_with_flac": gain_with_flac,
                            "flac_disc_a_bytes": a_flac_disc,
                            "flac_disc_b_bytes": b_flac_disc,
                            "flac_disc_a_mode": disc_a_mode,
                            "flac_disc_b_mode": disc_b_mode,
                            "gain_flac_hdr_disc": gain_flac_disc,
                            "same_path_bin_exp": int(aud["same_path_bin_exp"]),
                            "n_segments": n_seg,
                            "n_seg_long_exp": aud["n_seg_long_exp"],
                            "long_lag_seg_rate": aud["n_seg_long_exp"] / n_seg,
                            "huff_bin_fb": aud["huff_bin_fb"],
                            "rice_bin_fb": aud["rice_bin_fb"],
                            "huff_exp_fb": aud["huff_exp_fb"],
                            "rice_exp_fb": aud["rice_exp_fb"],
                            "side_bin_bytes": aud["side_bin_bytes"],
                            "side_exp_bytes": aud["side_exp_bytes"],
                            "all_5_bit_exact_ok": int(all5_ok),
                            "ab_flac_bit_exact_ok": int(ab_ok),
                        }
                        all_rows.append(row)

                elapsed_g = time.perf_counter() - t_g0
                log_msg(log_fp, f"Completed {ds} sub_T={sub_T}: {len(lst)*subs_per_parent} subblocks encoded & bit-exact verified in {elapsed_g:.2f}s")

        assert len(all_rows) == 8370
        assert decode_failures == 0
        log_msg(log_fp, f"ALL 8,370 subblocks verified: {total_decodes} independent decodes, 0 failures.")

        # 4. Block-by-block verification of sub_T=4096 against R15 per_block_billing.csv & audit/menu_bound.csv
        r15_billing_path = REAL_DIR / "r15" / "results" / "per_block_billing.csv"
        r15_map = {}
        with open(r15_billing_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                key = (r["dataset"], int(r["subject"]), int(r["block"]))
                r15_map[key] = r
        assert len(r15_map) == 558

        rows_4096 = [r for r in all_rows if r["sub_T"] == 4096]
        assert len(rows_4096) == 558
        checked_fields = [
            ("huff_bin_bytes", int),
            ("rice_bin_bytes", int),
            ("flac_l8_bytes", int),
            ("huff_exp_bytes", int),
            ("rice_exp_bytes", int),
            ("strategy_a_bytes", int),
            ("strategy_a_mode", str),
            ("strategy_b_bytes", int),
            ("strategy_b_mode", str),
            ("same_path_bin_exp", int),
            ("n_seg_long_exp", int),
            ("huff_bin_fb", int),
            ("rice_bin_fb", int),
            ("huff_exp_fb", int),
            ("rice_exp_fb", int),
            ("side_bin_bytes", int),
            ("side_exp_bytes", int),
        ]
        mismatches_4096 = 0
        for r in rows_4096:
            key = (r["dataset"], r["subject"], r["parent_block"])
            ref = r15_map[key]
            for fld, typ in checked_fields:
                if typ(r[fld]) != typ(ref[fld]):
                    mismatches_4096 += 1
                    raise AssertionError(f"R15 4096 mismatch on {key} field={fld}: {r[fld]} vs {ref[fld]}")
            if r["gain_with_flac"] != int(ref["saved_b_vs_a_bytes"]):
                mismatches_4096 += 1
                raise AssertionError(f"R15 4096 gain mismatch on {key}")
        log_msg(log_fp, f"4096 block-by-block R15 parity check PASSED: 558/558 blocks, 18 fields/block, 0 mismatches.")

        # Cross-check with audit/menu_bound.csv (discount=0 and discount=86)
        mb_path = ROOT_DIR / "audit" / "menu_bound.csv"
        mb_ref = {}
        with open(mb_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                mb_ref[(r["data"], int(r["external_discount"]))] = r
        for ds in ["ECG", "chest"]:
            sub4096 = [r for r in rows_4096 if r["dataset"] == ds]
            # Check FLAC header is uniformly 86B at 4096
            hdr_set = sorted({r["flac_header_bytes"] for r in sub4096})
            assert hdr_set == [86], f"Unexpected 4096 FLAC header sizes on {ds}: {hdr_set}"
            s0 = compute_regime_stats(sub4096, "gain_with_flac", "strategy_a_bytes", "strategy_b_bytes")
            sn = compute_regime_stats(sub4096, "gain_no_flac", "no_flac_a_bytes", "no_flac_b_bytes")
            s86 = compute_regime_stats(sub4096, "gain_flac_hdr_disc", "flac_disc_a_bytes", "flac_disc_b_bytes")

            ref0 = mb_ref[(ds, 0)]
            ref86 = mb_ref[(ds, 86)]
            assert sn["optional_saved_bytes"] == int(ref0["optional_before"])
            assert s0["a_bytes"] == int(ref0["with_external"])
            assert s0["optional_saved_bytes"] == int(ref0["optional_saved"])
            assert s0["win_subblocks"] == int(ref0["wins"])
            assert s0["win_subjects"] == int(ref0["subjects_winning"])
            assert s0["max_subblock_gain"] == int(ref0["largest_block_gain"])

            assert s86["a_bytes"] == int(ref86["with_external"])
            assert s86["optional_saved_bytes"] == int(ref86["optional_saved"])
            assert s86["win_subblocks"] == int(ref86["wins"])
            assert s86["win_subjects"] == int(ref86["subjects_winning"])
            assert s86["max_subblock_gain"] == int(ref86["largest_block_gain"])
        log_msg(log_fp, "4096 cross-check with audit/menu_bound.csv (discount=0 & discount=86) PASSED 100%.")

        # 5. Write per_subblock_audit.csv
        subblock_csv = RESULTS_DIR / "per_subblock_audit.csv"
        fieldnames = list(all_rows[0].keys())
        with open(subblock_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)
        log_msg(log_fp, f"Wrote {subblock_csv.relative_to(ROOT_DIR)} ({len(all_rows)} rows).")

        # 6. Build and verify all 24 real standalone container files
        file_manifest = []
        for ds in ["ECG", "chest"]:
            lst = ds_items[ds]
            C = lst[0]["x"].shape[0]
            sr = lst[0]["sr"]
            n_parent = len(lst)
            raw_total = sum(it["x"].nbytes for it in lst)
            for sub_T in SUB_SIZES:
                for strat in STRATEGIES:
                    fname = f"{ds.lower()}_T{sub_T}_{strat}.r16c"
                    fpath = FILES_DIR / fname
                    blobs = container_blobs[(ds, sub_T, strat)]
                    info = r16c.write_container_file(
                        path=fpath,
                        strategy_name=strat,
                        channels=C,
                        sample_rate=sr,
                        parent_T=4096,
                        sub_T=sub_T,
                        n_parent_blocks=n_parent,
                        blobs=blobs,
                    )
                    file_manifest.append({
                        "dataset": ds,
                        "sub_T": sub_T,
                        "strategy": strat,
                        "filename": fname,
                        "rel_path": str(fpath.relative_to(ROOT_DIR)).replace("\\", "/"),
                        "raw_bytes": raw_total,
                        "n_parent_blocks": n_parent,
                        "n_subblocks": info["n_subblocks"],
                        "header_bytes": info["header_bytes"],
                        "dir_bytes": info["dir_bytes"],
                        "meta_overhead_bytes": info["meta_overhead_bytes"],
                        "meta_pct_of_payload": 100.0 * info["meta_overhead_bytes"] / info["payload_bytes"],
                        "meta_pct_of_raw": 100.0 * info["meta_overhead_bytes"] / raw_total,
                        "payload_bytes": info["payload_bytes"],
                        "total_file_bytes": info["total_file_bytes"],
                        "total_ratio_vs_raw": info["total_file_bytes"] / raw_total,
                        "length_verified_ok": 1,
                    })
        log_msg(log_fp, f"Built & disk-verified all {len(file_manifest)} real container files in real/r16/files/.")

        manifest_csv = RESULTS_DIR / "part1_files_manifest.csv"
        with open(manifest_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(file_manifest[0].keys()))
            w.writeheader()
            w.writerows(file_manifest)

        # 7. Aggregate 3-regime summary, diagnostics, and per-subject breakdown
        regime_rows = []
        subject_rows = []
        summary_json = {
            "meta": {
                "experiment": "R16_Part1",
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
                "total_subblocks": len(all_rows),
                "total_independent_decodes": total_decodes,
                "decode_failures": decode_failures,
                "r15_4096_parity_mismatches": mismatches_4096,
                "menu_bound_4096_exact_match": True,
            },
            "granularity_diagnostics": {},
            "regimes": {},
            "files": file_manifest,
        }

        for ds in ["ECG", "chest"]:
            summary_json["granularity_diagnostics"][ds] = {}
            summary_json["regimes"][ds] = {}

            for sub_T in SUB_SIZES:
                subset = [r for r in all_rows if r["dataset"] == ds and r["sub_T"] == sub_T]
                n_sub = len(subset)
                raw_total = sum(r["raw_bytes"] for r in subset)
                flac_hdr_set = sorted({r["flac_header_bytes"] for r in subset})
                flac_pad_set = sorted({r["flac_padding_bytes"] for r in subset})

                # Mode counts for Strategy A & B
                a_mode_counts = defaultdict(int)
                b_mode_counts = defaultdict(int)
                disc_a_mode_counts = defaultdict(int)
                disc_b_mode_counts = defaultdict(int)
                for r in subset:
                    a_mode_counts[r["strategy_a_mode"]] += 1
                    b_mode_counts[r["strategy_b_mode"]] += 1
                    disc_a_mode_counts[r["flac_disc_a_mode"]] += 1
                    disc_b_mode_counts[r["flac_disc_b_mode"]] += 1

                # Path long-lag usage & fallback rates
                tot_segs = sum(r["n_segments"] for r in subset)
                tot_long_segs = sum(r["n_seg_long_exp"] for r in subset)
                n_sub_any_long = sum(1 for r in subset if r["n_seg_long_exp"] > 0)
                n_same_path = sum(r["same_path_bin_exp"] for r in subset)

                cand_totals = {
                    "huff_bin_bytes": sum(r["huff_bin_bytes"] for r in subset),
                    "rice_bin_bytes": sum(r["rice_bin_bytes"] for r in subset),
                    "flac_l8_bytes": sum(r["flac_l8_bytes"] for r in subset),
                    "flac_header_total_bytes": sum(r["flac_header_bytes"] for r in subset),
                    "flac_frame_total_bytes": sum(r["flac_frame_bytes"] for r in subset),
                    "huff_exp_bytes": sum(r["huff_exp_bytes"] for r in subset),
                    "rice_exp_bytes": sum(r["rice_exp_bytes"] for r in subset),
                    "side_bin_total_bytes": sum(r["side_bin_bytes"] for r in subset),
                    "side_exp_total_bytes": sum(r["side_exp_bytes"] for r in subset),
                }

                fb_stats = {}
                for k_fb in ["huff_bin_fb", "rice_bin_fb", "huff_exp_fb", "rice_exp_fb"]:
                    c0 = sum(1 for r in subset if r[k_fb] == 0)
                    c1 = sum(1 for r in subset if r[k_fb] == 1)
                    c2 = sum(1 for r in subset if r[k_fb] == 2)
                    fb_stats[k_fb] = {
                        "primary": c0,
                        "delta1": c1,
                        "delta2": c2,
                        "fallback_rate": (c1 + c2) / n_sub,
                    }

                # Directory overhead for this (ds, sub_T)
                dir_info = next(m for m in file_manifest if m["dataset"] == ds and m["sub_T"] == sub_T and m["strategy"] == "strategy_a")

                diag = {
                    "n_subblocks": n_sub,
                    "raw_bytes": raw_total,
                    "flac_header_unique_bytes": flac_hdr_set,
                    "flac_padding_unique_bytes": flac_pad_set,
                    "header_plus_dir_bytes": dir_info["meta_overhead_bytes"],
                    "header_bytes": dir_info["header_bytes"],
                    "dir_bytes": dir_info["dir_bytes"],
                    "candidate_totals": cand_totals,
                    "strategy_a_mode_counts": dict(a_mode_counts),
                    "strategy_b_mode_counts": dict(b_mode_counts),
                    "flac_disc_a_mode_counts": dict(disc_a_mode_counts),
                    "flac_disc_b_mode_counts": dict(disc_b_mode_counts),
                    "total_segments": tot_segs,
                    "total_long_lag_segments": tot_long_segs,
                    "long_lag_seg_rate": tot_long_segs / tot_segs,
                    "subblocks_with_long_lag": n_sub_any_long,
                    "subblocks_with_long_lag_rate": n_sub_any_long / n_sub,
                    "same_path_bin_exp_count": n_same_path,
                    "fallback_stats": fb_stats,
                }
                summary_json["granularity_diagnostics"][ds][str(sub_T)] = diag

                # Three regimes
                summary_json["regimes"][ds][str(sub_T)] = {}
                for reg_name, g_key, a_key, b_key in [
                    ("no_flac", "gain_no_flac", "no_flac_a_bytes", "no_flac_b_bytes"),
                    ("with_flac", "gain_with_flac", "strategy_a_bytes", "strategy_b_bytes"),
                    ("flac_hdr_discount", "gain_flac_hdr_disc", "flac_disc_a_bytes", "flac_disc_b_bytes"),
                ]:
                    st = compute_regime_stats(subset, g_key, a_key, b_key)
                    summary_json["regimes"][ds][str(sub_T)][reg_name] = st
                    regime_rows.append({
                        "dataset": ds,
                        "sub_T": sub_T,
                        "regime": reg_name,
                        "header_plus_dir_bytes": dir_info["meta_overhead_bytes"],
                        "flac_l8_total_bytes": cand_totals["flac_l8_bytes"],
                        "flac_header_total_bytes": cand_totals["flac_header_total_bytes"],
                        "long_lag_seg_rate": diag["long_lag_seg_rate"],
                        "subblocks_with_long_lag_rate": diag["subblocks_with_long_lag_rate"],
                        **st,
                    })

                # Per-subject breakdown
                subjects = sorted({r["subject"] for r in subset})
                for subj in subjects:
                    s_sub = [r for r in subset if r["subject"] == subj]
                    n_ss = len(s_sub)
                    n_sp = len({r["parent_idx"] for r in s_sub})
                    s_raw = sum(r["raw_bytes"] for r in s_sub)
                    s_segs = sum(r["n_segments"] for r in s_sub)
                    s_lsegs = sum(r["n_seg_long_exp"] for r in s_sub)
                    s_row = {
                        "dataset": ds,
                        "subject": subj,
                        "sub_T": sub_T,
                        "n_parent_blocks": n_sp,
                        "n_subblocks": n_ss,
                        "raw_bytes": s_raw,
                        "flac_l8_bytes": sum(r["flac_l8_bytes"] for r in s_sub),
                        "flac_header_bytes": sum(r["flac_header_bytes"] for r in s_sub),
                        "huff_bin_bytes": sum(r["huff_bin_bytes"] for r in s_sub),
                        "rice_bin_bytes": sum(r["rice_bin_bytes"] for r in s_sub),
                        "huff_exp_bytes": sum(r["huff_exp_bytes"] for r in s_sub),
                        "rice_exp_bytes": sum(r["rice_exp_bytes"] for r in s_sub),
                        "no_flac_a_bytes": sum(r["no_flac_a_bytes"] for r in s_sub),
                        "no_flac_b_bytes": sum(r["no_flac_b_bytes"] for r in s_sub),
                        "gain_no_flac": sum(r["gain_no_flac"] for r in s_sub),
                        "wins_no_flac": sum(1 for r in s_sub if r["gain_no_flac"] > 0),
                        "with_flac_a_bytes": sum(r["strategy_a_bytes"] for r in s_sub),
                        "with_flac_b_bytes": sum(r["strategy_b_bytes"] for r in s_sub),
                        "gain_with_flac": sum(r["gain_with_flac"] for r in s_sub),
                        "wins_with_flac": sum(1 for r in s_sub if r["gain_with_flac"] > 0),
                        "flac_disc_a_bytes": sum(r["flac_disc_a_bytes"] for r in s_sub),
                        "flac_disc_b_bytes": sum(r["flac_disc_b_bytes"] for r in s_sub),
                        "gain_flac_hdr_disc": sum(r["gain_flac_hdr_disc"] for r in s_sub),
                        "wins_flac_hdr_disc": sum(1 for r in s_sub if r["gain_flac_hdr_disc"] > 0),
                        "long_lag_seg_rate": s_lsegs / s_segs,
                        "subblocks_with_long_lag": sum(1 for r in s_sub if r["n_seg_long_exp"] > 0),
                        "flac_a_win_subblocks": sum(1 for r in s_sub if r["strategy_a_mode"] == "flac_l8"),
                        "flac_disc_a_win_subblocks": sum(1 for r in s_sub if r["flac_disc_a_mode"] == "flac_l8_hdrdisc"),
                        "huff_exp_fb_rate": sum(1 for r in s_sub if r["huff_exp_fb"] != 0) / n_ss,
                        "rice_exp_fb_rate": sum(1 for r in s_sub if r["rice_exp_fb"] != 0) / n_ss,
                    }
                    subject_rows.append(s_row)

        regime_csv = RESULTS_DIR / "part1_regime_summary.csv"
        with open(regime_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(regime_rows[0].keys()))
            w.writeheader()
            w.writerows(regime_rows)

        subj_csv = RESULTS_DIR / "part1_subject_breakdown.csv"
        with open(subj_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(subject_rows[0].keys()))
            w.writeheader()
            w.writerows(subject_rows)

        json_path = RESULTS_DIR / "part1_summary.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary_json, f, indent=2)

        # Print concise key table to log
        log_msg(log_fp, "--- Summary of Optional Long-Lag Gains (bytes / win subblocks / win subjects) ---")
        for rr in regime_rows:
            log_msg(
                log_fp,
                f"{rr['dataset']:5s} T={rr['sub_T']:4d} {rr['regime']:17s} | "
                f"A={rr['a_bytes']:>9,d} B={rr['b_bytes']:>9,d} "
                f"gain={rr['optional_saved_bytes']:>6,d} ({rr['saved_pct_of_a']:.4f}%) | "
                f"win_sub={rr['win_subblocks']:>4d}/{rr['n_subblocks']:<4d} ({100*rr['win_subblock_rate']:.2f}%) | "
                f"win_subj={rr['win_subjects']:>2d}/{rr['n_subjects']:<2d} | "
                f"max={rr['max_subblock_gain']:>4d} top1_subj={rr['top1_subject_share']*100:5.1f}% "
                f"long_seg={rr['long_lag_seg_rate']*100:5.2f}%"
            )

        log_msg(log_fp, f"=== R16 Part 1 finished successfully in {time.perf_counter() - t0_all:.2f}s ===")


if __name__ == "__main__":
    main()

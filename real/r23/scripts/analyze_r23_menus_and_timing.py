"""
R23 Stage 2: Post-hoc Menu Analysis (SLI2+FLAC vs R18 F1_S1 Compact Model; no_flac vs with_flac),
Fixed-10-Interval Curves, 15-Fold Leave-One-Subject-Out (Frozen-A Union Selection),
Per-Block Exhaustive 10-Interval Upper Bound + Winner Decomposition,
Key Counterexample 3-Factor Attribution (Fallback / Objective / FLAC Header),
and Single-Threaded Local CPU Time-Cost Boundary.

Strictly writes ONLY inside real/r23/ (relative paths).
Single-threaded local CPU only. Zero external requests, zero installs, zero delegation.

Usage (from repo root <repo_root>):
  python real/r23/scripts/analyze_r23_menus_and_timing.py
"""

import csv
import hashlib
import io
import json
import os
import platform
import struct
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numba
import numpy as np
import soundfile as sf
from scipy.stats import wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
R23_DIR = SCRIPT_DIR.parent
REAL_DIR = R23_DIR.parent
RESULTS_DIR = R23_DIR / "results"
LOGS_DIR = R23_DIR / "logs"

sys.path.insert(0, str(REAL_DIR / "r15" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r12" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "scripts"))

import r15_codecs as r15
import rice_codec as rc
import task3_eval_mitbih as r02
from slc_codecs import _viterbi_lag_path

ALL_SEGS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
SEGS_COARSE_FIRST = list(reversed(ALL_SEGS))  # [4096, 2048, ..., 8] for tie-break coarser
BLOCK_T = 4096
C_CHEST = 3
SR_CHEST = 52
DP_C = 6.0
DP_J = 15.0
PART_LEN = 256
CAND_BIN = np.array([0, 1], dtype=np.int32)
CAND_EXP = np.concatenate([CAND_BIN, np.arange(20, 68, dtype=np.int32)])

BOOT_REPS = 20000
BOOT_SEED = 20261224
N_BLOCKS = 462
N_SUBJECTS = 15

# File-level container overhead constants (N = 462 blocks)
DIR_BYTES_462 = 8 * (N_BLOCKS + 1)  # 3,704 B
F0_S0_FILE_OVERHEAD = 64 + DIR_BYTES_462  # 3,768 B (R16 R16BLK01)
F1_S1_FILE_OVERHEAD_WITH_FLAC = 96 + 42 + 12 + DIR_BYTES_462  # 3,854 B (R18 R18SYM01 F1_S1)
F1_S1_FILE_OVERHEAD_NO_FLAC = 96 + 0 + 12 + DIR_BYTES_462     # 3,812 B (no 42B FLAC header)
F1_S0_STANDALONE_FLAC_OVERHEAD = 80 + 42 + DIR_BYTES_462      # 3,826 B (R17/R18 standalone shared-header FLAC)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            c = f.read(1 << 20)
            if not c:
                break
            h.update(c)
    return h.hexdigest()


def load_r23_per_block():
    p = RESULTS_DIR / "r23_chest_per_block_all10.csv"
    rows = []
    str_cols = {"dataset"}
    with p.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out = {}
            for k, v in r.items():
                out[k] = v if k in str_cols else int(v)
            rows.append(out)
    assert len(rows) == N_BLOCKS * len(ALL_SEGS)
    return rows


def unit_bootstrap_ci(unit_base: np.ndarray, unit_alt: np.ndarray, n_reps: int = BOOT_REPS, seed: int = BOOT_SEED):
    n = len(unit_base)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_reps, n))
    b_sum = unit_base[idx].sum(axis=1)
    a_sum = unit_alt[idx].sum(axis=1)
    pct = 100.0 * (b_sum - a_sum) / b_sum
    return {
        "ci_lo_pct": float(np.percentile(pct, 2.5)),
        "ci_med_pct": float(np.percentile(pct, 50.0)),
        "ci_hi_pct": float(np.percentile(pct, 97.5)),
    }


def safe_wilcoxon(diffs: np.ndarray):
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return 1.0
    try:
        return float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        return None


def get_cand_lengths(row: dict, objective: str, regime: str):
    """
    Return inner payload lengths (BEFORE outer +1B selector) for the 5 candidates on a (block, seg_len) row.
    Regimes:
      - 'F0_S0_orig':           Original SLI2 (1B fb + 18B hdr + side + res) + Full 86B FLAC L8
      - 'F1_S1_compact_model':  R18 F1_S1 Compact Model (SLI2 - 17B; FLAC frame = 86B - 86B)
      - 'F1_S0_diag':           Diagnostic only (Original SLI2 + FLAC frame, h=0)
    """
    hb = row["huff_bin_post_total"]
    he = row["huff_exp_post_total"]
    if objective == "width":
        rb = row["rw_bin_post_total"]
        re = row["rw_exp_post_total"]
    elif objective == "ca2":
        rb = row["rc_bin_post_total"]
        re = row["rc_exp_post_total"]
    else:
        raise ValueError(objective)

    if regime == "F0_S0_orig":
        return {
            "huff_bin": hb,
            "rice_bin": rb,
            "huff_exp": he,
            "rice_exp": re,
            "flac_l8": row["flac_86b_bytes"],
        }
    elif regime == "F1_S1_compact_model":
        return {
            "huff_bin": hb - 17,
            "rice_bin": rb - 17,
            "huff_exp": he - 17,
            "rice_exp": re - 17,
            "flac_l8": row["flac_frame_bytes"],
        }
    elif regime == "F1_S0_diag":
        return {
            "huff_bin": hb,
            "rice_bin": rb,
            "huff_exp": he,
            "rice_exp": re,
            "flac_l8": row["flac_frame_bytes"],
        }
    else:
        raise ValueError(regime)


def pick_strategy_a(clen: dict, with_flac: bool):
    """
    Deterministic R15/R18 Strategy A selection (strict `<` in order flac_l8 -> rice_bin -> huff_bin).
    Returns (total_with_1b_selector, winner_name).
    """
    if with_flac:
        best_len = clen["flac_l8"]
        best_name = "flac_l8"
        if clen["rice_bin"] < best_len:
            best_len = clen["rice_bin"]
            best_name = "rice_bin"
        if clen["huff_bin"] < best_len:
            best_len = clen["huff_bin"]
            best_name = "huff_bin"
    else:
        best_len = clen["rice_bin"]
        best_name = "rice_bin"
        if clen["huff_bin"] < best_len:
            best_len = clen["huff_bin"]
            best_name = "huff_bin"
    return best_len + 1, best_name


def pick_strategy_b_from_a(a_tot: int, a_name: str, clen_exp: dict):
    """
    Deterministic Strategy B selection retaining A as optional fallback (strict `<` in order rice_exp -> huff_exp).
    Returns (b_tot_with_1b_selector, b_winner_name).
    """
    best_len = a_tot - 1
    best_name = a_name
    if clen_exp["rice_exp"] < best_len:
        best_len = clen_exp["rice_exp"]
        best_name = "rice_exp"
    if clen_exp["huff_exp"] < best_len:
        best_len = clen_exp["huff_exp"]
        best_name = "huff_exp"
    return best_len + 1, best_name


def analyze_isolated_codecs(rows: list):
    """Isolated single-codec 10-interval curves (huff, rice_width, rice_ca2), both post_fb and pre_fb."""
    by_seg = defaultdict(list)
    for r in rows:
        by_seg[r["seg_len"]].append(r)

    out = []
    codec_specs = [
        ("huff", "huff"),
        ("rice_width", "rw"),
        ("rice_ca2", "rc"),
    ]
    for cname, pref in codec_specs:
        for billing in ("post", "pre"):
            ref_b4096 = sum(r[f"{pref}_bin_{billing}_total"] for r in by_seg[4096])
            for seg in ALL_SEGS:
                sr = by_seg[seg]
                K = BLOCK_T // seg
                bin_tot = sum(r[f"{pref}_bin_{billing}_total"] for r in sr)
                exp_tot = sum(r[f"{pref}_exp_{billing}_total"] for r in sr)
                diff = bin_tot - exp_tot
                diff_pct = 100.0 * diff / bin_tot

                bin_side = sum(r[f"{pref}_bin_{billing}_side"] for r in sr)
                exp_side = sum(r[f"{pref}_exp_{billing}_side"] for r in sr)
                bin_res = sum(r[f"{pref}_bin_{billing}_res"] for r in sr)
                exp_res = sum(r[f"{pref}_exp_{billing}_res"] for r in sr)

                fb_bin = sum(1 for r in sr if r[f"{pref}_bin_fb"] != 0)
                fb_exp = sum(1 for r in sr if r[f"{pref}_exp_fb"] != 0)
                n_long_pre = sum(1 for r in sr if r[f"{pref}_exp_n_seg_long"] > 0)
                n_long_post = sum(1 for r in sr if r[f"{pref}_exp_n_seg_long"] > 0 and r[f"{pref}_exp_fb"] == 0)
                tot_long_segs = sum(r[f"{pref}_exp_n_seg_long"] for r in sr)
                long_seg_pct = 100.0 * tot_long_segs / (N_BLOCKS * K)

                blk_w = sum(1 for r in sr if r[f"{pref}_bin_{billing}_total"] > r[f"{pref}_exp_{billing}_total"])
                blk_t = sum(1 for r in sr if r[f"{pref}_bin_{billing}_total"] == r[f"{pref}_exp_{billing}_total"])
                blk_l = N_BLOCKS - blk_w - blk_t

                ub = np.zeros(N_SUBJECTS, dtype=np.int64)
                ue = np.zeros(N_SUBJECTS, dtype=np.int64)
                for r in sr:
                    ub[r["subject"] - 1] += r[f"{pref}_bin_{billing}_total"]
                    ue[r["subject"] - 1] += r[f"{pref}_exp_{billing}_total"]
                ud = ub - ue
                sw = int((ud > 0).sum())
                st = int((ud == 0).sum())
                sl = int((ud < 0).sum())
                ci = unit_bootstrap_ci(ub, ue)
                wp = safe_wilcoxon(ud)

                tot_gain_4096 = ref_b4096 - exp_tot
                gran_share = (100.0 * (ref_b4096 - bin_tot) / tot_gain_4096) if tot_gain_4096 != 0 else None

                out.append({
                    "codec": cname,
                    "billing": billing,
                    "seg_len": seg,
                    "K": K,
                    "bin_total_bytes": bin_tot,
                    "exp_total_bytes": exp_tot,
                    "diff_bin_minus_exp_bytes": diff,
                    "diff_pct": round(diff_pct, 6),
                    "boot_ci_lo_pct": round(ci["ci_lo_pct"], 6),
                    "boot_ci_hi_pct": round(ci["ci_hi_pct"], 6),
                    "wilcoxon_p": round(wp, 8) if wp is not None else "",
                    "bin_side_bytes": bin_side,
                    "exp_side_bytes": exp_side,
                    "bin_res_bytes": bin_res,
                    "exp_res_bytes": exp_res,
                    "fb_rate_bin_pct": round(100.0 * fb_bin / N_BLOCKS, 3),
                    "fb_rate_exp_pct": round(100.0 * fb_exp / N_BLOCKS, 3),
                    "blk_win": blk_w,
                    "blk_tie": blk_t,
                    "blk_loss": blk_l,
                    "subj_win": sw,
                    "subj_tie": st,
                    "subj_loss": sl,
                    "n_blk_long_pre": n_long_pre,
                    "n_blk_long_post": n_long_post,
                    "long_seg_pct": round(long_seg_pct, 4),
                    "granularity_share_pct": round(gran_share, 3) if gran_share is not None else "",
                })
    return out


def analyze_fixed_interval_menus(by_blk_seg: dict, log):
    """Fixed-interval menu evaluation across all 10 intervals x 2 objectives x 2 regimes x 2 menus."""
    out = []
    # Also store per-(objective, regime, seg) no_flac gain for FLAC masking ratio
    no_flac_gains = {}
    winner_decomp_rows = []

    flac_86b_sum = sum(by_blk_seg[(g, 32)]["flac_86b_bytes"] for g in range(N_BLOCKS))
    flac_frame_sum = sum(by_blk_seg[(g, 32)]["flac_frame_bytes"] for g in range(N_BLOCKS))
    standalone_flac_f0 = flac_86b_sum + F0_S0_FILE_OVERHEAD
    standalone_flac_f1 = flac_frame_sum + F1_S0_STANDALONE_FLAC_OVERHEAD
    assert standalone_flac_f0 == 3653401 and standalone_flac_f1 == 3613727

    for objective in ("width", "ca2"):
        for regime in ("F0_S0_orig", "F1_S1_compact_model"):
            for menu in ("no_flac", "with_flac"):
                with_flac = (menu == "with_flac")
                if regime == "F0_S0_orig":
                    fovh = F0_S0_FILE_OVERHEAD
                    std_flac_file = standalone_flac_f0 if with_flac else None
                else:
                    fovh = F1_S1_FILE_OVERHEAD_WITH_FLAC if with_flac else F1_S1_FILE_OVERHEAD_NO_FLAC
                    std_flac_file = standalone_flac_f1 if with_flac else None

                for seg in ALL_SEGS:
                    K = BLOCK_T // seg
                    ua = np.zeros(N_SUBJECTS, dtype=np.int64)
                    ub = np.zeros(N_SUBJECTS, dtype=np.int64)
                    a_tot_sum = 0
                    b_tot_sum = 0
                    win_blks = 0
                    max_blk_gain = 0
                    a_counts = Counter()
                    b_counts = Counter()
                    gain_by_exp_codec = Counter()
                    displaced_detail = defaultdict(lambda: [0, 0])  # (disp_a, win_b) -> [cnt, gain]

                    for g in range(N_BLOCKS):
                        r = by_blk_seg[(g, seg)]
                        sid = r["subject"]
                        cl = get_cand_lengths(r, objective, regime)
                        a_tot, a_name = pick_strategy_a(cl, with_flac)
                        b_tot, b_name = pick_strategy_b_from_a(a_tot, a_name, cl)
                        gain = a_tot - b_tot
                        assert gain >= 0

                        a_tot_sum += a_tot
                        b_tot_sum += b_tot
                        ua[sid - 1] += a_tot
                        ub[sid - 1] += b_tot
                        a_counts[a_name] += 1
                        b_counts[b_name] += 1
                        if gain > 0:
                            win_blks += 1
                            if gain > max_blk_gain:
                                max_blk_gain = gain
                            gain_by_exp_codec[b_name] += gain
                            displaced_detail[(a_name, b_name)][0] += 1
                            displaced_detail[(a_name, b_name)][1] += gain

                    gain_sum = a_tot_sum - b_tot_sum
                    ud = ua - ub
                    win_subjs = int((ud > 0).sum())
                    ci = unit_bootstrap_ci(ua, ub)
                    wp = safe_wilcoxon(ud)

                    if not with_flac:
                        no_flac_gains[(objective, regime, seg)] = gain_sum
                        mask_b = ""
                        mask_pct = ""
                    else:
                        nf_g = no_flac_gains[(objective, regime, seg)]
                        mask_b = nf_g - gain_sum
                        mask_pct = round(100.0 * mask_b / nf_g, 4) if nf_g > 0 else ""

                    a_file = a_tot_sum + fovh
                    b_file = b_tot_sum + fovh

                    # Exact R15 / R18 assertions at S=32, width, with_flac
                    if objective == "width" and seg == 32 and with_flac:
                        if regime == "F0_S0_orig":
                            assert a_tot_sum == 3642491 and b_tot_sum == 3641969 and gain_sum == 522 and win_blks == 14
                            assert a_file == 3646259 and b_file == 3645737
                        elif regime == "F1_S1_compact_model":
                            assert a_tot_sum == 3609342 and b_tot_sum == 3609082 and gain_sum == 260 and win_blks == 6
                            assert a_file == 3613196 and b_file == 3612936

                    out.append({
                        "objective": objective,
                        "regime": regime,
                        "menu": menu,
                        "seg_len": seg,
                        "K": K,
                        "A_payload_bytes": a_tot_sum,
                        "B_payload_bytes": b_tot_sum,
                        "gain_bytes": gain_sum,
                        "gain_pct_payload": round(100.0 * gain_sum / a_tot_sum, 6),
                        "file_overhead_bytes": fovh,
                        "A_file_bytes": a_file,
                        "B_file_bytes": b_file,
                        "gain_pct_file": round(100.0 * gain_sum / a_file, 6),
                        "boot_ci_lo_pct": round(ci["ci_lo_pct"], 6),
                        "boot_ci_hi_pct": round(ci["ci_hi_pct"], 6),
                        "wilcoxon_p": round(wp, 8) if wp is not None else "",
                        "win_blocks": win_blks,
                        "win_blocks_pct": round(100.0 * win_blks / N_BLOCKS, 3),
                        "win_subjects": win_subjs,
                        "max_block_gain": max_blk_gain,
                        "A_flac_blocks": a_counts["flac_l8"],
                        "A_flac_pct": round(100.0 * a_counts["flac_l8"] / N_BLOCKS, 3),
                        "A_rice_bin_blocks": a_counts["rice_bin"],
                        "A_huff_bin_blocks": a_counts["huff_bin"],
                        "B_flac_blocks": b_counts["flac_l8"],
                        "B_flac_pct": round(100.0 * b_counts["flac_l8"] / N_BLOCKS, 3),
                        "B_rice_bin_blocks": b_counts["rice_bin"],
                        "B_huff_bin_blocks": b_counts["huff_bin"],
                        "B_rice_exp_blocks": b_counts["rice_exp"],
                        "B_huff_exp_blocks": b_counts["huff_exp"],
                        "gain_from_rice_exp_bytes": gain_by_exp_codec["rice_exp"],
                        "gain_from_huff_exp_bytes": gain_by_exp_codec["huff_exp"],
                        "flac_masking_bytes": mask_b,
                        "flac_masking_pct": mask_pct,
                        "A_vs_standalone_flac_file_net": (std_flac_file - a_file) if std_flac_file is not None else "",
                        "B_vs_standalone_flac_file_net": (std_flac_file - b_file) if std_flac_file is not None else "",
                    })

                    if seg in (8, 16, 32):
                        for (da, wb), (cnt, gb) in sorted(displaced_detail.items()):
                            winner_decomp_rows.append({
                                "protocol": f"fixed_S{seg}",
                                "objective": objective,
                                "regime": regime,
                                "menu": menu,
                                "displaced_A_codec": da,
                                "winning_B_codec": wb,
                                "winning_B_seg_len": seg,
                                "n_blocks": cnt,
                                "gain_bytes": gb,
                                "share_of_total_gain_pct": round(100.0 * gb / gain_sum, 3) if gain_sum > 0 else 0.0,
                            })

    log("[FIXED-ALIGN] S=32 width with_flac matches R15/R16 F0_S0 (522 B, 14 blk) AND R18 F1_S1 (260 B, 6 blk) with 0 B error!")
    return out, winner_decomp_rows


def analyze_loo_frozen_a(by_blk_seg: dict, subj_blocks: dict, log):
    """
    15-fold Leave-One-Subject-Out:
      1. On Train(u) (other 14 subjects), select best single interval S_A* for Strategy A (tie-break coarser).
      2. Keeping A(b, S_A*) FROZEN, select best additional interval S_E* for expanded candidates minimizing
         sum_{b in Train(u)} min(A(b, S_A*), huff_exp(b, S_E), rice_exp(b, S_E)) (tie-break coarser).
      3. On held-out subject u, evaluate A(b, S_A*) and B(b) = min(A(b, S_A*), huff_exp(b, S_E*), rice_exp(b, S_E*))
         retaining the exact same frozen A as optional fallback.
    """
    fold_rows = []
    summary_rows = []
    winner_decomp_rows = []
    no_flac_loo_gains = {}

    for objective in ("width", "ca2"):
        for regime in ("F0_S0_orig", "F1_S1_compact_model"):
            for menu in ("no_flac", "with_flac"):
                with_flac = (menu == "with_flac")

                # Precompute per-block A(b, S) and candidate lengths for speed & clarity
                A_len = {}    # (g, seg) -> (a_tot, a_name)
                C_len = {}    # (g, seg) -> clen dict
                for g in range(N_BLOCKS):
                    for seg in ALL_SEGS:
                        cl = get_cand_lengths(by_blk_seg[(g, seg)], objective, regime)
                        C_len[(g, seg)] = cl
                        A_len[(g, seg)] = pick_strategy_a(cl, with_flac)

                # Per-subject totals of A(u, S)
                subj_A_sum = {}
                for sid in range(1, N_SUBJECTS + 1):
                    for seg in ALL_SEGS:
                        subj_A_sum[(sid, seg)] = sum(A_len[(g, seg)][0] for g in subj_blocks[sid])

                ua = np.zeros(N_SUBJECTS, dtype=np.int64)
                ub = np.zeros(N_SUBJECTS, dtype=np.int64)
                sa_counter = Counter()
                se_counter = Counter()
                n_folds_diff = 0
                n_folds_2b_changes = 0
                tot_win_blks = 0
                max_blk_gain = 0
                a_counts_all = Counter()
                b_counts_all = Counter()
                gain_by_exp_codec = Counter()
                displaced_detail = defaultdict(lambda: [0, 0])  # (da, wb, se) -> [cnt, gain]

                for u in range(1, N_SUBJECTS + 1):
                    train_subjs = [s for s in range(1, N_SUBJECTS + 1) if s != u]
                    train_blks = [g for s in train_subjs for g in subj_blocks[s]]

                    # Step 1: Select S_A* on Train(u), tie-break coarser (iterate SEGS_COARSE_FIRST, strict `<`)
                    train_A_by_seg = {seg: sum(subj_A_sum[(s, seg)] for s in train_subjs) for seg in ALL_SEGS}
                    min_train_A = min(train_A_by_seg.values())
                    tied_A = [seg for seg in SEGS_COARSE_FIRST if train_A_by_seg[seg] == min_train_A]
                    S_A_star = tied_A[0]  # coarsest

                    # Step 2: Freeze A at S_A*, select S_E* minimizing Train(u) union, tie-break coarser
                    train_B_by_se = {}
                    for se in ALL_SEGS:
                        s_tot = 0
                        for g in train_blks:
                            a_tot, a_name = A_len[(g, S_A_star)]
                            b_tot, _ = pick_strategy_b_from_a(a_tot, a_name, C_len[(g, se)])
                            s_tot += b_tot
                        train_B_by_se[se] = s_tot
                    min_train_B = min(train_B_by_se.values())
                    tied_E = [se for se in SEGS_COARSE_FIRST if train_B_by_se[se] == min_train_B]
                    S_E_star = tied_E[0]  # coarsest

                    # Audit: would adding +2 B file-level config when S_E != S_A* change argmin on Train(u)?
                    train_B_plus2 = {se: train_B_by_se[se] + (2 if (regime == "F1_S1_compact_model" and se != S_A_star) else 0) for se in ALL_SEGS}
                    min_p2 = min(train_B_plus2.values())
                    S_E_star_p2 = [se for se in SEGS_COARSE_FIRST if train_B_plus2[se] == min_p2][0]
                    changed_by_2b = int(S_E_star_p2 != S_E_star)
                    n_folds_2b_changes += changed_by_2b

                    sa_counter[S_A_star] += 1
                    se_counter[S_E_star] += 1
                    if S_E_star != S_A_star:
                        n_folds_diff += 1

                    # Step 3: Evaluate on held-out subject u retaining frozen A(b, S_A*) as fallback
                    ho_A = 0
                    ho_B = 0
                    ho_win_blks = 0
                    ho_a_cnt = Counter()
                    ho_b_cnt = Counter()
                    for g in subj_blocks[u]:
                        a_tot, a_name = A_len[(g, S_A_star)]
                        b_tot, b_name = pick_strategy_b_from_a(a_tot, a_name, C_len[(g, S_E_star)])
                        gain = a_tot - b_tot
                        assert gain >= 0
                        ho_A += a_tot
                        ho_B += b_tot
                        ho_a_cnt[a_name] += 1
                        ho_b_cnt[b_name] += 1
                        a_counts_all[a_name] += 1
                        b_counts_all[b_name] += 1
                        if gain > 0:
                            ho_win_blks += 1
                            tot_win_blks += 1
                            if gain > max_blk_gain:
                                max_blk_gain = gain
                            gain_by_exp_codec[b_name] += gain
                            displaced_detail[(a_name, b_name, S_E_star)][0] += 1
                            displaced_detail[(a_name, b_name, S_E_star)][1] += gain

                    ua[u - 1] = ho_A
                    ub[u - 1] = ho_B

                    # Diagnostic-only post-hoc oracle on held-out subject (NEVER used for selection)
                    ho_A_by_seg = {seg: subj_A_sum[(u, seg)] for seg in ALL_SEGS}
                    min_ho_A = min(ho_A_by_seg.values())
                    oracle_ho_SA = [seg for seg in SEGS_COARSE_FIRST if ho_A_by_seg[seg] == min_ho_A][0]
                    ho_B_by_se = {}
                    for se in ALL_SEGS:
                        ho_B_by_se[se] = sum(
                            pick_strategy_b_from_a(A_len[(g, S_A_star)][0], A_len[(g, S_A_star)][1], C_len[(g, se)])[0]
                            for g in subj_blocks[u]
                        )
                    min_ho_B = min(ho_B_by_se.values())
                    oracle_ho_SE = [se for se in SEGS_COARSE_FIRST if ho_B_by_se[se] == min_ho_B][0]

                    fold_rows.append({
                        "objective": objective,
                        "regime": regime,
                        "menu": menu,
                        "heldout_subject": u,
                        "n_blocks": len(subj_blocks[u]),
                        "train_S_A_star": S_A_star,
                        "train_S_A_ties": len(tied_A),
                        "train_A_bytes": min_train_A,
                        "train_S_E_star": S_E_star,
                        "train_S_E_ties": len(tied_E),
                        "train_B_union_bytes": min_train_B,
                        "train_gain_bytes": min_train_A - min_train_B,
                        "S_E_changes_if_plus2B_cfg": changed_by_2b,
                        "heldout_A_bytes": ho_A,
                        "heldout_B_bytes": ho_B,
                        "heldout_gain_bytes": ho_A - ho_B,
                        "heldout_gain_pct": round(100.0 * (ho_A - ho_B) / ho_A, 6),
                        "heldout_win_blocks": ho_win_blks,
                        "heldout_A_flac_blocks": ho_a_cnt["flac_l8"],
                        "heldout_B_flac_blocks": ho_b_cnt["flac_l8"],
                        "heldout_B_rice_exp_blocks": ho_b_cnt["rice_exp"],
                        "heldout_B_huff_exp_blocks": ho_b_cnt["huff_exp"],
                        "diag_oracle_heldout_SA": oracle_ho_SA,
                        "diag_regret_A_bytes": ho_A - min_ho_A,
                        "diag_oracle_heldout_SE_given_frozen_SA": oracle_ho_SE,
                        "diag_regret_B_bytes": ho_B - min_ho_B,
                    })

                a_tot_sum = int(ua.sum())
                b_tot_sum = int(ub.sum())
                gain_sum = a_tot_sum - b_tot_sum
                ud = ua - ub
                win_subjs = int((ud > 0).sum())
                ci = unit_bootstrap_ci(ua, ub)
                wp = safe_wilcoxon(ud)

                if not with_flac:
                    no_flac_loo_gains[(objective, regime)] = gain_sum
                    mask_b = ""
                    mask_pct = ""
                else:
                    nf_g = no_flac_loo_gains[(objective, regime)]
                    mask_b = nf_g - gain_sum
                    mask_pct = round(100.0 * mask_b / nf_g, 4) if nf_g > 0 else ""

                # File-level config accounting
                if regime == "F0_S0_orig":
                    fovh_A = F0_S0_FILE_OVERHEAD
                    extra_B_merged = 0  # seg_len already inside 18B SLI2 block header
                    extra_B_persubj = 0
                else:
                    fovh_A = F1_S1_FILE_OVERHEAD_WITH_FLAC if with_flac else F1_S1_FILE_OVERHEAD_NO_FLAC
                    extra_B_merged = 2 if n_folds_diff > 0 else 0
                    extra_B_persubj = 2 * n_folds_diff

                summary_rows.append({
                    "objective": objective,
                    "regime": regime,
                    "menu": menu,
                    "S_A_star_dist": json.dumps(dict(sorted(sa_counter.items()))),
                    "S_E_star_dist": json.dumps(dict(sorted(se_counter.items()))),
                    "n_folds_SE_ne_SA": n_folds_diff,
                    "n_folds_2B_cfg_changes_SE": n_folds_2b_changes,
                    "A_payload_bytes": a_tot_sum,
                    "B_payload_bytes": b_tot_sum,
                    "gain_bytes": gain_sum,
                    "gain_pct_payload": round(100.0 * gain_sum / a_tot_sum, 6),
                    "file_overhead_A_bytes": fovh_A,
                    "extra_file_cfg_B_merged_bytes": extra_B_merged,
                    "extra_file_cfg_B_per_subj_bytes": extra_B_persubj,
                    "gain_after_merged_cfg_bytes": gain_sum - extra_B_merged,
                    "gain_after_per_subj_cfg_bytes": gain_sum - extra_B_persubj,
                    "A_file_bytes": a_tot_sum + fovh_A,
                    "B_file_bytes": b_tot_sum + fovh_A + extra_B_merged,
                    "gain_pct_file": round(100.0 * (gain_sum - extra_B_merged) / (a_tot_sum + fovh_A), 6),
                    "boot_ci_lo_pct": round(ci["ci_lo_pct"], 6),
                    "boot_ci_hi_pct": round(ci["ci_hi_pct"], 6),
                    "wilcoxon_p": round(wp, 8) if wp is not None else "",
                    "win_blocks": tot_win_blks,
                    "win_blocks_pct": round(100.0 * tot_win_blks / N_BLOCKS, 3),
                    "win_subjects": win_subjs,
                    "max_block_gain": max_blk_gain,
                    "A_flac_blocks": a_counts_all["flac_l8"],
                    "A_flac_pct": round(100.0 * a_counts_all["flac_l8"] / N_BLOCKS, 3),
                    "B_flac_blocks": b_counts_all["flac_l8"],
                    "B_flac_pct": round(100.0 * b_counts_all["flac_l8"] / N_BLOCKS, 3),
                    "B_rice_exp_blocks": b_counts_all["rice_exp"],
                    "B_huff_exp_blocks": b_counts_all["huff_exp"],
                    "gain_from_rice_exp_bytes": gain_by_exp_codec["rice_exp"],
                    "gain_from_huff_exp_bytes": gain_by_exp_codec["huff_exp"],
                    "flac_masking_bytes": mask_b,
                    "flac_masking_pct": mask_pct,
                })

                for (da, wb, se), (cnt, gb) in sorted(displaced_detail.items()):
                    winner_decomp_rows.append({
                        "protocol": "loo_15fold",
                        "objective": objective,
                        "regime": regime,
                        "menu": menu,
                        "displaced_A_codec": da,
                        "winning_B_codec": wb,
                        "winning_B_seg_len": se,
                        "n_blocks": cnt,
                        "gain_bytes": gb,
                        "share_of_total_gain_pct": round(100.0 * gb / gain_sum, 3) if gain_sum > 0 else 0.0,
                    })

    log(f"[LOO] Completed 8 configurations x 15 folds = {len(fold_rows)} fold evaluations.")
    return fold_rows, summary_rows, winner_decomp_rows


def analyze_exhaustive_10(by_blk_seg: dict, log):
    """
    Per-block exhaustive 10-interval analysis:
      - A_10 (exhaust_local_10): best local candidate across all 10 intervals (+ flac_l8 if with_flac),
        tie-break: flac_l8 -> coarser S -> rice_bin -> huff_bin.
      - B_10 (exhaust_union_10): min(A_10, best expanded candidate across all 10 intervals),
        tie-break: retain A_10 unless strictly shorter; among strictly shorter expanded, coarser S -> rice_exp -> huff_exp.
      - exp_only_10 (diagnostic): best among expanded candidates across all 10 intervals (+ flac_l8 if with_flac).
      - Also checks +1B/block non-FLAC overflow sensitivity (only needed if total selector states >= 256).
    """
    per_blk_rows = []
    summary_rows = []
    winner_decomp_rows = []
    no_flac_ex_gains = {}

    for objective in ("width", "ca2"):
        for regime in ("F0_S0_orig", "F1_S1_compact_model"):
            for menu in ("no_flac", "with_flac"):
                with_flac = (menu == "with_flac")

                ua = np.zeros(N_SUBJECTS, dtype=np.int64)
                ub = np.zeros(N_SUBJECTS, dtype=np.int64)
                a10_sum = 0
                b10_sum = 0
                exponly10_sum = 0
                win_blks = 0
                exponly_worse_blks = 0
                max_blk_gain = 0

                # Sensitivity: +1B per non-FLAC block if 1B selector were exceeded (>=256)
                a10_ovf_sum = 0
                b10_ovf_sum = 0

                a10_codec_cnt = Counter()
                a10_seg_cnt = Counter()
                b10_codec_cnt = Counter()
                b10_seg_cnt = Counter()
                gain_by_exp_codec = Counter()
                gain_by_exp_seg = Counter()
                displaced_detail = defaultdict(lambda: [0, 0])  # (da, wb, wseg) -> [cnt, gain]

                for g in range(N_BLOCKS):
                    r0 = by_blk_seg[(g, 32)]
                    sid = r0["subject"]
                    blk = r0["block"]

                    # A_10: flac_l8 first (if with_flac), then coarser S (4096..8), rice_bin -> huff_bin
                    if with_flac:
                        cl0 = get_cand_lengths(r0, objective, regime)
                        a_best = cl0["flac_l8"]
                        a_codec = "flac_l8"
                        a_seg = 0
                        a_ovf_best = cl0["flac_l8"]
                    else:
                        a_best = 1 << 60
                        a_codec = ""
                        a_seg = 0
                        a_ovf_best = 1 << 60

                    for seg in SEGS_COARSE_FIRST:
                        cl = get_cand_lengths(by_blk_seg[(g, seg)], objective, regime)
                        for cname in ("rice_bin", "huff_bin"):
                            if cl[cname] < a_best:
                                a_best = cl[cname]
                                a_codec = cname
                                a_seg = seg
                            if cl[cname] + 1 < a_ovf_best:
                                a_ovf_best = cl[cname] + 1

                    # B_10: start from A_10, update ONLY if strictly shorter expanded exists
                    b_best = a_best
                    b_codec = a_codec
                    b_seg = a_seg
                    b_ovf_best = a_ovf_best

                    # Also track exp_only_10
                    if with_flac:
                        eo_best = get_cand_lengths(r0, objective, regime)["flac_l8"]
                    else:
                        eo_best = 1 << 60

                    for seg in SEGS_COARSE_FIRST:
                        cl = get_cand_lengths(by_blk_seg[(g, seg)], objective, regime)
                        for cname in ("rice_exp", "huff_exp"):
                            if cl[cname] < b_best:
                                b_best = cl[cname]
                                b_codec = cname
                                b_seg = seg
                            if cl[cname] + 1 < b_ovf_best:
                                b_ovf_best = cl[cname] + 1
                            if cl[cname] < eo_best:
                                eo_best = cl[cname]

                    # Add uniform +1 B outer selector
                    a_tot = a_best + 1
                    b_tot = b_best + 1
                    eo_tot = eo_best + 1
                    gain = a_tot - b_tot
                    assert gain >= 0

                    a10_sum += a_tot
                    b10_sum += b_tot
                    exponly10_sum += eo_tot
                    a10_ovf_sum += (a_ovf_best + 1)
                    b10_ovf_sum += (b_ovf_best + 1)
                    ua[sid - 1] += a_tot
                    ub[sid - 1] += b_tot

                    if eo_tot > a_tot:
                        exponly_worse_blks += 1

                    a10_codec_cnt[a_codec] += 1
                    a10_seg_cnt[a_seg] += 1
                    b10_codec_cnt[b_codec] += 1
                    b10_seg_cnt[b_seg] += 1

                    if gain > 0:
                        win_blks += 1
                        if gain > max_blk_gain:
                            max_blk_gain = gain
                        gain_by_exp_codec[b_codec] += gain
                        gain_by_exp_seg[b_seg] += gain
                        displaced_detail[(a_codec, b_codec, b_seg)][0] += 1
                        displaced_detail[(a_codec, b_codec, b_seg)][1] += gain

                    per_blk_rows.append({
                        "objective": objective,
                        "regime": regime,
                        "menu": menu,
                        "subject": sid,
                        "block_global_idx": g,
                        "block": blk,
                        "A10_bytes": a_tot,
                        "A10_codec": a_codec,
                        "A10_seg_len": a_seg,
                        "B10_bytes": b_tot,
                        "B10_codec": b_codec,
                        "B10_seg_len": b_seg,
                        "exp_only_10_bytes": eo_tot,
                        "gain_bytes": gain,
                    })

                gain_sum = a10_sum - b10_sum
                ud = ua - ub
                win_subjs = int((ud > 0).sum())
                ci = unit_bootstrap_ci(ua, ub)
                wp = safe_wilcoxon(ud)

                if not with_flac:
                    no_flac_ex_gains[(objective, regime)] = gain_sum
                    mask_b = ""
                    mask_pct = ""
                else:
                    nf_g = no_flac_ex_gains[(objective, regime)]
                    mask_b = nf_g - gain_sum
                    mask_pct = round(100.0 * mask_b / nf_g, 4) if nf_g > 0 else ""

                # Necessary configuration & 1B selector state counts
                if regime == "F0_S0_orig":
                    fovh = F0_S0_FILE_OVERHEAD
                    sel_states_A = 21 if with_flac else 20  # or 3/2 codec-only since SLI2 hdr carries seg_len
                    sel_states_B = 41 if with_flac else 40
                    interval_storage_note = "seg_len in 18B SLI2 header (+0B/blk); 1B outer selector"
                else:
                    # +19B file-level interval table (1B count + 10*2B uint16 replacing 2B seg_len)
                    base_ovh = F1_S1_FILE_OVERHEAD_WITH_FLAC if with_flac else F1_S1_FILE_OVERHEAD_NO_FLAC
                    fovh = base_ovh + 19
                    sel_states_A = (1 + 10 * 2 * 3) if with_flac else (10 * 2 * 3)  # 61 / 60 (<256)
                    sel_states_B = (1 + 10 * 4 * 3) if with_flac else (10 * 4 * 3)  # 121 / 120 (<256)
                    interval_storage_note = f"1B selector enumerates 10xCandx3fb ({sel_states_B}<256, min={25 if with_flac else 24}); +19B file-level seg table"

                summary_rows.append({
                    "objective": objective,
                    "regime": regime,
                    "menu": menu,
                    "selector_states_A": sel_states_A,
                    "selector_states_B": sel_states_B,
                    "fits_1B_selector": int(sel_states_B < 256),
                    "interval_storage_note": interval_storage_note,
                    "A10_payload_bytes": a10_sum,
                    "B10_payload_bytes": b10_sum,
                    "gain_bytes": gain_sum,
                    "gain_pct_payload": round(100.0 * gain_sum / a10_sum, 6),
                    "file_overhead_bytes": fovh,
                    "A10_file_bytes": a10_sum + fovh,
                    "B10_file_bytes": b10_sum + fovh,
                    "gain_pct_file": round(100.0 * gain_sum / (a10_sum + fovh), 6),
                    "exp_only_10_payload_bytes": exponly10_sum,
                    "exp_only_vs_A10_bytes": a10_sum - exponly10_sum,
                    "exp_only_worse_blocks": exponly_worse_blks,
                    "ovf_plus1B_nonflac_A10_bytes": a10_ovf_sum,
                    "ovf_plus1B_nonflac_B10_bytes": b10_ovf_sum,
                    "ovf_plus1B_nonflac_gain_bytes": a10_ovf_sum - b10_ovf_sum,
                    "boot_ci_lo_pct": round(ci["ci_lo_pct"], 6),
                    "boot_ci_hi_pct": round(ci["ci_hi_pct"], 6),
                    "wilcoxon_p": round(wp, 8) if wp is not None else "",
                    "win_blocks": win_blks,
                    "win_blocks_pct": round(100.0 * win_blks / N_BLOCKS, 3),
                    "win_subjects": win_subjs,
                    "max_block_gain": max_blk_gain,
                    "A10_codec_dist": json.dumps(dict(sorted(a10_codec_cnt.items()))),
                    "A10_seg_dist": json.dumps(dict(sorted(a10_seg_cnt.items()))),
                    "B10_codec_dist": json.dumps(dict(sorted(b10_codec_cnt.items()))),
                    "B10_seg_dist": json.dumps(dict(sorted(b10_seg_cnt.items()))),
                    "gain_from_rice_exp_bytes": gain_by_exp_codec["rice_exp"],
                    "gain_from_huff_exp_bytes": gain_by_exp_codec["huff_exp"],
                    "gain_by_exp_seg_bytes": json.dumps(dict(sorted(gain_by_exp_seg.items()))),
                    "flac_masking_bytes": mask_b,
                    "flac_masking_pct": mask_pct,
                })

                for (da, wb, wseg), (cnt, gb) in sorted(displaced_detail.items()):
                    winner_decomp_rows.append({
                        "protocol": "exhaust_10",
                        "objective": objective,
                        "regime": regime,
                        "menu": menu,
                        "displaced_A_codec": da,
                        "winning_B_codec": wb,
                        "winning_B_seg_len": wseg,
                        "n_blocks": cnt,
                        "gain_bytes": gb,
                        "share_of_total_gain_pct": round(100.0 * gb / gain_sum, 3) if gain_sum > 0 else 0.0,
                    })

    log(f"[EXHAUST10] Completed 8 configurations ({len(per_blk_rows)} per-block rows).")
    return per_blk_rows, summary_rows, winner_decomp_rows


def analyze_counterexamples_and_attribution(by_blk_seg: dict, iso_rows: list, fixed_rows: list, loo_rows: list, ex_rows: list, log):
    """
    Item 3: Key Counterexample & 3-Factor Attribution (Fallback / Objective / FLAC Header).
    Builds a structured CSV separating:
      A. Small-interval (S=8, 16, 32) FLAC header ladder: no_flac -> F0_S0 (86B FLAC) -> F1_S1 (0B block FLAC, 2B SLI2) -> F1_S0 (0B block FLAC, 19B SLI2)
      B. Objective effect (width vs ca2) holding interval & regime fixed (showing ΔA, ΔB, Δgain)
      C. Fallback effect (pre_fb vs post_fb isolated + exp_only vs union)
      D. Subject-level & block-level counterexamples under ca2 + S=8/16 (both F0_S0 & F1_S1 with_flac, plus negative/zero subjects).
    """
    ce_rows = []
    # Index helpers
    iso_idx = {(r["codec"], r["billing"], r["seg_len"]): r for r in iso_rows}
    fix_idx = {(r["objective"], r["regime"], r["menu"], r["seg_len"]): r for r in fixed_rows}

    # Helper for F1_S0_diag at S in (8, 16, 32)
    def eval_f1_s0_diag(objective: str, seg: int):
        a_sum = b_sum = w_blks = a_fl = 0
        for g in range(N_BLOCKS):
            cl = get_cand_lengths(by_blk_seg[(g, seg)], objective, "F1_S0_diag")
            at, an = pick_strategy_a(cl, True)
            bt, bn = pick_strategy_b_from_a(at, an, cl)
            a_sum += at
            b_sum += bt
            if at > bt:
                w_blks += 1
            if an == "flac_l8":
                a_fl += 1
        return a_sum, b_sum, a_sum - b_sum, w_blks, a_fl

    # A. 3-Factor Decomposition Matrix for S in {8, 16, 32}
    for seg in (8, 16, 32):
        for obj in ("width", "ca2"):
            r_nf_f0 = fix_idx[(obj, "F0_S0_orig", "no_flac", seg)]
            r_wf_f0 = fix_idx[(obj, "F0_S0_orig", "with_flac", seg)]
            r_wf_f1 = fix_idx[(obj, "F1_S1_compact_model", "with_flac", seg)]
            a_f1s0, b_f1s0, g_f1s0, wb_f1s0, afl_f1s0 = eval_f1_s0_diag(obj, seg)
            iso_r_pre = iso_idx[("rice_width" if obj == "width" else "rice_ca2", "pre", seg)]
            iso_r_post = iso_idx[("rice_width" if obj == "width" else "rice_ca2", "post", seg)]
            iso_h_pre = iso_idx[("huff", "pre", seg)]
            iso_h_post = iso_idx[("huff", "post", seg)]

            nf_g = r_nf_f0["gain_bytes"]
            f0_g = r_wf_f0["gain_bytes"]
            f1_g = r_wf_f1["gain_bytes"]

            ce_rows.append({
                "category": "three_factor_ladder",
                "objective": obj,
                "seg_len": seg,
                "entity": f"ALL_462_S{seg}_{obj}",
                "metric_1_label": "huff_pre_vs_post_B",
                "metric_1_val": f"{iso_h_pre['diff_bin_minus_exp_bytes']} -> {iso_h_post['diff_bin_minus_exp_bytes']}",
                "metric_2_label": "rice_pre_vs_post_B",
                "metric_2_val": f"{iso_r_pre['diff_bin_minus_exp_bytes']} -> {iso_r_post['diff_bin_minus_exp_bytes']}",
                "metric_3_label": "menu_no_flac_gain_B",
                "metric_3_val": str(nf_g),
                "metric_4_label": "F0_S0_with_flac_gain_B (mask%)",
                "metric_4_val": f"{f0_g} ({100.0*(1-f0_g/nf_g):.2f}%)" if nf_g > 0 else "0",
                "metric_5_label": "F1_S1_with_flac_gain_B (mask%)",
                "metric_5_val": f"{f1_g} ({100.0*(1-f1_g/nf_g):.2f}%)" if nf_g > 0 else "0",
                "metric_6_label": "F1_S0_h0_diag_gain_B (mask%)",
                "metric_6_val": f"{g_f1s0} ({100.0*(1-g_f1s0/nf_g):.2f}%)" if nf_g > 0 else "0",
                "note": f"FLAC header drop F0_S0->F1_S1 removes {f0_g - f1_g} B ({100.0*(f0_g-f1_g)/f0_g:.1f}% of F0_S0 gain); F1_S1 win_blk={r_wf_f1['win_blocks']} vs F0_S0 {r_wf_f0['win_blocks']}; F1_S0 win_blk={wb_f1s0}",
            })

    # B. Objective-shift attribution (width -> ca2, BOTH sides changed) at S in {8, 16, 32}
    for seg in (8, 16, 32):
        for regime in ("F0_S0_orig", "F1_S1_compact_model"):
            for menu in ("no_flac", "with_flac"):
                rw = fix_idx[("width", regime, menu, seg)]
                rc_r = fix_idx[("ca2", regime, menu, seg)]
                dA = rw["A_payload_bytes"] - rc_r["A_payload_bytes"]
                dB = rw["B_payload_bytes"] - rc_r["B_payload_bytes"]
                dG = rc_r["gain_bytes"] - rw["gain_bytes"]
                ce_rows.append({
                    "category": "objective_shift_width_to_ca2",
                    "objective": "ca2_vs_width",
                    "seg_len": seg,
                    "entity": f"{regime}_{menu}_S{seg}",
                    "metric_1_label": "A_improved_by_CA2_B",
                    "metric_1_val": str(dA),
                    "metric_2_label": "B_improved_by_CA2_B",
                    "metric_2_val": str(dB),
                    "metric_3_label": "gain_width_B",
                    "metric_3_val": str(rw["gain_bytes"]),
                    "metric_4_label": "gain_ca2_B",
                    "metric_4_val": str(rc_r["gain_bytes"]),
                    "metric_5_label": "delta_gain_B",
                    "metric_5_val": f"{dG:+d}",
                    "metric_6_label": "win_blks_width_to_ca2",
                    "metric_6_val": f"{rw['win_blocks']} -> {rc_r['win_blocks']}",
                    "note": f"Changing BOTH sides to CA2 improves A by {dA} B and B by {dB} B; net gain change = {dG:+d} B.",
                })

    # C. Subject-level counterexamples at S=8 and S=16 (CA2, F0_S0 vs F1_S1, with_flac)
    for seg in (8, 16):
        subj_stats = []
        for sid in range(1, N_SUBJECTS + 1):
            blks = [g for g in range(N_BLOCKS) if by_blk_seg[(g, seg)]["subject"] == sid]
            g_nf = g_f0 = g_f1 = wb_f0 = wb_f1 = 0
            a_f1_tot = 0
            for g in blks:
                r = by_blk_seg[(g, seg)]
                cl0 = get_cand_lengths(r, "ca2", "F0_S0_orig")
                at_nf, an_nf = pick_strategy_a(cl0, False)
                bt_nf, _ = pick_strategy_b_from_a(at_nf, an_nf, cl0)
                g_nf += at_nf - bt_nf

                at0, an0 = pick_strategy_a(cl0, True)
                bt0, _ = pick_strategy_b_from_a(at0, an0, cl0)
                g_f0 += at0 - bt0
                if at0 > bt0:
                    wb_f0 += 1

                cl1 = get_cand_lengths(r, "ca2", "F1_S1_compact_model")
                at1, an1 = pick_strategy_a(cl1, True)
                bt1, _ = pick_strategy_b_from_a(at1, an1, cl1)
                a_f1_tot += at1
                g_f1 += at1 - bt1
                if at1 > bt1:
                    wb_f1 += 1
            subj_stats.append((sid, len(blks), g_nf, g_f0, wb_f0, g_f1, wb_f1, 100.0 * g_f1 / a_f1_tot))

        # Top 5 gain subjects + bottom 3 (zero/lowest) subjects
        subj_sorted = sorted(subj_stats, key=lambda t: (-t[5], -t[3], t[0]))
        picked = subj_sorted[:5] + subj_sorted[-3:]
        seen_s = set()
        for sid, nb, g_nf, g_f0, wb_f0, g_f1, wb_f1, pct_f1 in picked:
            if sid in seen_s:
                continue
            seen_s.add(sid)
            ce_rows.append({
                "category": "subject_counterexample_ca2",
                "objective": "ca2",
                "seg_len": seg,
                "entity": f"subject_{sid:02d} ({nb} blks)",
                "metric_1_label": "no_flac_gain_B",
                "metric_1_val": str(g_nf),
                "metric_2_label": "F0_S0_with_flac_gain_B (wb)",
                "metric_2_val": f"{g_f0} ({wb_f0})",
                "metric_3_label": "F1_S1_with_flac_gain_B (wb)",
                "metric_3_val": f"{g_f1} ({wb_f1})",
                "metric_4_label": "F1_S1_gain_pct",
                "metric_4_val": f"{pct_f1:.4f}%",
                "metric_5_label": "F1_S1_mask_pct",
                "metric_5_val": f"{100.0*(1-g_f1/g_nf):.1f}%" if g_nf > 0 else "N/A",
                "metric_6_label": "header_drop_F0_to_F1_B",
                "metric_6_val": str(g_f0 - g_f1),
                "note": "Top positive or zero/negative subject counterexample under CA2 with_flac.",
            })

    # D. Top 10 block-level counterexamples at S=8 CA2 under F1_S1 with_flac (and F0_S0 with_flac)
    blk_ce = []
    for g in range(N_BLOCKS):
        r = by_blk_seg[(g, 8)]
        cl0 = get_cand_lengths(r, "ca2", "F0_S0_orig")
        cl1 = get_cand_lengths(r, "ca2", "F1_S1_compact_model")
        at0, an0 = pick_strategy_a(cl0, True)
        bt0, bn0 = pick_strategy_b_from_a(at0, an0, cl0)
        at1, an1 = pick_strategy_a(cl1, True)
        bt1, bn1 = pick_strategy_b_from_a(at1, an1, cl1)
        at_nf, an_nf = pick_strategy_a(cl0, False)
        bt_nf, _ = pick_strategy_b_from_a(at_nf, an_nf, cl0)
        blk_ce.append((at1 - bt1, at0 - bt0, at_nf - bt_nf, r["subject"], r["block"], g, an1, bn1, an0, bn0, r["rc_exp_n_seg_long"], r["flac_frame_bytes"], r["rc_exp_post_total"] - 17))
    blk_ce.sort(key=lambda t: (-t[0], -t[1], t[5]))
    for g_f1, g_f0, g_nf, sid, blk, gidx, an1, bn1, an0, bn0, nlong, ffrm, rc_cmp in blk_ce[:10]:
        ce_rows.append({
            "category": "block_counterexample_S8_ca2_top",
            "objective": "ca2",
            "seg_len": 8,
            "entity": f"subj_{sid:02d}_blk_{blk:02d} (gidx={gidx})",
            "metric_1_label": "no_flac_gain_B",
            "metric_1_val": str(g_nf),
            "metric_2_label": "F0_S0_gain_B (A->B)",
            "metric_2_val": f"{g_f0} ({an0}->{bn0})",
            "metric_3_label": "F1_S1_gain_B (A->B)",
            "metric_3_val": f"{g_f1} ({an1}->{bn1})",
            "metric_4_label": "rc_exp_long_segs_of_512",
            "metric_4_val": str(nlong),
            "metric_5_label": "flac_frame_B",
            "metric_5_val": str(ffrm),
            "metric_6_label": "rc_exp_compact_B",
            "metric_6_val": str(rc_cmp),
            "note": "Block where CA2 S=8 beats even F1_S1 shared-header FLAC (or top F0_S0).",
        })

    log(f"[COUNTEREXAMPLES] Generated {len(ce_rows)} structured 3-factor attribution & counterexample rows.")
    return ce_rows


def load_stratified_45_blocks():
    """Load 45 stratified chest blocks (first, middle, last block of all 15/15 subjects, identical to R22)."""
    uci_zip = REAL_DIR / "r08" / "data" / "uci_287_raw.zip"
    sampled = []
    with zipfile.ZipFile(uci_zip) as z:
        for sid in range(1, 16):
            p, = [n for n in z.namelist() if Path(n).name == f"{sid}.csv"]
            with z.open(p) as f:
                arr = np.loadtxt(f, dtype=np.int16, delimiter=",", usecols=(1, 2, 3)).T
            nb = arr.shape[1] // BLOCK_T
            picks = sorted(set([0, nb // 2, nb - 1]))
            for j in picks:
                x = np.ascontiguousarray(arr[:, BLOCK_T * j : BLOCK_T * (j + 1)], dtype=np.int16)
                sampled.append((sid, j, x))
    assert len(sampled) == 45
    return sampled


def _encode_flac_l8(x: np.ndarray) -> int:
    buf = io.BytesIO()
    sf.write(buf, np.ascontiguousarray(x.T, dtype=np.int16), SR_CHEST, format="FLAC", subtype="PCM_16", compression_level=1.0)
    return buf.tell()


def _encode_huff_with_fb_from_path(x, sh_path, seg_len, res_d1, res_d2):
    C, T = x.shape
    K = T // seg_len
    sb = r02.encode_paths_u16_smart(sh_path.reshape(1, K), joint=False)
    d = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_path.reshape(1, K), (C, K)).copy(), seg_len)
    res = r02.encode_int_residuals(d, r02.ENT_BITLEN_HUFF)
    prim_len = 18 + len(sb) + len(res)
    return 1 + min(prim_len, 18 + len(res_d1), 18 + len(res_d2))


def _encode_rice_with_fb_from_path(x, sh_path, seg_len, res_d1, res_d2):
    C, T = x.shape
    K = T // seg_len
    sb = r02.encode_paths_u16_smart(sh_path.reshape(1, K), joint=False)
    d = r02._apply_int_lag_predictor(x, np.broadcast_to(sh_path.reshape(1, K), (C, K)).copy(), seg_len)
    res, _ = rc.encode_int_residuals_rice(d, part_log2=8, separate_warmup=True)
    prim_len = 18 + len(sb) + len(res)
    return 1 + min(prim_len, 18 + len(res_d1), 18 + len(res_d2))


def _build_ca2_path_single(x, cand, seg_len, costs0_sum):
    C, T = x.shape
    K = T // seg_len
    sh = _viterbi_lag_path(costs0_sum, cand, DP_C, DP_J)
    if seg_len >= PART_LEN:
        return sh
    for _ in range(2):
        lt = np.broadcast_to(sh.reshape(1, K), (C, K)).copy()
        d_cur = r02._apply_int_lag_predictor(x, lt, seg_len)
        ks_cur, _, _, _, _, _ = rc._rice_encode_numba(d_cur, PART_LEN, True)
        ck = rc._rice_segment_costs_given_k(x, cand, seg_len, ks_cur, PART_LEN, True)
        new_p = _viterbi_lag_path(ck.sum(axis=1), cand, DP_C, DP_J)
        if np.array_equal(new_p, sh):
            break
        sh = new_p
    return sh


def time_menu_op(x: np.ndarray, op_name: str, loo_segs: dict) -> int:
    """Execute one full online menu encoding operation for timing boundary measurement."""
    if op_name == "flac_l8_only":
        return _encode_flac_l8(x)

    # All menu operations below include FLAC L8 + Huff + Rice with full residual/fallback serialization
    fl_len = _encode_flac_l8(x)
    d1 = r02._encode_delta1_i16(x)
    d2 = r02._encode_delta2_i16(x)
    h_rd1 = r02.encode_int_residuals(d1, r02.ENT_BITLEN_HUFF)
    h_rd2 = r02.encode_int_residuals(d2, r02.ENT_BITLEN_HUFF)
    r_rd1, _ = rc.encode_int_residuals_rice(d1, part_log2=8, separate_warmup=True)
    r_rd2, _ = rc.encode_int_residuals_rice(d2, part_log2=8, separate_warmup=True)

    if op_name in ("fixed_S32_width_A", "loo_width_A"):
        sa = 32 if op_name.startswith("fixed") else loo_segs["width_SA"]
        cb = r02._int_segment_costs(x, CAND_BIN, sa).sum(axis=1)
        sh_b = _viterbi_lag_path(cb, CAND_BIN, DP_C, DP_J)
        hb = _encode_huff_with_fb_from_path(x, sh_b, sa, h_rd1, h_rd2)
        rb = _encode_rice_with_fb_from_path(x, sh_b, sa, r_rd1, r_rd2)
        return 1 + min(fl_len, hb, rb)

    if op_name in ("fixed_S32_width_B", "loo_width_B"):
        sa = 32 if op_name.startswith("fixed") else loo_segs["width_SA"]
        se = 32 if op_name.startswith("fixed") else loo_segs["width_SE"]
        if sa == se:
            ce = r02._int_segment_costs(x, CAND_EXP, sa).sum(axis=1)
            sh_b = _viterbi_lag_path(np.ascontiguousarray(ce[:, :2]), CAND_BIN, DP_C, DP_J)
            sh_e = _viterbi_lag_path(ce, CAND_EXP, DP_C, DP_J)
        else:
            base = min(sa, se)
            cbase = r02._int_segment_costs(x, CAND_EXP, base).sum(axis=1)
            fa, fe = sa // base, se // base
            ca = cbase if fa == 1 else np.ascontiguousarray(cbase.reshape(BLOCK_T // sa, fa, -1).sum(axis=1))
            ce = cbase if fe == 1 else np.ascontiguousarray(cbase.reshape(BLOCK_T // se, fe, -1).sum(axis=1))
            sh_b = _viterbi_lag_path(np.ascontiguousarray(ca[:, :2]), CAND_BIN, DP_C, DP_J)
            sh_e = _viterbi_lag_path(ce, CAND_EXP, DP_C, DP_J)
        hb = _encode_huff_with_fb_from_path(x, sh_b, sa, h_rd1, h_rd2)
        rb = _encode_rice_with_fb_from_path(x, sh_b, sa, r_rd1, r_rd2)
        he = _encode_huff_with_fb_from_path(x, sh_e, se, h_rd1, h_rd2)
        re = _encode_rice_with_fb_from_path(x, sh_e, se, r_rd1, r_rd2)
        return 1 + min(fl_len, hb, rb, he, re)

    if op_name in ("fixed_S32_ca2_A", "loo_ca2_A"):
        sa = 32 if op_name.startswith("fixed") else loo_segs["ca2_SA"]
        # Huff uses width path; Rice uses CA2 path
        cb_w = r02._int_segment_costs(x, CAND_BIN, sa).sum(axis=1)
        sh_hb = _viterbi_lag_path(cb_w, CAND_BIN, DP_C, DP_J)
        hb = _encode_huff_with_fb_from_path(x, sh_hb, sa, h_rd1, h_rd2)

        cb_r = rc._rice_segment_costs_local(x, CAND_BIN, sa, PART_LEN, True).sum(axis=1)
        sh_rb = _build_ca2_path_single(x, CAND_BIN, sa, cb_r)
        rb = _encode_rice_with_fb_from_path(x, sh_rb, sa, r_rd1, r_rd2)
        return 1 + min(fl_len, hb, rb)

    if op_name in ("fixed_S32_ca2_B", "loo_ca2_B"):
        sa = 32 if op_name.startswith("fixed") else loo_segs["ca2_SA"]
        se = 32 if op_name.startswith("fixed") else loo_segs["ca2_SE"]
        # Huff bin(sa) & exp(se) via hierarchical width scan
        base = min(sa, se)
        cbase = r02._int_segment_costs(x, CAND_EXP, base).sum(axis=1)
        fa, fe = sa // base, se // base
        ca_w = cbase if fa == 1 else np.ascontiguousarray(cbase.reshape(BLOCK_T // sa, fa, -1).sum(axis=1))
        ce_w = cbase if fe == 1 else np.ascontiguousarray(cbase.reshape(BLOCK_T // se, fe, -1).sum(axis=1))
        sh_hb = _viterbi_lag_path(np.ascontiguousarray(ca_w[:, :2]), CAND_BIN, DP_C, DP_J)
        sh_he = _viterbi_lag_path(ce_w, CAND_EXP, DP_C, DP_J)
        hb = _encode_huff_with_fb_from_path(x, sh_hb, sa, h_rd1, h_rd2)
        he = _encode_huff_with_fb_from_path(x, sh_he, se, h_rd1, h_rd2)

        # Rice CA2 bin(sa) & exp(se)
        if sa == se:
            c0 = rc._rice_segment_costs_local(x, CAND_EXP, sa, PART_LEN, True).sum(axis=1)
            sh_rb = _build_ca2_path_single(x, CAND_BIN, sa, np.ascontiguousarray(c0[:, :2]))
            sh_re = _build_ca2_path_single(x, CAND_EXP, sa, c0)
        else:
            cb_r = rc._rice_segment_costs_local(x, CAND_BIN, sa, PART_LEN, True).sum(axis=1)
            ce_r = rc._rice_segment_costs_local(x, CAND_EXP, se, PART_LEN, True).sum(axis=1)
            sh_rb = _build_ca2_path_single(x, CAND_BIN, sa, cb_r)
            sh_re = _build_ca2_path_single(x, CAND_EXP, se, ce_r)
        rb = _encode_rice_with_fb_from_path(x, sh_rb, sa, r_rd1, r_rd2)
        re = _encode_rice_with_fb_from_path(x, sh_re, se, r_rd1, r_rd2)
        return 1 + min(fl_len, hb, rb, he, re)

    if op_name == "exhaust10_local_width":
        c8 = r02._int_segment_costs(x, CAND_BIN, 8).sum(axis=1)
        best = fl_len
        for seg in ALL_SEGS:
            fac = seg // 8
            cs = c8 if fac == 1 else np.ascontiguousarray(c8.reshape(BLOCK_T // seg, fac, -1).sum(axis=1))
            sh = _viterbi_lag_path(cs, CAND_BIN, DP_C, DP_J)
            best = min(best, _encode_huff_with_fb_from_path(x, sh, seg, h_rd1, h_rd2),
                       _encode_rice_with_fb_from_path(x, sh, seg, r_rd1, r_rd2))
        return 1 + best

    if op_name == "exhaust10_union_width":
        c8 = r02._int_segment_costs(x, CAND_EXP, 8).sum(axis=1)
        best = fl_len
        for seg in ALL_SEGS:
            fac = seg // 8
            ce = c8 if fac == 1 else np.ascontiguousarray(c8.reshape(BLOCK_T // seg, fac, -1).sum(axis=1))
            sh_b = _viterbi_lag_path(np.ascontiguousarray(ce[:, :2]), CAND_BIN, DP_C, DP_J)
            sh_e = _viterbi_lag_path(ce, CAND_EXP, DP_C, DP_J)
            best = min(
                best,
                _encode_huff_with_fb_from_path(x, sh_b, seg, h_rd1, h_rd2),
                _encode_rice_with_fb_from_path(x, sh_b, seg, r_rd1, r_rd2),
                _encode_huff_with_fb_from_path(x, sh_e, seg, h_rd1, h_rd2),
                _encode_rice_with_fb_from_path(x, sh_e, seg, r_rd1, r_rd2),
            )
        return 1 + best

    if op_name == "exhaust10_local_ca2":
        c8_w = r02._int_segment_costs(x, CAND_BIN, 8).sum(axis=1)
        c256_r = rc._rice_segment_costs_local(x, CAND_BIN, PART_LEN, PART_LEN, True).sum(axis=1)
        best = fl_len
        for seg in ALL_SEGS:
            fac = seg // 8
            cw = c8_w if fac == 1 else np.ascontiguousarray(c8_w.reshape(BLOCK_T // seg, fac, -1).sum(axis=1))
            sh_hb = _viterbi_lag_path(cw, CAND_BIN, DP_C, DP_J)
            hb = _encode_huff_with_fb_from_path(x, sh_hb, seg, h_rd1, h_rd2)

            if seg >= PART_LEN:
                f2 = seg // PART_LEN
                cr = c256_r if f2 == 1 else np.ascontiguousarray(c256_r.reshape(BLOCK_T // seg, f2, -1).sum(axis=1))
            else:
                cr = rc._rice_segment_costs_local(x, CAND_BIN, seg, PART_LEN, True).sum(axis=1)
            sh_rb = _build_ca2_path_single(x, CAND_BIN, seg, cr)
            rb = _encode_rice_with_fb_from_path(x, sh_rb, seg, r_rd1, r_rd2)
            best = min(best, hb, rb)
        return 1 + best

    if op_name == "exhaust10_union_ca2":
        c8_w = r02._int_segment_costs(x, CAND_EXP, 8).sum(axis=1)
        c256_r = rc._rice_segment_costs_local(x, CAND_EXP, PART_LEN, PART_LEN, True).sum(axis=1)
        best = fl_len
        for seg in ALL_SEGS:
            fac = seg // 8
            cw = c8_w if fac == 1 else np.ascontiguousarray(c8_w.reshape(BLOCK_T // seg, fac, -1).sum(axis=1))
            sh_hb = _viterbi_lag_path(np.ascontiguousarray(cw[:, :2]), CAND_BIN, DP_C, DP_J)
            sh_he = _viterbi_lag_path(cw, CAND_EXP, DP_C, DP_J)
            hb = _encode_huff_with_fb_from_path(x, sh_hb, seg, h_rd1, h_rd2)
            he = _encode_huff_with_fb_from_path(x, sh_he, seg, h_rd1, h_rd2)

            if seg >= PART_LEN:
                f2 = seg // PART_LEN
                cr = c256_r if f2 == 1 else np.ascontiguousarray(c256_r.reshape(BLOCK_T // seg, f2, -1).sum(axis=1))
            else:
                cr = rc._rice_segment_costs_local(x, CAND_EXP, seg, PART_LEN, True).sum(axis=1)
            sh_rb = _build_ca2_path_single(x, CAND_BIN, seg, np.ascontiguousarray(cr[:, :2]))
            sh_re = _build_ca2_path_single(x, CAND_EXP, seg, cr)
            rb = _encode_rice_with_fb_from_path(x, sh_rb, seg, r_rd1, r_rd2)
            re = _encode_rice_with_fb_from_path(x, sh_re, seg, r_rd1, r_rd2)
            best = min(best, hb, rb, he, re)
        return 1 + best

    raise ValueError(f"Unknown op_name: {op_name}")


def run_compute_cost_timing(loo_summary_rows, fixed_rows, ex_rows, log):
    """3-round random-interleaved single-core CPU timing on 45 stratified chest blocks (all 15 subjects)."""
    log("--- Running Local Single-Core CPU Timing Boundary (45 stratified blocks x 3 rounds) ---")
    sampled = load_stratified_45_blocks()

    # Extract dominant LOO intervals under F1_S1 with_flac (and also check if same under F0_S0)
    loo_idx = {(r["objective"], r["regime"], r["menu"]): r for r in loo_summary_rows}
    def top_key(d_str):
        d = json.loads(d_str)
        return int(max(d.items(), key=lambda kv: (kv[1], int(kv[0])))[0])

    loo_segs = {
        "width_SA": top_key(loo_idx[("width", "F1_S1_compact_model", "with_flac")]["S_A_star_dist"]),
        "width_SE": top_key(loo_idx[("width", "F1_S1_compact_model", "with_flac")]["S_E_star_dist"]),
        "ca2_SA": top_key(loo_idx[("ca2", "F1_S1_compact_model", "with_flac")]["S_A_star_dist"]),
        "ca2_SE": top_key(loo_idx[("ca2", "F1_S1_compact_model", "with_flac")]["S_E_star_dist"]),
    }
    log(f"[TIMING] Dominant F1_S1 with_flac LOO intervals: {loo_segs}")

    ops = [
        "flac_l8_only",
        "fixed_S32_width_A",
        "fixed_S32_width_B",
        "fixed_S32_ca2_A",
        "fixed_S32_ca2_B",
        "loo_width_A",
        "loo_width_B",
        "loo_ca2_A",
        "loo_ca2_B",
        "exhaust10_local_width",
        "exhaust10_union_width",
        "exhaust10_local_ca2",
        "exhaust10_union_ca2",
    ]

    # Warmup all kernels
    x0 = sampled[0][2]
    for op in ops:
        _ = time_menu_op(x0, op, loo_segs)

    rng = np.random.default_rng(BOOT_SEED)
    round_totals = {op: [] for op in ops}
    n_rounds = 3
    for rd in range(n_rounds):
        tasks = [(i, op) for i in range(len(sampled)) for op in ops]
        rng.shuffle(tasks)
        acc = {op: 0.0 for op in ops}
        for i, op in tasks:
            t0 = time.perf_counter()
            _ = time_menu_op(sampled[i][2], op, loo_segs)
            acc[op] += (time.perf_counter() - t0)
        for op in ops:
            round_totals[op].append(acc[op])
        log(f"  [TIMING] Round {rd+1}/{n_rounds} done (exhaust10_union_ca2={acc['exhaust10_union_ca2']:.2f}s)")

    # Lookup gains for marginal s/KiB computation (F0_S0 and F1_S1 with_flac)
    fix_idx = {(r["objective"], r["regime"], r["menu"], r["seg_len"]): r for r in fixed_rows}
    ex_idx = {(r["objective"], r["regime"], r["menu"]): r for r in ex_rows}

    base_ref_ms = float(np.mean(round_totals["fixed_S32_width_A"])) * 1000.0 / len(sampled)

    timing_rows = []
    ms_map = {}
    est_sec_map = {}
    for op in ops:
        arr_s = np.array(round_totals[op], dtype=np.float64)
        mean_ms_blk = float(arr_s.mean()) * 1000.0 / len(sampled)
        med_ms_blk = float(np.median(arr_s)) * 1000.0 / len(sampled)
        cv_pct = float(arr_s.std(ddof=1) / arr_s.mean() * 100.0) if arr_s.mean() > 0 else 0.0
        est_462_s = mean_ms_blk * N_BLOCKS / 1000.0
        ms_map[op] = mean_ms_blk
        est_sec_map[op] = est_462_s

    # Map each B-side op to its A-side baseline & byte gains (F0_S0 and F1_S1 with_flac)
    pair_specs = {
        "fixed_S32_width_B": ("fixed_S32_width_A",
                              fix_idx[("width", "F0_S0_orig", "with_flac", 32)]["gain_bytes"],
                              fix_idx[("width", "F1_S1_compact_model", "with_flac", 32)]["gain_bytes"]),
        "fixed_S32_ca2_B":   ("fixed_S32_ca2_A",
                              fix_idx[("ca2", "F0_S0_orig", "with_flac", 32)]["gain_bytes"],
                              fix_idx[("ca2", "F1_S1_compact_model", "with_flac", 32)]["gain_bytes"]),
        "loo_width_B":       ("loo_width_A",
                              loo_idx[("width", "F0_S0_orig", "with_flac")]["gain_bytes"],
                              loo_idx[("width", "F1_S1_compact_model", "with_flac")]["gain_bytes"]),
        "loo_ca2_B":         ("loo_ca2_A",
                              loo_idx[("ca2", "F0_S0_orig", "with_flac")]["gain_bytes"],
                              loo_idx[("ca2", "F1_S1_compact_model", "with_flac")]["gain_bytes"]),
        "exhaust10_union_width": ("exhaust10_local_width",
                                  ex_idx[("width", "F0_S0_orig", "with_flac")]["gain_bytes"],
                                  ex_idx[("width", "F1_S1_compact_model", "with_flac")]["gain_bytes"]),
        "exhaust10_union_ca2":   ("exhaust10_local_ca2",
                                  ex_idx[("ca2", "F0_S0_orig", "with_flac")]["gain_bytes"],
                                  ex_idx[("ca2", "F1_S1_compact_model", "with_flac")]["gain_bytes"]),
    }

    for op in ops:
        arr_s = np.array(round_totals[op], dtype=np.float64)
        mean_ms = ms_map[op]
        med_ms = float(np.median(arr_s)) * 1000.0 / len(sampled)
        cv_pct = float(arr_s.std(ddof=1) / arr_s.mean() * 100.0)
        est_s = est_sec_map[op]
        rel_x = mean_ms / base_ref_ms

        base_op = delta_s = g_f0 = g_f1 = s_per_kib_f0 = s_per_kib_f1 = ""
        if op in pair_specs:
            base_op, g_f0, g_f1 = pair_specs[op]
            delta_s = round(est_s - est_sec_map[base_op], 3)
            s_per_kib_f0 = round(delta_s / (g_f0 / 1024.0), 3) if g_f0 > 0 else "INF"
            s_per_kib_f1 = round(delta_s / (g_f1 / 1024.0), 3) if g_f1 > 0 else "INF"

        timing_rows.append({
            "op_name": op,
            "n_sample_blocks": len(sampled),
            "n_rounds": n_rounds,
            "mean_ms_per_block": round(mean_ms, 3),
            "median_ms_per_block": round(med_ms, 3),
            "round_cv_pct": round(cv_pct, 2),
            "est_462blk_total_sec": round(est_s, 2),
            "rel_vs_fixed_S32_width_A": round(rel_x, 2),
            "paired_A_baseline": base_op,
            "extra_sec_vs_A": delta_s,
            "F0_S0_with_flac_gain_B": g_f0,
            "F0_S0_sec_per_KiB": s_per_kib_f0,
            "F1_S1_with_flac_gain_B": g_f1,
            "F1_S1_sec_per_KiB": s_per_kib_f1,
            "loo_segs_used": json.dumps(loo_segs) if op.startswith("loo_") else "",
        })

    return timing_rows, loo_segs


def write_csv(path: Path, rows: list):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    log_path = LOGS_DIR / "analyze_r23.log"
    log_fp = log_path.open("w", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_fp.write(line + "\n")
        log_fp.flush()

    t0 = time.perf_counter()
    log("=== R23 Stage 2 Analysis & Timing Start ===")
    log(f"Env: Python {platform.python_version()}, NumPy {np.__version__}, Numba {numba.__version__}, threads={numba.get_num_threads()}")

    rows = load_r23_per_block()
    by_blk_seg = {(r["block_global_idx"], r["seg_len"]): r for r in rows}
    subj_blocks = defaultdict(list)
    for g in range(N_BLOCKS):
        subj_blocks[by_blk_seg[(g, 32)]["subject"]].append(g)

    # 1. Isolated single-codec summary
    iso_rows = analyze_isolated_codecs(rows)
    write_csv(RESULTS_DIR / "r23_isolated_codec_summary.csv", iso_rows)
    log(f"[WRITE] r23_isolated_codec_summary.csv ({len(iso_rows)} rows)")

    # 2. Fixed-interval menus
    fixed_rows, wd_fixed = analyze_fixed_interval_menus(by_blk_seg, log)
    write_csv(RESULTS_DIR / "r23_fixed_interval_menu_summary.csv", fixed_rows)
    log(f"[WRITE] r23_fixed_interval_menu_summary.csv ({len(fixed_rows)} rows)")

    # 3. 15-fold LOO (frozen A -> union S_E*)
    loo_folds, loo_summary, wd_loo = analyze_loo_frozen_a(by_blk_seg, subj_blocks, log)
    write_csv(RESULTS_DIR / "r23_loo_folds.csv", loo_folds)
    write_csv(RESULTS_DIR / "r23_loo_summary.csv", loo_summary)
    log(f"[WRITE] r23_loo_folds.csv ({len(loo_folds)} rows), r23_loo_summary.csv ({len(loo_summary)} rows)")

    # 4. Per-block exhaustive 10-interval + winner decomposition
    ex_per_blk, ex_summary, wd_ex = analyze_exhaustive_10(by_blk_seg, log)
    write_csv(RESULTS_DIR / "r23_exhaustive10_per_block.csv", ex_per_blk)
    write_csv(RESULTS_DIR / "r23_exhaustive10_summary.csv", ex_summary)
    wd_all = wd_fixed + wd_loo + wd_ex
    write_csv(RESULTS_DIR / "r23_winner_decomposition.csv", wd_all)
    log(f"[WRITE] r23_exhaustive10_per_block.csv ({len(ex_per_blk)} rows), r23_exhaustive10_summary.csv ({len(ex_summary)} rows), r23_winner_decomposition.csv ({len(wd_all)} rows)")

    # 5. Key counterexamples & 3-factor attribution
    ce_rows = analyze_counterexamples_and_attribution(by_blk_seg, iso_rows, fixed_rows, loo_summary, ex_summary, log)
    write_csv(RESULTS_DIR / "r23_counterexamples_decomposition.csv", ce_rows)
    log(f"[WRITE] r23_counterexamples_decomposition.csv ({len(ce_rows)} rows)")

    # 6. Timing boundary
    timing_rows, loo_segs_timed = run_compute_cost_timing(loo_summary, fixed_rows, ex_summary, log)
    write_csv(RESULTS_DIR / "r23_compute_cost_timing.csv", timing_rows)
    log(f"[WRITE] r23_compute_cost_timing.csv ({len(timing_rows)} rows)")

    # 7. Master summary JSON
    summary_obj = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "UCI 287 Chest (R15 all 462 blocks, 15 subjects, C=3, T=4096, int16, 11,354,112 B)",
        "intervals": ALL_SEGS,
        "candidates": {"local": [0, 1], "expanded": "0, 1, 20..67 (50 cands)"},
        "loo_summary": loo_summary,
        "exhaustive10_summary": ex_summary,
        "timing_summary": timing_rows,
        "loo_segs_timed": loo_segs_timed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (RESULTS_DIR / "r23_summary.json").write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    # 8. Commands log
    cmd_lines = [
        "# R23 Reproducible Commands (run from repo root <repo_root>, single-threaded local CPU)",
        "python real/r23/scripts/run_r23_rice_sweep.py --phase all",
        "python real/r23/scripts/analyze_r23_menus_and_timing.py",
    ]
    (RESULTS_DIR / "commands.log").write_text("\n".join(cmd_lines) + "\n", encoding="utf-8")

    # 9. Print key highlights to log
    log("=== KEY SUMMARY HIGHLIGHTS ===")
    for r in loo_summary:
        log(f"  [LOO] {r['objective']:5s} | {r['regime']:19s} | {r['menu']:9s} | S_A={r['S_A_star_dist']} S_E={r['S_E_star_dist']} | gain={r['gain_bytes']} B ({r['gain_pct_payload']:.4f}%) | wb={r['win_blocks']}/462 ws={r['win_subjects']}/15 | mask={r['flac_masking_pct']}%")
    for r in ex_summary:
        log(f"  [EX10] {r['objective']:5s} | {r['regime']:19s} | {r['menu']:9s} | gain={r['gain_bytes']} B ({r['gain_pct_payload']:.4f}%) | wb={r['win_blocks']}/462 ws={r['win_subjects']}/15 | mask={r['flac_masking_pct']}% | sel_B={r['selector_states_B']}")

    # 10. Deliverables SHA-256 manifest (all files in results/ and scripts/)
    manifest = []
    for sub in sorted((RESULTS_DIR.glob("*.csv")) ) + sorted((RESULTS_DIR.glob("*.json"))) + sorted((RESULTS_DIR.glob("*.log"))) + sorted((SCRIPT_DIR.glob("*.py"))):
        if sub.name == "deliverables_sha256.csv":
            continue
        manifest.append({
            "rel_path": sub.relative_to(R23_DIR).as_posix(),
            "bytes": sub.stat().st_size,
            "sha256": sha256_file(sub),
        })
    write_csv(RESULTS_DIR / "deliverables_sha256.csv", manifest)

    log(f"=== R23 Stage 2 COMPLETE in {time.perf_counter() - t0:.2f}s ===")
    log_fp.close()


if __name__ == "__main__":
    main()

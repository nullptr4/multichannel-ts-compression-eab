"""
R19 Controlled Synthetic Periodic Positive-Control Benchmark.

Strictly writes ONLY inside real/r19/ (resolved via relative paths).
Read-only reuse of R15 (codecs & chest loader), R17 (FLAC frame parser & 42B shared header),
and R18 (R18SYM01 symmetric F1_S1 container & compact SLI2 packing/decoding).

Frozen experimental design (locked in real/r19/START.md before execution):
  - Source templates: R15 chest subjects 1..15, block 0, first 3 axes, first 48 rows (48x3).
  - Three groups per template (repeated to T = 4096 = 85*48 + 16 rows):
      1. periodic_replay    : M[c, t % 48] (exact aligned period 48)
      2. fixed_indep_phase  : M[c, (t + phi_c) % 48] (exact period 48 per axis, indep fixed phase)
      3. random_cycle_shift : M[c, ((t - 48*p) + s_p) % 48] (per-cycle indep random shift, 3 axes same shift)
  - Shared integer Gaussian noise per (subject, noise_scale) across all 3 groups:
      noise_scales = [0.0, 0.05, 0.25, 1.0, 4.0] x per-axis template std (ddof=0)
      eps = np.rint(z * (scale * sigma[:, None])).astype(int64)
      Master seed = 20261224; per-(subject, scale) noise seed = 20261224 + sid*100 + scale_idx.
  - Explicit int16 overflow & residual wraparound audit; NEVER silently clip.
  - Full real encoding & 100% bit-exact decoding of:
      * 5 R15 candidates: huff_bin_32, rice_bin_32, flac_l8, huff_exp_32, rice_exp_32 (SEG_LEN=32, cands 20..67)
      * Strategy A & B (R15/R16 F0_S0)
      * R18 F1_S1 compact non-FLAC + 42B shared FLAC header + 30 real written .r18c files with disk read-back decode
      * Simple general compressors: raw_zstd3, d1_zstd3 (both (C,T) primary & (T,C) sensitivity)
  - Five reporting scopes:
      1. Huffman only (direct & optional)
      2. Rice only (direct & optional)
      3. Dual residual optional (Huffman + Rice, no FLAC)
      4. With FLAC - R16 (F0_S0: real block payload + container billing model +192 B)
      5. Symmetric shared metadata - R18 F1_S1 (real compact payload + real written .r18c file +278 B)
  - Full path diagnostics (long-lag share, lag-48 exact hit, k>=2 hit, fallbacks, per-template concentration)
    and boundary-vs-interior local diff cost decomposition (fixed_indep_phase vs random_cycle_shift).

Usage (relative path from repo root):
  python real/r19/scripts/run_r19_positive_control.py
"""

import csv
import hashlib
import json
import os
import platform
import struct
import sys
import time
from collections import Counter
from compression import zstd as std_zstd
from pathlib import Path
from typing import Dict, List, Tuple

# Pin single-threaded numerical execution BEFORE importing numpy/numba
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numba
import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
R19_DIR = SCRIPT_DIR.parent
REAL_DIR = R19_DIR.parent
FILES_DIR = R19_DIR / "files"
RESULTS_DIR = R19_DIR / "results"
LOGS_DIR = R19_DIR / "logs"

FILES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Read-only imports from prior rounds
sys.path.insert(0, str(REAL_DIR / "r18" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r17" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r15" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r12" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "scripts"))

import r15_codecs as r15
import r17_container as r17c
import r18_container as r18c
import rice_codec as rc
import task3_eval_mitbih as r02
from slc_codecs import _viterbi_lag_path

# Frozen constants
MASTER_SEED = 20261224
TEMPLATE_PERIOD = 48
BLOCK_T = 4096
N_CHANNELS = 3
SAMPLE_RATE = 52
SEG_LEN = r15.SEG_LEN  # 32
N_SEGS = BLOCK_T // SEG_LEN  # 128
N_CYCLES = (BLOCK_T + TEMPLATE_PERIOD - 1) // TEMPLATE_PERIOD  # 86 (85*48 + 16)
NOISE_SCALES = [0.0, 0.05, 0.25, 1.0, 4.0]
NOISE_TAGS = {0.0: "0", 0.05: "0p05", 0.25: "0p25", 1.0: "1", 4.0: "4"}
GROUPS = ["periodic_replay", "fixed_indep_phase", "random_cycle_shift"]
CAND_EXP = r15.CAND_CHEST_EXP  # [0, 1] U [20..67]
CAND_BIN = r15.CAND_BIN        # [0, 1]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def zigzag_bitlen_cost_i64(diffs: np.ndarray) -> np.ndarray:
    """
    Exact payload bit-length cost per sample matching r02._int_segment_costs:
      zz = (s << 1) ^ (s >> 31) for int32-range signed integer s (extended to int64 here),
      cost = max(0, bit_length(zz) - 1).
    """
    d = np.asarray(diffs, dtype=np.int64)
    zz = np.where(d >= 0, d * 2, (-d) * 2 - 1).astype(np.uint64)
    # bit_length of uint64
    bl = np.zeros_like(zz, dtype=np.int64)
    nz = zz > 0
    if np.any(nz):
        # exact integer bit length via float-free loop over bit shifts
        vals = zz[nz].copy()
        bits = np.zeros(vals.shape, dtype=np.int64)
        for shift in (32, 16, 8, 4, 2, 1):
            m = vals >= (np.uint64(1) << np.uint64(shift))
            vals[m] >>= np.uint64(shift)
            bits[m] += shift
        bits += 1  # since vals >= 1
        bl[nz] = bits
    return np.maximum(0, bl - 1)


def compute_local_diff_diagnostics(x_i64: np.ndarray) -> Dict[str, float]:
    """
    Compute exact boundary vs interior local differential cost for delta1, delta2, and lag-48.
      - d1 defined for t = 1..4095:
          boundary: t % 48 == 0 (t = 48, 96, ..., 4080; 85 rows x 3 axes = 255 samples)
          interior: t % 48 != 0 (4010 rows x 3 axes = 12030 samples)
      - d2 defined for t = 2..4095:
          boundary-affected: (t % 48 == 0) | (t % 48 == 1) (170 rows x 3 axes = 510 samples)
          interior: all other t >= 2 (3924 rows x 3 axes = 11772 samples)
      - lag48 defined for t = 48..4095 (4048 rows x 3 axes = 12144 samples)
    """
    C, T = x_i64.shape
    t_idx = np.arange(T)

    # Full d1 & d2 in int64 (no wraparound)
    d1_full = np.empty_like(x_i64)
    d1_full[:, 0] = x_i64[:, 0]
    d1_full[:, 1:] = x_i64[:, 1:] - x_i64[:, :-1]

    d2_full = np.empty_like(x_i64)
    d2_full[:, 0] = x_i64[:, 0]
    d2_full[:, 1] = x_i64[:, 1] - x_i64[:, 0]
    d2_full[:, 2:] = x_i64[:, 2:] - 2 * x_i64[:, 1:-1] + x_i64[:, :-2]

    d48 = x_i64[:, TEMPLATE_PERIOD:] - x_i64[:, :-TEMPLATE_PERIOD]

    d1_t = d1_full[:, 1:]
    t1 = t_idx[1:]
    m_d1_bnd = (t1 % TEMPLATE_PERIOD) == 0
    m_d1_int = ~m_d1_bnd

    d2_t = d2_full[:, 2:]
    t2 = t_idx[2:]
    m_d2_bnd = ((t2 % TEMPLATE_PERIOD) == 0) | ((t2 % TEMPLATE_PERIOD) == 1)
    m_d2_int = ~m_d2_bnd

    c_d1 = zigzag_bitlen_cost_i64(d1_t)
    c_d2 = zigzag_bitlen_cost_i64(d2_t)
    c_d48 = zigzag_bitlen_cost_i64(d48)

    d1_res_ovf = int(((d1_full < -32768) | (d1_full > 32767)).sum())
    d2_res_ovf = int(((d2_full < -32768) | (d2_full > 32767)).sum())
    d48_res_ovf = int(((d48 < -32768) | (d48 > 32767)).sum())

    return {
        "d1_min_i64": int(d1_full.min()),
        "d1_max_i64": int(d1_full.max()),
        "d1_res_int16_overflow_count": d1_res_ovf,
        "d2_min_i64": int(d2_full.min()),
        "d2_max_i64": int(d2_full.max()),
        "d2_res_int16_overflow_count": d2_res_ovf,
        "d48_min_i64": int(d48.min()),
        "d48_max_i64": int(d48.max()),
        "d48_res_int16_overflow_count": d48_res_ovf,
        "d1_total_bitcost": int(c_d1.sum()),
        "d1_bnd_bitcost": int(c_d1[:, m_d1_bnd].sum()),
        "d1_int_bitcost": int(c_d1[:, m_d1_int].sum()),
        "d1_bnd_mean_bits": float(c_d1[:, m_d1_bnd].mean()),
        "d1_int_mean_bits": float(c_d1[:, m_d1_int].mean()),
        "d1_bnd_mean_abs": float(np.abs(d1_t[:, m_d1_bnd]).mean()),
        "d1_int_mean_abs": float(np.abs(d1_t[:, m_d1_int]).mean()),
        "d2_total_bitcost": int(c_d2.sum()),
        "d2_bnd_bitcost": int(c_d2[:, m_d2_bnd].sum()),
        "d2_int_bitcost": int(c_d2[:, m_d2_int].sum()),
        "d2_bnd_mean_bits": float(c_d2[:, m_d2_bnd].mean()),
        "d2_int_mean_bits": float(c_d2[:, m_d2_int].mean()),
        "d2_bnd_mean_abs": float(np.abs(d2_t[:, m_d2_bnd]).mean()),
        "d2_int_mean_abs": float(np.abs(d2_t[:, m_d2_int]).mean()),
        "d48_total_bitcost": int(c_d48.sum()),
        "d48_mean_bits": float(c_d48.mean()),
        "d48_mean_abs": float(np.abs(d48).mean()),
    }


def compute_concentration_stats(subject_gains: List[Tuple[int, int]]) -> Dict:
    """Compute per-template contribution concentration metrics over the 15 subjects."""
    vals = [g for _, g in subject_gains]
    net_total = int(sum(vals))
    pos_items = [(sid, g) for sid, g in subject_gains if g > 0]
    pos_total = int(sum(g for _, g in pos_items))
    n_pos = len(pos_items)
    n_zero = sum(1 for g in vals if g == 0)
    n_neg = sum(1 for g in vals if g < 0)

    sorted_desc = sorted(subject_gains, key=lambda kv: (-kv[1], kv[0]))
    top1_sid, top1_val = sorted_desc[0]
    top3_sum = sum(v for _, v in sorted_desc[:3])
    top5_sum = sum(v for _, v in sorted_desc[:5])

    if pos_total > 0:
        shares_pos = [g / pos_total for _, g in pos_items]
        hhi_pos = float(sum(s * s for s in shares_pos))
        eff_n_pos = float(1.0 / hhi_pos) if hhi_pos > 0 else 0.0
        top1_share_pos = float(max(0, top1_val) / pos_total)
        top3_share_pos = float(sum(max(0, v) for _, v in sorted_desc[:3]) / pos_total)
        top5_share_pos = float(sum(max(0, v) for _, v in sorted_desc[:5]) / pos_total)
    else:
        hhi_pos = 0.0
        eff_n_pos = 0.0
        top1_share_pos = 0.0
        top3_share_pos = 0.0
        top5_share_pos = 0.0

    if net_total > 0:
        top1_share_net = float(top1_val / net_total)
        top3_share_net = float(top3_sum / net_total)
        top5_share_net = float(top5_sum / net_total)
    else:
        top1_share_net = None
        top3_share_net = None
        top5_share_net = None

    return {
        "net_gain_bytes": net_total,
        "pos_gain_bytes": pos_total,
        "n_pos_subjects": n_pos,
        "n_zero_subjects": n_zero,
        "n_neg_subjects": n_neg,
        "top1_subject": int(top1_sid),
        "top1_gain_bytes": int(top1_val),
        "top1_share_pos": top1_share_pos,
        "top3_share_pos": top3_share_pos,
        "top5_share_pos": top5_share_pos,
        "top1_share_net": top1_share_net,
        "top3_share_net": top3_share_net,
        "top5_share_net": top5_share_net,
        "hhi_pos": hhi_pos,
        "eff_n_pos": eff_n_pos,
        "median_gain_bytes": float(np.median(vals)),
        "min_gain_bytes": int(min(vals)),
        "max_gain_bytes": int(max(vals)),
    }


def write_csv(path: Path, rows: List[Dict], fieldnames: List[str] = None):
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    t0_all = time.perf_counter()
    print("=== R19 Controlled Synthetic Periodic Positive-Control Benchmark ===", flush=True)
    print(f"Python: {sys.version.split()[0]}, NumPy: {np.__version__}, Numba: {numba.__version__}, SoundFile: {sf.__version__}", flush=True)
    print(f"Master seed: {MASTER_SEED}, Period: {TEMPLATE_PERIOD}, T: {BLOCK_T}, SEG_LEN: {SEG_LEN}, Cands: [0,1] U [20..67]", flush=True)

    # ------------------------------------------------------------------
    # 1. Load R15 chest block 0 for all 15 subjects (read-only) & extract 48x3 templates
    # ------------------------------------------------------------------
    workload = r15.load_r12_workload()
    chest_all = [it for it in workload if it["dataset"] == "chest"]
    assert len(chest_all) == 462, f"Expected 462 R15 chest blocks, got {len(chest_all)}"

    # Verify R15 chest source hash against R12 record
    h_chest = hashlib.sha256()
    for it in chest_all:
        h_chest.update(it["x"].tobytes())
    chest_sha256 = h_chest.hexdigest()
    r12_flac_summary = json.loads((REAL_DIR / "r12" / "results" / "flac_summary.json").read_text(encoding="utf-8"))
    assert chest_sha256 == r12_flac_summary["input_hashes"]["chest"]["sha256"], "R15 chest SHA-256 mismatch!"
    print(f"[DATA] R15 chest verified (462 blocks, sha256={chest_sha256[:16]}...)", flush=True)

    chest_b0 = sorted([it for it in chest_all if it["block"] == 0], key=lambda it: it["subject"])
    assert [it["subject"] for it in chest_b0] == list(range(1, 16)), "Missing chest subjects!"

    # Warmup JIT kernels using first subject's real block 0
    r15.warmup_all_kernels(
        next(it for it in workload if it["dataset"] == "ECG")["x"],
        chest_b0[0]["x"],
    )

    # Extract 15 templates (48x3), audit constant templates, build deterministic bases
    templates = {}
    template_audit_rows = []
    constant_templates = []
    common_flac_hdr = r17c.build_common_flac_header(BLOCK_T, BLOCK_T, SAMPLE_RATE, N_CHANNELS, 16, BLOCK_T)
    sli2_cfg = r18c.build_sli2_file_config(N_CHANNELS, BLOCK_T, SEG_LEN)

    for it in chest_b0:
        sid = it["subject"]
        x0 = it["x"]
        assert x0.shape == (N_CHANNELS, BLOCK_T) and x0.dtype == np.int16 and it["sr"] == SAMPLE_RATE
        M = np.ascontiguousarray(x0[:, :TEMPLATE_PERIOD], dtype=np.int16)
        sigma = np.std(M.astype(np.float64), axis=1, ddof=0)
        is_const_any = bool(np.any(sigma == 0.0))
        is_const_all = bool(np.all(sigma == 0.0))
        if is_const_any:
            constant_templates.append(sid)

        # Group 1: periodic_replay
        idx_per = np.arange(BLOCK_T) % TEMPLATE_PERIOD
        base_periodic = np.ascontiguousarray(M[:, idx_per], dtype=np.int16)

        # Group 2: fixed_indep_phase (independent fixed phase per axis, held constant over all 4096 rows)
        seed_fphase = MASTER_SEED + 200000 + sid
        phi = np.random.default_rng(seed_fphase).integers(0, TEMPLATE_PERIOD, size=N_CHANNELS)
        base_fphase = np.empty((N_CHANNELS, BLOCK_T), dtype=np.int16)
        t_arr = np.arange(BLOCK_T)
        for c in range(N_CHANNELS):
            base_fphase[c, :] = M[c, (t_arr + int(phi[c])) % TEMPLATE_PERIOD]
        base_fphase = np.ascontiguousarray(base_fphase, dtype=np.int16)

        # Group 3: random_cycle_shift (independent circular shift per 48-row cycle, shared across 3 axes)
        seed_rshift = MASTER_SEED + 100000 + sid
        shifts = np.random.default_rng(seed_rshift).integers(0, TEMPLATE_PERIOD, size=N_CYCLES)
        base_rshift = np.empty((N_CHANNELS, BLOCK_T), dtype=np.int16)
        for p in range(N_CYCLES):
            t0 = p * TEMPLATE_PERIOD
            t1 = min(BLOCK_T, t0 + TEMPLATE_PERIOD)
            r = np.arange(t1 - t0)
            base_rshift[:, t0:t1] = M[:, (r + int(shifts[p])) % TEMPLATE_PERIOD]
        base_rshift = np.ascontiguousarray(base_rshift, dtype=np.int16)

        # Sanity invariants on clean bases
        assert np.array_equal(base_periodic[:, TEMPLATE_PERIOD:], base_periodic[:, :-TEMPLATE_PERIOD])
        assert np.array_equal(base_fphase[:, TEMPLATE_PERIOD:], base_fphase[:, :-TEMPLATE_PERIOD])

        templates[sid] = {
            "M": M,
            "sigma": sigma,
            "is_const_any": is_const_any,
            "is_const_all": is_const_all,
            "seed_fphase": seed_fphase,
            "phi": [int(v) for v in phi],
            "seed_rshift": seed_rshift,
            "shifts": [int(v) for v in shifts],
            "bases": {
                "periodic_replay": base_periodic,
                "fixed_indep_phase": base_fphase,
                "random_cycle_shift": base_rshift,
            },
        }

        template_audit_rows.append({
            "subject": sid,
            "source_block0_sha256": sha256_bytes(x0.tobytes()),
            "template_48x3_sha256": sha256_bytes(M.tobytes()),
            "min_ax0": int(M[0].min()), "max_ax0": int(M[0].max()), "std_ax0": round(float(sigma[0]), 6),
            "min_ax1": int(M[1].min()), "max_ax1": int(M[1].max()), "std_ax1": round(float(sigma[1]), 6),
            "min_ax2": int(M[2].min()), "max_ax2": int(M[2].max()), "std_ax2": round(float(sigma[2]), 6),
            "std_mean": round(float(sigma.mean()), 6),
            "is_const_any_axis": int(is_const_any),
            "is_const_all_axes": int(is_const_all),
            "seed_fphase": seed_fphase,
            "phi_ax0": int(phi[0]), "phi_ax1": int(phi[1]), "phi_ax2": int(phi[2]),
            "seed_rshift": seed_rshift,
            "rshift_first8": ",".join(str(int(v)) for v in shifts[:8]),
            "rshift_sha256": sha256_bytes(np.asarray(shifts, dtype="<i4").tobytes()),
        })

    write_csv(RESULTS_DIR / "r19_template_audit.csv", template_audit_rows)
    print(f"[TEMPLATES] Extracted 15 templates (48x3). Constant templates (any axis std==0): {len(constant_templates)}", flush=True)

    # ------------------------------------------------------------------
    # 2. Generate all 225 blocks (15 subjects x 5 noise scales x 3 groups),
    #    run full 5-candidate + R18 F1_S1 + Zstd3 encoding & 100% bit-exact decoding
    # ------------------------------------------------------------------
    per_block_rows = []
    # Store real F1_S1 blobs per (group, noise_scale) to write real .r18c files
    r18_cell_blobs_a: Dict[Tuple[str, float], List[bytes]] = {(g, s): [] for g in GROUPS for s in NOISE_SCALES}
    r18_cell_blobs_b: Dict[Tuple[str, float], List[bytes]] = {(g, s): [] for g in GROUPS for s in NOISE_SCALES}
    r18_cell_truth: Dict[Tuple[str, float], List[np.ndarray]] = {(g, s): [] for g in GROUPS for s in NOISE_SCALES}

    total_bitexact_checks = 0
    total_overflow_blocks = 0
    total_failed_blocks = 0
    failed_configs = []

    for scale_idx, scale in enumerate(NOISE_SCALES):
        for sid in range(1, 16):
            tinfo = templates[sid]
            sigma = tinfo["sigma"]

            # Independent standard normal vector per (subject, noise_scale), shared across all 3 groups
            noise_seed = MASTER_SEED + sid * 100 + scale_idx
            rng_noise = np.random.default_rng(noise_seed)
            z = rng_noise.standard_normal((N_CHANNELS, BLOCK_T))
            eps_i64 = np.rint(z * (scale * sigma[:, None])).astype(np.int64)
            eps_sha = sha256_bytes(np.ascontiguousarray(eps_i64, dtype="<i8").tobytes())
            eps_min = int(eps_i64.min())
            eps_max = int(eps_i64.max())

            for group in GROUPS:
                base = tinfo["bases"][group]
                x_i64 = base.astype(np.int64) + eps_i64
                ovf_mask = (x_i64 < -32768) | (x_i64 > 32767)
                ovf_cnt = int(ovf_mask.sum())
                x_min = int(x_i64.min())
                x_max = int(x_i64.max())

                loc_diag = compute_local_diff_diagnostics(x_i64)

                if ovf_cnt > 0:
                    total_overflow_blocks += 1
                    total_failed_blocks += 1
                    failed_configs.append({
                        "group": group, "noise_scale": scale, "subject": sid,
                        "reason": "INT16_INPUT_OVERFLOW", "overflow_count": ovf_cnt,
                        "x_min_i64": x_min, "x_max_i64": x_max,
                    })
                    raise RuntimeError(
                        f"Unexpected int16 overflow on {(group, scale, sid)}: count={ovf_cnt}, range=[{x_min}, {x_max}]"
                    )

                x = np.ascontiguousarray(x_i64, dtype=np.int16)
                input_sha = sha256_bytes(x.tobytes())
                raw_bytes = int(x.nbytes)
                assert raw_bytes == 24576

                # --- Exact R15 Viterbi paths for full lag diagnostics ---
                costs_exp = r02._int_segment_costs(x, CAND_EXP, SEG_LEN)
                costs_exp_sum = costs_exp.sum(axis=1)
                costs_bin_sum = np.ascontiguousarray(costs_exp_sum[:, :2])
                sh_path_bin = _viterbi_lag_path(costs_bin_sum, CAND_BIN, r15.DP_C, r15.DP_J)
                sh_path_exp = _viterbi_lag_path(costs_exp_sum, CAND_EXP, r15.DP_C, r15.DP_J)

                n_seg_d2_exp = int((sh_path_exp == 0).sum())
                n_seg_d1_exp = int((sh_path_exp == 1).sum())
                n_seg_long_exp = int((sh_path_exp > 1).sum())
                n_seg_lag48_exp = int((sh_path_exp == TEMPLATE_PERIOD).sum())
                n_seg_other_long_exp = int(((sh_path_exp > 1) & (sh_path_exp != TEMPLATE_PERIOD)).sum())
                n_seg_long_k2plus = int((sh_path_exp[2:] > 1).sum())
                n_seg_lag48_k2plus = int((sh_path_exp[2:] == TEMPLATE_PERIOD).sum())
                long_lags_only = [int(v) for v in sh_path_exp if v > 1]
                if long_lags_only:
                    top_lag, top_lag_cnt = Counter(long_lags_only).most_common(1)[0]
                else:
                    top_lag, top_lag_cnt = -1, 0

                # --- Full R15 5-candidate real encoding & parity check ---
                aud = r15.encode_block_full_audit(x, SAMPLE_RATE, CAND_EXP)
                ba_r15 = r15.encode_strategy_a(x, SAMPLE_RATE)
                bb_r15 = r15.encode_strategy_b(x, SAMPLE_RATE, CAND_EXP)
                assert ba_r15 == aud["blob_a"] and bb_r15 == aud["blob_b"]
                assert aud["n_seg_long_exp"] == n_seg_long_exp

                # Bit-exact decode verification for R15 Strategy A, B, FLAC, and all 5 candidates
                assert r15.verify_bit_exact(x, r15.decode_strategy_block(ba_r15))
                assert r15.verify_bit_exact(x, r15.decode_strategy_block(bb_r15))
                assert r15.verify_bit_exact(x, r15.decode_flac_l8_block(aud["blob_flac"]))
                for mode_b, bkey in [
                    (r15.MODE_HUFF_BIN, "blob_huff_bin"),
                    (r15.MODE_RICE_BIN, "blob_rice_bin"),
                    (r15.MODE_FLAC_L8, "blob_flac"),
                    (r15.MODE_HUFF_EXP, "blob_huff_exp"),
                    (r15.MODE_RICE_EXP, "blob_rice_exp"),
                ]:
                    rec_c = r15.decode_strategy_block(bytes([mode_b]) + aud[bkey])
                    assert r15.verify_bit_exact(x, rec_c), f"R15 bit-exact failed on {bkey} {(group, scale, sid)}"
                total_bitexact_checks += 8

                len_hb = len(aud["blob_huff_bin"])
                len_rb = len(aud["blob_rice_bin"])
                len_flac = len(aud["blob_flac"])
                len_he = len(aud["blob_huff_exp"])
                len_re = len(aud["blob_rice_exp"])

                # --- R18 F1_S1 real compact repacking & 42B shared FLAC frame extraction ---
                parsed_flac = r17c.parse_standalone_flac_block(aud["blob_flac"])
                assert parsed_flac["header_bytes"] == 86
                assert parsed_flac["channels"] == N_CHANNELS and parsed_flac["sample_rate"] == SAMPLE_RATE
                assert parsed_flac["bits_per_sample"] == 16 and parsed_flac["total_samples"] == BLOCK_T
                assert parsed_flac["crc16_ok"] is True
                flac_frame = parsed_flac["frame_bytes"]
                len_flac_frame = len(flac_frame)
                assert len_flac_frame == len_flac - 86

                # Decode raw FLAC frame via shared 42B header
                flac_f1_stored = bytes([r18c.SEL_FLAC_L8]) + flac_frame
                rec_flac_f1 = r18c.decode_r18_subblock(
                    flac_f1_stored, r18c.FLAC_MODE_SHARED_42B, common_flac_hdr, sli2_cfg
                )
                assert r15.verify_bit_exact(x, rec_flac_f1)
                total_bitexact_checks += 1

                compact_stored = {}
                compact_inner_len = {}
                for cname, bkey in [
                    ("huff_bin_32", "blob_huff_bin"),
                    ("rice_bin_32", "blob_rice_bin"),
                    ("huff_exp_32", "blob_huff_exp"),
                    ("rice_exp_32", "blob_rice_exp"),
                ]:
                    orig_b = aud[bkey]
                    sel_b, inner_b, meta_c = r18c.pack_compact_non_flac_candidate(
                        orig_b, cname, N_CHANNELS, BLOCK_T, SEG_LEN
                    )
                    assert meta_c["delta_bytes"] == -17
                    stored_b = bytes([sel_b]) + inner_b
                    # Byte-exact reconstruction of original R15 blob
                    rec_mode, rec_orig = r18c.reconstruct_original_non_flac_blob(stored_b, sli2_cfg)
                    assert rec_orig == orig_b, f"R18 reconstruct mismatch on {cname} {(group, scale, sid)}"
                    # Independent R18 decode bit-exact check
                    rec_x = r18c.decode_r18_subblock(
                        stored_b, r18c.FLAC_MODE_SHARED_42B, common_flac_hdr, sli2_cfg
                    )
                    assert r15.verify_bit_exact(x, rec_x), f"R18 decode mismatch on {cname} {(group, scale, sid)}"
                    total_bitexact_checks += 1
                    compact_stored[cname] = stored_b
                    compact_inner_len[cname] = len(inner_b)

                # R18 F1_S1 Strategy A & B selection (exact R18 tie-break: flac -> rice_bin -> huff_bin -> rice_exp -> huff_exp)
                f1s1_a_mode = "flac_l8"
                f1s1_a_inner = len_flac_frame
                f1s1_a_blob = flac_f1_stored
                if compact_inner_len["rice_bin_32"] < f1s1_a_inner:
                    f1s1_a_mode = "rice_bin_32"
                    f1s1_a_inner = compact_inner_len["rice_bin_32"]
                    f1s1_a_blob = compact_stored["rice_bin_32"]
                if compact_inner_len["huff_bin_32"] < f1s1_a_inner:
                    f1s1_a_mode = "huff_bin_32"
                    f1s1_a_inner = compact_inner_len["huff_bin_32"]
                    f1s1_a_blob = compact_stored["huff_bin_32"]

                f1s1_b_mode = f1s1_a_mode
                f1s1_b_inner = f1s1_a_inner
                f1s1_b_blob = f1s1_a_blob
                if compact_inner_len["rice_exp_32"] < f1s1_b_inner:
                    f1s1_b_mode = "rice_exp_32"
                    f1s1_b_inner = compact_inner_len["rice_exp_32"]
                    f1s1_b_blob = compact_stored["rice_exp_32"]
                if compact_inner_len["huff_exp_32"] < f1s1_b_inner:
                    f1s1_b_mode = "huff_exp_32"
                    f1s1_b_inner = compact_inner_len["huff_exp_32"]
                    f1s1_b_blob = compact_stored["huff_exp_32"]

                r18_f1s1_a_payload = len(f1s1_a_blob)  # == 1 + f1s1_a_inner
                r18_f1s1_b_payload = len(f1s1_b_blob)  # == 1 + f1s1_b_inner
                assert r18_f1s1_a_payload == 1 + f1s1_a_inner
                assert r18_f1s1_b_payload == 1 + f1s1_b_inner

                r18_cell_blobs_a[(group, scale)].append(f1s1_a_blob)
                r18_cell_blobs_b[(group, scale)].append(f1s1_b_blob)
                r18_cell_truth[(group, scale)].append(x)

                # --- Simple general-purpose competitors: Zstd3 (raw & delta1, (C,T) primary & (T,C) sensitivity) ---
                raw_z3_ct = std_zstd.compress(x.tobytes(), level=3)
                rec_rz3_ct = np.frombuffer(std_zstd.decompress(raw_z3_ct), dtype=np.int16).reshape(N_CHANNELS, BLOCK_T).copy()
                assert r15.verify_bit_exact(x, rec_rz3_ct)

                d1_i16 = r02._encode_delta1_i16(x)
                d1_z3_ct = std_zstd.compress(np.ascontiguousarray(d1_i16, dtype=np.int16).tobytes(), level=3)
                rec_d1_ct = np.frombuffer(std_zstd.decompress(d1_z3_ct), dtype=np.int16).reshape(N_CHANNELS, BLOCK_T).copy()
                assert r15.verify_bit_exact(x, r02._decode_delta1_i16(rec_d1_ct))

                x_tc = np.ascontiguousarray(x.T, dtype=np.int16)
                raw_z3_tc = std_zstd.compress(x_tc.tobytes(), level=3)
                rec_rz3_tc = np.ascontiguousarray(
                    np.frombuffer(std_zstd.decompress(raw_z3_tc), dtype=np.int16).reshape(BLOCK_T, N_CHANNELS).T
                )
                assert r15.verify_bit_exact(x, rec_rz3_tc)

                d1_tc = np.ascontiguousarray(d1_i16.T, dtype=np.int16)
                d1_z3_tc = std_zstd.compress(d1_tc.tobytes(), level=3)
                rec_d1_tc = np.ascontiguousarray(
                    np.frombuffer(std_zstd.decompress(d1_z3_tc), dtype=np.int16).reshape(BLOCK_T, N_CHANNELS).T
                )
                assert r15.verify_bit_exact(x, r02._decode_delta1_i16(rec_d1_tc))
                total_bitexact_checks += 4

                # --- Compute all 5 reporting scopes (per-block payload bytes) ---
                # Scope 1: Huffman only
                huff_direct_gain = len_hb - len_he
                huff_opt_a = 1 + len_hb
                huff_opt_b = 1 + min(len_hb, len_he)
                huff_opt_gain = huff_opt_a - huff_opt_b

                # Scope 2: Rice only
                rice_direct_gain = len_rb - len_re
                rice_opt_a = 1 + len_rb
                rice_opt_b = 1 + min(len_rb, len_re)
                rice_opt_gain = rice_opt_a - rice_opt_b

                # Scope 3: Dual residual optional (Huffman + Rice, no FLAC)
                dual_a_s0 = 1 + min(len_hb, len_rb)
                dual_b_s0 = 1 + min(len_hb, len_rb, len_he, len_re)
                dual_gain = dual_a_s0 - dual_b_s0
                dual_a_s1 = dual_a_s0 - 17
                dual_b_s1 = dual_b_s0 - 17

                # Scope 4: With FLAC - R16 (F0_S0) real block payload
                r16_a_payload = len(ba_r15)
                r16_b_payload = len(bb_r15)
                r16_gain = r16_a_payload - r16_b_payload

                # Scope 5: Symmetric R18 F1_S1 real compact block payload
                r18_f1s1_gain = r18_f1s1_a_payload - r18_f1s1_b_payload

                per_block_rows.append({
                    "group": group,
                    "noise_scale": scale,
                    "noise_tag": NOISE_TAGS[scale],
                    "subject": sid,
                    "noise_seed": noise_seed,
                    "phase_or_shift_seed": tinfo["seed_fphase"] if group == "fixed_indep_phase" else (tinfo["seed_rshift"] if group == "random_cycle_shift" else 0),
                    "input_sha256": input_sha,
                    "noise_sha256": eps_sha,
                    "raw_bytes": raw_bytes,
                    "x_min_i64": x_min,
                    "x_max_i64": x_max,
                    "int16_overflow_count": ovf_cnt,
                    "eps_min": eps_min,
                    "eps_max": eps_max,
                    "is_const_template": int(tinfo["is_const_any"]),
                    # 5 real R15 candidates
                    "huff_bin_bytes": len_hb,
                    "rice_bin_bytes": len_rb,
                    "flac_l8_bytes": len_flac,
                    "flac_raw_frame_bytes": len_flac_frame,
                    "huff_exp_bytes": len_he,
                    "rice_exp_bytes": len_re,
                    # R18 compact non-FLAC inner lengths
                    "huff_bin_s1_inner": compact_inner_len["huff_bin_32"],
                    "rice_bin_s1_inner": compact_inner_len["rice_bin_32"],
                    "huff_exp_s1_inner": compact_inner_len["huff_exp_32"],
                    "rice_exp_s1_inner": compact_inner_len["rice_exp_32"],
                    # Zstd3 competitors
                    "raw_zstd3_ct_bytes": len(raw_z3_ct),
                    "d1_zstd3_ct_bytes": len(d1_z3_ct),
                    "raw_zstd3_tc_bytes": len(raw_z3_tc),
                    "d1_zstd3_tc_bytes": len(d1_z3_tc),
                    # Scope 1: Huffman
                    "huff_direct_gain_bytes": huff_direct_gain,
                    "huff_opt_a_bytes": huff_opt_a,
                    "huff_opt_b_bytes": huff_opt_b,
                    "huff_opt_gain_bytes": huff_opt_gain,
                    # Scope 2: Rice
                    "rice_direct_gain_bytes": rice_direct_gain,
                    "rice_opt_a_bytes": rice_opt_a,
                    "rice_opt_b_bytes": rice_opt_b,
                    "rice_opt_gain_bytes": rice_opt_gain,
                    # Scope 3: Dual residual optional
                    "dual_a_s0_bytes": dual_a_s0,
                    "dual_b_s0_bytes": dual_b_s0,
                    "dual_a_s1_bytes": dual_a_s1,
                    "dual_b_s1_bytes": dual_b_s1,
                    "dual_gain_bytes": dual_gain,
                    # Scope 4: R16 (F0_S0) payload
                    "r16_a_payload_bytes": r16_a_payload,
                    "r16_b_payload_bytes": r16_b_payload,
                    "r16_gain_bytes": r16_gain,
                    "r16_a_mode": r15.EXTERNAL_MODE_TABLE[aud["a_mode"]],
                    "r16_b_mode": r15.EXTERNAL_MODE_TABLE[aud["b_mode"]],
                    # Scope 5: R18 (F1_S1) payload
                    "r18_f1s1_a_payload_bytes": r18_f1s1_a_payload,
                    "r18_f1s1_b_payload_bytes": r18_f1s1_b_payload,
                    "r18_f1s1_gain_bytes": r18_f1s1_gain,
                    "r18_f1s1_a_mode": f1s1_a_mode,
                    "r18_f1s1_b_mode": f1s1_b_mode,
                    # Path & lag-48 diagnostics
                    "n_seg_total": N_SEGS,
                    "n_seg_d2_exp": n_seg_d2_exp,
                    "n_seg_d1_exp": n_seg_d1_exp,
                    "n_seg_long_exp": n_seg_long_exp,
                    "n_seg_lag48_exp": n_seg_lag48_exp,
                    "n_seg_other_long_exp": n_seg_other_long_exp,
                    "n_seg_long_k2plus": n_seg_long_k2plus,
                    "n_seg_lag48_k2plus": n_seg_lag48_k2plus,
                    "long_lag_seg_ratio": round(n_seg_long_exp / N_SEGS, 6),
                    "lag48_seg_ratio": round(n_seg_lag48_exp / N_SEGS, 6),
                    "lag48_k2plus_ratio": round(n_seg_lag48_k2plus / (N_SEGS - 2), 6),
                    "top_long_lag": top_lag,
                    "top_long_lag_count": top_lag_cnt,
                    "same_path_bin_exp": int(aud["same_path_bin_exp"]),
                    # Fallbacks (0=primary, 1=delta1, 2=delta2)
                    "huff_bin_fb": aud["huff_bin_fb"],
                    "rice_bin_fb": aud["rice_bin_fb"],
                    "huff_exp_fb": aud["huff_exp_fb"],
                    "rice_exp_fb": aud["rice_exp_fb"],
                    "side_bin_bytes": aud["side_bin_bytes"],
                    "side_exp_bytes": aud["side_exp_bytes"],
                    # Local diff boundary vs interior & residual overflow diagnostics
                    **loc_diag,
                })

        print(f"[ENCODE] Completed noise_scale={scale} (45 blocks, cumulative bit-exact checks={total_bitexact_checks})", flush=True)

    assert len(per_block_rows) == 225
    write_csv(RESULTS_DIR / "r19_per_block_results.csv", per_block_rows)

    # ------------------------------------------------------------------
    # 3. Write 30 real R18SYM01 (F1_S1) container files & verify 100% disk read-back decoding
    # ------------------------------------------------------------------
    r18_files_manifest = []
    disk_readback_checks = 0
    r18_file_totals: Dict[Tuple[str, float, str], Dict] = {}

    for group in GROUPS:
        for scale in NOISE_SCALES:
            ntag = NOISE_TAGS[scale]
            truths = r18_cell_truth[(group, scale)]
            assert len(truths) == 15
            for strat, blobs in [
                ("strategy_a", r18_cell_blobs_a[(group, scale)]),
                ("strategy_b", r18_cell_blobs_b[(group, scale)]),
            ]:
                fname = f"{group}_n{ntag}_f1_s1_{strat}.r18c"
                fpath = FILES_DIR / fname
                wmeta = r18c.write_r18_container_file(
                    path=fpath,
                    strategy_name=strat,
                    flac_mode=r18c.FLAC_MODE_SHARED_42B,
                    channels=N_CHANNELS,
                    sample_rate=SAMPLE_RATE,
                    parent_T=BLOCK_T,
                    sub_T=BLOCK_T,
                    n_parent_blocks=15,
                    common_flac_hdr=common_flac_hdr,
                    sli2_cfg=sli2_cfg,
                    blobs=blobs,
                )
                # Full independent disk read-back decode of all 15 blocks
                rmeta, d_flac_hdr, d_sli2_cfg, d_offsets = r18c.read_r18_container_header_and_dir(fpath)
                with open(fpath, "rb") as f:
                    for bi in range(15):
                        off0 = int(d_offsets[bi])
                        off1 = int(d_offsets[bi + 1])
                        f.seek(off0)
                        disk_blob = f.read(off1 - off0)
                        rec = r18c.decode_r18_subblock(
                            disk_blob, rmeta["flac_mode"], d_flac_hdr, d_sli2_cfg
                        )
                        assert r15.verify_bit_exact(truths[bi], rec), f"Disk readback failed on {fname} blk {bi}"
                        disk_readback_checks += 1

                fsha = sha256_bytes(fpath.read_bytes())
                entry = {
                    "filename": fname,
                    "group": group,
                    "noise_scale": scale,
                    "strategy": strat,
                    "accounting_type": "real_written_r18c_file",
                    "n_blocks": 15,
                    "header_bytes": wmeta["header_bytes"],
                    "common_flac_hdr_bytes": wmeta["common_flac_hdr_bytes"],
                    "sli2_cfg_bytes": wmeta["sli2_cfg_bytes"],
                    "dir_bytes": wmeta["dir_bytes"],
                    "meta_overhead_bytes": wmeta["meta_overhead_bytes"],
                    "payload_bytes": wmeta["payload_bytes"],
                    "total_file_bytes": wmeta["total_file_bytes"],
                    "disk_readback_verified_blocks": 15,
                    "file_sha256": fsha,
                }
                r18_files_manifest.append(entry)
                r18_file_totals[(group, scale, strat)] = entry

    write_csv(RESULTS_DIR / "r19_r18_files_manifest.csv", r18_files_manifest)
    print(f"[R18 FILES] Wrote 30 real .r18c files and verified {disk_readback_checks}/450 disk read-back block decodes (0 failures).", flush=True)

    # ------------------------------------------------------------------
    # 4. Aggregate summaries by (group, noise_scale), per-template contributions,
    #    and strict fixed_indep_phase vs random_cycle_shift local diff comparison
    # ------------------------------------------------------------------
    summary_rows = []
    contrib_rows = []
    phase_vs_shift_rows = []

    by_cell: Dict[Tuple[str, float], List[Dict]] = {}
    for r in per_block_rows:
        by_cell.setdefault((r["group"], r["noise_scale"]), []).append(r)

    R16_MODEL_OVERHEAD = 64 + 8 * (15 + 1)  # 192 B (exact R16BLK01 header + directory for 15 blocks)
    R18_REAL_OVERHEAD = 96 + 42 + 12 + 8 * (15 + 1)  # 278 B (verified on real .r18c files)

    for scale in NOISE_SCALES:
        for group in GROUPS:
            rows = sorted(by_cell[(group, scale)], key=lambda x: x["subject"])
            assert len(rows) == 15
            raw_tot = sum(r["raw_bytes"] for r in rows)

            # 5 candidate sums
            hb_tot = sum(r["huff_bin_bytes"] for r in rows)
            rb_tot = sum(r["rice_bin_bytes"] for r in rows)
            flac_tot = sum(r["flac_l8_bytes"] for r in rows)
            flac_frame_tot = sum(r["flac_raw_frame_bytes"] for r in rows)
            he_tot = sum(r["huff_exp_bytes"] for r in rows)
            re_tot = sum(r["rice_exp_bytes"] for r in rows)

            # Scope 1: Huffman
            huff_dir_gain = hb_tot - he_tot
            huff_opt_a = sum(r["huff_opt_a_bytes"] for r in rows)
            huff_opt_b = sum(r["huff_opt_b_bytes"] for r in rows)
            huff_opt_gain = huff_opt_a - huff_opt_b

            # Scope 2: Rice
            rice_dir_gain = rb_tot - re_tot
            rice_opt_a = sum(r["rice_opt_a_bytes"] for r in rows)
            rice_opt_b = sum(r["rice_opt_b_bytes"] for r in rows)
            rice_opt_gain = rice_opt_a - rice_opt_b

            # Scope 3: Dual residual optional
            dual_a_s0 = sum(r["dual_a_s0_bytes"] for r in rows)
            dual_b_s0 = sum(r["dual_b_s0_bytes"] for r in rows)
            dual_a_s1 = sum(r["dual_a_s1_bytes"] for r in rows)
            dual_b_s1 = sum(r["dual_b_s1_bytes"] for r in rows)
            dual_gain = dual_a_s0 - dual_b_s0

            # Scope 4: R16 (F0_S0)
            r16_a_pay = sum(r["r16_a_payload_bytes"] for r in rows)
            r16_b_pay = sum(r["r16_b_payload_bytes"] for r in rows)
            r16_gain = r16_a_pay - r16_b_pay
            r16_a_file_model = r16_a_pay + R16_MODEL_OVERHEAD
            r16_b_file_model = r16_b_pay + R16_MODEL_OVERHEAD
            r16_flac_file_model = flac_tot + R16_MODEL_OVERHEAD

            # Scope 5: R18 (F1_S1)
            r18_a_pay = sum(r["r18_f1s1_a_payload_bytes"] for r in rows)
            r18_b_pay = sum(r["r18_f1s1_b_payload_bytes"] for r in rows)
            r18_gain = r18_a_pay - r18_b_pay
            r18_a_file_real = r18_file_totals[(group, scale, "strategy_a")]["total_file_bytes"]
            r18_b_file_real = r18_file_totals[(group, scale, "strategy_b")]["total_file_bytes"]
            assert r18_a_file_real == r18_a_pay + R18_REAL_OVERHEAD
            assert r18_b_file_real == r18_b_pay + R18_REAL_OVERHEAD
            # Standalone shared-FLAC billing model (same 96+42+12+128=278B or R17 80+42+128=250B, 0B outer mode tag)
            r17_flac_file_model = flac_frame_tot + (80 + 42 + 8 * 16)
            r18_flac_samehdr_model = flac_frame_tot + R18_REAL_OVERHEAD

            # Zstd3 competitors (sum of 15 standalone compressed block frames, 0B container overhead)
            rz3_ct = sum(r["raw_zstd3_ct_bytes"] for r in rows)
            d1z3_ct = sum(r["d1_zstd3_ct_bytes"] for r in rows)
            rz3_tc = sum(r["raw_zstd3_tc_bytes"] for r in rows)
            d1z3_tc = sum(r["d1_zstd3_tc_bytes"] for r in rows)
            best_z3_ct = min(rz3_ct, d1z3_ct)
            best_z3_all = min(rz3_ct, d1z3_ct, rz3_tc, d1z3_tc)
            z3_ct_block_opt = sum(1 + min(r["raw_zstd3_ct_bytes"], r["d1_zstd3_ct_bytes"]) for r in rows)

            # Path, lag-48, fallback, and winner diagnostics
            tot_segs = sum(r["n_seg_total"] for r in rows)
            tot_long = sum(r["n_seg_long_exp"] for r in rows)
            tot_lag48 = sum(r["n_seg_lag48_exp"] for r in rows)
            tot_other_long = sum(r["n_seg_other_long_exp"] for r in rows)
            tot_k2plus = 15 * (N_SEGS - 2)
            tot_long_k2plus = sum(r["n_seg_long_k2plus"] for r in rows)
            tot_lag48_k2plus = sum(r["n_seg_lag48_k2plus"] for r in rows)

            # Fallback counts per candidate (0=primary, 1=d1, 2=d2)
            fb_counts = {}
            for col in ("huff_bin_fb", "rice_bin_fb", "huff_exp_fb", "rice_exp_fb"):
                c_fb = Counter(r[col] for r in rows)
                fb_counts[col] = {0: c_fb[0], 1: c_fb[1], 2: c_fb[2]}

            r16_a_modes = Counter(r["r16_a_mode"] for r in rows)
            r16_b_modes = Counter(r["r16_b_mode"] for r in rows)
            r18_a_modes = Counter(r["r18_f1s1_a_mode"] for r in rows)
            r18_b_modes = Counter(r["r18_f1s1_b_mode"] for r in rows)

            # Concentration stats on R18 F1_S1, R16, Dual, Huff, Rice
            conc_r18 = compute_concentration_stats([(r["subject"], r["r18_f1s1_gain_bytes"]) for r in rows])
            conc_r16 = compute_concentration_stats([(r["subject"], r["r16_gain_bytes"]) for r in rows])
            conc_dual = compute_concentration_stats([(r["subject"], r["dual_gain_bytes"]) for r in rows])

            summary_rows.append({
                "group": group,
                "noise_scale": scale,
                "n_blocks": 15,
                "raw_bytes": raw_tot,
                # 5 candidate payload totals
                "huff_bin_bytes": hb_tot,
                "rice_bin_bytes": rb_tot,
                "flac_l8_bytes": flac_tot,
                "flac_raw_frame_bytes": flac_frame_tot,
                "huff_exp_bytes": he_tot,
                "rice_exp_bytes": re_tot,
                # Scope 1: Huffman
                "huff_direct_gain_bytes": huff_dir_gain,
                "huff_direct_gain_pct": round(100.0 * huff_dir_gain / hb_tot, 4),
                "huff_opt_a_bytes": huff_opt_a,
                "huff_opt_b_bytes": huff_opt_b,
                "huff_opt_gain_bytes": huff_opt_gain,
                "huff_opt_gain_pct": round(100.0 * huff_opt_gain / huff_opt_a, 4),
                # Scope 2: Rice
                "rice_direct_gain_bytes": rice_dir_gain,
                "rice_direct_gain_pct": round(100.0 * rice_dir_gain / rb_tot, 4),
                "rice_opt_a_bytes": rice_opt_a,
                "rice_opt_b_bytes": rice_opt_b,
                "rice_opt_gain_bytes": rice_opt_gain,
                "rice_opt_gain_pct": round(100.0 * rice_opt_gain / rice_opt_a, 4),
                # Scope 3: Dual residual optional
                "dual_a_s0_bytes": dual_a_s0,
                "dual_b_s0_bytes": dual_b_s0,
                "dual_gain_bytes": dual_gain,
                "dual_gain_pct_s0": round(100.0 * dual_gain / dual_a_s0, 4),
                "dual_a_s1_bytes": dual_a_s1,
                "dual_b_s1_bytes": dual_b_s1,
                "dual_gain_pct_s1": round(100.0 * dual_gain / dual_a_s1, 4),
                # Scope 4: R16 (F0_S0) payload vs container billing model
                "r16_a_payload_bytes": r16_a_pay,
                "r16_b_payload_bytes": r16_b_pay,
                "r16_gain_bytes": r16_gain,
                "r16_gain_pct_payload": round(100.0 * r16_gain / r16_a_pay, 4),
                "r16_a_file_model_bytes": r16_a_file_model,
                "r16_b_file_model_bytes": r16_b_file_model,
                "r16_gain_pct_file_model": round(100.0 * r16_gain / r16_a_file_model, 4),
                "r16_flac_file_model_bytes": r16_flac_file_model,
                "r16_b_win_blocks": sum(1 for r in rows if r["r16_gain_bytes"] > 0),
                "r16_flac_a_blocks": r16_a_modes["flac_l8"],
                "r16_flac_b_blocks": r16_b_modes["flac_l8"],
                # Scope 5: R18 (F1_S1) payload vs real written .r18c file
                "r18_f1s1_a_payload_bytes": r18_a_pay,
                "r18_f1s1_b_payload_bytes": r18_b_pay,
                "r18_f1s1_gain_bytes": r18_gain,
                "r18_f1s1_gain_pct_payload": round(100.0 * r18_gain / r18_a_pay, 4),
                "r18_f1s1_a_file_real_bytes": r18_a_file_real,
                "r18_f1s1_b_file_real_bytes": r18_b_file_real,
                "r18_f1s1_gain_pct_file_real": round(100.0 * r18_gain / r18_a_file_real, 4),
                "r17_flac_file_model_bytes": r17_flac_file_model,
                "r18_flac_samehdr_model_bytes": r18_flac_samehdr_model,
                "r18_f1s1_b_win_blocks": sum(1 for r in rows if r["r18_f1s1_gain_bytes"] > 0),
                "r18_f1s1_flac_a_blocks": r18_a_modes["flac_l8"],
                "r18_f1s1_flac_b_blocks": r18_b_modes["flac_l8"],
                "r18_f1s1_huff_exp_b_blocks": r18_b_modes["huff_exp_32"],
                "r18_f1s1_rice_exp_b_blocks": r18_b_modes["rice_exp_32"],
                # Zstd3 competitors
                "raw_zstd3_ct_bytes": rz3_ct,
                "d1_zstd3_ct_bytes": d1z3_ct,
                "raw_zstd3_tc_bytes": rz3_tc,
                "d1_zstd3_tc_bytes": d1z3_tc,
                "best_zstd3_ct_bytes": best_z3_ct,
                "best_zstd3_all_bytes": best_z3_all,
                "zstd3_ct_block_opt_bytes": z3_ct_block_opt,
                "r18_b_pay_minus_best_z3_ct": r18_b_pay - best_z3_ct,
                "r18_b_file_minus_best_z3_ct": r18_b_file_real - best_z3_ct,
                "z3_ct_beats_r18_b_payload": int(best_z3_ct < r18_b_pay),
                "z3_ct_beats_r18_b_file": int(best_z3_ct < r18_b_file_real),
                "z3_all_beats_r18_b_payload": int(best_z3_all < r18_b_pay),
                # Path & lag-48 diagnostics
                "long_lag_seg_pct": round(100.0 * tot_long / tot_segs, 4),
                "lag48_seg_pct": round(100.0 * tot_lag48 / tot_segs, 4),
                "other_long_seg_pct": round(100.0 * tot_other_long / tot_segs, 4),
                "lag48_among_long_pct": round(100.0 * tot_lag48 / tot_long, 4) if tot_long > 0 else 0.0,
                "long_lag_k2plus_pct": round(100.0 * tot_long_k2plus / tot_k2plus, 4),
                "lag48_k2plus_pct": round(100.0 * tot_lag48_k2plus / tot_k2plus, 4),
                # Fallback counts (primary / d1 / d2 out of 15 blocks)
                "huff_bin_fb_p_d1_d2": f"{fb_counts['huff_bin_fb'][0]}/{fb_counts['huff_bin_fb'][1]}/{fb_counts['huff_bin_fb'][2]}",
                "rice_bin_fb_p_d1_d2": f"{fb_counts['rice_bin_fb'][0]}/{fb_counts['rice_bin_fb'][1]}/{fb_counts['rice_bin_fb'][2]}",
                "huff_exp_fb_p_d1_d2": f"{fb_counts['huff_exp_fb'][0]}/{fb_counts['huff_exp_fb'][1]}/{fb_counts['huff_exp_fb'][2]}",
                "rice_exp_fb_p_d1_d2": f"{fb_counts['rice_exp_fb'][0]}/{fb_counts['rice_exp_fb'][1]}/{fb_counts['rice_exp_fb'][2]}",
                # Concentration on R18 F1_S1
                "r18_conc_n_pos": conc_r18["n_pos_subjects"],
                "r18_conc_top1_sid": conc_r18["top1_subject"],
                "r18_conc_top1_share": round(conc_r18["top1_share_pos"], 4),
                "r18_conc_top3_share": round(conc_r18["top3_share_pos"], 4),
                "r18_conc_top5_share": round(conc_r18["top5_share_pos"], 4),
                "r18_conc_hhi": round(conc_r18["hhi_pos"], 4),
                "r18_conc_eff_n": round(conc_r18["eff_n_pos"], 2),
                # Concentration on Dual
                "dual_conc_n_pos": conc_dual["n_pos_subjects"],
                "dual_conc_top1_share": round(conc_dual["top1_share_pos"], 4),
                "dual_conc_top3_share": round(conc_dual["top3_share_pos"], 4),
                "dual_conc_hhi": round(conc_dual["hhi_pos"], 4),
                # Local diff totals
                "d1_total_bitcost": sum(r["d1_total_bitcost"] for r in rows),
                "d1_bnd_bitcost": sum(r["d1_bnd_bitcost"] for r in rows),
                "d1_int_bitcost": sum(r["d1_int_bitcost"] for r in rows),
                "d2_total_bitcost": sum(r["d2_total_bitcost"] for r in rows),
                "d2_bnd_bitcost": sum(r["d2_bnd_bitcost"] for r in rows),
                "d2_int_bitcost": sum(r["d2_int_bitcost"] for r in rows),
                "d48_total_bitcost": sum(r["d48_total_bitcost"] for r in rows),
            })

            # Per-template contribution table
            for r in rows:
                sid = r["subject"]
                share_r18 = (r["r18_f1s1_gain_bytes"] / r18_gain) if r18_gain > 0 else 0.0
                share_r16 = (r["r16_gain_bytes"] / r16_gain) if r16_gain > 0 else 0.0
                share_dual = (r["dual_gain_bytes"] / dual_gain) if dual_gain > 0 else 0.0
                contrib_rows.append({
                    "group": group,
                    "noise_scale": scale,
                    "subject": sid,
                    "template_std_mean": round(float(templates[sid]["sigma"].mean()), 4),
                    "huff_direct_gain_bytes": r["huff_direct_gain_bytes"],
                    "rice_direct_gain_bytes": r["rice_direct_gain_bytes"],
                    "dual_gain_bytes": r["dual_gain_bytes"],
                    "dual_gain_share": round(share_dual, 4),
                    "r16_gain_bytes": r["r16_gain_bytes"],
                    "r16_gain_share": round(share_r16, 4),
                    "r18_f1s1_a_payload": r["r18_f1s1_a_payload_bytes"],
                    "r18_f1s1_b_payload": r["r18_f1s1_b_payload_bytes"],
                    "r18_f1s1_gain_bytes": r["r18_f1s1_gain_bytes"],
                    "r18_f1s1_gain_pct": round(100.0 * r["r18_f1s1_gain_bytes"] / r["r18_f1s1_a_payload_bytes"], 4),
                    "r18_f1s1_gain_share": round(share_r18, 4),
                    "r18_f1s1_a_mode": r["r18_f1s1_a_mode"],
                    "r18_f1s1_b_mode": r["r18_f1s1_b_mode"],
                    "long_lag_seg_ratio": r["long_lag_seg_ratio"],
                    "lag48_seg_ratio": r["lag48_seg_ratio"],
                    "huff_exp_fb": r["huff_exp_fb"],
                    "rice_exp_fb": r["rice_exp_fb"],
                    "raw_zstd3_ct_bytes": r["raw_zstd3_ct_bytes"],
                    "d1_zstd3_ct_bytes": r["d1_zstd3_ct_bytes"],
                })

        # Strict comparison: periodic_replay vs fixed_indep_phase vs random_cycle_shift at this noise scale
        s_map = {r["group"]: r for r in summary_rows if r["noise_scale"] == scale}
        rp = s_map["periodic_replay"]
        fp = s_map["fixed_indep_phase"]
        rs = s_map["random_cycle_shift"]

        # Average per-sample boundary/interior bits across the 15 blocks
        def mean_metric(g, col):
            return float(np.mean([r[col] for r in by_cell[(g, scale)]]))

        phase_vs_shift_rows.append({
            "noise_scale": scale,
            # Local d1 boundary vs interior bit cost
            "d1_bnd_bits_periodic": round(mean_metric("periodic_replay", "d1_bnd_mean_bits"), 4),
            "d1_bnd_bits_fixed_phase": round(mean_metric("fixed_indep_phase", "d1_bnd_mean_bits"), 4),
            "d1_bnd_bits_rand_shift": round(mean_metric("random_cycle_shift", "d1_bnd_mean_bits"), 4),
            "d1_bnd_bits_shift_minus_fphase": round(mean_metric("random_cycle_shift", "d1_bnd_mean_bits") - mean_metric("fixed_indep_phase", "d1_bnd_mean_bits"), 4),
            "d1_int_bits_periodic": round(mean_metric("periodic_replay", "d1_int_mean_bits"), 4),
            "d1_int_bits_fixed_phase": round(mean_metric("fixed_indep_phase", "d1_int_mean_bits"), 4),
            "d1_int_bits_rand_shift": round(mean_metric("random_cycle_shift", "d1_int_mean_bits"), 4),
            "d1_int_bits_shift_minus_fphase": round(mean_metric("random_cycle_shift", "d1_int_mean_bits") - mean_metric("fixed_indep_phase", "d1_int_mean_bits"), 4),
            "d1_total_bitcost_shift_minus_fphase": rs["d1_total_bitcost"] - fp["d1_total_bitcost"],
            "d1_bnd_bitcost_shift_minus_fphase": rs["d1_bnd_bitcost"] - fp["d1_bnd_bitcost"],
            "d1_int_bitcost_shift_minus_fphase": rs["d1_int_bitcost"] - fp["d1_int_bitcost"],
            # Local d2 boundary vs interior bit cost
            "d2_bnd_bits_fixed_phase": round(mean_metric("fixed_indep_phase", "d2_bnd_mean_bits"), 4),
            "d2_bnd_bits_rand_shift": round(mean_metric("random_cycle_shift", "d2_bnd_mean_bits"), 4),
            "d2_int_bits_fixed_phase": round(mean_metric("fixed_indep_phase", "d2_int_mean_bits"), 4),
            "d2_int_bits_rand_shift": round(mean_metric("random_cycle_shift", "d2_int_mean_bits"), 4),
            "d2_total_bitcost_shift_minus_fphase": rs["d2_total_bitcost"] - fp["d2_total_bitcost"],
            "d2_bnd_bitcost_shift_minus_fphase": rs["d2_bnd_bitcost"] - fp["d2_bnd_bitcost"],
            "d2_int_bitcost_shift_minus_fphase": rs["d2_int_bitcost"] - fp["d2_int_bitcost"],
            # Lag-48 residual bit cost
            "d48_mean_bits_periodic": round(mean_metric("periodic_replay", "d48_mean_bits"), 4),
            "d48_mean_bits_fixed_phase": round(mean_metric("fixed_indep_phase", "d48_mean_bits"), 4),
            "d48_mean_bits_rand_shift": round(mean_metric("random_cycle_shift", "d48_mean_bits"), 4),
            # Local baseline codec byte changes (random_cycle_shift minus fixed_indep_phase)
            "huff_bin_shift_minus_fphase": rs["huff_bin_bytes"] - fp["huff_bin_bytes"],
            "rice_bin_shift_minus_fphase": rs["rice_bin_bytes"] - fp["rice_bin_bytes"],
            "flac_frame_shift_minus_fphase": rs["flac_raw_frame_bytes"] - fp["flac_raw_frame_bytes"],
            "r18_a_pay_shift_minus_fphase": rs["r18_f1s1_a_payload_bytes"] - fp["r18_f1s1_a_payload_bytes"],
            "r18_b_pay_shift_minus_fphase": rs["r18_f1s1_b_payload_bytes"] - fp["r18_f1s1_b_payload_bytes"],
            "r18_a_pay_fphase_minus_periodic": fp["r18_f1s1_a_payload_bytes"] - rp["r18_f1s1_a_payload_bytes"],
            "r18_b_pay_fphase_minus_periodic": fp["r18_f1s1_b_payload_bytes"] - rp["r18_f1s1_b_payload_bytes"],
            # Search gains across all 3 groups
            "r18_gain_pct_periodic": rp["r18_f1s1_gain_pct_file_real"],
            "r18_gain_pct_fixed_phase": fp["r18_f1s1_gain_pct_file_real"],
            "r18_gain_pct_rand_shift": rs["r18_f1s1_gain_pct_file_real"],
            "r18_gain_bytes_periodic": rp["r18_f1s1_gain_bytes"],
            "r18_gain_bytes_fixed_phase": fp["r18_f1s1_gain_bytes"],
            "r18_gain_bytes_rand_shift": rs["r18_f1s1_gain_bytes"],
        })

    write_csv(RESULTS_DIR / "r19_summary_by_group_noise.csv", summary_rows)
    write_csv(RESULTS_DIR / "r19_per_template_contribution.csv", contrib_rows)
    write_csv(RESULTS_DIR / "r19_phase_vs_shift_local_cost.csv", phase_vs_shift_rows)

    # ------------------------------------------------------------------
    # 5. Evaluate Pre-Registered Hypotheses (Frozen Thresholds from START.md)
    # ------------------------------------------------------------------
    s_idx = {(r["group"], r["noise_scale"]): r for r in summary_rows}
    p_005 = s_idx[("periodic_replay", 0.05)]
    fp_005 = s_idx[("fixed_indep_phase", 0.05)]
    rs_005 = s_idx[("random_cycle_shift", 0.05)]
    p_4 = s_idx[("periodic_replay", 4.0)]
    fp_4 = s_idx[("fixed_indep_phase", 4.0)]
    rs_4 = s_idx[("random_cycle_shift", 4.0)]
    p_0 = s_idx[("periodic_replay", 0.0)]
    fp_0 = s_idx[("fixed_indep_phase", 0.0)]
    rs_0 = s_idx[("random_cycle_shift", 0.0)]

    h1_file_gt_1pct = p_005["r18_f1s1_gain_pct_file_real"] > 1.0
    h1_pay_gt_1pct = p_005["r18_f1s1_gain_pct_payload"] > 1.0
    h1_gt_rshift = (
        p_005["r18_f1s1_gain_pct_file_real"] > rs_005["r18_f1s1_gain_pct_file_real"]
        and p_005["r18_f1s1_gain_bytes"] > rs_005["r18_f1s1_gain_bytes"]
    )
    h1_pass = bool(h1_file_gt_1pct and h1_pay_gt_1pct and h1_gt_rshift)

    h2_p4_lt_1pct = p_4["r18_f1s1_gain_pct_file_real"] < 1.0 and p_4["r18_f1s1_gain_pct_payload"] < 1.0
    h2_fp4_lt_1pct = fp_4["r18_f1s1_gain_pct_file_real"] < 1.0 and fp_4["r18_f1s1_gain_pct_payload"] < 1.0
    h2_rs4_lt_1pct = rs_4["r18_f1s1_gain_pct_file_real"] < 1.0 and rs_4["r18_f1s1_gain_pct_payload"] < 1.0
    h2_pass = bool(h2_p4_lt_1pct and h2_fp4_lt_1pct and h2_rs4_lt_1pct)

    h3_p0_z3_beats_b_pay = bool(p_0["best_zstd3_ct_bytes"] < p_0["r18_f1s1_b_payload_bytes"])
    h3_p0_z3_beats_b_file = bool(p_0["best_zstd3_ct_bytes"] < p_0["r18_f1s1_b_file_real_bytes"])
    h3_fp0_z3_beats_b_pay = bool(fp_0["best_zstd3_ct_bytes"] < fp_0["r18_f1s1_b_payload_bytes"])

    # Global range & residual overflow audit summary
    res_ovf_summary = {
        "input_int16_overflow_blocks": total_overflow_blocks,
        "input_min_i64_global": min(r["x_min_i64"] for r in per_block_rows),
        "input_max_i64_global": max(r["x_max_i64"] for r in per_block_rows),
        "d1_res_int16_overflow_blocks": sum(1 for r in per_block_rows if r["d1_res_int16_overflow_count"] > 0),
        "d2_res_int16_overflow_blocks": sum(1 for r in per_block_rows if r["d2_res_int16_overflow_count"] > 0),
        "d48_res_int16_overflow_blocks": sum(1 for r in per_block_rows if r["d48_res_int16_overflow_count"] > 0),
        "d1_res_min_i64_global": min(r["d1_min_i64"] for r in per_block_rows),
        "d1_res_max_i64_global": max(r["d1_max_i64"] for r in per_block_rows),
        "d2_res_min_i64_global": min(r["d2_min_i64"] for r in per_block_rows),
        "d2_res_max_i64_global": max(r["d2_max_i64"] for r in per_block_rows),
        "d48_res_min_i64_global": min(r["d48_min_i64"] for r in per_block_rows),
        "d48_res_max_i64_global": max(r["d48_max_i64"] for r in per_block_rows),
    }

    summary_json = {
        "experiment": "R19_synthetic_periodic_positive_control",
        "elapsed_sec": round(time.perf_counter() - t0_all, 3),
        "environment": {
            "platform": platform.platform(),
            "python": sys.version,
            "numpy": np.__version__,
            "numba": numba.__version__,
            "soundfile": sf.__version__,
            "libsndfile": sf.__libsndfile_version__,
            "threads": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "NUMBA_NUM_THREADS": os.environ.get("NUMBA_NUM_THREADS"),
            },
        },
        "source_r15_chest_sha256": chest_sha256,
        "frozen_config": {
            "master_seed": MASTER_SEED,
            "template_period": TEMPLATE_PERIOD,
            "block_T": BLOCK_T,
            "channels": N_CHANNELS,
            "sample_rate": SAMPLE_RATE,
            "seg_len": SEG_LEN,
            "dp_c": r15.DP_C,
            "dp_j": r15.DP_J,
            "cand_bin": [int(v) for v in CAND_BIN],
            "cand_exp": [int(v) for v in CAND_EXP],
            "noise_scales": NOISE_SCALES,
            "groups": GROUPS,
            "r16_container_model_overhead_bytes": R16_MODEL_OVERHEAD,
            "r18_container_real_overhead_bytes": R18_REAL_OVERHEAD,
        },
        "constant_templates": constant_templates,
        "failed_configs": failed_configs,
        "overflow_and_range_audit": res_ovf_summary,
        "verification": {
            "total_blocks": len(per_block_rows),
            "in_memory_bitexact_checks": total_bitexact_checks,
            "r18_files_written": len(r18_files_manifest),
            "r18_disk_readback_bitexact_checks": disk_readback_checks,
            "total_failures": total_failed_blocks,
        },
        "hypotheses_verdict": {
            "H1_periodic_0p05_gt_1pct_and_gt_rand_shift": {
                "verdict": "CONFIRMED" if h1_pass else "FALSIFIED",
                "periodic_0p05_r18_file_gain_pct": p_005["r18_f1s1_gain_pct_file_real"],
                "periodic_0p05_r18_payload_gain_pct": p_005["r18_f1s1_gain_pct_payload"],
                "periodic_0p05_r18_gain_bytes": p_005["r18_f1s1_gain_bytes"],
                "fixed_phase_0p05_r18_file_gain_pct": fp_005["r18_f1s1_gain_pct_file_real"],
                "fixed_phase_0p05_r18_gain_bytes": fp_005["r18_f1s1_gain_bytes"],
                "rand_shift_0p05_r18_file_gain_pct": rs_005["r18_f1s1_gain_pct_file_real"],
                "rand_shift_0p05_r18_gain_bytes": rs_005["r18_f1s1_gain_bytes"],
            },
            "H2_noise_4x_lt_1pct": {
                "verdict": "CONFIRMED" if h2_pass else "FALSIFIED",
                "periodic_4x_r18_file_gain_pct": p_4["r18_f1s1_gain_pct_file_real"],
                "periodic_4x_r18_payload_gain_pct": p_4["r18_f1s1_gain_pct_payload"],
                "fixed_phase_4x_r18_file_gain_pct": fp_4["r18_f1s1_gain_pct_file_real"],
                "rand_shift_4x_r18_file_gain_pct": rs_4["r18_f1s1_gain_pct_file_real"],
            },
            "H3_zero_noise_zstd3_overshadows_search": {
                "verdict": "CONFIRMED" if h3_p0_z3_beats_b_pay else "FALSIFIED",
                "periodic_0_r18_a_payload": p_0["r18_f1s1_a_payload_bytes"],
                "periodic_0_r18_b_payload": p_0["r18_f1s1_b_payload_bytes"],
                "periodic_0_r18_b_file": p_0["r18_f1s1_b_file_real_bytes"],
                "periodic_0_raw_zstd3_ct": p_0["raw_zstd3_ct_bytes"],
                "periodic_0_d1_zstd3_ct": p_0["d1_zstd3_ct_bytes"],
                "periodic_0_raw_zstd3_tc": p_0["raw_zstd3_tc_bytes"],
                "periodic_0_d1_zstd3_tc": p_0["d1_zstd3_tc_bytes"],
                "periodic_0_best_zstd3_ct": p_0["best_zstd3_ct_bytes"],
                "periodic_0_z3_ct_beats_b_payload": h3_p0_z3_beats_b_pay,
                "periodic_0_z3_ct_beats_b_file": h3_p0_z3_beats_b_file,
                "fixed_phase_0_best_zstd3_ct": fp_0["best_zstd3_ct_bytes"],
                "fixed_phase_0_r18_b_payload": fp_0["r18_f1s1_b_payload_bytes"],
                "fixed_phase_0_z3_ct_beats_b_payload": h3_fp0_z3_beats_b_pay,
            },
        },
        "summary_by_group_noise": summary_rows,
        "phase_vs_shift_local_cost": phase_vs_shift_rows,
    }

    (RESULTS_DIR / "r19_summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== SUMMARY TABLE (R18 F1_S1 File/Payload & Zstd3 & Lag-48 Hit) ===", flush=True)
    for r in summary_rows:
        print(
            f"{r['group']:18s} | n={str(r['noise_scale']):4s} | "
            f"Huff={r['huff_direct_gain_pct']:+6.2f}% | Rice={r['rice_direct_gain_pct']:+6.2f}% | "
            f"Dual={r['dual_gain_pct_s0']:+6.2f}% | R16={r['r16_gain_pct_payload']:+6.2f}% | "
            f"R18_pay={r['r18_f1s1_gain_pct_payload']:+6.2f}% (file={r['r18_f1s1_gain_pct_file_real']:+6.2f}%, {r['r18_f1s1_gain_bytes']:+6d}B) | "
            f"B_pay={r['r18_f1s1_b_payload_bytes']:6d} vs Z3={r['best_zstd3_ct_bytes']:6d} | "
            f"long={r['long_lag_seg_pct']:5.1f}% L48={r['lag48_seg_pct']:5.1f}%",
            flush=True,
        )

    print("\n=== HYPOTHESES VERDICT ===", flush=True)
    for hk, hv in summary_json["hypotheses_verdict"].items():
        print(f"  {hk}: {hv['verdict']} -> {hv}", flush=True)
    print(f"\n[DONE] Elapsed {summary_json['elapsed_sec']:.2f}s. Total bit-exact checks: {total_bitexact_checks} + {disk_readback_checks} disk = {total_bitexact_checks + disk_readback_checks} (0 failures).", flush=True)


if __name__ == "__main__":
    main()

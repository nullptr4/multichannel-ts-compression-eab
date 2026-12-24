"""
R03 Stage 2: Core Three-Arm HAR Synchronization Control (bitlen_huff + XOR, S=8, fbAdj).

Tests whether shared-path relative behavior (M4 vs M3j) in UCI HAR Dev WALKING
comes from cross-channel synchronization, cleanly separating synchronization from
within-channel cycle-boundary splicing effects.

Design:
  - Dataset: UCI HAR DEV SPLIT ONLY (21 subjects, WALKING, 91 deduplicated segments,
    6 raw IMU channels, float32, 505,728 values; zero test-set access asserted).
  - Cycle partitioning: Read-only reuse of R01 `run_destruction_control.py`
    (`estimate_dominant_period` & `detect_variable_cycle_boundaries`), keeping the exact
    same 91 segments and bit-exact frozen prefix [0:b_0] & suffix [b_M:T].
  - Cyclic Latin-square balanced permutation design (B=2 Latin blocks x 6 seeds = 12 seeds):
      * Arm 1 (`orig`):   identity permutation on all 6 channels.
      * Arm 2 (`common`): on seed s = 6*b + r, all 6 channels get the SAME non-identity
                          permutation pi_{b, r}.
      * Arm 3 (`indep`):  on seed s = 6*b + r, channel c gets pi_{b, (r + c) mod 6}.
    Guarantees every channel encounters the EXACT SAME multiset of permutations (and
    complete 1D waveforms) across seeds in `indep` and `common`, and across all 6 channels.
  - Codecs: Read-only reuse of R02 `task2_separation_and_bench.py`:
      * M1  = adj_bl_huff (boundary control, 0 selector bytes)
      * M3j = M3j_S8_fbAdj_bl_huff (indep lag selection + joint path coding + adj fallback, +1B selector)
      * M4  = M4_S8_fbAdj_bl_huff (shared lag path + identical adj fallback, +1B selector)
  - Verification:
      * 100% prefix/suffix invariance, bit-level sample conservation, permutation multiset
        identity, cryptographic 1D waveform multiset identity, exact per-channel adjacent-XOR
        bit-length marginal sum identity, R02 `orig` byte-for-byte parity across all 21 subjects,
        and 100% bit-exact decode assertion on every encoded block.
  - Inference:
      * Primary estimand: Delta_i = (M4 - M3j)_indep - (M4 - M3j)_common [bits/val],
        aggregated over the 12 seeds WITHIN each subject i first.
      * All CIs and tests use N=21 independent subjects ONLY (seeds are never treated as subjects).
"""

import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
import numpy as np
from scipy.stats import binomtest, t as student_t, wilcoxon

R03_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_DIR = os.path.dirname(R03_DIR)
DATA_DIR = os.path.join(REAL_DIR, "data")
SCRIPTS_R01_DIR = os.path.join(REAL_DIR, "scripts")
SCRIPTS_R02_DIR = os.path.join(REAL_DIR, "r02", "scripts")
R02_RESULTS_DIR = os.path.join(REAL_DIR, "r02", "results")
RESULTS_DIR = os.path.join(R03_DIR, "results")
LOGS_DIR = os.path.join(R03_DIR, "logs")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

sys.path.insert(0, SCRIPTS_R01_DIR)
sys.path.insert(0, SCRIPTS_R02_DIR)

from run_destruction_control import (
    detect_variable_cycle_boundaries,
    estimate_dominant_period,
)
from slc_codecs import (
    ENTROPY_BITLEN_HUFF,
    METHOD_ADJ,
    METHOD_SHARED_VAR,
    RES_XOR,
    verify_bit_exact,
)
from task2_separation_and_bench import (
    decode_block_r02,
    encode_with_fallback,
)

MASTER_RNG_SEED = 20261224
BOOT_RNG_SEED = 2026122403
N_LATIN_BLOCKS = 2
N_CHANNELS = 6
N_SEEDS = N_LATIN_BLOCKS * N_CHANNELS  # 12 seeds
N_BOOT = 20000

METHOD_SPECS = [
    ("M1", {"kind": "r01", "method_id": METHOD_ADJ}, "none"),
    ("M3j", {"kind": "indep_joint", "seg_len": 8, "lag_min": 20, "lag_max": 128, "dp_c": 6.0, "dp_j": 15.0, "allow_lag1": True}, "adj"),
    ("M4", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "lag_max": 128, "dp_c": 6.0, "dp_j": 15.0, "allow_lag1": True}, "adj"),
]


def sample_distinct_non_identity_perms(M: int, k: int, rng: np.random.Generator) -> list:
    """Sample k pairwise-distinct non-identity permutations of range(M) uniformly without replacement."""
    assert M >= 4 and k <= 6, f"Need M>=4 for k<=6 distinct non-identity perms; got M={M}, k={k}"
    ident = tuple(range(M))
    chosen = []
    chosen_set = set()
    while len(chosen) < k:
        p = tuple(int(v) for v in rng.permutation(M))
        if p != ident and p not in chosen_set:
            chosen.append(p)
            chosen_set.add(p)
    return chosen


def apply_channel_perms(x: np.ndarray, bounds: list, perms_per_ch: list) -> np.ndarray:
    """
    Permute complete cycles [bounds[m]:bounds[m+1]] independently per channel according to perms_per_ch[c],
    keeping prefix [0:bounds[0]] and suffix [bounds[-1]:T] bit-exact in place.
    """
    C, T = x.shape
    M = len(bounds) - 1
    assert len(perms_per_ch) == C
    out = np.empty_like(x)
    b0, bM = bounds[0], bounds[-1]
    for c in range(C):
        perm = perms_per_ch[c]
        assert len(perm) == M
        pos = 0
        if b0 > 0:
            out[c, :b0] = x[c, :b0]
            pos = b0
        for idx in perm:
            seg = x[c, bounds[idx]:bounds[idx + 1]]
            L = len(seg)
            out[c, pos:pos + L] = seg
            pos += L
        if bM < T:
            rem = T - bM
            out[c, pos:pos + rem] = x[c, bM:]
            pos += rem
        assert pos == T
    return out


def verify_permutation_conservation(orig: np.ndarray, perm_x: np.ndarray, bounds: list):
    """Strict bit-level checks: shape, dtype, prefix/suffix invariance, and exact uint32 multiset conservation."""
    assert perm_x.shape == orig.shape and perm_x.dtype == orig.dtype == np.float32
    u_orig = orig.view(np.uint32)
    u_perm = perm_x.view(np.uint32)
    b0, bM = bounds[0], bounds[-1]
    if b0 > 0:
        assert np.array_equal(u_orig[:, :b0], u_perm[:, :b0]), "Prefix not bit-identical!"
    if bM < orig.shape[1]:
        assert np.array_equal(u_orig[:, bM:], u_perm[:, bM:]), "Suffix not bit-identical!"
    for c in range(orig.shape[0]):
        assert np.array_equal(np.sort(u_orig[c]), np.sort(u_perm[c])), f"Sample conservation failed on ch {c}!"


def adj_xor_bitlen_sum_per_channel(x: np.ndarray) -> np.ndarray:
    """Exact sum of uint32 adjacent-XOR bit lengths for each channel (matches M1 residual structure)."""
    u = x.view(np.uint32)
    C, T = u.shape
    xor_u = np.empty_like(u)
    xor_u[:, 0] = u[:, 0]
    xor_u[:, 1:] = u[:, 1:] ^ u[:, :-1]
    bl = np.frexp(xor_u.astype(np.float64))[1].astype(np.int64)
    return bl.sum(axis=1)


def boundary_jump_sum_per_channel(x: np.ndarray, bounds: list, perms_per_ch: list) -> np.ndarray:
    """Exact sum of |x[c, pos] - x[c, pos-1]| at every cycle junction in the permuted array."""
    C, T = x.shape
    b0 = bounds[0]
    lens = [bounds[m + 1] - bounds[m] for m in range(len(bounds) - 1)]
    out = np.zeros(C, dtype=np.float64)
    for c in range(C):
        junctions = []
        pos = b0
        if pos > 0:
            junctions.append(pos)
        for idx in perms_per_ch[c]:
            pos += lens[idx]
            if pos < T:
                junctions.append(pos)
        for j in junctions:
            out[c] += abs(float(x[c, j]) - float(x[c, j - 1]))
    return out


def build_and_verify_schedule(walk_segs: list) -> tuple:
    """
    Generate cyclic Latin-square permutation schedule for all 91 segments and verify:
      1. Exact permutation multiset identity across channels and between `common` & `indep`
         within each 6-seed Latin block and across all 12 seeds.
      2. Cryptographic 1D waveform multiset identity per channel between `common` & `indep`.
      3. Bit-level sample conservation and prefix/suffix identity for every segment x seed x arm.
      4. Exact per-channel adjacent-XOR bitlen sum and boundary jump sum identity between `common` & `indep`.
    Returns (schedule_dict, verification_summary).
    """
    rng = np.random.default_rng(MASTER_RNG_SEED)
    schedule = {}

    conservation_checks = 0
    multiset_checks = 0
    waveform_hash_checks = 0
    max_adj_bl_diff = 0
    max_bjump_diff = 0.0

    fixed_point_rates = []
    preserved_adj_pair_rates = []
    indep_pairwise_coinc_rates = []

    for meta, x6, bounds in walk_segs:
        sid = meta["seg_id"]
        M = len(bounds) - 1
        blocks = []
        common_perms_all = []  # [seed][ch] -> tuple
        indep_perms_all = []   # [seed][ch] -> tuple

        for b_idx in range(N_LATIN_BLOCKS):
            pool = sample_distinct_non_identity_perms(M, N_CHANNELS, rng)
            blocks.append([list(p) for p in pool])
            for r in range(N_CHANNELS):
                p_common = [pool[r] for _ in range(N_CHANNELS)]
                p_indep = [pool[(r + c) % N_CHANNELS] for c in range(N_CHANNELS)]
                assert len(set(p_indep)) == N_CHANNELS, "Indep channels must be pairwise distinct!"
                common_perms_all.append(p_common)
                indep_perms_all.append(p_indep)

                # Descriptive stats
                fp = sum(1 for m in range(M) if pool[r][m] == m) / M
                adj_pres = sum(1 for m in range(M - 1) if pool[r][m + 1] == pool[r][m] + 1) / (M - 1)
                fixed_point_rates.append(fp)
                preserved_adj_pair_rates.append(adj_pres)

                # Pairwise cross-channel slot coincidence in indep
                coinc = 0
                n_pairs = 0
                for c1 in range(N_CHANNELS):
                    for c2 in range(c1 + 1, N_CHANNELS):
                        coinc += sum(1 for j in range(M) if p_indep[c1][j] == p_indep[c2][j])
                        n_pairs += M
                indep_pairwise_coinc_rates.append(coinc / n_pairs)

            # Verify exact multiset identity within this 6-seed Latin block
            sl = slice(b_idx * N_CHANNELS, (b_idx + 1) * N_CHANNELS)
            ref_ms = Counter(pool)
            for c in range(N_CHANNELS):
                ms_c_common = Counter(common_perms_all[s][c] for s in range(sl.start, sl.stop))
                ms_c_indep = Counter(indep_perms_all[s][c] for s in range(sl.start, sl.stop))
                assert ms_c_common == ref_ms, f"Common block multiset mismatch seg={sid} b={b_idx} ch={c}"
                assert ms_c_indep == ref_ms, f"Indep block multiset mismatch seg={sid} b={b_idx} ch={c}"
                multiset_checks += 2

        # Verify exact multiset identity across ALL 12 seeds across all channels
        ref_all = Counter(common_perms_all[s][0] for s in range(N_SEEDS))
        for c in range(N_CHANNELS):
            assert Counter(common_perms_all[s][c] for s in range(N_SEEDS)) == ref_all
            assert Counter(indep_perms_all[s][c] for s in range(N_SEEDS)) == ref_all
            multiset_checks += 2

        # Apply permutations & verify bit-level conservation + cryptographic 1D waveform multiset + marginals
        common_hashes = [[] for _ in range(N_CHANNELS)]
        indep_hashes = [[] for _ in range(N_CHANNELS)]
        common_bl_sum = np.zeros(N_CHANNELS, dtype=np.int64)
        indep_bl_sum = np.zeros(N_CHANNELS, dtype=np.int64)
        common_bj_sum = np.zeros(N_CHANNELS, dtype=np.float64)
        indep_bj_sum = np.zeros(N_CHANNELS, dtype=np.float64)

        for s in range(N_SEEDS):
            xc = apply_channel_perms(x6, bounds, common_perms_all[s])
            xi = apply_channel_perms(x6, bounds, indep_perms_all[s])
            verify_permutation_conservation(x6, xc, bounds)
            verify_permutation_conservation(x6, xi, bounds)
            conservation_checks += 2

            common_bl_sum += adj_xor_bitlen_sum_per_channel(xc)
            indep_bl_sum += adj_xor_bitlen_sum_per_channel(xi)
            common_bj_sum += boundary_jump_sum_per_channel(xc, bounds, common_perms_all[s])
            indep_bj_sum += boundary_jump_sum_per_channel(xi, bounds, indep_perms_all[s])

            for c in range(N_CHANNELS):
                common_hashes[c].append(hashlib.sha256(xc[c].tobytes()).hexdigest())
                indep_hashes[c].append(hashlib.sha256(xi[c].tobytes()).hexdigest())

        for c in range(N_CHANNELS):
            assert Counter(common_hashes[c]) == Counter(indep_hashes[c]), f"1D waveform multiset mismatch seg={sid} ch={c}"
            waveform_hash_checks += 1

        bl_diff = int(np.max(np.abs(common_bl_sum - indep_bl_sum)))
        bj_diff = float(np.max(np.abs(common_bj_sum - indep_bj_sum)))
        assert bl_diff == 0, f"Per-channel adj-XOR bitlen marginal mismatch seg={sid}: {bl_diff}"
        assert bj_diff < 1e-12, f"Per-channel boundary jump marginal mismatch seg={sid}: {bj_diff}"
        max_adj_bl_diff = max(max_adj_bl_diff, bl_diff)
        max_bjump_diff = max(max_bjump_diff, bj_diff)

        schedule[str(sid)] = {
            "seg_id": sid,
            "subject": meta["subject"],
            "T": int(x6.shape[1]),
            "M_cycles": M,
            "bounds": [int(v) for v in bounds],
            "latin_blocks": blocks,  # [2][6][M]
        }

    verif = {
        "n_segments": len(walk_segs),
        "n_latin_blocks": N_LATIN_BLOCKS,
        "n_channels": N_CHANNELS,
        "n_seeds": N_SEEDS,
        "master_rng_seed": MASTER_RNG_SEED,
        "conservation_checks_passed": conservation_checks,
        "permutation_multiset_checks_passed": multiset_checks,
        "waveform_sha256_multiset_checks_passed": waveform_hash_checks,
        "max_per_channel_adj_xor_bitlen_sum_diff_indep_vs_common": max_adj_bl_diff,
        "max_per_channel_boundary_jump_sum_diff_indep_vs_common": max_bjump_diff,
        "mean_fixed_point_rate_in_perms": round(float(np.mean(fixed_point_rates)), 4),
        "mean_preserved_adjacent_cycle_pair_rate": round(float(np.mean(preserved_adj_pair_rates)), 4),
        "mean_indep_pairwise_cross_channel_cycle_coincidence": round(float(np.mean(indep_pairwise_coinc_rates)), 4),
        "common_pairwise_cross_channel_cycle_coincidence": 1.0,
    }
    return schedule, verif


def get_arm_perms(sched_entry: dict, arm: str, seed_idx: int) -> list:
    M = sched_entry["M_cycles"]
    if arm == "orig":
        ident = tuple(range(M))
        return [ident for _ in range(N_CHANNELS)]
    b_idx = seed_idx // N_CHANNELS
    r = seed_idx % N_CHANNELS
    pool = sched_entry["latin_blocks"][b_idx]
    if arm == "common":
        p = tuple(pool[r])
        return [p for _ in range(N_CHANNELS)]
    elif arm == "indep":
        return [tuple(pool[(r + c) % N_CHANNELS]) for c in range(N_CHANNELS)]
    else:
        raise ValueError(f"Unknown arm: {arm}")


def subject_cluster_stats(vals: np.ndarray, weights: np.ndarray, boot_indices: np.ndarray) -> dict:
    """
    Compute rigorous subject-level statistics across N=21 independent subjects.
    `vals`: shape (N,) per-subject contrast in bits/val.
    `weights`: shape (N,) per-subject sample counts (for value-weighted pooled estimand).
    `boot_indices`: shape (N_BOOT, N) pre-sampled subject indices with replacement.
    """
    N = len(vals)
    assert N == 21
    mean_u = float(np.mean(vals))
    sd_u = float(np.std(vals, ddof=1))
    se_u = sd_u / np.sqrt(N)
    t_crit = float(student_t.ppf(0.975, df=N - 1))
    t_ci = [mean_u - t_crit * se_u, mean_u + t_crit * se_u]

    # Unweighted subject bootstrap
    boot_u = vals[boot_indices].mean(axis=1)
    boot_u_ci = [float(np.quantile(boot_u, 0.025)), float(np.quantile(boot_u, 0.975))]

    # Value-weighted (corpus-level) subject-cluster bootstrap
    w = weights.astype(np.float64)
    pool_est = float(np.sum(w * vals) / np.sum(w))
    bw = w[boot_indices]
    bv = vals[boot_indices]
    boot_w = np.sum(bw * bv, axis=1) / np.sum(bw, axis=1)
    boot_w_ci = [float(np.quantile(boot_w, 0.025)), float(np.quantile(boot_w, 0.975))]

    n_pos = int(np.sum(vals > 0))
    n_zero = int(np.sum(vals == 0))
    n_neg = int(np.sum(vals < 0))
    if np.all(vals == 0):
        wilc_p = 1.0
        sign_p = 1.0
    else:
        wilc_p = float(wilcoxon(vals, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)
        sign_p = float(binomtest(n_pos, n_pos + n_neg, p=0.5, alternative="two-sided").pvalue) if (n_pos + n_neg) > 0 else 1.0

    return {
        "n_subjects": N,
        "unweighted_mean": round(mean_u, 6),
        "unweighted_sd": round(sd_u, 6),
        "unweighted_se": round(se_u, 6),
        "t_95ci": [round(t_ci[0], 6), round(t_ci[1], 6)],
        "boot_unweighted_95ci": [round(boot_u_ci[0], 6), round(boot_u_ci[1], 6)],
        "weighted_pooled": round(pool_est, 6),
        "boot_weighted_95ci": [round(boot_w_ci[0], 6), round(boot_w_ci[1], 6)],
        "median": round(float(np.median(vals)), 6),
        "q25": round(float(np.percentile(vals, 25)), 6),
        "q75": round(float(np.percentile(vals, 75)), 6),
        "min": round(float(np.min(vals)), 6),
        "max": round(float(np.max(vals)), 6),
        "n_pos": n_pos,
        "n_zero": n_zero,
        "n_neg": n_neg,
        "wilcoxon_exact_p": float(f"{wilc_p:.6g}"),
        "sign_test_exact_p": float(f"{sign_p:.6g}"),
    }


def evaluate_backend(walk_segs: list, schedule: dict, entropy_id: int, res_mode: int, methods_cfg: list, log_fn, parity_csv_path: str = None) -> dict:
    """
    Evaluate all 3 arms (`orig`, `common` x 12 seeds, `indep` x 12 seeds) on all 91 WALKING segments
    with 100% bit-exact decode verification on every block.
    """
    t0 = time.time()
    subjects = sorted(set(m["subject"] for m, _, _ in walk_segs))
    assert len(subjects) == 21
    subj_vals = {sid: sum(int(x.size) for m, x, _ in walk_segs if m["subject"] == sid) for sid in subjects}
    subj_blocks = {sid: sum(1 for m, _, _ in walk_segs if m["subject"] == sid) for sid in subjects}
    total_vals = sum(subj_vals.values())

    # Storage: records[arm][seed_idx][subj][mname] = {total_bytes, header_bytes, selector_bytes, side_bytes, residual_bytes, fallback_blocks}
    def empty_acc():
        return {
            "total_bytes": 0,
            "header_bytes": 0,
            "selector_bytes": 0,
            "side_bytes": 0,
            "residual_bytes": 0,
            "fallback_blocks": 0,
            "joint_modes": Counter(),
        }

    records = {
        "orig": {0: {sid: {mn: empty_acc() for mn, _, _ in methods_cfg} for sid in subjects}},
        "common": {s: {sid: {mn: empty_acc() for mn, _, _ in methods_cfg} for sid in subjects} for s in range(N_SEEDS)},
        "indep": {s: {sid: {mn: empty_acc() for mn, _, _ in methods_cfg} for sid in subjects} for s in range(N_SEEDS)},
    }

    decode_checks = 0
    # Warmup JIT once
    _x0 = walk_segs[0][1]
    for mn, mspec, fb_mode in methods_cfg:
        _b, _ = encode_with_fallback(_x0, mspec, entropy_id, res_mode, fallback_mode=fb_mode)
        assert verify_bit_exact(_x0, decode_block_r02(_b))

    # 1. Arm `orig` (1 pass)
    for meta, x6, bounds in walk_segs:
        subj = meta["subject"]
        for mn, mspec, fb_mode in methods_cfg:
            blob, bd = encode_with_fallback(x6, mspec, entropy_id, res_mode, fallback_mode=fb_mode)
            rec = decode_block_r02(blob)
            assert verify_bit_exact(x6, rec), f"Bit-exact failed: orig seg={meta['seg_id']} {mn}"
            decode_checks += 1
            acc = records["orig"][0][subj][mn]
            acc["total_bytes"] += bd["total_bytes"]
            acc["header_bytes"] += bd["header_bytes"]
            acc["selector_bytes"] += bd["selector_bytes"]
            acc["side_bytes"] += bd["side_bytes"]
            acc["residual_bytes"] += bd["residual_bytes"]
            acc["fallback_blocks"] += 1 if bd["fell_back"] > 0 else 0
            if mspec["kind"] == "indep_joint" and bd["fell_back"] == 0:
                jmode = int(blob[21]) if fb_mode != "none" else int(blob[20])
                acc["joint_modes"][jmode] += 1

    # Optional R02 byte-for-byte parity check on `orig` arm across all 21 subjects
    parity_checks_passed = 0
    if parity_csv_path is not None:
        r02_rows = {
            int(r["subject"]): r
            for r in csv.DictReader(open(parity_csv_path, encoding="utf-8"))
            if r["scope"] == "WALKING"
        }
        col_map = {
            "M1": "adj_bl_huff_bytes",
            "M3j": "M3j_S8_fbAdj_bl_huff_bytes",
            "M4": "M4_S8_fbAdj_bl_huff_bytes",
        }
        for subj in subjects:
            for mn, col in col_map.items():
                if mn in records["orig"][0][subj]:
                    got = records["orig"][0][subj][mn]["total_bytes"]
                    exp = int(r02_rows[subj][col])
                    assert got == exp, f"R02 parity mismatch subj={subj} {mn}: got {got}, expected {exp}"
                    parity_checks_passed += 1
        log_fn(f"  [Parity] R02 orig byte-for-byte parity PASSED ({parity_checks_passed}/{parity_checks_passed} subject-method pairs).")

    # 2. Arms `common` and `indep` across all 12 seeds
    for arm in ("common", "indep"):
        t_arm = time.time()
        for s in range(N_SEEDS):
            for meta, x6, bounds in walk_segs:
                subj = meta["subject"]
                sched_entry = schedule[str(meta["seg_id"])]
                perms = get_arm_perms(sched_entry, arm, s)
                xp = apply_channel_perms(x6, bounds, perms)
                verify_permutation_conservation(x6, xp, bounds)
                for mn, mspec, fb_mode in methods_cfg:
                    blob, bd = encode_with_fallback(xp, mspec, entropy_id, res_mode, fallback_mode=fb_mode)
                    rec = decode_block_r02(blob)
                    assert verify_bit_exact(xp, rec), f"Bit-exact failed: {arm} s={s} seg={meta['seg_id']} {mn}"
                    decode_checks += 1
                    acc = records[arm][s][subj][mn]
                    acc["total_bytes"] += bd["total_bytes"]
                    acc["header_bytes"] += bd["header_bytes"]
                    acc["selector_bytes"] += bd["selector_bytes"]
                    acc["side_bytes"] += bd["side_bytes"]
                    acc["residual_bytes"] += bd["residual_bytes"]
                    acc["fallback_blocks"] += 1 if bd["fell_back"] > 0 else 0
                    if mspec["kind"] == "indep_joint" and bd["fell_back"] == 0:
                        jmode = int(blob[21]) if fb_mode != "none" else int(blob[20])
                        acc["joint_modes"][jmode] += 1
        log_fn(f"  [Arm {arm:6s}] 12 seeds x 91 segs x {len(methods_cfg)} methods completed in {time.time() - t_arm:.2f}s.")

    # 3. Aggregate per-subject (averaging over 12 seeds within each subject FIRST!) and per-seed
    boot_rng = np.random.default_rng(BOOT_RNG_SEED)
    boot_indices = boot_rng.integers(0, len(subjects), size=(N_BOOT, len(subjects)))
    w_arr = np.array([subj_vals[sid] for sid in subjects], dtype=np.float64)

    def get_bpv(arm, s, sid, mn):
        return 8.0 * records[arm][s][sid][mn]["total_bytes"] / subj_vals[sid]

    per_subject_summary = []
    # Arrays across 21 subjects for contrasts
    arr = {k: [] for k in [
        "M1_orig", "M1_common", "M1_indep",
        "M3j_orig", "M3j_common", "M3j_indep",
        "M4_orig", "M4_common", "M4_indep",
        "gap_orig", "gap_common", "gap_indep",
        "delta_gap_indep_minus_common",
        "delta_gap_common_minus_orig",
        "delta_gap_indep_minus_orig",
        "delta_M1_common_minus_orig",
        "delta_M1_indep_minus_common",
        "delta_M1_indep_minus_orig",
        "delta_M3j_common_minus_orig",
        "delta_M3j_indep_minus_common",
        "delta_M4_common_minus_orig",
        "delta_M4_indep_minus_common",
    ]}

    for sid in subjects:
        n_v = subj_vals[sid]
        n_b = subj_blocks[sid]
        row = {"subject": sid, "n_blocks": n_b, "n_vals": n_v, "raw_bytes": n_v * 4}

        for arm in ("orig", "common", "indep"):
            seeds_iter = [0] if arm == "orig" else list(range(N_SEEDS))
            for mn, _, _ in methods_cfg:
                tbytes = [records[arm][s][sid][mn]["total_bytes"] for s in seeds_iter]
                hbytes = [records[arm][s][sid][mn]["header_bytes"] for s in seeds_iter]
                selbytes = [records[arm][s][sid][mn]["selector_bytes"] for s in seeds_iter]
                sbytes = [records[arm][s][sid][mn]["side_bytes"] for s in seeds_iter]
                rbytes = [records[arm][s][sid][mn]["residual_bytes"] for s in seeds_iter]
                fb = [records[arm][s][sid][mn]["fallback_blocks"] for s in seeds_iter]
                bpvs = [8.0 * b / n_v for b in tbytes]
                row[f"{mn}_{arm}_bytes_mean"] = round(float(np.mean(tbytes)), 3)
                row[f"{mn}_{arm}_bytes_sd_seeds"] = round(float(np.std(tbytes, ddof=1)), 3) if len(tbytes) > 1 else 0.0
                row[f"{mn}_{arm}_bpv"] = round(float(np.mean(bpvs)), 6)
                row[f"{mn}_{arm}_bpv_sd_seeds"] = round(float(np.std(bpvs, ddof=1)), 6) if len(bpvs) > 1 else 0.0
                row[f"{mn}_{arm}_header_bytes_mean"] = round(float(np.mean(hbytes)), 3)
                row[f"{mn}_{arm}_selector_bytes_mean"] = round(float(np.mean(selbytes)), 3)
                row[f"{mn}_{arm}_side_bytes_mean"] = round(float(np.mean(sbytes)), 3)
                row[f"{mn}_{arm}_residual_bytes_mean"] = round(float(np.mean(rbytes)), 3)
                row[f"{mn}_{arm}_fb_rate"] = round(float(np.mean(fb) / n_b), 4)

        g_orig = row["M4_orig_bpv"] - row["M3j_orig_bpv"]
        g_comm = row["M4_common_bpv"] - row["M3j_common_bpv"]
        g_ind = row["M4_indep_bpv"] - row["M3j_indep_bpv"]
        # Exact seed-level gap SD within subject (diagnostic of MC stability)
        g_comm_seeds = [get_bpv("common", s, sid, "M4") - get_bpv("common", s, sid, "M3j") for s in range(N_SEEDS)]
        g_ind_seeds = [get_bpv("indep", s, sid, "M4") - get_bpv("indep", s, sid, "M3j") for s in range(N_SEEDS)]
        d_ic_seeds = [g_ind_seeds[s] - g_comm_seeds[s] for s in range(N_SEEDS)]

        row["gap_M4_minus_M3j_orig_bpv"] = round(g_orig, 6)
        row["gap_M4_minus_M3j_common_bpv"] = round(g_comm, 6)
        row["gap_M4_minus_M3j_indep_bpv"] = round(g_ind, 6)
        row["delta_gap_indep_minus_common_bpv"] = round(g_ind - g_comm, 6)
        row["delta_gap_indep_minus_common_sd_seeds"] = round(float(np.std(d_ic_seeds, ddof=1)), 6)
        row["delta_gap_common_minus_orig_bpv"] = round(g_comm - g_orig, 6)
        row["delta_gap_indep_minus_orig_bpv"] = round(g_ind - g_orig, 6)
        row["delta_M1_common_minus_orig_bpv"] = round(row["M1_common_bpv"] - row["M1_orig_bpv"], 6)
        row["delta_M1_indep_minus_common_bpv"] = round(row["M1_indep_bpv"] - row["M1_common_bpv"], 6)
        row["delta_M3j_indep_minus_common_bpv"] = round(row["M3j_indep_bpv"] - row["M3j_common_bpv"], 6)
        row["delta_M4_indep_minus_common_bpv"] = round(row["M4_indep_bpv"] - row["M4_common_bpv"], 6)
        per_subject_summary.append(row)

        arr["M1_orig"].append(row["M1_orig_bpv"])
        arr["M1_common"].append(row["M1_common_bpv"])
        arr["M1_indep"].append(row["M1_indep_bpv"])
        arr["M3j_orig"].append(row["M3j_orig_bpv"])
        arr["M3j_common"].append(row["M3j_common_bpv"])
        arr["M3j_indep"].append(row["M3j_indep_bpv"])
        arr["M4_orig"].append(row["M4_orig_bpv"])
        arr["M4_common"].append(row["M4_common_bpv"])
        arr["M4_indep"].append(row["M4_indep_bpv"])
        arr["gap_orig"].append(g_orig)
        arr["gap_common"].append(g_comm)
        arr["gap_indep"].append(g_ind)
        arr["delta_gap_indep_minus_common"].append(g_ind - g_comm)
        arr["delta_gap_common_minus_orig"].append(g_comm - g_orig)
        arr["delta_gap_indep_minus_orig"].append(g_ind - g_orig)
        arr["delta_M1_common_minus_orig"].append(row["M1_common_bpv"] - row["M1_orig_bpv"])
        arr["delta_M1_indep_minus_common"].append(row["M1_indep_bpv"] - row["M1_common_bpv"])
        arr["delta_M1_indep_minus_orig"].append(row["M1_indep_bpv"] - row["M1_orig_bpv"])
        arr["delta_M3j_common_minus_orig"].append(row["M3j_common_bpv"] - row["M3j_orig_bpv"])
        arr["delta_M3j_indep_minus_common"].append(row["M3j_indep_bpv"] - row["M3j_common_bpv"])
        arr["delta_M4_common_minus_orig"].append(row["M4_common_bpv"] - row["M4_orig_bpv"])
        arr["delta_M4_indep_minus_common"].append(row["M4_indep_bpv"] - row["M4_common_bpv"])

    stats_summary = {k: subject_cluster_stats(np.array(v, dtype=np.float64), w_arr, boot_indices) for k, v in arr.items()}

    # 4. Corpus-level arm totals (averaged across 12 seeds for common/indep)
    corpus_arm_summary = {}
    for arm in ("orig", "common", "indep"):
        seeds_iter = [0] if arm == "orig" else list(range(N_SEEDS))
        corpus_arm_summary[arm] = {}
        for mn, _, _ in methods_cfg:
            tot_b = [sum(records[arm][s][sid][mn]["total_bytes"] for sid in subjects) for s in seeds_iter]
            hdr_b = [sum(records[arm][s][sid][mn]["header_bytes"] for sid in subjects) for s in seeds_iter]
            sel_b = [sum(records[arm][s][sid][mn]["selector_bytes"] for sid in subjects) for s in seeds_iter]
            sid_b = [sum(records[arm][s][sid][mn]["side_bytes"] for sid in subjects) for s in seeds_iter]
            res_b = [sum(records[arm][s][sid][mn]["residual_bytes"] for sid in subjects) for s in seeds_iter]
            fb_c = [sum(records[arm][s][sid][mn]["fallback_blocks"] for sid in subjects) for s in seeds_iter]
            jm_tot = Counter()
            for s in seeds_iter:
                for sid in subjects:
                    jm_tot.update(records[arm][s][sid][mn]["joint_modes"])
            corpus_arm_summary[arm][mn] = {
                "total_bytes_mean": round(float(np.mean(tot_b)), 2),
                "total_bytes_sd_across_seeds": round(float(np.std(tot_b, ddof=1)), 2) if len(tot_b) > 1 else 0.0,
                "bpv_mean": round(8.0 * float(np.mean(tot_b)) / total_vals, 6),
                "bpv_sd_across_seeds": round(8.0 * float(np.std(tot_b, ddof=1)) / total_vals, 6) if len(tot_b) > 1 else 0.0,
                "header_bytes_mean": round(float(np.mean(hdr_b)), 2),
                "selector_bytes_mean": round(float(np.mean(sel_b)), 2),
                "side_bytes_mean": round(float(np.mean(sid_b)), 2),
                "residual_bytes_mean": round(float(np.mean(res_b)), 2),
                "overhead_bytes_mean": round(float(np.mean(hdr_b) + np.mean(sel_b) + np.mean(sid_b)), 2),
                "fallback_blocks_mean": round(float(np.mean(fb_c)), 2),
                "fallback_rate_pct": round(100.0 * float(np.mean(fb_c)) / len(walk_segs), 2),
                "joint_path_modes_non_fb": {str(k): int(v) for k, v in sorted(jm_tot.items())},
            }

    # 5. Per-seed summary table (12 seeds, corpus totals; explicitly NOT independent subjects!)
    per_seed_rows = []
    for s in range(N_SEEDS):
        srow = {"seed_idx": s, "latin_block": s // N_CHANNELS, "block_slot": s % N_CHANNELS}
        for arm in ("common", "indep"):
            for mn, _, _ in methods_cfg:
                tb = sum(records[arm][s][sid][mn]["total_bytes"] for sid in subjects)
                sb = sum(records[arm][s][sid][mn]["side_bytes"] for sid in subjects)
                selb = sum(records[arm][s][sid][mn]["selector_bytes"] for sid in subjects)
                hb = sum(records[arm][s][sid][mn]["header_bytes"] for sid in subjects)
                rb = sum(records[arm][s][sid][mn]["residual_bytes"] for sid in subjects)
                fb = sum(records[arm][s][sid][mn]["fallback_blocks"] for sid in subjects)
                srow[f"{mn}_{arm}_bytes"] = int(tb)
                srow[f"{mn}_{arm}_bpv"] = round(8.0 * tb / total_vals, 6)
                srow[f"{mn}_{arm}_side_bytes"] = int(sb)
                srow[f"{mn}_{arm}_overhead_bytes"] = int(hb + selb + sb)
                srow[f"{mn}_{arm}_residual_bytes"] = int(rb)
                srow[f"{mn}_{arm}_fb_blocks"] = int(fb)
            srow[f"gap_M4_minus_M3j_{arm}_bpv"] = round(srow[f"M4_{arm}_bpv"] - srow[f"M3j_{arm}_bpv"], 6)
        srow["delta_gap_indep_minus_common_bpv"] = round(
            srow["gap_M4_minus_M3j_indep_bpv"] - srow["gap_M4_minus_M3j_common_bpv"], 6
        )
        srow["delta_M1_indep_minus_common_bpv"] = round(srow["M1_indep_bpv"] - srow["M1_common_bpv"], 6)
        per_seed_rows.append(srow)

    # 6. Per-subject x per-seed detailed table (21 x 12 = 252 rows)
    per_subj_seed_rows = []
    for sid in subjects:
        n_v = subj_vals[sid]
        for s in range(N_SEEDS):
            r = {"subject": sid, "seed_idx": s, "latin_block": s // N_CHANNELS, "n_vals": n_v}
            for arm in ("common", "indep"):
                for mn, _, _ in methods_cfg:
                    acc = records[arm][s][sid][mn]
                    r[f"{mn}_{arm}_bytes"] = int(acc["total_bytes"])
                    r[f"{mn}_{arm}_bpv"] = round(8.0 * acc["total_bytes"] / n_v, 6)
                    r[f"{mn}_{arm}_side_bytes"] = int(acc["side_bytes"])
                    r[f"{mn}_{arm}_fb_blocks"] = int(acc["fallback_blocks"])
            r["gap_common_bpv"] = round(r["M4_common_bpv"] - r["M3j_common_bpv"], 6)
            r["gap_indep_bpv"] = round(r["M4_indep_bpv"] - r["M3j_indep_bpv"], 6)
            r["delta_gap_ic_bpv"] = round(r["gap_indep_bpv"] - r["gap_common_bpv"], 6)
            r["delta_M1_ic_bpv"] = round(r["M1_indep_bpv"] - r["M1_common_bpv"], 6)
            per_subj_seed_rows.append(r)

    return {
        "total_vals": total_vals,
        "total_raw_bytes": total_vals * 4,
        "n_segments": len(walk_segs),
        "n_subjects": len(subjects),
        "n_seeds": N_SEEDS,
        "decode_checks_passed": decode_checks,
        "r02_orig_parity_checks_passed": parity_checks_passed,
        "elapsed_sec": round(time.time() - t0, 2),
        "corpus_arm_summary": corpus_arm_summary,
        "subject_level_stats": stats_summary,
        "per_subject": per_subject_summary,
        "per_seed": per_seed_rows,
        "per_subject_per_seed": per_subj_seed_rows,
    }


def main():
    t0 = time.time()
    log_lines = []

    def log(msg: str):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=== R03 Stage 2: Core Three-Arm HAR Synchronization Control (bitlen_huff + XOR, S=8, fbAdj) ===")
    manifest = json.load(open(os.path.join(DATA_DIR, "data_manifest.json"), encoding="utf-8"))
    npz = np.load(os.path.join(DATA_DIR, "uci_har_dedup_segments.npz"))

    dev_meta = manifest["dev_segments_meta"]
    walk_meta = [s for s in dev_meta if s["activity_name"] == "WALKING"]
    dev_subjects = sorted(set(s["subject"] for s in walk_meta))
    assert len(dev_subjects) == 21 and len(walk_meta) == 91

    walk_segs = []
    for s in walk_meta:
        key = f"dev_seg_{s['seg_id']:04d}_f32"
        assert key.startswith("dev_seg_"), "Non-dev access blocked!"
        x6 = np.ascontiguousarray(npz[key][:6], dtype=np.float32)
        p0 = estimate_dominant_period(x6)
        bounds = detect_variable_cycle_boundaries(x6, p0)
        walk_segs.append((s, x6, bounds))

    log(f"[DEV ONLY] Loaded {len(walk_segs)} WALKING segments across {len(dev_subjects)} subjects ({sum(x.size for _, x, _ in walk_segs):,} values, {sum(x.nbytes for _, x, _ in walk_segs):,} raw bytes).")

    # Build & exhaustively verify cyclic Latin-square permutation schedule
    schedule, verif = build_and_verify_schedule(walk_segs)
    sched_path = os.path.join(RESULTS_DIR, "permutation_schedule.json")
    with open(sched_path, "w", encoding="utf-8") as f:
        json.dump({"verification": verif, "segments": schedule}, f, indent=2)

    log(
        f"[Schedule Verified] conservation={verif['conservation_checks_passed']} PASS, "
        f"perm_multiset={verif['permutation_multiset_checks_passed']} PASS, "
        f"waveform_sha256_multiset={verif['waveform_sha256_multiset_checks_passed']} PASS, "
        f"max_adj_bl_diff={verif['max_per_channel_adj_xor_bitlen_sum_diff_indep_vs_common']}, "
        f"max_bjump_diff={verif['max_per_channel_boundary_jump_sum_diff_indep_vs_common']:.3e}"
    )
    log(
        f"  Perm diagnostics: fixed_point_rate={verif['mean_fixed_point_rate_in_perms']:.4f}, "
        f"preserved_adj_pair={verif['mean_preserved_adjacent_cycle_pair_rate']:.4f}, "
        f"indep_cross_ch_coinc={verif['mean_indep_pairwise_cross_channel_cycle_coincidence']:.4f} (common=1.0000)"
    )

    # Run core three-arm evaluation on primary backend (bitlen_huff + XOR)
    parity_csv = os.path.join(R02_RESULTS_DIR, "task2_per_subject_dev.csv")
    res = evaluate_backend(
        walk_segs,
        schedule,
        entropy_id=ENTROPY_BITLEN_HUFF,
        res_mode=RES_XOR,
        methods_cfg=METHOD_SPECS,
        log_fn=log,
        parity_csv_path=parity_csv,
    )

    log(f"\n=== Core Results: bitlen_huff + XOR (S=8, fbAdj, decode_checks={res['decode_checks_passed']} PASS) ===")
    for arm in ("orig", "common", "indep"):
        ca = res["corpus_arm_summary"][arm]
        g = ca["M4"]["bpv_mean"] - ca["M3j"]["bpv_mean"]
        log(
            f"  Arm {arm:6s} | M1={ca['M1']['bpv_mean']:.5f} ({ca['M1']['total_bytes_mean']:.1f} B) | "
            f"M3j={ca['M3j']['bpv_mean']:.5f} ({ca['M3j']['total_bytes_mean']:.1f} B, side={ca['M3j']['side_bytes_mean']:.1f} B, fb={ca['M3j']['fallback_rate_pct']:.1f}%) | "
            f"M4={ca['M4']['bpv_mean']:.5f} ({ca['M4']['total_bytes_mean']:.1f} B, side={ca['M4']['side_bytes_mean']:.1f} B, fb={ca['M4']['fallback_rate_pct']:.1f}%) | "
            f"(M4-M3j)={g:+.5f} b/val"
        )

    st = res["subject_level_stats"]
    log("\n=== Subject-Level Contrasts (N=21 independent subjects; seeds aggregated within subject FIRST) ===")
    for k in [
        "gap_orig",
        "gap_common",
        "gap_indep",
        "delta_gap_indep_minus_common",
        "delta_gap_common_minus_orig",
        "delta_gap_indep_minus_orig",
        "delta_M1_common_minus_orig",
        "delta_M1_indep_minus_common",
        "delta_M3j_common_minus_orig",
        "delta_M3j_indep_minus_common",
        "delta_M4_common_minus_orig",
        "delta_M4_indep_minus_common",
    ]:
        s = st[k]
        log(
            f"  {k:32s} | mean={s['unweighted_mean']:+.5f} (t95={s['t_95ci']}, boot95={s['boot_unweighted_95ci']}) | "
            f"pool={s['weighted_pooled']:+.5f} (boot95={s['boot_weighted_95ci']}) | "
            f"med={s['median']:+.5f} | +/0/-={s['n_pos']}/{s['n_zero']}/{s['n_neg']} | wilc_p={s['wilcoxon_exact_p']}"
        )

    # Save JSON + CSVs + Log
    out_json = os.path.join(RESULTS_DIR, "stage2_core_huff_xor_results.json")
    save_payload = {
        "backend": "bitlen_huff_xor",
        "methods": [m[0] for m in METHOD_SPECS],
        "schedule_verification": verif,
        **{k: v for k, v in res.items() if k != "per_subject_per_seed"},
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(save_payload, f, indent=2)

    def write_csv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(os.path.join(RESULTS_DIR, "stage2_core_per_subject.csv"), res["per_subject"])
    write_csv(os.path.join(RESULTS_DIR, "stage2_core_per_seed.csv"), res["per_seed"])
    write_csv(os.path.join(RESULTS_DIR, "stage2_core_per_subject_per_seed.csv"), res["per_subject_per_seed"])

    out_log = os.path.join(LOGS_DIR, "stage2_core_huff_xor.log")
    with open(out_log, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    log(f"\n[Stage 2] Completed in {time.time() - t0:.2f}s. Saved results to {RESULTS_DIR}.")


if __name__ == "__main__":
    main()

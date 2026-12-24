"""
R02 Task 2: Separating Shared-Clock Gain from Encoder Preference, Path Coding, and Fallback
on UCI HAR DEV SPLIT ONLY (21 subjects, 600 deduplicated segments, ZERO test-set access).

Reuses primitives from `real/scripts/slc_codecs.py` without modifying any R01 file.

Covers all R02 Task 2 requirements:
  1. Per-subject (all 21 dev subjects) full-billed total bytes & bits/val for:
     M0_raw, M1_adj, M2a_fix_strict, M3_indep (R01 path coding),
     M3_indep_joint (cross-channel joint lag-path compression), and M4_shared,
     across both `bitlen_huff` and `bytesplit_zstd` (and `bytesplit_zlib` / `OrdDelta` summary),
     plus direct comparison against `M0_raw + bytesplit_zstd`.
  2. Identical per-block fallback (`{method, M1_adj}` and `{method, M1_adj, M0_raw}`)
     applied equally to all main comparators, with explicit billed 1-byte selector overhead
     inside every standalone decodable blob (and stream-level 1-bit reference logged).
  3. Explicit correction of R01 `dev_probe.py`'s 6-bit path approximation (must be 7 bits
     for 128 candidate lags) and replacement with actual full-billed bitstreams.
  4. Repeated local CPU encode & decode+readback timing (5 timed passes after JIT warmup,
     including full lag cost search, Viterbi DP, fallback evaluation, and full decode+readback),
     compared directly against `M0_raw + bytesplit_zstd` (plus single-channel readback test).
  5. 100% bit-exact assertions on EVERY block of EVERY method (0 failures tolerated).
"""

import csv
import json
import os
import struct
import sys
import time
from compression import zstd as std_zstd
import numpy as np
from scipy.stats import wilcoxon

R02_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_DIR = os.path.dirname(R02_DIR)
DATA_DIR = os.path.join(REAL_DIR, "data")
SCRIPTS_R01_DIR = os.path.join(REAL_DIR, "scripts")
RESULTS_DIR = os.path.join(R02_DIR, "results")
LOGS_DIR = os.path.join(R02_DIR, "logs")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

sys.path.insert(0, SCRIPTS_R01_DIR)
from slc_codecs import (
    DTYPE_F32,
    ENTROPY_BITLEN_HUFF,
    ENTROPY_BYTESPLIT_ZLIB,
    ENTROPY_BYTESPLIT_ZSTD,
    ENTROPY_NAMES,
    MAGIC,
    METHOD_ADJ,
    METHOD_FIXED_ANY,
    METHOD_FIXED_STRICT,
    METHOD_INDEP_VAR,
    METHOD_RAW,
    METHOD_SHARED_VAR,
    RES_ORD_DELTA,
    RES_XOR,
    _apply_predictor_u32,
    _invert_predictor_u32,
    _segment_costs_u32,
    _viterbi_lag_path,
    decode_block,
    decode_lag_paths,
    decode_residuals,
    encode_block,
    encode_lag_paths,
    encode_residuals,
    float_to_ord_u,
    huff_decode_u8,
    huff_encode_u8,
    ord_u_to_float,
    verify_bit_exact,
)

MAGIC_R02 = b"SLC2"
METHOD_INDEP_JOINT = 6  # R02 extension: independent lag selection + joint cross-channel path coding


# ---------------------------------------------------------------------------
# 1. Joint Cross-Channel Lag-Path Compression for M3_indep (100% Bit-Exact)
# ---------------------------------------------------------------------------

def _consensus_base_path(paths: np.ndarray) -> np.ndarray:
    """Compute per-segment cross-channel consensus lag (mode, tie-broken by lower median)."""
    C, K = paths.shape
    base = np.empty(K, dtype=np.int32)
    for k in range(K):
        col = paths[:, k]
        vals, cnts = np.unique(col, return_counts=True)
        max_c = cnts.max()
        if max_c >= 2:
            # pick smallest lag among tied modes
            base[k] = int(vals[np.argmax(cnts)])
        else:
            s = np.sort(col)
            base[k] = int(s[C // 2])
    return base


def encode_lag_paths_joint(paths: np.ndarray) -> bytes:
    """
    Bit-exact joint encoder for (C, K) independent lag paths.
    Tries 5 strictly lossless modes and picks the smallest actual byte stream,
    explicitly billing a 1-byte mode tag:
      mode 0: R01 encode_lag_paths (per-channel temporal deltas -> Order-0 Huff)
      mode 1: Consensus base path (temporal-delta Huff) + cross-channel deviation ZigZag Huff
      mode 2: Consensus base path + cross-channel deviation temporal-delta ZigZag Huff
      mode 3: Transposed (K, C) raw lag matrix -> zstd(3)
      mode 4: Init lags (C,) + transposed (K-1, C) temporal deltas -> zstd(3)
    """
    C, K = paths.shape
    cands = []

    # Mode 0: R01 temporal-delta Huffman
    cands.append(b"\x00" + encode_lag_paths(paths))

    # Mode 1 & Mode 2: Consensus base path + cross-channel deviations
    base = _consensus_base_path(paths)  # (K,)
    base_blob = encode_lag_paths(base.reshape(1, K))
    dev = paths - base.reshape(1, K)  # (C, K)
    if int(np.max(np.abs(dev))) <= 127:
        d_flat = dev.reshape(-1).astype(np.int32)
        zz_dev = ((d_flat << 1) ^ (d_flat >> 31)).astype(np.uint8)
        dev_blob = huff_encode_u8(zz_dev)
        cands.append(b"\x01" + struct.pack("<H", len(base_blob)) + base_blob + dev_blob)

        if K > 1:
            dev_init = dev[:, 0].astype(np.int8).tobytes()
            dd = (dev[:, 1:] - dev[:, :-1]).reshape(-1).astype(np.int32)
            if int(np.max(np.abs(dd))) <= 127:
                zz_dd = ((dd << 1) ^ (dd >> 31)).astype(np.uint8)
                dd_blob = huff_encode_u8(zz_dd)
                cands.append(b"\x02" + struct.pack("<H", len(base_blob)) + base_blob + dev_init + dd_blob)

    # Mode 3: Transposed (K, C) raw lags -> zstd(3)
    max_val = int(paths.max())
    if max_val <= 255:
        raw_kc = np.ascontiguousarray(paths.T, dtype=np.uint8).tobytes()
        cands.append(b"\x03\x01" + std_zstd.compress(raw_kc, level=3))
    else:
        raw_kc = np.ascontiguousarray(paths.T, dtype=np.uint16).tobytes()
        cands.append(b"\x03\x02" + std_zstd.compress(raw_kc, level=3))

    # Mode 4: Init lags + transposed (K-1, C) temporal deltas -> zstd(3)
    if K > 1:
        dt = paths[:, 1:] - paths[:, :-1]
        if int(np.max(np.abs(dt))) <= 127 and max_val <= 255:
            init_b = paths[:, 0].astype(np.uint8).tobytes()
            dt_kc = np.ascontiguousarray(dt.T, dtype=np.int8).tobytes()
            cands.append(b"\x04\x01" + init_b + std_zstd.compress(dt_kc, level=3))

    best = min(cands, key=len)
    return best


def decode_lag_paths_joint(buf: bytes, C: int, K: int) -> np.ndarray:
    mode = buf[0]
    if mode == 0:
        return decode_lag_paths(buf[1:], C, K)
    elif mode == 1:
        blen = struct.unpack("<H", buf[1:3])[0]
        base = decode_lag_paths(buf[3:3 + blen], 1, K)[0]
        zz_dev = huff_decode_u8(buf[3 + blen:], C * K).astype(np.int32)
        dev = ((zz_dev >> 1) ^ -(zz_dev & 1)).reshape(C, K)
        return (base.reshape(1, K) + dev).astype(np.int32)
    elif mode == 2:
        blen = struct.unpack("<H", buf[1:3])[0]
        pos = 3
        base = decode_lag_paths(buf[pos:pos + blen], 1, K)[0]
        pos += blen
        dev_init = np.frombuffer(buf, dtype=np.int8, offset=pos, count=C).astype(np.int32)
        pos += C
        zz_dd = huff_decode_u8(buf[pos:], C * (K - 1)).astype(np.int32)
        dd = ((zz_dd >> 1) ^ -(zz_dd & 1)).reshape(C, K - 1)
        dev = np.empty((C, K), dtype=np.int32)
        dev[:, 0] = dev_init
        for k in range(1, K):
            dev[:, k] = dev[:, k - 1] + dd[:, k - 1]
        return (base.reshape(1, K) + dev).astype(np.int32)
    elif mode == 3:
        width = buf[1]
        raw_kc = std_zstd.decompress(buf[2:])
        dt = np.uint8 if width == 1 else np.uint16
        arr = np.frombuffer(raw_kc, dtype=dt).reshape(K, C).T.astype(np.int32)
        return np.ascontiguousarray(arr)
    elif mode == 4:
        assert buf[1] == 1
        init = np.frombuffer(buf, dtype=np.uint8, offset=2, count=C).astype(np.int32)
        dt_kc = std_zstd.decompress(buf[2 + C:])
        dt = np.frombuffer(dt_kc, dtype=np.int8).reshape(K - 1, C).T.astype(np.int32)
        out = np.empty((C, K), dtype=np.int32)
        out[:, 0] = init
        for k in range(1, K):
            out[:, k] = out[:, k - 1] + dt[:, k - 1]
        return out
    else:
        raise ValueError(f"Unknown joint lag path mode: {mode}")


# ---------------------------------------------------------------------------
# 2. R02 Block Encoder / Decoder (Reusing slc_codecs + Joint Path + Fallback)
# ---------------------------------------------------------------------------

def encode_block_indep_joint(
    x: np.ndarray,
    entropy_id: int = ENTROPY_BITLEN_HUFF,
    res_mode: int = RES_XOR,
    seg_len: int = 8,
    lag_min: int = 20,
    lag_max: int = 128,
    dp_penalty_change: float = 6.0,
    dp_penalty_jump: float = 15.0,
    allow_lag1_in_var: bool = True,
):
    """M3_indep_var with joint cross-channel lag-path compression. Same 20-byte header layout."""
    assert x.ndim == 2 and x.dtype == np.float32
    C, T = x.shape
    u = np.ascontiguousarray(x.view(np.uint32) if res_mode == RES_XOR else float_to_ord_u(x))
    K = (T + seg_len - 1) // seg_len
    L_cap = min(lag_max, max(1, T - 1))

    if allow_lag1_in_var:
        if lag_min <= 2:
            cand_lags = np.arange(1, L_cap + 1, dtype=np.int32)
        else:
            per = np.arange(min(lag_min, L_cap), L_cap + 1, dtype=np.int32)
            cand_lags = np.unique(np.concatenate([np.array([1], dtype=np.int32), per]))
    else:
        cand_lags = np.arange(min(lag_min, L_cap), L_cap + 1, dtype=np.int32)

    costs = _segment_costs_u32(u, cand_lags, seg_len, res_mode)
    lag_table = np.empty((C, K), dtype=np.int32)
    for c in range(C):
        lag_table[c] = _viterbi_lag_path(costs[:, c, :], cand_lags, dp_penalty_change, dp_penalty_jump)

    side_bytes = encode_lag_paths_joint(lag_table)
    res = _apply_predictor_u32(u, lag_table, seg_len, res_mode)
    res_bytes = encode_residuals(res, entropy_id)

    header = struct.pack(
        "<4sBBBBHIHI",
        MAGIC_R02,
        METHOD_INDEP_JOINT,
        DTYPE_F32,
        res_mode,
        entropy_id,
        C,
        T,
        seg_len,
        len(side_bytes),
    )
    blob = header + side_bytes + res_bytes
    bd = {
        "raw_bytes": int(x.nbytes),
        "total_bytes": int(len(blob)),
        "header_bytes": int(len(header)),
        "selector_bytes": 0,
        "side_bytes": int(len(side_bytes)),
        "residual_bytes": int(len(res_bytes)),
        "joint_path_mode": int(side_bytes[0]),
        "fell_back": 0,
    }
    return blob, bd


def decode_block_r02(blob: bytes) -> np.ndarray:
    """Standalone decoder supporting SLC1 (R01), SLC2 (M3_joint), and FB1/FB2 (fallback wrappers)."""
    tag = blob[:4]
    if tag == MAGIC:
        return decode_block(blob)
    elif tag == MAGIC_R02:
        magic, method_id, dtype_flag, res_mode, entropy_id, C, T, seg_len, side_len = struct.unpack(
            "<4sBBBBHIHI", blob[:20]
        )
        assert method_id == METHOD_INDEP_JOINT and dtype_flag == DTYPE_F32
        side_bytes = blob[20:20 + side_len]
        res_bytes = blob[20 + side_len:]
        res = decode_residuals(res_bytes, C, T, dtype_flag, entropy_id)
        K = (T + seg_len - 1) // seg_len
        lag_table = decode_lag_paths_joint(side_bytes, C, K)
        u = _invert_predictor_u32(res, lag_table, seg_len, res_mode)
        return u.view(np.float32) if res_mode == RES_XOR else ord_u_to_float(u, dtype_flag)
    elif blob[0] in (0xF0, 0xF1, 0xF2):
        # Fallback wrapper: 1 explicit selector byte (0xF0=primary, 0xF1=fallback_adj, 0xF2=fallback_raw)
        # followed directly by the chosen standalone block blob.
        return decode_block_r02(blob[1:])
    else:
        raise ValueError(f"Unknown R02 container header: {blob[:4]!r}")


def encode_method_core(x, method_spec, entropy_id, res_mode):
    """Dispatch core (no-fallback) encoder for a method spec dict."""
    kind = method_spec["kind"]
    if kind == "indep_joint":
        return encode_block_indep_joint(
            x,
            entropy_id=entropy_id,
            res_mode=res_mode,
            seg_len=method_spec["seg_len"],
            lag_min=method_spec["lag_min"],
            lag_max=method_spec.get("lag_max", 128),
            dp_penalty_change=method_spec["dp_c"],
            dp_penalty_jump=method_spec["dp_j"],
            allow_lag1_in_var=method_spec.get("allow_lag1", True),
        )
    else:
        blob, bd = encode_block(
            x,
            method_id=method_spec["method_id"],
            entropy_id=entropy_id,
            res_mode=res_mode,
            seg_len=method_spec.get("seg_len", 32),
            lag_min=method_spec.get("lag_min", 20),
            lag_max=method_spec.get("lag_max", 128),
            dp_penalty_change=method_spec.get("dp_c", 6.0),
            dp_penalty_jump=method_spec.get("dp_j", 15.0),
            allow_lag1_in_var=method_spec.get("allow_lag1", True),
        )
        bd["selector_bytes"] = 0
        bd["fell_back"] = 0
        return blob, bd


def encode_with_fallback(x, method_spec, entropy_id, res_mode, fallback_mode="adj"):
    """
    Identical per-block fallback wrapper for any method.
    fallback_mode:
      "none": no fallback, 0 selector bytes
      "adj":  2-way {primary, M1_adj}, +1 byte explicit selector on EVERY block
      "adj_raw": 3-way {primary, M1_adj, M0_raw}, +1 byte explicit selector on EVERY block
    Returns (blob, breakdown).
    """
    b_prim, bd_prim = encode_method_core(x, method_spec, entropy_id, res_mode)
    if fallback_mode == "none":
        return b_prim, bd_prim

    b_adj, bd_adj = encode_block(x, METHOD_ADJ, entropy_id=entropy_id, res_mode=res_mode)
    best_code = 0xF0
    best_blob = b_prim
    best_bd = bd_prim
    fell_back = 0

    if len(b_adj) < len(best_blob):
        best_code = 0xF1
        best_blob = b_adj
        best_bd = bd_adj
        fell_back = 1

    if fallback_mode == "adj_raw":
        b_raw, bd_raw = encode_block(x, METHOD_RAW, entropy_id=entropy_id, res_mode=res_mode)
        if len(b_raw) < len(best_blob):
            best_code = 0xF2
            best_blob = b_raw
            best_bd = bd_raw
            fell_back = 2

    final_blob = bytes([best_code]) + best_blob
    out_bd = {
        "raw_bytes": int(x.nbytes),
        "total_bytes": int(len(final_blob)),
        "header_bytes": int(best_bd["header_bytes"]),
        "selector_bytes": 1,
        "side_bytes": int(best_bd["side_bytes"]),
        "residual_bytes": int(best_bd["residual_bytes"]),
        "fell_back": fell_back,
    }
    assert out_bd["header_bytes"] + out_bd["selector_bytes"] + out_bd["side_bytes"] + out_bd["residual_bytes"] == out_bd["total_bytes"]
    return final_blob, out_bd


# ---------------------------------------------------------------------------
# 3. Single-Channel Storage Baseline (for honest single-column readback cost)
# ---------------------------------------------------------------------------

def encode_per_channel_raw_zstd(x: np.ndarray) -> list:
    """Encode each of the C channels independently as raw+bytesplit_zstd (enables O(1/C) single-column read)."""
    blobs = []
    for c in range(x.shape[0]):
        b, _ = encode_block(x[c:c + 1], METHOD_RAW, entropy_id=ENTROPY_BYTESPLIT_ZSTD, res_mode=RES_XOR)
        blobs.append(b)
    return blobs


def encode_per_channel_adj_huff(x: np.ndarray) -> list:
    blobs = []
    for c in range(x.shape[0]):
        b, _ = encode_block(x[c:c + 1], METHOD_ADJ, entropy_id=ENTROPY_BITLEN_HUFF, res_mode=RES_XOR)
        blobs.append(b)
    return blobs


# ---------------------------------------------------------------------------
# 4. Statistics Helpers
# ---------------------------------------------------------------------------

def paired_subject_stats(subj_dict_a, subj_dict_b):
    """
    Compute paired statistics across 21 dev subjects for saving of B relative to A:
      saving_pct = 100 * (bytes_A - bytes_B) / bytes_A  (positive = B is smaller/better).
    """
    subjs = sorted(set(subj_dict_a.keys()) & set(subj_dict_b.keys()))
    diffs = []
    for sid in subjs:
        a = subj_dict_a[sid]["total_bytes"]
        b = subj_dict_b[sid]["total_bytes"]
        diffs.append(100.0 * (a - b) / a)
    arr = np.array(diffs, dtype=np.float64)
    wins = int(np.sum(arr > 0))
    ties = int(np.sum(arr == 0))
    losses = int(np.sum(arr < 0))
    if np.all(arr == 0):
        pval = 1.0
    else:
        try:
            pval = float(wilcoxon(arr, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            pval = float("nan")
    return {
        "n_subjects": len(subjs),
        "mean_saving_pct": round(float(np.mean(arr)), 4),
        "median_saving_pct": round(float(np.median(arr)), 4),
        "std_saving_pct": round(float(np.std(arr)), 4),
        "min_saving_pct": round(float(np.min(arr)), 4),
        "max_saving_pct": round(float(np.max(arr)), 4),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "wilcoxon_p": round(pval, 6) if not np.isnan(pval) else None,
    }


# ---------------------------------------------------------------------------
# 5. Main Evaluation
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=== R02 Task 2: Separating Shared Gain vs Encoder Preference & CPU Bench (UCI HAR DEV ONLY) ===")
    manifest = json.load(open(os.path.join(DATA_DIR, "data_manifest.json")))
    npz = np.load(os.path.join(DATA_DIR, "uci_har_dedup_segments.npz"))

    dev_meta = manifest["dev_segments_meta"]
    dev_subjects = sorted(set(s["subject"] for s in dev_meta))
    assert len(dev_subjects) == 21 and len(dev_meta) == 600, "DEV split integrity check failed!"

    dev_segs = []
    for s in dev_meta:
        key = f"dev_seg_{s['seg_id']:04d}_f32"
        assert key.startswith("dev_seg_"), "Non-dev access blocked!"
        x = np.ascontiguousarray(npz[key][:6], dtype=np.float32)  # 6 raw independent IMU channels
        dev_segs.append((s, x))
    log(f"[DEV ONLY] Loaded {len(dev_segs)} segments across {len(dev_subjects)} subjects ({sum(x.nbytes for _, x in dev_segs):,} raw bytes, ZERO test access).")

    # Warmup Numba JIT
    _x0 = dev_segs[0][1]
    for mid in (METHOD_RAW, METHOD_ADJ, METHOD_FIXED_STRICT, METHOD_INDEP_VAR, METHOD_SHARED_VAR):
        _b, _ = encode_block(_x0, mid, ENTROPY_BITLEN_HUFF, RES_XOR, seg_len=8, lag_min=20, dp_penalty_change=6.0, dp_penalty_jump=15.0)
        assert verify_bit_exact(_x0, decode_block_r02(_b))
    _bj, _ = encode_block_indep_joint(_x0, ENTROPY_BITLEN_HUFF, RES_XOR, seg_len=8, lag_min=20, dp_penalty_change=6.0, dp_penalty_jump=15.0)
    assert verify_bit_exact(_x0, decode_block_r02(_bj))
    log(f"JIT warmup + codec sanity check passed ({time.time() - t0:.2f}s).")

    # ------------------------------------------------------------------
    # PART A: dev_probe 6-bit vs 7-bit Audit + Actual Bitstreams (S=32, L=1..128)
    # ------------------------------------------------------------------
    log("\n--- PART A: dev_probe 6-bit -> 7-bit Correction & Actual Full-Billed Bitstreams (S=32, L=1..128) ---")
    probe_audit = {}
    for scope_name, pred in [
        ("WALKING", lambda s: s["activity_name"] == "WALKING"),
        ("PERIODIC", lambda s: s["is_periodic_activity"]),
        ("ALL", lambda s: True),
    ]:
        sub = [(s, x) for s, x in dev_segs if pred(s)]
        tot_vals = sum(x.size for _, x in sub)
        tot_raw_b = sum(x.nbytes for _, x in sub)
        n_segs_32 = sum((x.shape[1] + 31) // 32 for _, x in sub)

        # Compute exact greedy bitlen costs (matching dev_probe.py & audit/lag_costs.py)
        # Note: L in 1..128 => 128 candidates => fixed-width index MUST be 7 bits (ceil(log2(128)) = 7), NOT 6!
        cand128 = np.arange(1, 129, dtype=np.int32)
        tot_adj_bl = 0
        tot_sh_bl = 0
        tot_ind_bl = 0
        for _, x in sub:
            u = x.view(np.uint32)
            # Exact bitlen sum matching dev_probe (bitlen, not bitlen-1)
            C, T = u.shape
            t_idx = np.arange(T)
            idx = t_idx[None, :] - cand128[:, None]
            pred_u = u[:, np.where(idx < 0, t_idx - 1, idx)]
            pred_u[:, :, 0] = 0
            xor_u = pred_u ^ u[:, None, :]
            bl = np.frexp(xor_u.astype(np.float64))[1]  # exact bit_length (0->0, 1->1, etc.)
            K = (T + 31) // 32
            # Pad to multiple of 32 if needed (all UCI HAR lengths are multiples of 64, assert!)
            assert T % 32 == 0
            seg_bl = bl.reshape(C, 128, K, 32).sum(axis=3)  # (C, 128, K)
            tot_adj_bl += int(seg_bl[:, 0, :].sum())
            tot_sh_bl += int(seg_bl.sum(axis=0).min(axis=0).sum())
            tot_ind_bl += int(seg_bl.min(axis=1).sum())

        assert tot_sh_bl >= tot_ind_bl, "Invariant violated: shared residual cost must be >= independent!"

        # Now compute ACTUAL full-billed bitstreams for the exact same L=1..128, S=32 setting!
        actual_streams = {}
        probe_methods = [
            ("M0_raw_huff", {"kind": "r01", "method_id": METHOD_RAW}, ENTROPY_BITLEN_HUFF, "none"),
            ("M0_raw_zstd", {"kind": "r01", "method_id": METHOD_RAW}, ENTROPY_BYTESPLIT_ZSTD, "none"),
            ("M1_adj_huff", {"kind": "r01", "method_id": METHOD_ADJ}, ENTROPY_BITLEN_HUFF, "none"),
            ("M3_indep_S32_dp0_huff", {"kind": "r01", "method_id": METHOD_INDEP_VAR, "seg_len": 32, "lag_min": 1, "dp_c": 0.0, "dp_j": 0.0}, ENTROPY_BITLEN_HUFF, "none"),
            ("M3_joint_S32_dp0_huff", {"kind": "indep_joint", "seg_len": 32, "lag_min": 1, "dp_c": 0.0, "dp_j": 0.0}, ENTROPY_BITLEN_HUFF, "none"),
            ("M3_joint_S32_dp0_fb_huff", {"kind": "indep_joint", "seg_len": 32, "lag_min": 1, "dp_c": 0.0, "dp_j": 0.0}, ENTROPY_BITLEN_HUFF, "adj"),
            ("M4_shared_S32_dp0_huff", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 32, "lag_min": 1, "dp_c": 0.0, "dp_j": 0.0}, ENTROPY_BITLEN_HUFF, "none"),
            ("M4_shared_S32_dp0_fb_huff", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 32, "lag_min": 1, "dp_c": 0.0, "dp_j": 0.0}, ENTROPY_BITLEN_HUFF, "adj"),
            ("M3_joint_S32_viterbi_fb_huff", {"kind": "indep_joint", "seg_len": 32, "lag_min": 1, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, "adj"),
            ("M4_shared_S32_viterbi_fb_huff", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 32, "lag_min": 1, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, "adj"),
        ]
        for mname, mspec, ent_id, fb_mode in probe_methods:
            tb = sb = selb = fb_cnt = 0
            for _, x in sub:
                blob, bd = encode_with_fallback(x, mspec, ent_id, RES_XOR, fallback_mode=fb_mode)
                rec = decode_block_r02(blob)
                assert verify_bit_exact(x, rec), f"Bit-exact failed in Part A: {mname}"
                tb += bd["total_bytes"]
                sb += bd["side_bytes"]
                selb += bd["selector_bytes"]
                fb_cnt += 1 if bd["fell_back"] > 0 else 0
            actual_streams[mname] = {
                "total_bytes": tb,
                "side_bytes": sb,
                "selector_bytes": selb,
                "fallback_blocks": fb_cnt,
                "bits_per_val": round(8.0 * tb / tot_vals, 5),
            }

        probe_audit[scope_name] = {
            "n_segments": len(sub),
            "n_values": tot_vals,
            "n_seg32_blocks": n_segs_32,
            "approx_diagnostic_only": {
                "adj_bitlen_bval": round(tot_adj_bl / tot_vals, 5),
                "shared_res_only_bval": round(tot_sh_bl / tot_vals, 5),
                "indep_res_only_bval": round(tot_ind_bl / tot_vals, 5),
                "buggy_6bit_shared_bval": round((tot_sh_bl + 6 * n_segs_32) / tot_vals, 5),
                "fixed_7bit_shared_bval": round((tot_sh_bl + 7 * n_segs_32) / tot_vals, 5),
                "buggy_6bit_indep_bval": round((tot_ind_bl + 6 * 6 * n_segs_32) / tot_vals, 5),
                "fixed_7bit_indep_bval": round((tot_ind_bl + 7 * 6 * n_segs_32) / tot_vals, 5),
                "fixed_7bit_shared_vs_adj_pct": round(100.0 * (tot_adj_bl - (tot_sh_bl + 7 * n_segs_32)) / tot_adj_bl, 4),
            },
            "actual_bitstreams": actual_streams,
        }
        adj_real = actual_streams["M1_adj_huff"]["total_bytes"]
        m4_real = actual_streams["M4_shared_S32_viterbi_fb_huff"]["total_bytes"]
        m3j_real = actual_streams["M3_joint_S32_viterbi_fb_huff"]["total_bytes"]
        log(
            f"  [{scope_name:8s}] Approx(7b): adj={probe_audit[scope_name]['approx_diagnostic_only']['adj_bitlen_bval']:.4f}, "
            f"sh+7b={probe_audit[scope_name]['approx_diagnostic_only']['fixed_7bit_shared_bval']:.4f} "
            f"(vs 6b bug={probe_audit[scope_name]['approx_diagnostic_only']['buggy_6bit_shared_bval']:.4f}), "
            f"ind+7b={probe_audit[scope_name]['approx_diagnostic_only']['fixed_7bit_indep_bval']:.4f}"
        )
        log(
            f"             ACTUAL(S32,L1..128): adj={actual_streams['M1_adj_huff']['bits_per_val']:.4f}, "
            f"M4_dp0={actual_streams['M4_shared_S32_dp0_huff']['bits_per_val']:.4f}, "
            f"M4_vit_fb={actual_streams['M4_shared_S32_viterbi_fb_huff']['bits_per_val']:.4f} ({100*(adj_real-m4_real)/adj_real:+.3f}% vs adj), "
            f"M3j_vit_fb={actual_streams['M3_joint_S32_viterbi_fb_huff']['bits_per_val']:.4f} ({100*(adj_real-m3j_real)/adj_real:+.3f}% vs adj), "
            f"raw_zstd={actual_streams['M0_raw_zstd']['bits_per_val']:.4f}"
        )

    # ------------------------------------------------------------------
    # PART B: Full Separation Matrix on All 600 Dev Blocks (Per-Subject + Aggregate)
    # ------------------------------------------------------------------
    log("\n--- PART B: Full Separation Matrix (21 Dev Subjects, Joint Path, Identical Fallback, Cross-Backend) ---")

    # Define the comprehensive method matrix (using R01 frozen dev config: Lmin=20, Lmax=128, dp=(6,15), S=8 & S=32)
    METHODS = [
        # --- Backend: bytesplit_zstd (key external comparator: raw + bytesplit_zstd) ---
        ("raw_bs_zstd", {"kind": "r01", "method_id": METHOD_RAW}, ENTROPY_BYTESPLIT_ZSTD, RES_XOR, "none"),
        ("adj_bs_zstd", {"kind": "r01", "method_id": METHOD_ADJ}, ENTROPY_BYTESPLIT_ZSTD, RES_XOR, "none"),
        ("adj_fbRaw_bs_zstd", {"kind": "r01", "method_id": METHOD_ADJ}, ENTROPY_BYTESPLIT_ZSTD, RES_XOR, "adj_raw"),
        ("M3_S8_bs_zstd", {"kind": "r01", "method_id": METHOD_INDEP_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BYTESPLIT_ZSTD, RES_XOR, "none"),
        ("M3j_S8_bs_zstd", {"kind": "indep_joint", "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BYTESPLIT_ZSTD, RES_XOR, "none"),
        ("M3j_S8_fbAdj_bs_zstd", {"kind": "indep_joint", "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BYTESPLIT_ZSTD, RES_XOR, "adj"),
        ("M3j_S8_fbAdjRaw_bs_zstd", {"kind": "indep_joint", "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BYTESPLIT_ZSTD, RES_XOR, "adj_raw"),
        ("M4_S8_bs_zstd", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BYTESPLIT_ZSTD, RES_XOR, "none"),
        ("M4_S8_fbAdj_bs_zstd", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BYTESPLIT_ZSTD, RES_XOR, "adj"),
        ("M4_S8_fbAdjRaw_bs_zstd", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BYTESPLIT_ZSTD, RES_XOR, "adj_raw"),

        # --- Backend: bytesplit_zlib (secondary general backend check) ---
        ("raw_bs_zlib", {"kind": "r01", "method_id": METHOD_RAW}, ENTROPY_BYTESPLIT_ZLIB, RES_XOR, "none"),
        ("adj_bs_zlib", {"kind": "r01", "method_id": METHOD_ADJ}, ENTROPY_BYTESPLIT_ZLIB, RES_XOR, "none"),
        ("M4_S8_fbAdj_bs_zlib", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BYTESPLIT_ZLIB, RES_XOR, "adj"),

        # --- Backend: bitlen_huff (XOR) — full separation without & with joint path & identical fallback ---
        ("raw_bl_huff", {"kind": "r01", "method_id": METHOD_RAW}, ENTROPY_BITLEN_HUFF, RES_XOR, "none"),
        ("adj_bl_huff", {"kind": "r01", "method_id": METHOD_ADJ}, ENTROPY_BITLEN_HUFF, RES_XOR, "none"),
        ("adj_fbRaw_bl_huff", {"kind": "r01", "method_id": METHOD_ADJ}, ENTROPY_BITLEN_HUFF, RES_XOR, "adj_raw"),
        ("M2a_fix_bl_huff", {"kind": "r01", "method_id": METHOD_FIXED_STRICT, "seg_len": 32, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "none"),
        ("M2a_fix_fbAdj_bl_huff", {"kind": "r01", "method_id": METHOD_FIXED_STRICT, "seg_len": 32, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "adj"),

        ("M3_S8_bl_huff", {"kind": "r01", "method_id": METHOD_INDEP_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "none"),
        ("M3j_S8_bl_huff", {"kind": "indep_joint", "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "none"),
        ("M3_S8_fbAdj_bl_huff", {"kind": "r01", "method_id": METHOD_INDEP_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "adj"),
        ("M3j_S8_fbAdj_bl_huff", {"kind": "indep_joint", "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "adj"),
        ("M3j_S8_fbAdjRaw_bl_huff", {"kind": "indep_joint", "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "adj_raw"),

        ("M4_S8_bl_huff", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "none"),
        ("M4_S8_fbAdj_bl_huff", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "adj"),
        ("M4_S8_fbAdjRaw_bl_huff", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "adj_raw"),

        ("M3_S32_bl_huff", {"kind": "r01", "method_id": METHOD_INDEP_VAR, "seg_len": 32, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "none"),
        ("M3j_S32_bl_huff", {"kind": "indep_joint", "seg_len": 32, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "none"),
        ("M3j_S32_fbAdj_bl_huff", {"kind": "indep_joint", "seg_len": 32, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "adj"),
        ("M4_S32_bl_huff", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 32, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "none"),
        ("M4_S32_fbAdj_bl_huff", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 32, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "adj"),

        # --- Backend: bitlen_huff (OrdDelta) — checking if OrdDelta changes M3j vs M4 separation ---
        ("adj_ord_bl_huff", {"kind": "r01", "method_id": METHOD_ADJ}, ENTROPY_BITLEN_HUFF, RES_ORD_DELTA, "none"),
        ("M3j_S8_fbAdj_ord_bl_huff", {"kind": "indep_joint", "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_ORD_DELTA, "adj"),
        ("M4_S8_fbAdj_ord_bl_huff", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_ORD_DELTA, "adj"),
    ]

    # Evaluate every method on all 600 dev segments with 100% bit-exact verification
    per_block_records = {}  # method_name -> list of 600 bd dicts
    joint_mode_counts = {}
    total_bit_exact_checks = 0

    for mname, mspec, ent_id, rmode, fb_mode in METHODS:
        t_m = time.time()
        recs = []
        jm_cnt = {}
        for s, x in dev_segs:
            blob, bd = encode_with_fallback(x, mspec, ent_id, rmode, fallback_mode=fb_mode)
            rec = decode_block_r02(blob)
            assert verify_bit_exact(x, rec), f"Bit-exact FAILED for {mname} seg {s['seg_id']}!"
            total_bit_exact_checks += 1
            if "joint_path_mode" in bd:
                mcode = bd["joint_path_mode"]
                jm_cnt[mcode] = jm_cnt.get(mcode, 0) + 1
            recs.append({
                "seg_id": s["seg_id"],
                "subject": s["subject"],
                "activity": s["activity_name"],
                "is_periodic": s["is_periodic_activity"],
                "n_vals": int(x.size),
                "raw_bytes": bd["raw_bytes"],
                "total_bytes": bd["total_bytes"],
                "header_bytes": bd["header_bytes"],
                "selector_bytes": bd["selector_bytes"],
                "side_bytes": bd["side_bytes"],
                "residual_bytes": bd["residual_bytes"],
                "fell_back": bd["fell_back"],
            })
        per_block_records[mname] = recs
        if jm_cnt:
            joint_mode_counts[mname] = jm_cnt

        # Quick aggregate printout
        tot_b = sum(r["total_bytes"] for r in recs)
        tot_v = sum(r["n_vals"] for r in recs)
        walk_b = sum(r["total_bytes"] for r in recs if r["activity"] == "WALKING")
        walk_v = sum(r["n_vals"] for r in recs if r["activity"] == "WALKING")
        per_b = sum(r["total_bytes"] for r in recs if r["is_periodic"])
        per_v = sum(r["n_vals"] for r in recs if r["is_periodic"])
        side_all = sum(r["side_bytes"] for r in recs)
        sel_all = sum(r["selector_bytes"] for r in recs)
        fb_pct = 100.0 * sum(1 for r in recs if r["fell_back"] > 0) / len(recs)
        log(
            f"  {mname:26s} | WALK={8*walk_b/walk_v:.4f} | PER={8*per_b/per_v:.4f} | ALL={8*tot_b/tot_v:.4f} b/val | "
            f"side={side_all:6d}B sel={sel_all:3d}B fb={fb_pct:5.1f}% ({time.time()-t_m:.1f}s)"
        )

    # Aggregate summaries by scope and per-subject (all 21 dev subjects!)
    scope_summaries = {}
    per_subject_tables = {}

    for scope_name, pred in [
        ("WALKING", lambda r: r["activity"] == "WALKING"),
        ("PERIODIC", lambda r: r["is_periodic"]),
        ("STATIC", lambda r: not r["is_periodic"]),
        ("ALL", lambda r: True),
    ]:
        scope_summaries[scope_name] = {}
        per_subject_tables[scope_name] = {}
        for mname, _, _, _, _ in METHODS:
            recs = [r for r in per_block_records[mname] if pred(r)]
            tb = sum(r["total_bytes"] for r in recs)
            rb = sum(r["raw_bytes"] for r in recs)
            nv = sum(r["n_vals"] for r in recs)
            hb = sum(r["header_bytes"] for r in recs)
            selb = sum(r["selector_bytes"] for r in recs)
            sb = sum(r["side_bytes"] for r in recs)
            resb = sum(r["residual_bytes"] for r in recs)
            fb_cnt = sum(1 for r in recs if r["fell_back"] > 0)
            fb_raw_cnt = sum(1 for r in recs if r["fell_back"] == 2)
            # Stream-level 1-bit selector equivalent (reference only; primary total_bytes bills full 1B/block)
            bit1_sel_bytes = (len(recs) + 7) // 8 if selb > 0 else 0
            scope_summaries[scope_name][mname] = {
                "n_blocks": len(recs),
                "n_vals": nv,
                "raw_bytes": rb,
                "total_bytes": tb,
                "header_bytes": hb,
                "selector_bytes": selb,
                "stream_1bit_selector_ref_bytes": bit1_sel_bytes,
                "side_bytes": sb,
                "residual_bytes": resb,
                "bits_per_val": round(8.0 * tb / nv, 5),
                "ratio": round(rb / tb, 5),
                "fallback_blocks": fb_cnt,
                "fallback_raw_blocks": fb_raw_cnt,
                "fallback_pct": round(100.0 * fb_cnt / len(recs), 2),
            }

            # Per-subject rollup (21 subjects)
            by_subj = {}
            for sid in dev_subjects:
                srecs = [r for r in recs if r["subject"] == sid]
                stb = sum(r["total_bytes"] for r in srecs)
                snv = sum(r["n_vals"] for r in srecs)
                ssb = sum(r["side_bytes"] for r in srecs)
                ssel = sum(r["selector_bytes"] for r in srecs)
                sfb = sum(1 for r in srecs if r["fell_back"] > 0)
                by_subj[sid] = {
                    "n_blocks": len(srecs),
                    "n_vals": snv,
                    "total_bytes": stb,
                    "side_bytes": ssb,
                    "selector_bytes": ssel,
                    "bits_per_val": round(8.0 * stb / snv, 5) if snv > 0 else None,
                    "fallback_blocks": sfb,
                }
            per_subject_tables[scope_name][mname] = by_subj

    # Compute key paired subject-level comparisons (21 independent dev subjects!)
    KEY_PAIRS = [
        ("adj_bl_huff", "M4_S8_bl_huff"),
        ("adj_bl_huff", "M4_S8_fbAdj_bl_huff"),
        ("adj_bl_huff", "M3_S8_bl_huff"),
        ("adj_bl_huff", "M3j_S8_bl_huff"),
        ("adj_bl_huff", "M3j_S8_fbAdj_bl_huff"),
        ("M3_S8_bl_huff", "M3j_S8_bl_huff"),
        ("M3_S8_bl_huff", "M4_S8_bl_huff"),
        ("M3j_S8_bl_huff", "M4_S8_bl_huff"),
        ("M3_S8_fbAdj_bl_huff", "M4_S8_fbAdj_bl_huff"),
        ("M3j_S8_fbAdj_bl_huff", "M4_S8_fbAdj_bl_huff"),
        ("M3j_S32_fbAdj_bl_huff", "M4_S32_fbAdj_bl_huff"),
        ("M3j_S8_fbAdj_ord_bl_huff", "M4_S8_fbAdj_ord_bl_huff"),
        ("raw_bs_zstd", "adj_bl_huff"),
        ("raw_bs_zstd", "M4_S8_fbAdj_bl_huff"),
        ("raw_bs_zstd", "M3j_S8_fbAdj_bl_huff"),
        ("raw_bs_zstd", "M4_S8_fbAdj_ord_bl_huff"),
        ("raw_bs_zstd", "adj_bs_zstd"),
        ("raw_bs_zstd", "M4_S8_fbAdj_bs_zstd"),
        ("adj_bs_zstd", "M4_S8_fbAdj_bs_zstd"),
        ("M3j_S8_fbAdj_bs_zstd", "M4_S8_fbAdj_bs_zstd"),
    ]

    paired_comparisons = {}
    log("\n--- Subject-Level Paired Statistics (21 Dev Subjects, No Pseudo-Replication) ---")
    for scope_name in ("WALKING", "PERIODIC", "ALL"):
        paired_comparisons[scope_name] = {}
        log(f"  [Scope: {scope_name}]")
        for a, b in KEY_PAIRS:
            st = paired_subject_stats(per_subject_tables[scope_name][a], per_subject_tables[scope_name][b])
            paired_comparisons[scope_name][f"{b}_vs_{a}"] = st
            log(
                f"    {b:25s} vs {a:24s}: mean={st['mean_saving_pct']:+.4f}% med={st['median_saving_pct']:+.4f}% "
                f"[{st['min_saving_pct']:+.3f}%, {st['max_saving_pct']:+.3f}%] W/T/L={st['wins']}/{st['ties']}/{st['losses']} p={st['wilcoxon_p']}"
            )

    # Save per-subject CSV for complete transparency
    csv_path = os.path.join(RESULTS_DIR, "task2_per_subject_dev.csv")
    csv_methods = [
        "raw_bs_zstd", "raw_bl_huff",
        "adj_bl_huff", "adj_bs_zstd",
        "M3_S8_bl_huff", "M3j_S8_bl_huff", "M3_S8_fbAdj_bl_huff", "M3j_S8_fbAdj_bl_huff",
        "M4_S8_bl_huff", "M4_S8_fbAdj_bl_huff",
        "M3j_S32_fbAdj_bl_huff", "M4_S32_fbAdj_bl_huff",
        "M3j_S8_fbAdj_bs_zstd", "M4_S8_fbAdj_bs_zstd",
        "M4_S8_fbAdj_ord_bl_huff",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["scope", "subject", "n_blocks", "n_vals"]
        for m in csv_methods:
            header.extend([f"{m}_bytes", f"{m}_bval"])
        w.writerow(header)
        for scope_name in ("WALKING", "PERIODIC", "ALL"):
            for sid in dev_subjects:
                ref = per_subject_tables[scope_name][csv_methods[0]][sid]
                row = [scope_name, sid, ref["n_blocks"], ref["n_vals"]]
                for m in csv_methods:
                    d = per_subject_tables[scope_name][m][sid]
                    row.extend([d["total_bytes"], d["bits_per_val"]])
                w.writerow(row)
    log(f"Saved per-subject CSV: {csv_path}")

    # ------------------------------------------------------------------
    # PART C: Repeated CPU Encode & Decode+Readback Benchmarks (5 Timed Runs)
    # ------------------------------------------------------------------
    log("\n--- PART C: Repeated CPU Encode & Decode+Readback Benchmarks (5 timed passes, ALL 600 dev blocks = 12.21 MB) ---")
    N_REPS = 5
    BENCH_METHODS = [
        ("raw_bs_zstd", {"kind": "r01", "method_id": METHOD_RAW}, ENTROPY_BYTESPLIT_ZSTD, RES_XOR, "none"),
        ("raw_bl_huff", {"kind": "r01", "method_id": METHOD_RAW}, ENTROPY_BITLEN_HUFF, RES_XOR, "none"),
        ("adj_bs_zstd", {"kind": "r01", "method_id": METHOD_ADJ}, ENTROPY_BYTESPLIT_ZSTD, RES_XOR, "none"),
        ("adj_bl_huff", {"kind": "r01", "method_id": METHOD_ADJ}, ENTROPY_BITLEN_HUFF, RES_XOR, "none"),
        ("M4_S8_bl_huff", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "none"),
        ("M4_S8_fbAdj_bl_huff", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "adj"),
        ("M4_S32_fbAdj_bl_huff", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 32, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "adj"),
        ("M3_S8_bl_huff", {"kind": "r01", "method_id": METHOD_INDEP_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "none"),
        ("M3j_S8_fbAdj_bl_huff", {"kind": "indep_joint", "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "adj"),
        ("M3j_S32_fbAdj_bl_huff", {"kind": "indep_joint", "seg_len": 32, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_XOR, "adj"),
        ("M4_S8_fbAdj_bs_zstd", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BYTESPLIT_ZSTD, RES_XOR, "adj"),
        ("M4_S8_fbAdj_ord_bl_huff", {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0}, ENTROPY_BITLEN_HUFF, RES_ORD_DELTA, "adj"),
    ]

    all_xs = [x for _, x in dev_segs]
    total_raw_mb = sum(x.nbytes for x in all_xs) / (1024.0 * 1024.0)
    bench_results = {}

    for mname, mspec, ent_id, rmode, fb_mode in BENCH_METHODS:
        enc_times = []
        dec_times = []
        blobs = None
        for rep in range(N_REPS):
            t_e0 = time.perf_counter()
            cur_blobs = []
            for x in all_xs:
                b, _ = encode_with_fallback(x, mspec, ent_id, rmode, fallback_mode=fb_mode)
                cur_blobs.append(b)
            t_e1 = time.perf_counter()
            enc_times.append(t_e1 - t_e0)
            blobs = cur_blobs

            # Decode + full readback materialization (sum of array elements forces full memory read)
            t_d0 = time.perf_counter()
            readback_sink = 0.0
            decoded_list = []
            for b in blobs:
                rec = decode_block_r02(b)
                readback_sink += float(rec.sum())
                decoded_list.append(rec)
            t_d1 = time.perf_counter()
            dec_times.append(t_d1 - t_d0)

            # Bit-exact verification outside timer on EVERY rep
            for x, rec in zip(all_xs, decoded_list):
                assert verify_bit_exact(x, rec), f"Bench bit-exact failed on {mname} rep {rep}!"
                total_bit_exact_checks += 1

        tot_bytes = sum(len(b) for b in blobs)
        enc_arr = np.array(enc_times)
        dec_arr = np.array(dec_times)
        bench_results[mname] = {
            "n_reps": N_REPS,
            "raw_mb": round(total_raw_mb, 4),
            "total_bytes": int(tot_bytes),
            "bits_per_val": round(8.0 * tot_bytes / sum(x.size for x in all_xs), 5),
            "encode_sec_runs": [round(float(v), 4) for v in enc_times],
            "encode_sec_median": round(float(np.median(enc_arr)), 4),
            "encode_sec_mean": round(float(np.mean(enc_arr)), 4),
            "encode_sec_std": round(float(np.std(enc_arr)), 4),
            "encode_mb_s_median": round(float(total_raw_mb / np.median(enc_arr)), 2),
            "decode_readback_sec_runs": [round(float(v), 4) for v in dec_times],
            "decode_readback_sec_median": round(float(np.median(dec_arr)), 4),
            "decode_readback_sec_mean": round(float(np.mean(dec_arr)), 4),
            "decode_readback_sec_std": round(float(np.std(dec_arr)), 4),
            "decode_mb_s_median": round(float(total_raw_mb / np.median(dec_arr)), 2),
        }
        log(
            f"  {mname:26s} | enc={np.median(enc_arr):.4f}s ± {np.std(enc_arr):.4f}s ({total_raw_mb/np.median(enc_arr):6.2f} MB/s) | "
            f"dec+read={np.median(dec_arr):.4f}s ± {np.std(dec_arr):.4f}s ({total_raw_mb/np.median(dec_arr):6.2f} MB/s) | "
            f"{bench_results[mname]['bits_per_val']:.4f} b/val"
        )

    # Single-channel readback comparison: per-channel raw_bs_zstd & per-channel adj_bl_huff vs 6-ch block M4_S8_fbAdj_bl_huff
    log("\n--- Single-Channel Readback Cost Check (Reading Channel 0 of 6 across all 600 Dev blocks) ---")
    per_ch_raw_zstd_blobs = [encode_per_channel_raw_zstd(x) for x in all_xs]
    per_ch_adj_huff_blobs = [encode_per_channel_adj_huff(x) for x in all_xs]
    m4_6ch_blobs = [
        encode_with_fallback(
            x,
            {"kind": "r01", "method_id": METHOD_SHARED_VAR, "seg_len": 8, "lag_min": 20, "dp_c": 6.0, "dp_j": 15.0},
            ENTROPY_BITLEN_HUFF,
            RES_XOR,
            "adj",
        )[0]
        for x in all_xs
    ]
    raw_6ch_blobs = [encode_block(x, METHOD_RAW, ENTROPY_BYTESPLIT_ZSTD, RES_XOR)[0] for x in all_xs]

    single_col_bench = {}
    for label, mode_type, blist in [
        ("per_ch_raw_bs_zstd (decode ch0 only)", "per_ch", per_ch_raw_zstd_blobs),
        ("per_ch_adj_bl_huff (decode ch0 only)", "per_ch", per_ch_adj_huff_blobs),
        ("6ch_block_raw_bs_zstd (must decode 6ch)", "block6", raw_6ch_blobs),
        ("6ch_block_M4_S8_fbAdj_bl_huff (must decode 6ch)", "block6", m4_6ch_blobs),
    ]:
        t_runs = []
        tot_sz = sum(sum(len(cb) for cb in b) for b in blist) if mode_type == "per_ch" else sum(len(b) for b in blist)
        for rep in range(N_REPS):
            t_d0 = time.perf_counter()
            sink = 0.0
            recs = []
            for b in blist:
                if mode_type == "per_ch":
                    ch0 = decode_block(b[0])[0]
                else:
                    ch0 = decode_block_r02(b)[0]
                sink += float(ch0.sum())
                recs.append(ch0)
            t_d1 = time.perf_counter()
            t_runs.append(t_d1 - t_d0)
            for x, ch0 in zip(all_xs, recs):
                assert verify_bit_exact(x[0], ch0), f"Single-channel bit-exact failed for {label}!"
                total_bit_exact_checks += 1
        single_col_bench[label] = {
            "all6_total_bytes": int(tot_sz),
            "all6_bits_per_val": round(8.0 * tot_sz / sum(x.size for x in all_xs), 5),
            "read_1ch_sec_median": round(float(np.median(t_runs)), 4),
            "read_1ch_sec_std": round(float(np.std(t_runs)), 4),
            "read_1ch_runs": [round(float(v), 4) for v in t_runs],
        }
        log(
            f"  {label:48s} | all6={single_col_bench[label]['all6_bits_per_val']:.4f} b/val | "
            f"read_ch0={single_col_bench[label]['read_1ch_sec_median']:.4f}s ± {single_col_bench[label]['read_1ch_sec_std']:.4f}s"
        )

    out_obj = {
        "dataset": "UCI HAR Inertial Signals DEV split ONLY (21 subjects, 600 segments, 6 raw IMU ch, float32)",
        "total_bit_exact_assertions_passed": total_bit_exact_checks,
        "elapsed_sec": round(time.time() - t0, 2),
        "dev_probe_6vs7_and_actual_audit": probe_audit,
        "joint_path_mode_counts": joint_mode_counts,
        "scope_summaries": scope_summaries,
        "paired_subject_comparisons": paired_comparisons,
        "per_subject_tables": per_subject_tables,
        "cpu_benchmarks": bench_results,
        "single_column_readback_bench": single_col_bench,
    }
    out_path = os.path.join(RESULTS_DIR, "task2_separation_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)

    log(f"\n[DONE] Task 2 completed in {time.time() - t0:.2f}s. Total bit-exact assertions PASSED: {total_bit_exact_checks} (0 failures). Saved {out_path}")
    log_path = os.path.join(LOGS_DIR, "task2_separation_and_bench.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()

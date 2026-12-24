"""
R30 Core Codec, Loader, Masked-Viterbi Parity Checker, and Strictly Isolated Menu Codecs.

All paths are resolved relative to this script (zero hardcoded absolute paths).
Read-only reuse of R02 (Huffman SLI2), R12 (Rice-256 SLI2), R15 (FLAC L8 & Rice+Huff+FLAC),
and R08 UCI 287 raw zip. Strictly writes NOTHING outside real/r30/.
Single-threaded local CPU only.
"""

import hashlib
import io
import os
import struct
import sys
import zipfile
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numba
import numpy as np
import soundfile as sf
from numba import njit

numba.set_num_threads(1)

SCRIPT_DIR = Path(__file__).resolve().parent
R30_DIR = SCRIPT_DIR.parent
REAL_DIR = R30_DIR.parent
ROOT_DIR = REAL_DIR.parent

sys.path.insert(0, str(REAL_DIR / "r15" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r12" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "r02" / "scripts"))
sys.path.insert(0, str(REAL_DIR / "scripts"))

import r15_codecs as r15
import rice_codec as rc
import task3_eval_mitbih as r02
from slc_codecs import _viterbi_lag_path

# ---------------------------------------------------------------------------
# Frozen R30 Experiment Constants
# ---------------------------------------------------------------------------
BLOCK_T = 4096
CHEST_C = 3
CHEST_SR = 52
SEG_LEN = 32
N_SEGS = BLOCK_T // SEG_LEN  # 128
FAIR_SKIP_ROWS = 192
FAIR_SKIP_SEGS = FAIR_SKIP_ROWS // SEG_LEN  # 6 (rows 0..191; max lag 163 has full history at t>=192)
DP_C = 6.0
DP_J = 15.0

EXPECTED_CHEST_SHA256 = "4b24cd72a3279997d096f051e0e5fff34a2e6f4b0202baecbb68976237812628"

CAND_BIN = np.array([0, 1], dtype=np.int32)
WINDOWS = [
    ("W1_20_67", 20, 67),
    ("W2_68_115", 68, 115),
    ("W3_116_163", 116, 163),
]
WINDOW_CANDS = {
    name: np.concatenate([CAND_BIN, np.arange(lo, hi + 1, dtype=np.int32)])
    for name, lo, hi in WINDOWS
}
REGIMES = ["fair_skip192", "natural"]

# ---------------------------------------------------------------------------
# Dedicated, Strictly Isolated Menu Tag Tables
# ---------------------------------------------------------------------------
# Menu Family 1: Huffman + FLAC ONLY (NEVER mixed with paper's Rice-including 0x01..0x05 menu!)
HF_MODE_HUFF_BIN = 0x11
HF_MODE_FLAC_L8 = 0x12
HF_MODE_HUFF_EXP = 0x13

HUFF_FLAC_MODE_TABLE = {
    HF_MODE_HUFF_BIN: "huff_bin_32",
    HF_MODE_FLAC_L8: "flac_l8",
    HF_MODE_HUFF_EXP: "huff_exp_32",
}

# Menu Family 2 (Optional Budget Extension): Original R15 Rice + Huffman + FLAC (0x01..0x05)
RHF_MODE_HUFF_BIN = r15.MODE_HUFF_BIN   # 0x01
RHF_MODE_RICE_BIN = r15.MODE_RICE_BIN   # 0x02
RHF_MODE_FLAC_L8 = r15.MODE_FLAC_L8     # 0x03
RHF_MODE_HUFF_EXP = r15.MODE_HUFF_EXP   # 0x04
RHF_MODE_RICE_EXP = r15.MODE_RICE_EXP   # 0x05

RICE_HUFF_FLAC_MODE_TABLE = dict(r15.EXTERNAL_MODE_TABLE)


# ---------------------------------------------------------------------------
# Data Loading & Bit-Exact Assertion
# ---------------------------------------------------------------------------

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def assert_bit_exact(orig: np.ndarray, rec: np.ndarray, label: str) -> None:
    if (
        rec.dtype != np.int16
        or rec.shape != orig.shape
        or not rec.flags["C_CONTIGUOUS"]
        or orig.tobytes() != rec.tobytes()
    ):
        raise AssertionError(f"Bit-exact decode FAILED for {label}")


def load_chest_462():
    """
    Load exact UCI 287 chest workload: 15 original subjects (1..15), 462 blocks,
    shape (3, 4096) int16, sr=52. Verifies total SHA-256 and records per-block SHA-256.
    """
    uci_zip = REAL_DIR / "r08" / "data" / "uci_287_raw.zip"
    items = []
    h_all = hashlib.sha256()
    gidx = 0
    with zipfile.ZipFile(uci_zip) as z:
        for sid in range(1, 16):
            p, = [n for n in z.namelist() if Path(n).name == f"{sid}.csv"]
            with z.open(p) as f:
                arr = np.loadtxt(f, dtype=np.int16, delimiter=",", usecols=(1, 2, 3)).T
            nb = arr.shape[1] // BLOCK_T
            for j in range(nb):
                x = np.ascontiguousarray(arr[:, BLOCK_T * j : BLOCK_T * (j + 1)], dtype=np.int16)
                assert x.shape == (CHEST_C, BLOCK_T) and x.dtype == np.int16
                raw_b = x.tobytes()
                h_all.update(raw_b)
                items.append({
                    "dataset": "chest",
                    "subject": sid,
                    "block_global_idx": gidx,
                    "subject_block_idx": j,
                    "start_sample": BLOCK_T * j,
                    "sr": CHEST_SR,
                    "x": x,
                    "raw_sha256": sha256_bytes(raw_b),
                })
                gidx += 1
    assert len(items) == 462, f"Expected 462 chest blocks, got {len(items)}"
    total_sha = h_all.hexdigest()
    assert total_sha == EXPECTED_CHEST_SHA256, f"Chest SHA mismatch: {total_sha} != {EXPECTED_CHEST_SHA256}"
    return items, total_sha


# ---------------------------------------------------------------------------
# Search-Restricted Viterbi (Search Restriction ONLY; Transition Costs Unchanged)
# ---------------------------------------------------------------------------

@njit
def _viterbi_lag_path_masked_explicit(seg_costs, cand_lags, penalty_change, penalty_jump, skip_segs):
    """
    Independent reference implementation of search-restricted Viterbi DP:
      - For k < skip_segs: ONLY states j in {0, 1} (cand_lags[j] in {0, 1}) are allowed.
      - For k >= skip_segs: ALL states j in 0..M-1 are allowed.
      - Transition penalties (stay=0, |lj-li|<=2 -> penalty_change, else -> penalty_jump)
        are strictly identical to slc_codecs._viterbi_lag_path, including the jump from
        k = skip_segs - 1 (local) to k = skip_segs (long lag).
    """
    K, M = seg_costs.shape
    INF = 1.0e30
    dp = np.full((K, M), INF, dtype=np.float64)
    back = np.zeros((K, M), dtype=np.int32)

    init_limit = 2 if skip_segs > 0 else M
    for j in range(init_limit):
        dp[0, j] = float(seg_costs[0, j])

    for k in range(1, K):
        prev_limit = 2 if (k - 1) < skip_segs else M
        curr_limit = 2 if k < skip_segs else M

        best_prev_val = dp[k - 1, 0]
        best_prev_idx = 0
        for i in range(1, prev_limit):
            if dp[k - 1, i] < best_prev_val:
                best_prev_val = dp[k - 1, i]
                best_prev_idx = i

        for j in range(curr_limit):
            lj = int(cand_lags[j])
            best_c = best_prev_val + penalty_jump
            best_p = best_prev_idx

            if j < prev_limit:
                stay_c = dp[k - 1, j]
                if stay_c < best_c:
                    best_c = stay_c
                    best_p = j

            lo = max(0, j - 2)
            hi = min(prev_limit - 1, j + 2)
            for i in range(lo, hi + 1):
                if i == j:
                    continue
                if abs(lj - int(cand_lags[i])) <= 2:
                    c_drift = dp[k - 1, i] + penalty_change
                    if c_drift < best_c:
                        best_c = c_drift
                        best_p = i

            dp[k, j] = best_c + float(seg_costs[k, j])
            back[k, j] = best_p

    last_limit = 2 if (K - 1) < skip_segs else M
    best_last = 0
    best_last_val = dp[K - 1, 0]
    for j in range(1, last_limit):
        if dp[K - 1, j] < best_last_val:
            best_last_val = dp[K - 1, j]
            best_last = j

    path = np.empty(K, dtype=np.int32)
    cur = best_last
    for k in range(K - 1, -1, -1):
        path[k] = cand_lags[cur]
        cur = back[k, cur]
    return path


def solve_shared_viterbi_path(costs_sum: np.ndarray, cand_lags: np.ndarray, skip_segs: int = 0) -> np.ndarray:
    """
    Solve shared S=32 Viterbi path using unmodified slc_codecs._viterbi_lag_path.
    When skip_segs > 0 (fair_skip192: skip_segs=6), sets cost[:skip_segs, 2:] = 1e15
    so only local states {0, 1} can be selected on the first `skip_segs` segments.
    """
    if skip_segs == 0 or len(cand_lags) <= 2:
        return _viterbi_lag_path(np.ascontiguousarray(costs_sum, dtype=np.float64), cand_lags, DP_C, DP_J)
    masked = np.ascontiguousarray(costs_sum, dtype=np.float64).copy()
    masked[:skip_segs, 2:] = 1.0e15
    path = _viterbi_lag_path(masked, cand_lags, DP_C, DP_J)
    assert bool((path[:skip_segs] < 2).all()), f"Search restriction violated on first {skip_segs} segments!"
    return path


# ---------------------------------------------------------------------------
# Exact Serialization & Standalone Decoders
# ---------------------------------------------------------------------------

def encode_huff_from_path(
    x: np.ndarray,
    sh_path: np.ndarray,
    huff_d1_blob: bytes,
    huff_d2_blob: bytes,
):
    """
    Serialize one shared S=32 path under original Huffman (ENT_BITLEN_HUFF=0),
    returning pre-fallback blob, post-fallback blob, and exact component metrics.
    """
    C, T = x.shape
    K = len(sh_path)
    assert K == N_SEGS and T == BLOCK_T
    side_bytes = r02.encode_paths_u16_smart(sh_path.reshape(1, K), joint=False)
    lag_table = np.broadcast_to(sh_path.reshape(1, K), (C, K)).copy()
    d_prim = r02._apply_int_lag_predictor(x, lag_table, SEG_LEN)
    res_bytes = r02.encode_int_residuals(d_prim, r02.ENT_BITLEN_HUFF)
    hdr = struct.pack(
        "<4sBBHIHI",
        r02.MAGIC_INT,
        r02.INT_M_SHARED_VAR,
        r02.ENT_BITLEN_HUFF,
        C,
        T,
        SEG_LEN,
        len(side_bytes),
    )
    blob_pre = hdr + side_bytes + res_bytes
    blob_post = r15._select_with_fb(blob_pre, huff_d1_blob, huff_d2_blob)
    fb_code = int(blob_post[0] - 0xE0)

    if fb_code == 0:
        post_side_bytes = len(side_bytes)
        post_res_bytes = len(res_bytes)
    elif fb_code == 1:
        post_side_bytes = 0
        post_res_bytes = len(huff_d1_blob) - 18
    else:
        post_side_bytes = 0
        post_res_bytes = len(huff_d2_blob) - 18

    return {
        "blob_pre": blob_pre,
        "blob_post": blob_post,
        "pre_total_bytes": len(blob_pre),
        "pre_side_bytes": len(side_bytes),
        "pre_res_bytes": len(res_bytes),
        "side_mode": int(side_bytes[0]),
        "post_total_bytes": len(blob_post),
        "post_side_bytes": post_side_bytes,
        "post_res_bytes": post_res_bytes,
        "fb_code": fb_code,
    }


def encode_rice_from_path(
    x: np.ndarray,
    sh_path: np.ndarray,
    rice_d1_blob: bytes,
    rice_d2_blob: bytes,
):
    """
    Serialize one shared S=32 path under R12 Rice-256 (ENT_RICE_256=5, separate warmup),
    returning pre-fallback blob, post-fallback blob, and exact component metrics.
    """
    C, T = x.shape
    K = len(sh_path)
    assert K == N_SEGS and T == BLOCK_T
    side_bytes = r02.encode_paths_u16_smart(sh_path.reshape(1, K), joint=False)
    lag_table = np.broadcast_to(sh_path.reshape(1, K), (C, K)).copy()
    d_prim = r02._apply_int_lag_predictor(x, lag_table, SEG_LEN)
    blob_pre = r15._pack_sli2_rice_block(d_prim, r02.INT_M_SHARED_VAR, SEG_LEN, side_bytes)
    blob_post = r15._select_with_fb(blob_pre, rice_d1_blob, rice_d2_blob)
    fb_code = int(blob_post[0] - 0xE0)
    pre_res_bytes = len(blob_pre) - 18 - len(side_bytes)
    return {
        "blob_pre": blob_pre,
        "blob_post": blob_post,
        "pre_total_bytes": len(blob_pre),
        "pre_side_bytes": len(side_bytes),
        "pre_res_bytes": pre_res_bytes,
        "post_total_bytes": len(blob_post),
        "fb_code": fb_code,
    }


def encode_flac_l8(x: np.ndarray, sr: int = CHEST_SR) -> bytes:
    """Standalone FLAC L8 stream with complete 86B container header."""
    return r15.encode_flac_l8_block(x, sr)


def decode_flac_l8(raw: bytes) -> np.ndarray:
    return r15.decode_flac_l8_block(raw)


# ---------------------------------------------------------------------------
# Menu Family 1: Strictly Isolated Huffman + FLAC Menus (Tags 0x11/0x12/0x13)
# ---------------------------------------------------------------------------

def select_huff_flac_local_menu(blob_huff_bin_post: bytes, blob_flac: bytes):
    """
    2-way local menu {huff_bin_32, flac_l8} + 1B outer tag (0x11 / 0x12).
    Deterministic strict `<` tie-break: flac_l8 -> huff_bin_32.
    """
    best_mode = HF_MODE_FLAC_L8
    best_blob = blob_flac
    if len(blob_huff_bin_post) < len(best_blob):
        best_mode = HF_MODE_HUFF_BIN
        best_blob = blob_huff_bin_post
    min_len = min(len(blob_flac), len(blob_huff_bin_post))
    tied = [
        name
        for name, b in (("flac_l8", blob_flac), ("huff_bin_32", blob_huff_bin_post))
        if len(b) == min_len
    ]
    return bytes([best_mode]) + best_blob, best_mode, "|".join(tied)


def select_huff_flac_exp_optional_menu(
    blob_huff_bin_post: bytes,
    blob_flac: bytes,
    blob_huff_exp_post: bytes,
):
    """
    3-way optional expanded menu {huff_bin_32, flac_l8, huff_exp_32} + 1B outer tag (0x11/0x12/0x13).
    Deterministic strict `<` tie-break: flac_l8 -> huff_bin_32 -> huff_exp_32.
    """
    best_mode = HF_MODE_FLAC_L8
    best_blob = blob_flac
    if len(blob_huff_bin_post) < len(best_blob):
        best_mode = HF_MODE_HUFF_BIN
        best_blob = blob_huff_bin_post
    if len(blob_huff_exp_post) < len(best_blob):
        best_mode = HF_MODE_HUFF_EXP
        best_blob = blob_huff_exp_post
    min_len = min(len(blob_flac), len(blob_huff_bin_post), len(blob_huff_exp_post))
    tied = [
        name
        for name, b in (
            ("flac_l8", blob_flac),
            ("huff_bin_32", blob_huff_bin_post),
            ("huff_exp_32", blob_huff_exp_post),
        )
        if len(b) == min_len
    ]
    return bytes([best_mode]) + best_blob, best_mode, "|".join(tied)


def select_huff_flac_exp_replace_menu(blob_flac: bytes, blob_huff_exp_post: bytes):
    """
    2-way replacement expanded menu {huff_exp_32, flac_l8} + 1B outer tag (0x12 / 0x13).
    Deterministic strict `<` tie-break: flac_l8 -> huff_exp_32.
    """
    best_mode = HF_MODE_FLAC_L8
    best_blob = blob_flac
    if len(blob_huff_exp_post) < len(best_blob):
        best_mode = HF_MODE_HUFF_EXP
        best_blob = blob_huff_exp_post
    return bytes([best_mode]) + best_blob, best_mode


def decode_huff_flac_menu_block(blob: bytes) -> np.ndarray:
    """Standalone decoder for R30 Huffman+FLAC menus ONLY (rejects any Rice tags)."""
    if len(blob) < 2:
        raise ValueError("Truncated Huffman+FLAC menu block")
    mode = blob[0]
    mode_name = HUFF_FLAC_MODE_TABLE.get(mode)
    if mode_name is None:
        raise ValueError(f"Unknown or disallowed tag in Huffman+FLAC menu: 0x{mode:02x}")
    payload = blob[1:]
    if mode_name in ("huff_bin_32", "huff_exp_32"):
        return r02.decode_int_block(payload)
    if mode_name == "flac_l8":
        return decode_flac_l8(payload)
    raise ValueError(f"Unexpected mode_name: {mode_name}")


# ---------------------------------------------------------------------------
# Menu Family 2: Original R15 Rice + Huffman + FLAC Menus (Tags 0x01..0x05)
# ---------------------------------------------------------------------------

def select_r15_strategy_a(blob_huff_bin: bytes, blob_rice_bin: bytes, blob_flac: bytes):
    """Exact R15 Strategy A: 3-way {flac_l8, rice_bin_32, huff_bin_32} + 1B tag."""
    best_mode = RHF_MODE_FLAC_L8
    best_blob = blob_flac
    if len(blob_rice_bin) < len(best_blob):
        best_mode = RHF_MODE_RICE_BIN
        best_blob = blob_rice_bin
    if len(blob_huff_bin) < len(best_blob):
        best_mode = RHF_MODE_HUFF_BIN
        best_blob = blob_huff_bin
    return bytes([best_mode]) + best_blob, best_mode


def select_r15_strategy_b(
    blob_huff_bin: bytes,
    blob_rice_bin: bytes,
    blob_flac: bytes,
    blob_huff_exp: bytes,
    blob_rice_exp: bytes,
):
    """Exact R15 Strategy B: 5-way {flac_l8, rice_bin_32, huff_bin_32, rice_exp_32, huff_exp_32} + 1B tag."""
    best_mode = RHF_MODE_FLAC_L8
    best_blob = blob_flac
    if len(blob_rice_bin) < len(best_blob):
        best_mode = RHF_MODE_RICE_BIN
        best_blob = blob_rice_bin
    if len(blob_huff_bin) < len(best_blob):
        best_mode = RHF_MODE_HUFF_BIN
        best_blob = blob_huff_bin
    if len(blob_rice_exp) < len(best_blob):
        best_mode = RHF_MODE_RICE_EXP
        best_blob = blob_rice_exp
    if len(blob_huff_exp) < len(best_blob):
        best_mode = RHF_MODE_HUFF_EXP
        best_blob = blob_huff_exp
    return bytes([best_mode]) + best_blob, best_mode


def decode_r15_menu_block(blob: bytes) -> np.ndarray:
    """Standalone decoder for R15 Rice+Huffman+FLAC menus (tags 0x01..0x05)."""
    return r15.decode_strategy_block(blob, mode_table=RICE_HUFF_FLAC_MODE_TABLE)


# ---------------------------------------------------------------------------
# Path Diagnostics Helpers
# ---------------------------------------------------------------------------

def summarize_path_usage(sh_path: np.ndarray, lo: int, hi: int, fb_code: int) -> dict:
    """Compute exact pre-fallback and post-fallback lag usage statistics for one 128-segment path."""
    n_seg_d2 = int((sh_path == 0).sum())
    n_seg_d1 = int((sh_path == 1).sum())
    long_mask = sh_path >= 2
    n_seg_long_pre = int(long_mask.sum())
    n_seg_long_first6 = int((sh_path[:FAIR_SKIP_SEGS] >= 2).sum())
    n_seg_long_after6 = int((sh_path[FAIR_SKIP_SEGS:] >= 2).sum())
    n_switches = int((sh_path[1:] != sh_path[:-1]).sum())

    if n_seg_long_pre > 0:
        long_vals = sh_path[long_mask]
        assert int(long_vals.min()) >= lo and int(long_vals.max()) <= hi, (
            f"Path contains out-of-window lag outside [{lo}, {hi}]"
        )
        uniq, cnts = np.unique(long_vals, return_counts=True)
        n_distinct_long = int(len(uniq))
        top_long_lag = int(uniq[int(np.argmax(cnts))])
        min_long_lag = int(long_vals.min())
        med_long_lag = float(np.median(long_vals))
        max_long_lag = int(long_vals.max())
    else:
        n_distinct_long = 0
        top_long_lag = -1
        min_long_lag = -1
        med_long_lag = -1.0
        max_long_lag = -1

    n_seg_long_post = n_seg_long_pre if fb_code == 0 else 0
    return {
        "n_switches": n_switches,
        "n_seg_d2": n_seg_d2,
        "n_seg_d1": n_seg_d1,
        "n_seg_long_pre": n_seg_long_pre,
        "n_seg_long_first6": n_seg_long_first6,
        "n_seg_long_after6": n_seg_long_after6,
        "n_seg_long_post": n_seg_long_post,
        "used_long_pre": int(n_seg_long_pre > 0),
        "used_long_post": int(n_seg_long_post > 0),
        "n_distinct_long_pre": n_distinct_long,
        "top_long_lag_pre": top_long_lag,
        "min_long_lag_pre": min_long_lag,
        "med_long_lag_pre": med_long_lag,
        "max_long_lag_pre": max_long_lag,
    }

"""Stage 2: Verify 3-column (C=3) compatibility of R02 codec & ecg_control path decoding; run full regression tests."""
import csv
import json
import os
import struct
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

R08_DIR = Path(__file__).resolve().parents[1]
REAL_DIR = R08_DIR.parent
R02_SCRIPTS = REAL_DIR / "r02" / "scripts"
sys.path.insert(0, str(R02_SCRIPTS))

import task3_eval_mitbih as r02

CSV_DIR = R08_DIR / "data" / "extracted" / "Activity Recognition from Single Chest-Mounted Accelerometer"
RESULTS_DIR = R08_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_first_block(sid: int, block_idx: int = 0) -> np.ndarray:
    rows = []
    start = block_idx * 4096
    end = start + 4096
    with open(CSV_DIR / f"{sid}.csv", "r", encoding="utf-8") as f:
        for i, r in enumerate(csv.reader(f)):
            if i < start:
                continue
            if i >= end:
                break
            rows.append((int(r[1]), int(r[2]), int(r[3])))
    arr = np.array(rows, dtype=np.int16).T  # (3, 4096)
    return np.ascontiguousarray(arr)


def main():
    t0 = time.time()
    rng = np.random.default_rng(287)
    K = 128
    report = {"r02_path_modes_seen": {}, "path_tests": [], "real_block_tests": [], "ecg_control_hardcoded_p2_check": None}

    # 1. Synthetic stress tests for encode_paths_u16_smart / decode_paths_u16_smart with P=1 and P=3
    test_cases = [
        ("P1_const0", np.zeros((1, K), dtype=np.int32), False),
        ("P1_binary_alt", (np.arange(K) % 2).reshape(1, K).astype(np.int32), False),
        ("P1_long_smooth", np.clip(40 + np.cumsum(rng.integers(-1, 2, size=K)), 20, 67).reshape(1, K).astype(np.int32), False),
        ("P1_large_jumps", rng.choice([0, 1, 20, 67, 250, 460], size=(1, K)).astype(np.int32), False),
        ("P3_const0_joint", np.zeros((3, K), dtype=np.int32), True),
        ("P3_binary_shared_joint", np.tile((np.arange(K) % 2), (3, 1)).astype(np.int32), True),
        ("P3_binary_indep_joint", rng.integers(0, 2, size=(3, K), dtype=np.int32), True),
        ("P3_long_correlated_joint", np.vstack([
            np.full(K, 35, dtype=np.int32),
            np.full(K, 35, dtype=np.int32) + rng.integers(-2, 3, size=K),
            np.full(K, 35, dtype=np.int32) + rng.integers(-2, 3, size=K),
        ]).astype(np.int32), True),
        ("P3_long_mixed_joint", rng.choice([0, 1, 20, 35, 50, 67], size=(3, K)).astype(np.int32), True),
        ("P3_huge_jumps_escapes_joint", rng.choice([0, 1, 200, 460, 1000], size=(3, K)).astype(np.int32), True),
        ("P3_high_entropy_joint", rng.integers(0, 500, size=(3, K), dtype=np.int32), True),
        ("P3_nonjoint", rng.choice([0, 1, 20, 67, 300], size=(3, K)).astype(np.int32), False),
        # Trigger mode 3 with escapes in dev (ch1, ch2 differ from ch0 by > 126)
        ("P3_mode3_dev_escapes", np.vstack([
            np.full(K, 1, dtype=np.int32),
            np.where(np.arange(K) % 16 == 0, 300, 1),
            np.where(np.arange(K) % 20 == 0, 400, 1),
        ]).astype(np.int32), True),
        # Trigger mode 4 with temporal escapes (>126)
        ("P3_mode4_dt_escapes", np.tile(np.where(np.arange(K) % 10 == 0, 300, 1), (3, 1)).astype(np.int32), True),
    ]

    modes_seen = set()
    for name, paths, joint in test_cases:
        P = paths.shape[0]
        blob = r02.encode_paths_u16_smart(paths, joint=joint)
        mode = int(blob[0])
        modes_seen.add(mode)
        dec = r02.decode_paths_u16_smart(blob, P, K, joint=joint)
        ok = (dec.shape == paths.shape) and np.array_equal(dec, paths)
        assert ok, f"Path roundtrip FAILED on {name} (mode={mode})!"
        report["path_tests"].append({"name": name, "P": P, "K": K, "joint": joint, "selected_mode": mode, "bytes": len(blob), "ok": ok})
        print(f"  [PASS] {name:28s} | P={P} joint={str(joint):5s} | mode={mode} | bytes={len(blob):4d}", flush=True)

    # 2. Explicitly test ALL 5 individual path modes (0,1,2,3,4) on P=3 by inspecting decoded match
    # Verify mode 1, 2, 3, 4, 0 explicitly by constructing exact encoded buffers matching task3_eval_mitbih
    print("\n--- Testing all 5 modes (0..4) explicitly for P=3, K=128 ---", flush=True)
    p3_sample = np.vstack([
        np.clip(30 + np.cumsum(rng.integers(-1, 2, size=K)), 20, 67),
        np.clip(32 + np.cumsum(rng.integers(-1, 2, size=K)), 20, 67),
        np.clip(28 + np.cumsum(rng.integers(-1, 2, size=K)), 20, 67),
    ]).astype(np.int32)
    p3_esc = p3_sample.copy()
    p3_esc[1, 10] = 300
    p3_esc[2, 50] = 450

    from compression import zstd as std_zstd
    from slc_codecs import huff_encode_u8

    def test_forced_modes(paths, tag):
        P, K_ = paths.shape
        # Mode 0
        b0 = b"\x00" + std_zstd.compress(np.ascontiguousarray(paths.T, dtype=np.uint16).tobytes(), level=3)
        assert np.array_equal(r02.decode_paths_u16_smart(b0, P, K_, joint=True), paths)
        # Mode 1 (joint=True and joint=False)
        init_b = paths[:, 0].astype(np.uint16).tobytes()
        dt = (paths[:, 1:] - paths[:, :-1]).astype(np.int16)
        b1_j = b"\x01" + init_b + std_zstd.compress(np.ascontiguousarray(dt.T, dtype=np.int16).tobytes(), level=3)
        assert np.array_equal(r02.decode_paths_u16_smart(b1_j, P, K_, joint=True), paths)
        b1_nj = b"\x01" + init_b + std_zstd.compress(np.ascontiguousarray(dt, dtype=np.int16).tobytes(), level=3)
        assert np.array_equal(r02.decode_paths_u16_smart(b1_nj, P, K_, joint=False), paths)
        # Mode 2 (when |dt|<=127)
        if int(np.max(np.abs(dt))) <= 127:
            d32 = dt.reshape(-1).astype(np.int32)
            zz = ((d32 << 1) ^ (d32 >> 31)).astype(np.uint8)
            b2 = b"\x02" + init_b + huff_encode_u8(zz)
            assert np.array_equal(r02.decode_paths_u16_smart(b2, P, K_, joint=True), paths)
        # Mode 4
        d_flat = dt.reshape(-1).astype(np.int32)
        sym = np.empty(len(d_flat), dtype=np.uint8)
        escs = []
        for i, v in enumerate(d_flat):
            if -126 <= v <= 126:
                sym[i] = np.uint8((v << 1) ^ (v >> 31))
            else:
                sym[i] = 255
                escs.append(int(v))
        h_sym = huff_encode_u8(sym)
        b4 = b"\x04" + init_b + struct.pack("<H", len(h_sym)) + h_sym + np.array(escs, dtype=np.int16).tobytes()
        assert np.array_equal(r02.decode_paths_u16_smart(b4, P, K_, joint=True), paths)
        # Mode 3
        base_b = r02.encode_paths_u16_smart(paths[0:1, :], joint=False)
        dev = (paths[1:, :] - paths[0:1, :]).astype(np.int16)
        dev_flat = dev.reshape(-1).astype(np.int32)
        sym3 = np.empty(len(dev_flat), dtype=np.uint8)
        escs3 = []
        for i, v in enumerate(dev_flat):
            if -126 <= v <= 126:
                sym3[i] = np.uint8((v << 1) ^ (v >> 31))
            else:
                sym3[i] = 255
                escs3.append(int(v))
        h_dev = huff_encode_u8(sym3)
        b3 = b"\x03" + struct.pack("<HH", len(base_b), len(h_dev)) + base_b + h_dev + np.array(escs3, dtype=np.int16).tobytes()
        assert np.array_equal(r02.decode_paths_u16_smart(b3, P, K_, joint=True), paths)
        print(f"  [PASS] All forced modes (0,1,2/4,3) exact roundtrip on {tag} (P={P}, K={K_})", flush=True)

    test_forced_modes(p3_sample, "p3_sample_no_escape")
    test_forced_modes(p3_esc, "p3_sample_with_escapes")

    # 3. Test real UCI 287 3-column blocks & audit/ecg_control.py path verification method
    print("\n--- Testing real UCI 287 (3, 4096) blocks & ecg_control.py verification method ---", flush=True)
    ecg_p2_failed = False
    ecg_p2_error = None
    for sid, bidx in [(1, 0), (1, 10), (2, 5), (6, 10), (13, 0)]:
        x = load_first_block(sid, bidx)
        assert x.shape == (3, 4096) and x.dtype == np.int16
        for mode, mid in [("shared", r02.INT_M_SHARED_VAR), ("joint", r02.INT_M_INDEP_JOINT)]:
            for cname, lo, hi in [("binary", 0, 1), ("long", 20, 67)]:
                blob, bd = r02.encode_int_block_fb(
                    x, mid, r02.ENT_BITLEN_HUFF, fb_mode="d1_d2",
                    seg_len=32, lag_min=lo, lag_max=hi, dp_c=6.0, dp_j=15.0, include_delta2_in_cand=True,
                )
                y = r02.decode_int_block(blob)
                assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
                hdr = struct.unpack("<4sBBHIHI", blob[1:19])
                magic, m_id, ent_id, C_hdr, T_hdr, seg_len_hdr, side_len = hdr
                assert C_hdr == 3 and T_hdr == 4096 and seg_len_hdr == 32
                nlong = 0
                if blob[0] == 0xE0:
                    # Correct generalized P = 1 if shared else C_hdr (=3)
                    P_corr = 1 if mode == "shared" else C_hdr
                    a = r02.decode_paths_u16_smart(blob[19:19 + side_len], P_corr, T_hdr // seg_len_hdr, joint=(mode == "joint"))
                    assert ((a <= 1) | ((a >= lo) & (a <= hi))).all()
                    nlong = int((a > 1).sum())
                    # Check what audit/ecg_control.py's hardcoded P=2 does on joint C=3
                    if mode == "joint" and not ecg_p2_failed:
                        try:
                            a_p2 = r02.decode_paths_u16_smart(blob[19:19 + side_len], 2, T_hdr // seg_len_hdr, joint=True)
                            ecg_p2_error = f"Returned wrong shape {a_p2.shape} instead of (3, 128) (silent truncation/corruption)"
                            ecg_p2_failed = True
                        except Exception as e:
                            ecg_p2_error = f"{type(e).__name__}: {e}"
                            ecg_p2_failed = True
                report["real_block_tests"].append({
                    "subject": sid, "block_idx": bidx, "mode": mode, "cand": cname,
                    "sel_code": int(blob[0]), "total_bytes": len(blob), "side_bytes": side_len, "nlong": nlong,
                })
        print(f"  [PASS] Real block subj={sid:2d} blk={bidx:2d}: all 4 modes bit-exact + path-verified", flush=True)

    report["r02_path_modes_seen"] = sorted(modes_seen)
    report["r02_codec_c3_compatible"] = True
    report["ecg_control_hardcoded_p2_check"] = {
        "hardcoded_p2_incompatible_on_c3": ecg_p2_failed,
        "observed_failure": ecg_p2_error,
        "fix_in_r08": "Pass dynamic P = 1 if mode == 'shared' else C_hdr (C_hdr=3 from SLI2 header) instead of ecg_control.py line 20's hardcoded `2`.",
    }
    report["elapsed_sec"] = round(time.time() - t0, 2)

    out_path = RESULTS_DIR / "compat_3col_regression.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] 3-column regression passed! R02 codec C=3 compatible=True; ecg_control hardcoded P=2 failure confirmed: {ecg_p2_error}")


if __name__ == "__main__":
    main()

"""
R25 Independent Integrity & Offline-Replay Readiness Verifier.

Checks:
  1. Zero hardcoded absolute paths in real/r25/scripts/*.py.
  2. Exact row counts, bit_exact_ok==1, byte-accounting & tie-breaking invariants across all CSVs.
  3. Direct re-encoding and SHA-256 bitstream replay check on stratified blocks from all 3 datasets
     (including packed binary 0x10, packed chest 0x11, packed ECG 0x12, legacy modes, and fallbacks).
  4. Exact match of deliverables_sha256.csv for every recorded file.

Usage (from repo or offline-package root):
  python -X utf8 real/r25/scripts/verify_r25.py
"""

import csv
import hashlib
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

SCRIPT_DIR = Path(__file__).resolve().parent
R25_DIR = SCRIPT_DIR.parent
RESULTS_DIR = R25_DIR / "results"
ROOT_DIR = R25_DIR.parent.parent

sys.path.insert(0, str(SCRIPT_DIR))
import r25_packed_codec as rc25
import run_r25_packed_paths as rr25


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_no_hardcoded_paths():
    for pyf in sorted(SCRIPT_DIR.glob("*.py")):
        if pyf.name == Path(__file__).name:
            continue
        txt = pyf.read_text(encoding="utf-8")
        for forbidden in ("D:/paper", "D:\\paper", "C:\\Users", "C:/Users"):
            assert forbidden not in txt, f"Hardcoded path {forbidden!r} found in {pyf.name}"
    print("[PASS] 0 hardcoded absolute paths in R25 scripts")


def check_csv_invariants(path: Path, expected_rows: int):
    cnt = 0
    seen_modes = set()
    tie_kept_old = 0
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cnt += 1
            assert int(r["bit_exact_ok"]) == 1
            d1 = int(r["huff_d1_bytes"])
            d2 = int(r["huff_d2_bytes"])
            K = int(r["K"])
            assert K == 4096 // int(r["seg_len"])

            for pfx in ("bin", "exp"):
                old_s = int(r[f"{pfx}_old_side_bytes"])
                pack_s = int(r[f"{pfx}_pack_cand_bytes"])
                new_s = int(r[f"{pfx}_new_pre_side_bytes"])
                used_p = int(r[f"{pfx}_used_packed"])
                res_b = int(r[f"{pfx}_res_bytes"])
                n_long = int(r[f"{pfx}_n_long"])
                ptype = r[f"{pfx}_path_type"]
                pmode = int(r[f"{pfx}_pack_cand_mode"])
                nmode = int(r[f"{pfx}_new_side_mode"])
                omode = int(r[f"{pfx}_old_side_mode"])
                seen_modes.add(nmode)

                # Path type & mode rule
                if n_long == 0:
                    assert ptype == "binary_0_1" and pmode == rc25.MODE_PACK_BIN
                    assert pack_s == 1 + (K + 7) // 8
                else:
                    assert ptype == "long_lag" and pmode in (rc25.MODE_PACK_IDX_CHEST, rc25.MODE_PACK_IDX_ECG)
                    bits = 6 if pmode == rc25.MODE_PACK_IDX_CHEST else 9
                    assert pack_s == 1 + (K * bits + 7) // 8

                # Shortest path selection with tie-keep-old
                if pack_s < old_s:
                    assert used_p == 1 and new_s == pack_s and nmode == pmode
                else:
                    assert used_p == 0 and new_s == old_s and nmode == omode
                    if pack_s == old_s:
                        tie_kept_old += 1

                # Pre/post total & fallback arithmetic
                old_pre = int(r[f"{pfx}_old_pre_total_bytes"])
                new_pre = int(r[f"{pfx}_new_pre_total_bytes"])
                old_post = int(r[f"{pfx}_old_post_total_bytes"])
                new_post = int(r[f"{pfx}_new_post_total_bytes"])
                assert old_pre == 18 + old_s + res_b
                assert new_pre == 18 + new_s + res_b
                assert old_post == 1 + min(old_pre, d1, d2)
                assert new_post == 1 + min(new_pre, d1, d2)

    assert cnt == expected_rows, f"{path.name}: got {cnt} rows, expected {expected_rows}"
    print(f"[PASS] {path.name}: {cnt:,} rows verified | tie_kept_old={tie_kept_old:,} | new_modes={sorted(seen_modes)}")


def spot_replay_bitstreams():
    """Independently re-run serialization+decode on representative blocks and match CSV SHA-256 exactly."""
    chest_items, _ = rr25.load_chest_r22()
    ecg41_items, _ = rr25.load_ecg41_r22()
    ecg3_items, _, _ = rr25.load_ecg3_orig()

    # Load CSV lookup maps
    def load_map(p: Path):
        m = {}
        with p.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                m[(int(r["block_global_idx"]), int(r["seg_len"]))] = r
        return m

    cm = load_map(RESULTS_DIR / "r25_chest_per_block_all10.csv")
    em = load_map(RESULTS_DIR / "r25_ecg41_per_block_all10.csv")
    e3m = load_map(RESULTS_DIR / "r25_ecg3_orig_s32_per_block.csv")

    # Find specific blocks that exercise mode 0x10, 0x11, 0x12, fallback flips, and ECG-3 wins->losses
    ecg_mode12_keys = [k for k, r in em.items() if int(r["exp_new_side_mode"]) == 0x12]
    chest_mode11_keys = [k for k, r in cm.items() if int(r["exp_new_side_mode"]) == 0x11 and k[1] == 32][:3]
    chest_s8_keys = [(0, 8), (200, 8), (350, 8)]
    ecg_s16_keys = [(0, 16), (1210, 16)]
    ecg3_keys = [(16, 32), (66, 32), (91, 32)]  # rec 200 blk 16, rec 205 blk 2, rec 205 blk 27

    checks = 0
    for items, cmap, keys in [
        (chest_items, cm, chest_mode11_keys + chest_s8_keys),
        (ecg41_items, em, ecg_mode12_keys + ecg_s16_keys),
        (ecg3_items, e3m, ecg3_keys),
    ]:
        for bidx, slen in keys:
            rows, _ = rr25.evaluate_block_intervals(items[bidx], [slen])
            row = rows[0]
            ref = cmap[(bidx, slen)]
            for hcol in (
                "raw_sha256",
                "bin_old_post_sha256",
                "bin_new_pre_sha256",
                "bin_new_post_sha256",
                "exp_old_post_sha256",
                "exp_new_pre_sha256",
                "exp_new_post_sha256",
            ):
                assert row[hcol] == ref[hcol], f"SHA mismatch {hcol} on blk={bidx} S={slen}"
            checks += 1
    print(f"[PASS] Bitstream SHA-256 live replay matched on {checks} stratified cases (incl. 0x10, 0x11, 0x12, ECG-3)")


def check_sha_manifest():
    mpath = RESULTS_DIR / "deliverables_sha256.csv"
    n = 0
    with mpath.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = ROOT_DIR / r["relative_path"]
            assert p.exists(), f"Missing manifest file: {r['relative_path']}"
            assert p.stat().st_size == int(r["bytes"])
            assert sha256_file(p) == r["sha256"], f"SHA mismatch: {r['relative_path']}"
            n += 1
    print(f"[PASS] deliverables_sha256.csv verified ({n}/{n} files exact SHA-256 match)")


def main():
    check_no_hardcoded_paths()
    check_csv_invariants(RESULTS_DIR / "r25_chest_s32_per_block.csv", 462)
    check_csv_invariants(RESULTS_DIR / "r25_ecg41_s32_per_block.csv", 1312)
    check_csv_invariants(RESULTS_DIR / "r25_ecg3_orig_s32_per_block.csv", 96)
    check_csv_invariants(RESULTS_DIR / "r25_chest_per_block_all10.csv", 4620)
    check_csv_invariants(RESULTS_DIR / "r25_ecg41_per_block_all10.csv", 13120)
    spot_replay_bitstreams()
    check_sha_manifest()
    print("[ALL R25 INTEGRITY CHECKS PASSED]")


if __name__ == "__main__":
    main()

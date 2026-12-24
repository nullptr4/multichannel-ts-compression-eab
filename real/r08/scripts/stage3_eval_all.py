"""Stage 3a: Staged per-subject evaluation of all 15 UCI 287 subjects (462 blocks) using read-only R02 codec & ecg_control verification."""
import csv
import json
import os
import struct
import sys
import time
from collections import Counter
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
CKPT_DIR = RESULTS_DIR / "per_subject_checkpoints"
LOGS_DIR = R08_DIR / "logs"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

BLOCK_LEN = 4096
SEG_LEN = 32
K_SEGS = BLOCK_LEN // SEG_LEN  # 128
DP_C = 6.0
DP_J = 15.0

SCHEMES = [
    ("S_binary", "shared", "binary", r02.INT_M_SHARED_VAR, 0, 1),
    ("J_binary", "joint", "binary", r02.INT_M_INDEP_JOINT, 0, 1),
    ("S_long", "shared", "long", r02.INT_M_SHARED_VAR, 20, 67),
    ("J_long", "joint", "long", r02.INT_M_INDEP_JOINT, 20, 67),
]

WIDE_HEADER = [
    "subject", "block_idx", "start_row", "end_row_excl", "raw_bytes", "n_vals", "majority_label",
    "d1_bytes", "d2_bytes", "base_bytes", "base_winner",
]
for sname, _, _, _, _, _ in SCHEMES:
    WIDE_HEADER.extend([
        f"{sname}_total_bytes",
        f"{sname}_selector_bytes",
        f"{sname}_header_bytes",
        f"{sname}_side_bytes",
        f"{sname}_residual_bytes",
        f"{sname}_sel_code",
        f"{sname}_fell_back",
        f"{sname}_path_mode",
        f"{sname}_n_seg_total",
        f"{sname}_n_seg_lag0",
        f"{sname}_n_seg_lag1",
        f"{sname}_n_seg_long",
    ])
WIDE_HEADER.extend([
    "pooled_binary_bytes",
    "pooled_binary_winner",
    "pooled_union_bytes",
    "pooled_union_winner",
    "primary_saving_bytes",
    "S_union_bytes",
    "S_union_saving_bytes",
    "J_union_bytes",
    "J_union_saving_bytes",
])


def load_subject_arrays(sid: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys, zs, labs = [], [], [], []
    with open(CSV_DIR / f"{sid}.csv", "r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if not r:
                continue
            xs.append(int(r[1]))
            ys.append(int(r[2]))
            zs.append(int(r[3]))
            labs.append(int(r[4]))
    sig = np.vstack([
        np.array(xs, dtype=np.int16),
        np.array(ys, dtype=np.int16),
        np.array(zs, dtype=np.int16),
    ])
    return np.ascontiguousarray(sig), np.array(labs, dtype=np.int32)


def main():
    t0 = time.time()
    manifest = json.loads((RESULTS_DIR / "blocks_manifest.json").read_text(encoding="utf-8"))
    per_subj_expected = {int(k): int(v) for k, v in manifest["per_subject_block_counts"].items()}

    # JIT warmup on synthetic (3, 4096) int16 array
    _dummy = np.zeros((3, BLOCK_LEN), dtype=np.int16)
    for _, _, _, mid, lo, hi in SCHEMES:
        _b, _ = r02.encode_int_block_fb(
            _dummy, mid, r02.ENT_BITLEN_HUFF, fb_mode="d1_d2",
            seg_len=SEG_LEN, lag_min=lo, lag_max=hi, dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True,
        )
        _y = r02.decode_int_block(_b)
        assert _dummy.tobytes() == _y.tobytes()
    print(f"[INFO] Numba JIT warmup complete ({time.time()-t0:.2f}s)", flush=True)

    total_bitexact_assertions = 0
    total_path_assertions = 0
    all_wide_rows = []
    all_long_rows = []

    for sid in range(1, 16):
        expected_nb = per_subj_expected[sid]
        ckpt_path = CKPT_DIR / f"subj_{sid:02d}.csv"
        t_s = time.time()

        if ckpt_path.exists():
            with open(ckpt_path, "r", encoding="utf-8", newline="") as f:
                existing = list(csv.DictReader(f))
            if len(existing) == expected_nb:
                print(f"[RESUME] Subj {sid:2d}: loaded existing checkpoint ({expected_nb} blocks)", flush=True)
                for row_dict in existing:
                    all_wide_rows.append([row_dict[col] for col in WIDE_HEADER])
                continue

        sig, labs = load_subject_arrays(sid)
        n_rows = sig.shape[1]
        nb = n_rows // BLOCK_LEN
        assert nb == expected_nb, f"Subj {sid}: block count mismatch {nb} vs {expected_nb}"

        subj_rows = []
        for bi in range(nb):
            st = bi * BLOCK_LEN
            ed = st + BLOCK_LEN
            x = np.ascontiguousarray(sig[:, st:ed], dtype=np.int16)
            assert x.shape == (3, BLOCK_LEN) and x.dtype == np.int16
            maj_lab = Counter(labs[st:ed].tolist()).most_common(1)[0][0]

            # Baseline B: delta1 vs delta2 + 1B selector (identical to audit/ecg_control.py)
            b_d1, bd_d1 = r02.encode_int_block(x, r02.INT_M_DELTA1, r02.ENT_BITLEN_HUFF)
            y_d1 = r02.decode_int_block(b_d1)
            assert x.dtype == y_d1.dtype and x.shape == y_d1.shape and x.tobytes() == y_d1.tobytes()
            total_bitexact_assertions += 1

            b_d2, bd_d2 = r02.encode_int_block(x, r02.INT_M_DELTA2, r02.ENT_BITLEN_HUFF)
            y_d2 = r02.decode_int_block(b_d2)
            assert x.dtype == y_d2.dtype and x.shape == y_d2.shape and x.tobytes() == y_d2.tobytes()
            total_bitexact_assertions += 1

            d1_len = len(b_d1)
            d2_len = len(b_d2)
            base_bytes = 1 + min(d1_len, d2_len)
            base_winner = "d1" if d1_len <= d2_len else "d2"

            row = [sid, bi, st, ed, int(x.nbytes), int(x.size), int(maj_lab), d1_len, d2_len, base_bytes, base_winner]
            scheme_sizes = {}

            for sname, mode, cset, mid, lo, hi in SCHEMES:
                blob, bd = r02.encode_int_block_fb(
                    x, mid, r02.ENT_BITLEN_HUFF, fb_mode="d1_d2",
                    seg_len=SEG_LEN, lag_min=lo, lag_max=hi, dp_c=DP_C, dp_j=DP_J, include_delta2_in_cand=True,
                )
                y = r02.decode_int_block(blob)
                assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), (
                    f"Bit-exact FAILED on subj={sid} blk={bi} scheme={sname}"
                )
                total_bitexact_assertions += 1

                # Parse SLI2 header & verify full byte accounting + ecg_control path assertions
                sel_code = int(blob[0])
                assert sel_code in (0xE0, 0xE1, 0xE2)
                magic, m_id_h, ent_id_h, C_h, T_h, seg_len_h, side_len = struct.unpack("<4sBBHIHI", blob[1:19])
                assert magic == b"SLI2" and C_h == 3 and T_h == BLOCK_LEN and seg_len_h == SEG_LEN
                assert side_len == bd["side_bytes"]
                assert len(blob) == bd["total_bytes"] == (1 + 18 + side_len + bd["residual_bytes"])

                n_seg_tot = K_SEGS if mode == "shared" else (C_h * K_SEGS)
                if sel_code == 0xE0:
                    P_dec = 1 if mode == "shared" else C_h
                    a = r02.decode_paths_u16_smart(blob[19:19 + side_len], P_dec, K_SEGS, joint=(mode == "joint"))
                    assert a.shape == (P_dec, K_SEGS)
                    # Strict candidate-set membership assertion (same as audit/ecg_control.py)
                    assert ((a <= 1) | ((a >= lo) & (a <= hi))).all(), (
                        f"Out-of-candidate lag detected on subj={sid} blk={bi} {sname}: {np.unique(a)}"
                    )
                    if cset == "binary":
                        assert (a <= 1).all(), f"Binary scheme used lag>1 on subj={sid} blk={bi} {sname}"
                    total_path_assertions += 1
                    path_mode = int(blob[19])
                    n_lag0 = int((a == 0).sum())
                    n_lag1 = int((a == 1).sum())
                    n_long = int((a > 1).sum())
                else:
                    assert side_len == 0
                    path_mode = -1
                    n_lag0 = 0
                    n_lag1 = 0
                    n_long = 0

                scheme_sizes[sname] = len(blob)
                row.extend([
                    len(blob),
                    bd["selector_bytes"],
                    bd["header_bytes"],
                    side_len,
                    bd["residual_bytes"],
                    sel_code,
                    bd["fell_back"],
                    path_mode,
                    n_seg_tot,
                    n_lag0,
                    n_lag1,
                    n_long,
                ])

            sb_sz = scheme_sizes["S_binary"]
            jb_sz = scheme_sizes["J_binary"]
            sl_sz = scheme_sizes["S_long"]
            jl_sz = scheme_sizes["J_long"]

            p_bin = min(sb_sz, jb_sz)
            p_bin_win = "S_binary" if sb_sz <= jb_sz else "J_binary"

            all_4 = [("S_binary", sb_sz), ("J_binary", jb_sz), ("S_long", sl_sz), ("J_long", jl_sz)]
            p_uni_win, p_uni = min(all_4, key=lambda kv: kv[1])
            prim_sav = p_bin - p_uni

            s_uni = min(sb_sz, sl_sz)
            j_uni = min(jb_sz, jl_sz)

            row.extend([
                p_bin, p_bin_win, p_uni, p_uni_win, prim_sav,
                s_uni, sb_sz - s_uni, j_uni, jb_sz - j_uni,
            ])
            subj_rows.append(row)

        # Atomic checkpoint save for subject
        tmp_path = CKPT_DIR / f"subj_{sid:02d}.csv.tmp"
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(WIDE_HEADER)
            w.writerows(subj_rows)
        os.replace(tmp_path, ckpt_path)

        all_wide_rows.extend(subj_rows)
        s_bin_sum = sum(r[WIDE_HEADER.index("pooled_binary_bytes")] for r in subj_rows)
        s_uni_sum = sum(r[WIDE_HEADER.index("pooled_union_bytes")] for r in subj_rows)
        s_sav_pct = 100.0 * (s_bin_sum - s_uni_sum) / s_bin_sum
        print(
            f"[DONE] Subj {sid:2d} | blocks={nb:2d} | pooled_bin={s_bin_sum:7d} B | pooled_union={s_uni_sum:7d} B | "
            f"saving={s_bin_sum-s_uni_sum:4d} B ({s_sav_pct:.4f}%) | {time.time()-t_s:.2f}s",
            flush=True,
        )

    # Save merged per_block_metrics.csv and ecg_control-style per_block_long.csv
    wide_path = RESULTS_DIR / "per_block_metrics.csv"
    with open(wide_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(WIDE_HEADER)
        w.writerows(all_wide_rows)

    # Build long-format CSV matching audit/ecg_control.csv schema
    idx_map = {col: i for i, col in enumerate(WIDE_HEADER)}
    long_path = RESULTS_DIR / "per_block_long.csv"
    with open(long_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "block", "mode", "set", "base", "size", "side", "used_lags_gt1", "fell_back", "sel_code"])
        for r in all_wide_rows:
            for sname, mode, cset, _, _, _ in SCHEMES:
                w.writerow([
                    r[idx_map["subject"]],
                    r[idx_map["block_idx"]],
                    mode,
                    cset,
                    r[idx_map["base_bytes"]],
                    r[idx_map[f"{sname}_total_bytes"]],
                    r[idx_map[f"{sname}_side_bytes"]],
                    r[idx_map[f"{sname}_n_seg_long"]],
                    r[idx_map[f"{sname}_fell_back"]],
                    r[idx_map[f"{sname}_sel_code"]],
                ])

    audit_log = {
        "total_blocks": len(all_wide_rows),
        "total_bitexact_assertions_passed": total_bitexact_assertions,
        "total_nonfallback_path_assertions_passed": total_path_assertions,
        "elapsed_sec": round(time.time() - t0, 2),
        "wide_csv": str(wide_path.relative_to(R08_DIR)).replace("\\", "/"),
        "long_csv": str(long_path.relative_to(R08_DIR)).replace("\\", "/"),
    }
    (RESULTS_DIR / "eval_assertions.json").write_text(json.dumps(audit_log, indent=2), encoding="utf-8")
    print(
        f"\n[COMPLETE] All {len(all_wide_rows)} blocks evaluated in {time.time()-t0:.2f}s | "
        f"bit-exact assertions passed={total_bitexact_assertions} (0 failures) | "
        f"path candidate-set assertions passed={total_path_assertions} (0 failures)",
        flush=True,
    )


if __name__ == "__main__":
    main()

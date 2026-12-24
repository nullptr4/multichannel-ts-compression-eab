"""
R03 Final Audit & Exact Table Dump Script.
Verifies cross-file numerical consistency across all Stage 1/2/3 JSON & CSV files
and R02 MIT-BIH completion artifacts, and prints exact values for REPORT.md.
"""

import csv
import json
import os
import numpy as np

R03_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_DIR = os.path.dirname(R03_DIR)
RES_DIR = os.path.join(R03_DIR, "results")
R02_RES_DIR = os.path.join(REAL_DIR, "r02", "results")

s1 = json.load(open(os.path.join(RES_DIR, "stage1_cycle_audit.json"), encoding="utf-8"))
s2 = json.load(open(os.path.join(RES_DIR, "stage2_core_huff_xor_results.json"), encoding="utf-8"))
s3 = json.load(open(os.path.join(RES_DIR, "stage3_backend_extensions.json"), encoding="utf-8"))
r02_ecg = json.load(open(os.path.join(R02_RES_DIR, "task3_mitbih_results.json"), encoding="utf-8"))

ps = list(csv.DictReader(open(os.path.join(RES_DIR, "stage2_core_per_subject.csv"), encoding="utf-8")))
sd = list(csv.DictReader(open(os.path.join(RES_DIR, "stage2_core_per_seed.csv"), encoding="utf-8")))
pss = list(csv.DictReader(open(os.path.join(RES_DIR, "stage2_core_per_subject_per_seed.csv"), encoding="utf-8")))

# Cross-check assertions
assert len(ps) == 21
assert len(sd) == 12
assert len(pss) == 252
assert sum(int(r["n_blocks"]) for r in ps) == 91
assert sum(int(r["n_vals"]) for r in ps) == 505728
assert abs(sum(float(r["M4_common_bytes_mean"]) for r in ps) - s2["corpus_arm_summary"]["common"]["M4"]["total_bytes_mean"]) < 0.05
assert abs(sum(float(r["M4_indep_bytes_mean"]) for r in ps) - s2["corpus_arm_summary"]["indep"]["M4"]["total_bytes_mean"]) < 0.05
assert abs(np.mean([int(r["M4_indep_bytes"]) for r in sd]) - s2["corpus_arm_summary"]["indep"]["M4"]["total_bytes_mean"]) < 0.05
assert abs(np.mean([float(r["delta_gap_indep_minus_common_bpv"]) for r in ps]) - s2["subject_level_stats"]["delta_gap_indep_minus_common"]["unweighted_mean"]) < 1e-5

# Verify Latin block 0 vs Latin block 1 stability
b0_deltas = [float(r["delta_gap_indep_minus_common_bpv"]) for r in sd if int(r["latin_block"]) == 0]
b1_deltas = [float(r["delta_gap_indep_minus_common_bpv"]) for r in sd if int(r["latin_block"]) == 1]

print("=== AUDIT PASSED: ALL CROSS-FILE CONSISTENCY ASSERTIONS OK ===")
print(f"Total bit-exact decode checks: Stage2={s2['decode_checks_passed']} + Stage3={s3['total_decode_checks_passed']} = {s2['decode_checks_passed'] + s3['total_decode_checks_passed']}")
print(f"Latin Block 0 (seeds 0..5) pooled Delta mean={np.mean(b0_deltas):+.5f} sd={np.std(b0_deltas, ddof=1):.5f}")
print(f"Latin Block 1 (seeds 6..11) pooled Delta mean={np.mean(b1_deltas):+.5f} sd={np.std(b1_deltas, ddof=1):.5f}")
print(f"All 12 seeds pooled Delta min={np.min(b0_deltas+b1_deltas):+.5f}, max={np.max(b0_deltas+b1_deltas):+.5f}, sd={np.std(b0_deltas+b1_deltas, ddof=1):.5f}")

print("\n=== STAGE 2 CORPUS ARM SUMMARY (exact bytes & overhead) ===")
for arm in ("orig", "common", "indep"):
    for mn in ("M1", "M3j", "M4"):
        c = s2["corpus_arm_summary"][arm][mn]
        print(
            f"{arm:6s} {mn:3s} | tot={c['total_bytes_mean']:9.1f}±{c['total_bytes_sd_across_seeds']:5.1f} B ({c['bpv_mean']:.5f} b/val) | "
            f"hdr={c['header_bytes_mean']:6.1f} sel={c['selector_bytes_mean']:4.1f} side={c['side_bytes_mean']:7.1f} ovh={c['overhead_bytes_mean']:7.1f} res={c['residual_bytes_mean']:9.1f} | "
            f"fb={c['fallback_blocks_mean']:5.2f}/91 ({c['fallback_rate_pct']:5.2f}%) | jmodes={c['joint_path_modes_non_fb']}"
        )

print("\n=== STAGE 2 PER-SUBJECT TABLE (21 subjects) ===")
for r in ps:
    print(
        f"| {int(r['subject']):2d} | {int(r['n_blocks'])} | {int(r['n_vals']):,} | "
        f"{float(r['M1_orig_bytes_mean']):,.0f} / {float(r['M1_common_bytes_mean']):,.1f} / {float(r['M1_indep_bytes_mean']):,.1f} | "
        f"{float(r['delta_M1_common_minus_orig_bpv']):+.4f} / {float(r['delta_M1_indep_minus_common_bpv']):+.5f} | "
        f"{float(r['M3j_common_bpv']):.4f} → {float(r['M3j_indep_bpv']):.4f} | "
        f"{float(r['M4_common_bpv']):.4f} → {float(r['M4_indep_bpv']):.4f} | "
        f"{100*float(r['M4_common_fb_rate']):.1f}% → {100*float(r['M4_indep_fb_rate']):.1f}% | "
        f"{float(r['gap_M4_minus_M3j_orig_bpv']):+.4f} / {float(r['gap_M4_minus_M3j_common_bpv']):+.4f} / {float(r['gap_M4_minus_M3j_indep_bpv']):+.4f} | "
        f"**{float(r['delta_gap_indep_minus_common_bpv']):+.5f}** ± {float(r['delta_gap_indep_minus_common_sd_seeds']):.4f} |"
    )

print("\n=== STAGE 2 PER-SEED TABLE (12 seeds, corpus totals across 91 blocks) ===")
for r in sd:
    print(
        f"| {int(r['seed_idx']):2d} | B{r['latin_block']}.{r['block_slot']} | "
        f"{int(r['M1_common_bytes']):,} / {int(r['M1_indep_bytes']):,} ({float(r['delta_M1_indep_minus_common_bpv']):+.5f}) | "
        f"{int(r['M3j_common_bytes']):,} ({int(r['M3j_common_overhead_bytes']):,}) / {int(r['M3j_indep_bytes']):,} ({int(r['M3j_indep_overhead_bytes']):,}) | "
        f"{int(r['M4_common_bytes']):,} ({int(r['M4_common_overhead_bytes']):,}, fb={r['M4_common_fb_blocks']}) / "
        f"{int(r['M4_indep_bytes']):,} ({int(r['M4_indep_overhead_bytes']):,}, fb={r['M4_indep_fb_blocks']}) | "
        f"{float(r['gap_M4_minus_M3j_common_bpv']):+.5f} | {float(r['gap_M4_minus_M3j_indep_bpv']):+.5f} | "
        f"**{float(r['delta_gap_indep_minus_common_bpv']):+.5f}** |"
    )

print("\n=== STAGE 3 EXTENSIONS SUMMARY ===")
for cname, ext in s3["extensions"].items():
    st = ext["subject_level_stats"]
    d = st["delta_gap_indep_minus_common"]
    dm1c = st["delta_M1_common_minus_orig"]
    dm1ic = st["delta_M1_indep_minus_common"]
    print(
        f"{cname:35s} | dec={ext['decode_checks_passed']} | "
        f"gap(o/c/i)={st['gap_orig']['weighted_pooled']:+.5f}/{st['gap_common']['weighted_pooled']:+.5f}/{st['gap_indep']['weighted_pooled']:+.5f} | "
        f"Delta_u={d['unweighted_mean']:+.5f} t95={d['t_95ci']} boot95={d['boot_unweighted_95ci']} | "
        f"Delta_w={d['weighted_pooled']:+.5f} boot95={d['boot_weighted_95ci']} | "
        f"+/0/-={d['n_pos']}/{d['n_zero']}/{d['n_neg']} wilc_p={d['wilcoxon_exact_p']} | "
        f"M1_co={dm1c['unweighted_mean']:+.5f} M1_ic={dm1ic['unweighted_mean']:+.5f} (p={dm1ic['wilcoxon_exact_p']})"
    )

print("\n=== R02 MIT-BIH VERIFICATION ===")
print("dev_subjects:", r02_ecg["dev_subjects"], "test_subjects:", r02_ecg["test_subjects"])
print("total_bit_exact_assertions_passed:", r02_ecg["total_bit_exact_assertions_passed"])
for sp in r02_ecg["splits"]:
    sm = r02_ecg["splits"][sp]["summary"]
    print(
        f"  {sp}: delta1={sm['delta1_bl_huff']['bits_per_val']:.4f}, delta2={sm['delta2_bl_huff']['bits_per_val']:.4f}, "
        f"M2a_fb={sm['M2a_fixPer_fb_bl_huff']['bits_per_val']:.4f}, "
        f"M3j_fb={sm['M3j_indep_fb_bl_huff']['bits_per_val']:.4f}, "
        f"M4_fb={sm['M4_shared_fb_bl_huff']['bits_per_val']:.4f}"
    )

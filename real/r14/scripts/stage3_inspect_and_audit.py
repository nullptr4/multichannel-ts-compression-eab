"""
R14 Stage 3: Detailed Audit & Diagnostic Inspection of Menu Oracle, Ties,
Leave-One-Baseline-Out Sensitivity, Per-Subject / Seasonal Breakdown, and Top Blocks.
"""

import csv
import json
from pathlib import Path

R14_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = R14_DIR / "results"


def main():
    d = json.loads((RESULTS_DIR / "menu_oracle_summary.json").read_text(encoding="utf-8"))
    master = list(csv.DictReader((RESULTS_DIR / "per_block_master.csv").open(encoding="utf-8")))
    assert len(master) == 1020

    print("=== 1. LEAVE-ONE-BASELINE-OUT & STRUCTURAL SENSITIVITY ===")
    for track in ("combined_huff_rice", "r02_huffman", "r12_rice256"):
        print(f"\n*** TRACK: {track} ***")
        for ds in ("ECG", "UCI287", "UCI235"):
            print(f"  [{ds}]")
            for row in d["sensitivity"][ds][track]:
                print(
                    f"    {row['scenario']:26s} | T0={row['tier0_B_bytes']:8d} | "
                    f"T1={row['tier1_bytes']:8d} (+loc {row['local_gain_bytes']:6d}, {row['local_gain_pct_of_B']:6.3f}%, w={row['local_win_blocks']:3d}) | "
                    f"T2={row['tier2_bytes']:8d} (+lng {row['longlag_gain_bytes']:5d}, {row['longlag_gain_pct_of_T1']:6.4f}%, w={row['longlag_win_blocks']:3d}, t={row['longlag_tie_blocks']:3d}) | "
                    f"dir_lng={row['direct_longlag_gain_bytes']:6d}"
                )

    print("\n=== 2. TIER-LEVEL WINNER & TIE BREAKDOWN (MAIN FULL B) ===")
    for ds in ("ECG", "UCI287", "UCI235"):
        print(f"\n[{ds}]")
        for track in ("combined_huff_rice", "r02_huffman", "r12_rice256"):
            ml = d["main_ladders"][ds][track]
            print(f"  Track={track}:")
            for tk in ("tier0_B", "tier1_B_plus_local", "tier2_B_plus_local_plus_longlag"):
                t = ml[tk]
                print(
                    f"    {tk:32s}: tot={t['total_bytes']:8d} | solo={t['solo_wins']} | "
                    f"tied={t['tied_wins']} | tie_blks={t['n_blocks_with_tie']} (xfam={t['n_blocks_tie_cross_family']}) | "
                    f"menu_tag={t['menu_tag_bytes']}, int_fb=[{t['internal_fb_selector_bytes_min']},{t['internal_fb_selector_bytes_max']}]"
                )

    print("\n=== 3. PER-SUBJECT / SEASON BREAKDOWN ===")
    for ds in ("ECG", "UCI287", "UCI235"):
        for track in ("combined_huff_rice", "r02_huffman", "r12_rice256"):
            ent = d["per_subject_and_season"][ds][track]
            gf = ent["group_field"]
            ci_str = ""
            if "subject_bootstrap_longlag_pct_95ci" in ent:
                ci_str = (
                    f" | 95% subj boot CI: loc={ent['subject_bootstrap_local_pct_95ci']}, "
                    f"lng={ent['subject_bootstrap_longlag_pct_95ci']}"
                )
            print(
                f"\n[{ds} | {track}] groups={ent['n_groups']}, loc>0={ent['n_groups_local_gain_gt0']}, "
                f"lng>0={ent['n_groups_longlag_gain_gt0']}{ci_str}"
            )
            if track == "combined_huff_rice" or ds == "ECG":
                for g in ent["groups"]:
                    print(
                        f"  {g[gf]:12s} (n={g['n_blocks']:3d}): T0={g['tier0_B_bytes']:7d}, "
                        f"+loc={g['local_gain_bytes']:5d} ({g['local_gain_pct']:.4f}%, w={g['local_win_blocks']:2d}), "
                        f"+lng={g['longlag_gain_bytes']:4d} ({g['longlag_gain_pct']:.4f}%, w={g['longlag_win_blocks']:2d})"
                    )

    print("\n=== 4. FLAT MENU (ABSORBING REDUNDANT 1B INTERNAL FALLBACK SELECTOR) ===")
    for ds in ("ECG", "UCI287", "UCI235"):
        print(f"  [{ds}]")
        for track, vals in d["extra_diagnostics"]["flat_menu_no_double_selector"][ds].items():
            print(f"    {track:20s}: {vals}")

    print("\n=== 5. TOP LONG-LAG SURVIVING BLOCKS ===")
    for ds in ("ECG", "UCI287"):
        for track in ("combined_huff_rice", "r12_rice256"):
            ml = d["main_ladders"][ds][track]
            print(f"\n  [{ds} | {track}] Top surviving blocks:")
            for b in ml["top_longlag_gain_blocks"]:
                print("   ", b)

    # Check the 2 blocks on UCI235 where d1_zstd3 beats raw_zstd3
    print("\n=== 6. UCI235 BLOCKS WHERE d1_zstd3 < raw_zstd3 ===")
    for r in master:
        if r["dataset"] == "UCI235" and int(r["d1_zstd3_bytes"]) < int(r["raw_zstd3_bytes"]):
            print(
                f"  blk={r['block_idx']} season={r['season']} raw_zstd3={r['raw_zstd3_bytes']} "
                f"d1_zstd3={r['d1_zstd3_bytes']} diff={int(r['raw_zstd3_bytes']) - int(r['d1_zstd3_bytes'])} B"
            )

    # Check ECG blocks where rice_exp_32 beat rice_bin_32 & flac_l8, vs huff_bin_32
    print("\n=== 7. ECG BLOCKS WHERE rice_exp_32 < min(flac_l8, rice_bin_32) ===")
    for r in master:
        if r["dataset"] == "ECG":
            fl = int(r["flac_l8_bytes"])
            rb = int(r["rice_bin_32_bytes"])
            re = int(r["rice_exp_32_bytes"])
            hb = int(r["huff_bin_32_bytes"])
            he = int(r["huff_exp_32_bytes"])
            if re < min(fl, rb):
                print(
                    f"  rec={r['subject']} blk={int(r['block_idx']):2d} | flac={fl} huff_bin={hb} huff_exp={he} "
                    f"rice_bin={rb} rice_exp={re} | rice_gain={min(fl,rb)-re} | comb_gain={min(fl,hb,rb)-min(fl,hb,rb,he,re)}"
                )


if __name__ == "__main__":
    main()

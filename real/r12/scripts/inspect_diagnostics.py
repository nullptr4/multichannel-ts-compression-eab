"""Detailed mechanistic diagnostic printout & CSV summary for R12."""
import csv
import json
from pathlib import Path
import numpy as np

R12_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = R12_DIR / "results"


def main():
    d = json.loads((RESULTS_DIR / "rice_interaction_analysis.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((RESULTS_DIR / "rice_per_block.csv").open(encoding="utf-8")))
    flac_subj = list(csv.DictReader((RESULTS_DIR / "flac_per_subject.csv").open(encoding="utf-8")))
    flac_col = list(csv.DictReader((RESULTS_DIR / "flac_per_column.csv").open(encoding="utf-8")))
    flac_blk = list(csv.DictReader((RESULTS_DIR / "flac_per_block.csv").open(encoding="utf-8")))

    for ds in ["ECG", "chest"]:
        print(f"\n================ {ds} ================")
        print("--- FLAC vs R02 vs Rice ---")
        for k, v in d["flac_vs_r02_vs_rice"][ds].items():
            print(f"  {k:28s}: {v['bytes']:9,d} B ({v['bits_per_val']:.4f} b/val)")

        md = d["mechanistic_diagnostics"][ds]
        print("\n--- Fallback rates (primary_0xE0 / fb_d1 / fb_d2) ---")
        for pref in ["r02", "rice_r02path_warm", "rice_r02path_nowarm", "rice_ca1_local", "rice_ca2_partk_cd"]:
            parts = []
            for k in ["4096_binary", "4096_expanded", "128_binary", "128_expanded", "32_binary", "32_expanded"]:
                fr = md["fallback_rates"][pref][k]
                parts.append(f"{k}={fr['fallback_pct']:5.1f}%({fr['primary_0xE0']}/{fr['fb_d1_0xE1']}/{fr['fb_d2_0xE2']})")
            print(f"  {pref:18s}: " + " | ".join(parts))

        print("\n--- Pre-FB vs Post-FB Side & Residual Diffs (Binary minus Expanded) ---")
        for iv in ["4096", "128", "32"]:
            for pref in ["r02", "rice_r02path_warm", "rice_ca1_local", "rice_ca2_partk_cd"]:
                sb = md["side_vs_res_decomp"][pref][f"{iv}_binary"]
                se = md["side_vs_res_decomp"][pref][f"{iv}_expanded"]
                if iv != "4096":
                    print(
                        f"  iv={iv:4s} {pref:18s} | "
                        f"PRE  B-E={sb['pre_fb_total']-se['pre_fb_total']:+7,d} (side={sb['pre_fb_side']-se['pre_fb_side']:+7,d}, res={sb['pre_fb_res']-se['pre_fb_res']:+7,d}) | "
                        f"POST B-E={sb['post_fb_total']-se['post_fb_total']:+7,d} (side={sb['post_fb_side']-se['post_fb_side']:+7,d}, res={sb['post_fb_res']-se['post_fb_res']:+7,d})"
                    )

        print("\n--- Segment usage (expanded, iv=128 & iv=32) ---")
        for iv in ["128", "32"]:
            for pref in ["rice_r02path_warm", "rice_ca1_local", "rice_ca2_partk_cd"]:
                se = md["side_vs_res_decomp"][pref][f"{iv}_expanded"]
                tot_seg = se["n_seg_lag0_sum"] + se["n_seg_lag1_sum"] + se["n_seg_long_sum"]
                print(
                    f"  iv={iv:3s} {pref:18s}: lag0={se['n_seg_lag0_sum']:6,d} ({100*se['n_seg_lag0_sum']/tot_seg:5.1f}%), "
                    f"lag1={se['n_seg_lag1_sum']:6,d} ({100*se['n_seg_lag1_sum']/tot_seg:5.1f}%), "
                    f"long={se['n_seg_long_sum']:6,d} ({100*se['n_seg_long_sum']/tot_seg:5.1f}%), "
                    f"switches={se['n_switches_sum']:6,d}, mean_k={se['mean_k_pre_fb']:.3f}"
                )

        print("\n--- Block-level Agreement: R02 vs Primary Rice-256 ---")
        for key in ["128_post_fb", "128_pre_fb", "32_post_fb", "32_pre_fb"]:
            ag = md["r02_vs_rice_block_agreement"][key]
            print(
                f"  {key:12s}: both_E_win={ag['both_E_wins']:3d}, r02_only={ag['r02_only_E_wins']:3d}, "
                f"rice_only={ag['rice_only_E_wins']:3d}, neither={ag['neither_E_wins']:3d} | "
                f"corr={ag['pearson_corr_B_minus_E']} | sum_r02={ag['sum_r02_B_minus_E']:+7,d} sum_rice={ag['sum_rice_B_minus_E']:+7,d}"
            )

        print("\n--- Backend Level d1/d2 Comparison ---")
        bc = md["backend_level_comparison"]
        for k, v in bc.items():
            print(f"  {k:28s}: {v:9,d} B")

        print("\n--- Per-subject interaction bytes (4096->32) ---")
        subjs = [p["subject"] for p in d["factorial_interactions"][ds]["r02"]["post_fb"]["per_subject"]]
        print(f"  subjects: {subjs}")
        for pref in ["r02", "rice_r02path_warm", "rice_r02path_nowarm", "rice_ca1_local", "rice_ca2_partk_cd"]:
            st_post = d["factorial_interactions"][ds][pref]["post_fb"]
            st_pre = d["factorial_interactions"][ds][pref]["pre_fb"]
            print(f"  {pref:18s} post_fb: {st_post['subject_interaction_bytes']} (sum={st_post['interaction_4096_to_32_bytes']:+d})")
            print(f"  {pref:18s} pre_fb : {st_pre['subject_interaction_bytes']} (sum={st_pre['interaction_4096_to_32_bytes']:+d})")

        print("\n--- Top divergent blocks (iv=32, post_fb & pre_fb) ---")
        for stage in ["32_post_fb", "32_pre_fb"]:
            ag = md["r02_vs_rice_block_agreement"][stage]
            print(f"  [{stage}] Top 3 Rice > R02 (expanded benefit larger under Rice):")
            for item in ag["top5_rice_gain_over_r02"][:3]:
                print("   ", item)
            print(f"  [{stage}] Top 3 R02 > Rice (expanded benefit larger under R02):")
            for item in ag["top5_r02_gain_over_rice"][:3]:
                print("   ", item)

        # Also check on ECG: which exact blocks have n_seg_long > 0 and what happens to them!
        if ds == "ECG":
            print("\n--- ECG iv=32 blocks with n_seg_long > 0 (fixed R02 path) ---")
            b_map = {(int(r["subject"]), int(r["block"])): r for r in rows if r["dataset"] == "ECG" and int(r["interval"]) == 32 and r["cand_set"] == "binary"}
            e_map = {(int(r["subject"]), int(r["block"])): r for r in rows if r["dataset"] == "ECG" and int(r["interval"]) == 32 and r["cand_set"] == "expanded"}
            cnt_long = 0
            for k in sorted(e_map.keys()):
                re = e_map[k]
                rb = b_map[k]
                nl = int(re["rice_r02path_warm_n_seg_long"])
                if nl > 0:
                    cnt_long += 1
                    print(
                        f"  subj={k[0]} blk={k[1]:2d} n_long={nl:3d} | "
                        f"R02 B-E post={int(rb['r02_post_fb_bytes'])-int(re['r02_post_fb_bytes']):+4d} (res_pre={int(rb['r02_pre_fb_res_bytes'])-int(re['r02_pre_fb_res_bytes']):+4d}, side={int(rb['r02_pre_fb_side_bytes'])-int(re['r02_pre_fb_side_bytes']):+4d}) | "
                        f"Rice B-E post={int(rb['rice_r02path_warm_post_fb_bytes'])-int(re['rice_r02path_warm_post_fb_bytes']):+4d} (res_pre={int(rb['rice_r02path_warm_pre_fb_res_bytes'])-int(re['rice_r02path_warm_pre_fb_res_bytes']):+4d})"
                    )
            print(f"  Total ECG iv=32 blocks with n_seg_long > 0: {cnt_long}/96")

        # Also check on chest: decompose pre_fb B-E by whether n_seg_long > 0 and by fallback status!
        if ds == "chest":
            print("\n--- Chest iv=32 breakdown by n_seg_long > 0 and fallback gating ---")
            b_map = {(int(r["subject"]), int(r["block"])): r for r in rows if r["dataset"] == "chest" and int(r["interval"]) == 32 and r["cand_set"] == "binary"}
            e_map = {(int(r["subject"]), int(r["block"])): r for r in rows if r["dataset"] == "chest" and int(r["interval"]) == 32 and r["cand_set"] == "expanded"}
            long_blks = [k for k in sorted(e_map.keys()) if int(e_map[k]["rice_r02path_warm_n_seg_long"]) > 0]
            zero_blks = [k for k in sorted(e_map.keys()) if int(e_map[k]["rice_r02path_warm_n_seg_long"]) == 0]
            print(f"  Blocks with n_seg_long > 0 (R02 path): {len(long_blks)}/462; n_seg_long == 0: {len(zero_blks)}/462")
            for label, blist in [("n_long>0", long_blks), ("n_long==0", zero_blks)]:
                r02_pre = sum(int(b_map[k]["r02_pre_fb_bytes"]) - int(e_map[k]["r02_pre_fb_bytes"]) for k in blist)
                r02_post = sum(int(b_map[k]["r02_post_fb_bytes"]) - int(e_map[k]["r02_post_fb_bytes"]) for k in blist)
                rice_pre = sum(int(b_map[k]["rice_r02path_warm_pre_fb_bytes"]) - int(e_map[k]["rice_r02path_warm_pre_fb_bytes"]) for k in blist)
                rice_post = sum(int(b_map[k]["rice_r02path_warm_post_fb_bytes"]) - int(e_map[k]["rice_r02path_warm_post_fb_bytes"]) for k in blist)
                side_d = sum(int(b_map[k]["rice_r02path_warm_pre_fb_side_bytes"]) - int(e_map[k]["rice_r02path_warm_pre_fb_side_bytes"]) for k in blist)
                r02_res = sum(int(b_map[k]["r02_pre_fb_res_bytes"]) - int(e_map[k]["r02_pre_fb_res_bytes"]) for k in blist)
                rice_res = sum(int(b_map[k]["rice_r02path_warm_pre_fb_res_bytes"]) - int(e_map[k]["rice_r02path_warm_pre_fb_res_bytes"]) for k in blist)
                print(
                    f"    [{label:9s} n={len(blist):3d}] side_B-E={side_d:+7,d} | "
                    f"R02: res_pre={r02_res:+7,d} pre={r02_pre:+7,d} post={r02_post:+7,d} | "
                    f"Rice: res_pre={rice_res:+7,d} pre={rice_pre:+7,d} post={rice_post:+7,d}"
                )
            # Among n_long>0 blocks, split by R02 pre_fb win vs loss
            r02_pos = [k for k in long_blks if int(b_map[k]["r02_pre_fb_bytes"]) > int(e_map[k]["r02_pre_fb_bytes"])]
            r02_neg = [k for k in long_blks if int(b_map[k]["r02_pre_fb_bytes"]) <= int(e_map[k]["r02_pre_fb_bytes"])]
            rice_pos = [k for k in long_blks if int(b_map[k]["rice_r02path_warm_pre_fb_bytes"]) > int(e_map[k]["rice_r02path_warm_pre_fb_bytes"])]
            rice_neg = [k for k in long_blks if int(b_map[k]["rice_r02path_warm_pre_fb_bytes"]) <= int(e_map[k]["rice_r02path_warm_pre_fb_bytes"])]
            print(f"    Among {len(long_blks)} n_long>0 blocks (pre_fb):")
            print(f"      R02 : {len(r02_pos)} wins (sum={sum(int(b_map[k]['r02_pre_fb_bytes'])-int(e_map[k]['r02_pre_fb_bytes']) for k in r02_pos):+d}B), {len(r02_neg)} losses/ties (sum={sum(int(b_map[k]['r02_pre_fb_bytes'])-int(e_map[k]['r02_pre_fb_bytes']) for k in r02_neg):+d}B)")
            print(f"      Rice: {len(rice_pos)} wins (sum={sum(int(b_map[k]['rice_r02path_warm_pre_fb_bytes'])-int(e_map[k]['rice_r02path_warm_pre_fb_bytes']) for k in rice_pos):+d}B), {len(rice_neg)} losses/ties (sum={sum(int(b_map[k]['rice_r02path_warm_pre_fb_bytes'])-int(e_map[k]['rice_r02path_warm_pre_fb_bytes']) for k in rice_neg):+d}B)")

            # Also check CA1/CA2 on chest iv=32: how many blocks have n_seg_long > 0?
            for pref in ["rice_ca1_local", "rice_ca2_partk_cd"]:
                nl_c = sum(1 for k in e_map if int(e_map[k][f"{pref}_n_seg_long"]) > 0)
                w_pre = sum(1 for k in e_map if int(b_map[k][f"{pref}_pre_fb_bytes"]) > int(e_map[k][f"{pref}_pre_fb_bytes"]))
                w_post = sum(1 for k in e_map if int(b_map[k][f"{pref}_post_fb_bytes"]) > int(e_map[k][f"{pref}_post_fb_bytes"]))
                print(f"    [{pref}] n_long>0 blocks={nl_c}/462 | E<B pre_fb={w_pre}/462 | E<B post_fb={w_post}/462")


if __name__ == "__main__":
    main()

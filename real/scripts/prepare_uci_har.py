import hashlib
import json
import os
import numpy as np

REAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REAL_DIR, "data")
DATASET_ROOT = os.path.join(DATA_DIR, "uci_har_extracted", "UCI HAR Dataset")

CHANNELS_9 = [
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
]
# First 6 are raw 3-axis accelerometer + 3-axis gyroscope (independent physical sensors);
# last 3 (body_acc) are Butterworth high-pass filtered from total_acc.
CHANNELS_6_IDX = [0, 1, 2, 3, 4, 5]

ACTIVITY_MAP = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}
PERIODIC_ACTIVITIES = {1, 2, 3}
STATIC_ACTIVITIES = {4, 5, 6}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split_raw(split: str):
    subj_path = os.path.join(DATASET_ROOT, split, f"subject_{split}.txt")
    y_path = os.path.join(DATASET_ROOT, split, f"y_{split}.txt")
    subjects = np.loadtxt(subj_path, dtype=np.int32)
    activities = np.loadtxt(y_path, dtype=np.int32)

    file_hashes = {
        os.path.relpath(subj_path, DATASET_ROOT): sha256_file(subj_path),
        os.path.relpath(y_path, DATASET_ROOT): sha256_file(y_path),
    }

    sig_dir = os.path.join(DATASET_ROOT, split, "Inertial Signals")
    ch_arrays_f64 = []
    ch_arrays_f32 = []
    for ch in CHANNELS_9:
        p = os.path.join(sig_dir, f"{ch}_{split}.txt")
        file_hashes[os.path.relpath(p, DATASET_ROOT)] = sha256_file(p)
        arr64 = np.loadtxt(p, dtype=np.float64)
        ch_arrays_f64.append(arr64)
        ch_arrays_f32.append(arr64.astype(np.float32))

    # Shape: (N_windows, 9, 128)
    data64 = np.stack(ch_arrays_f64, axis=1)
    data32 = np.stack(ch_arrays_f32, axis=1)
    return subjects, activities, data64, data32, file_hashes


def stitch_non_overlapping(subjects, activities, data64, data32):
    """
    Reconstruct zero-overlap continuous segments from 128-sample 50%-overlap windows.
    Rules:
    - Check consecutive windows (i-1, i).
    - If same subject and data64[i-1, :, 64:] == data64[i, :, :64] exactly:
      * If same activity: append the non-overlapping tail [64:] to current segment.
      * If different activity: drop the overlapping first 64 samples (already emitted in prev segment),
        and start a new segment for the new activity with only the fresh tail [64:]!
    - Otherwise (new subject, or discontinuity / non-overlap):
      * Start a new segment with the full 128 samples.
    This guarantees ZERO duplicated timestamps both within and across activity boundaries.
    """
    n_win = len(subjects)
    segments = []
    stats = {
        "n_windows": int(n_win),
        "raw_windowed_timestamps": int(n_win * 128),
        "exact_overlap_same_act": 0,
        "exact_overlap_diff_act": 0,
        "near_overlap_not_exact": 0,
        "disjoint_same_subj": 0,
        "subject_transitions": 0,
        "dropped_overlap_timestamps": 0,
    }

    cur_subj = None
    cur_act = None
    cur_chunks64 = []
    cur_chunks32 = []
    cur_win_indices = []

    def flush():
        if cur_chunks64:
            seg64 = np.concatenate(cur_chunks64, axis=1)  # (9, T)
            seg32 = np.concatenate(cur_chunks32, axis=1)  # (9, T)
            segments.append({
                "subject": int(cur_subj),
                "activity": int(cur_act),
                "activity_name": ACTIVITY_MAP[int(cur_act)],
                "is_periodic_activity": int(cur_act) in PERIODIC_ACTIVITIES,
                "n_windows": len(cur_win_indices),
                "win_start": int(cur_win_indices[0]),
                "win_end": int(cur_win_indices[-1]),
                "length": int(seg64.shape[1]),
                "data64": seg64,
                "data32": seg32,
            })

    for i in range(n_win):
        s = int(subjects[i])
        a = int(activities[i])
        if i == 0:
            cur_subj, cur_act = s, a
            cur_chunks64 = [data64[i]]
            cur_chunks32 = [data32[i]]
            cur_win_indices = [i]
            continue

        prev_s = int(subjects[i - 1])
        prev_a = int(activities[i - 1])
        if s == prev_s:
            exact_ov = bool(np.array_equal(data64[i - 1, :, 64:], data64[i, :, :64]))
            if not exact_ov:
                max_diff = float(np.max(np.abs(data64[i - 1, :, 64:] - data64[i, :, :64])))
                if max_diff < 1e-6:
                    stats["near_overlap_not_exact"] += 1
            if exact_ov:
                stats["dropped_overlap_timestamps"] += 64
                if a == prev_a:
                    stats["exact_overlap_same_act"] += 1
                    cur_chunks64.append(data64[i, :, 64:])
                    cur_chunks32.append(data32[i, :, 64:])
                    cur_win_indices.append(i)
                else:
                    stats["exact_overlap_diff_act"] += 1
                    flush()
                    cur_subj, cur_act = s, a
                    cur_chunks64 = [data64[i, :, 64:]]
                    cur_chunks32 = [data32[i, :, 64:]]
                    cur_win_indices = [i]
            else:
                stats["disjoint_same_subj"] += 1
                flush()
                cur_subj, cur_act = s, a
                cur_chunks64 = [data64[i]]
                cur_chunks32 = [data32[i]]
                cur_win_indices = [i]
        else:
            stats["subject_transitions"] += 1
            flush()
            cur_subj, cur_act = s, a
            cur_chunks64 = [data64[i]]
            cur_chunks32 = [data32[i]]
            cur_win_indices = [i]

    flush()

    total_dedup_ts = sum(seg["length"] for seg in segments)
    assert total_dedup_ts + stats["dropped_overlap_timestamps"] == stats["raw_windowed_timestamps"]
    stats["dedup_timestamps"] = int(total_dedup_ts)
    stats["n_segments"] = len(segments)
    stats["segment_lengths_summary"] = {
        "min": int(min(s["length"] for s in segments)),
        "median": float(np.median([s["length"] for s in segments])),
        "mean": float(np.mean([s["length"] for s in segments])),
        "max": int(max(s["length"] for s in segments)),
    }

    per_act = {}
    for act_id, act_name in ACTIVITY_MAP.items():
        asegs = [s for s in segments if s["activity"] == act_id]
        per_act[act_name] = {
            "n_segments": len(asegs),
            "total_timestamps": int(sum(s["length"] for s in asegs)),
            "min_len": int(min(s["length"] for s in asegs)) if asegs else 0,
            "median_len": float(np.median([s["length"] for s in asegs])) if asegs else 0.0,
            "max_len": int(max(s["length"] for s in asegs)) if asegs else 0,
        }
    stats["per_activity"] = per_act
    return segments, stats


def check_decimal_precision(split: str):
    sig_dir = os.path.join(DATASET_ROOT, split, "Inertial Signals")
    p = os.path.join(sig_dir, f"total_acc_x_{split}.txt")
    sample_tokens = []
    with open(p, "r") as f:
        for _ in range(10):
            sample_tokens.extend(f.readline().strip().split())
    f64 = np.array([float(t) for t in sample_tokens], dtype=np.float64)
    f32 = f64.astype(np.float32)
    rel_err = np.max(np.abs(f64 - f32.astype(np.float64)) / np.maximum(np.abs(f64), 1e-12))
    # Check how many tokens match float32 round-trip at 7 significant digits
    rt_match = sum(1 for t, v32 in zip(sample_tokens, f32) if abs(float(t) - float(v32)) <= 1e-7 * max(abs(float(t)), 1.0))
    return {
        "n_checked_tokens": len(sample_tokens),
        "max_rel_err_f64_vs_f32": float(rel_err),
        "f32_7sig_match_ratio": float(rt_match / len(sample_tokens)),
        "example_tokens": sample_tokens[:6],
    }


def main():
    print("[prepare] loading train (dev) and test splits ...", flush=True)
    tr_subj, tr_act, tr_64, tr_32, tr_hashes = load_split_raw("train")
    te_subj, te_act, te_64, te_32, te_hashes = load_split_raw("test")

    dev_subjects = sorted(np.unique(tr_subj).tolist())
    test_subjects = sorted(np.unique(te_subj).tolist())
    overlap_subjects = sorted(set(dev_subjects) & set(test_subjects))
    assert len(overlap_subjects) == 0, f"Subject overlap detected: {overlap_subjects}"
    print(f"[prepare] subject split verified: dev={len(dev_subjects)}, test={len(test_subjects)}, overlap=0", flush=True)

    dev_segs, dev_stats = stitch_non_overlapping(tr_subj, tr_act, tr_64, tr_32)
    test_segs, test_stats = stitch_non_overlapping(te_subj, te_act, te_64, te_32)

    print(f"[prepare] dev:  {dev_stats['n_windows']} windows -> {dev_stats['n_segments']} zero-overlap segments, "
          f"{dev_stats['dedup_timestamps']} timestamps (dropped {dev_stats['dropped_overlap_timestamps']} overlap pts)", flush=True)
    print(f"[prepare] test: {test_stats['n_windows']} windows -> {test_stats['n_segments']} zero-overlap segments, "
          f"{test_stats['dedup_timestamps']} timestamps (dropped {test_stats['dropped_overlap_timestamps']} overlap pts)", flush=True)

    # Save prepared segments to npz (flat arrays + index metadata for fast lossless loading)
    def pack_split(segs, prefix, out_dict):
        meta = []
        for idx, seg in enumerate(segs):
            out_dict[f"{prefix}_seg_{idx:04d}_f32"] = np.ascontiguousarray(seg["data32"], dtype=np.float32)
            out_dict[f"{prefix}_seg_{idx:04d}_f64"] = np.ascontiguousarray(seg["data64"], dtype=np.float64)
            meta.append({
                "seg_id": idx,
                "subject": seg["subject"],
                "activity": seg["activity"],
                "activity_name": seg["activity_name"],
                "is_periodic_activity": seg["is_periodic_activity"],
                "n_windows": seg["n_windows"],
                "length": seg["length"],
            })
        return meta

    npz_dict = {}
    dev_meta = pack_split(dev_segs, "dev", npz_dict)
    test_meta = pack_split(test_segs, "test", npz_dict)

    npz_path = os.path.join(DATA_DIR, "uci_har_dedup_segments.npz")
    np.savez(npz_path, **npz_dict)
    npz_sha = sha256_file(npz_path)

    with open(os.path.join(DATA_DIR, "download_record.json"), "r", encoding="utf-8") as f:
        dl_rec = json.load(f)

    manifest = {
        "dataset_name": dl_rec["dataset_name"],
        "source_url": dl_rec["download_meta"]["final_url"],
        "outer_zip_sha256": dl_rec["outer_zip_sha256"],
        "inner_zips": dl_rec["inner_zips"],
        "prepared_npz_path": os.path.relpath(npz_path, DATA_DIR),
        "prepared_npz_sha256": npz_sha,
        "sampling_rate_hz": 50,
        "channels_9": CHANNELS_9,
        "channels_6_raw_imu": [CHANNELS_9[i] for i in CHANNELS_6_IDX],
        "precision_check_train": check_decimal_precision("train"),
        "subject_split": {
            "dev_subjects": dev_subjects,
            "test_subjects": test_subjects,
            "n_dev_subjects": len(dev_subjects),
            "n_test_subjects": len(test_subjects),
            "subject_overlap_count": len(overlap_subjects),
        },
        "dev_stats": dev_stats,
        "test_stats": test_stats,
        "dev_segments_meta": dev_meta,
        "test_segments_meta": test_meta,
        "raw_file_sha256": {**tr_hashes, **te_hashes},
    }

    manifest_path = os.path.join(DATA_DIR, "data_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[prepare] wrote {manifest_path} and {npz_path} (sha256={npz_sha[:16]}...)", flush=True)


if __name__ == "__main__":
    main()

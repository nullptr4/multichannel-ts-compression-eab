# More Predictors or More Frequent Decisions? A Controlled Study of Multichannel Time Series Compression [Experiment, Analysis & Benchmark]

Public reproducibility repository for the PVLDB Vol. 20 Research Track (Experiment, Analysis & Benchmark) submission.

**Author:** Kangyi Zhao (Hangzhou Dianzi University, Hangzhou, China) — `24050611@hdu.edu.cn`

## Quick Verification (No Large Downloads Required)

From the repository root, run:

```bash
python -X utf8 audit/registration.py
```

This script uses only the Python standard library to recompute and verify all headline numerical claims in the abstract directly from the included per-block result tables and the six 512-row physical container files (`real/r16`, `real/r17`, `real/r18`).

Additional standalone audits that run directly on the included tables:

```bash
python -X utf8 audit/menu_bound.py
python -X utf8 audit/packed.py
python -X utf8 audit/intervals.py
python -X utf8 audit/joint.py
python -X utf8 audit/path_effects.py
python -X utf8 audit/windows.py
```

## Reference Environment

- OS / Architecture: Windows x64 (Python scripts are cross-platform; building the optional Sprintz C++ baseline uses MinGW `g++` with AVX2/BMI2/LZCNT or any C++17 compiler)
- Python: CPython 3.14 (compatible with Python 3.10+)
- Key Python packages: `numpy`, `scipy`, `numba`, `llvmlite`, `pyarrow`, `zstandard`, `soundfile` (libsndfile / libFLAC), `matplotlib`

## Mapping Paper Sections to Audit & Generation Scripts

| Manuscript Section / Question | Audit Scripts (`audit/`) | Generation Scripts (`real/`) |
|---|---|---|
| Abstract headline numbers | `registration.py` | Tables + `r16`, `r17`, `r18` containers |
| Sections 2–3: Switching frequency vs. predictor set | `factorial.py`, `factorial_subjects.py`, `single.py`, `windows.py`, `ecg_control.py` | `real/r02/scripts/`, `real/r07/scripts/`, `real/r08/`, `real/r26/scripts/`, `real/r30/scripts/` |
| Section 4: Household power counterexample | `household.py`, `power_base.py` | `real/r13/scripts/` |
| Section 5: Competing codecs & search time | `menu_bound.py`, `menu_time.py`, `objectives.py`, `backend_check.py`, `flac_blocks.py` | `real/r12/scripts/`, `real/r14/scripts/`, `real/r15/scripts/` |
| Section 6: Metadata placement & range reads | `ranges.py`, `headers.py`, `compact.py`, `cross_parent.py`, `portfolio.py` | `real/r16/scripts/`, `real/r17/scripts/`, `real/r18/scripts/` |
| Section 7: 41 held-out ECG records & interval sweep | `holdout.py`, `intervals.py`, `packed.py`, `packed_streams.py`, `path_effects.py`, `joint.py` | `real/r21/scripts/`, `real/r22/scripts/`, `real/r23/scripts/`, `real/r25/scripts/` |
| Section 8: Synthetic positive control & exploratory gait | `positive.py`, `noise_sweep.py`, `gait.py` | `real/r19/scripts/`, `real/r20/scripts/` |
| Sections 9–10: Alignment perturbation & column projection | `r03_pairs.py`, `parquet_reads.py`, `layout_pages.py`, `stripes.py`, `placement.py` | `real/r03/scripts/`, `real/r09/scripts/`, `real/r10/scripts/`, `real/r11/scripts/` |
| Figures | `paper/header_curve.py`, `paper/interval_curve.py` | Regenerates Figures in the paper |

## Full Regeneration from Raw Public Datasets

Raw third-party datasets are not redistributed in this repository to respect dataset licensing and keep the repository lightweight. See [`references/dataset-notes.md`](references/dataset-notes.md) for all official URLs, attribution, and licenses (CC BY 4.0 and ODC Attribution 1.0).

1. **Fetch raw datasets** using the provided acquisition scripts (which verify official SHA-256 checksums):
   - UCI HAR: `python -X utf8 real/scripts/download_uci_har.py`
   - MIT-BIH initial 6 records: `python -X utf8 real/r02/scripts/task3_download_mitbih.py`
   - MIT-BIH 41 held-out records: `python -X utf8 real/mit_holdout/fetch.py`
   - UCI 287 (chest accelerometer): download `Activity Recognition from Single Chest-Mounted Accelerometer` (`https://doi.org/10.24432/C56P5J`) into `real/r08/data/uci_287_raw.zip`
   - UCI 235 (household power): `python -X utf8 real/r13/scripts/stage1_download_and_audit.py`
   - Gait in Parkinson's Disease (exploratory): `python -X utf8 real/r20/scripts/stage1_download_and_audit.py`

2. **Regenerate stage groups** (always run in a clean working copy if you wish to preserve the archived reference tables):
   - Early ECG & HAR rounds: `python -X utf8 regenerate_early_rounds.py --groups all --report-json all.json`
   - Chest layout & Parquet study: `python -X utf8 fresh_layout.py`
   - FLAC, Rice, Household, Sprintz, and menu timing: `python -X utf8 regenerate_r12_r15.py --groups all --report-json middle.json`
   - Restart-interval & header placement containers (80 files): `python -X utf8 fresh_r16_r18.py --budget-sec 7200`
   - Synthetic positive control, exploratory gait, and 41-record ECG holdout: `python -X utf8 regenerate_r19_r21.py --groups all --budget-sec 0 --report-json late.json`
   - Ten-interval sweep, packed predictor indices, exhaustive constant-lag check, and matched lag windows: see `real/r22/scripts/`, `real/r23/scripts/`, `real/r25/scripts/`, `real/r26/scripts/`, and `real/r30/scripts/`.

3. **Optional Sprintz C++ baseline**:
   The included Apache 2.0 Sprintz source subset (`real/r14/third_party/sprintz/`) and compatibility patches (`real/r14/patches/`) can be compiled via `real/r14/scripts/build_sprintz.ps1` and verified with `python -X utf8 run.py --sprintz`.

## License

Our code and scripts are released under the [MIT License](LICENSE). Third-party software (Sprintz) and external datasets retain their respective licenses as documented in `LICENSE` and `references/dataset-notes.md`.

# External Datasets, Attribution, and Licenses

This repository does **not** redistribute raw external dataset files. All datasets used in the paper are publicly available from their original archives and are fetched and verified against official checksums by the acquisition scripts in this repository.

1. **UCI Human Activity Recognition Using Smartphones (UCI HAR)**
   - Source: https://archive.ics.uci.edu/dataset/240/humanactivityrecognitionusingsmartphones
   - License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
   - Acquisition script: `real/scripts/download_uci_har.py`
   - Usage notes: Disjoint window selection, six-channel selection, and explicit precision accounting (IEEE float32 / float64 verified bit-for-bit against their respective representations).

2. **MIT-BIH Arrhythmia Database (v1.0.0)**
   - Source: https://www.physionet.org/content/mitdb/1.0.0/
   - License: [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/)
   - Acquisition scripts: `real/r02/scripts/task3_download_mitbih.py` (initial 6 records: 100, 101, 102 for development; 200, 203, 205 for evaluation) and `real/mit_holdout/fetch.py` (41 held-out records, excluding 100, 101, 102, 200, 203, 205, and 202 since the official directory identifies records 201 and 202 as the same subject).
   - Checksums: Verified against PhysioNet `SHA256SUMS.txt`.

3. **Activity Recognition from Single Chest-Mounted Accelerometer (UCI 287)**
   - Source: https://doi.org/10.24432/C56P5J (P. Casale, O. Pujol, P. Radeva, 2012)
   - License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
   - Usage notes: Only the three integer axes (`x`, `y`, `z`) at 52 Hz across all 15 participants are coded; original row order is retained and trailing partial blocks (< 4,096 rows) are omitted. A sensitivity check restricts blocks to the first 100,000 rows per file.

4. **Individual Household Electric Power Consumption (UCI 235)**
   - Source: https://doi.org/10.24432/C58K54 (Georges Hebrail and Alice Berard, 2006)
   - License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
   - Acquisition script: `real/r13/scripts/stage1_download_and_audit.py`
   - Usage notes: Only the three integer sub-metering columns are used. Series are split conservatively at missing values and timestamp gaps, retaining disjoint complete 4,096-minute blocks.

5. **Gait in Parkinson's Disease (v1.0.0, Exploratory)**
   - Source: https://doi.org/10.13026/C24H3N (Jeffrey Hausdorff, 2008, PhysioNet)
   - License: [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/)
   - Acquisition script: `real/r20/scripts/stage1_download_and_audit.py`
   - Usage notes: Uses usual walking (`_01`) total left/right force columns at 100 Hz as an exploratory storage-byte audit only (no clinical inference). Original power-of-ten int16 scaling failed range checks; the exploratory follow-up uses an exact 11/100 rational step.

6. **Third-Party Codec Baseline: Sprintz**
   - Included subset under `real/r14/third_party/sprintz/` (revision `a056cdb67d049669875ab5487359aca99ae873ea`) with compatibility patches documented in `real/r14/patches/`.
   - License: Apache License 2.0 (`real/r14/third_party/sprintz/LICENSE`).

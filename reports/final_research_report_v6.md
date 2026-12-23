# Bearing Fault Diagnosis Across CWRU, HUST v3, and Paderborn

## Abstract

This project evaluates classical machine-learning baselines for bearing fault classification across three laboratory datasets, emphasizing the difference between recording/load holdout and bearing-identity holdout. CWRU provides a reproducible four-class baseline but repeated physical bearings across loads prevent a physical-specimen generalization claim. HUST v3 adds a seven-label bearing-type-grouped evaluation across five bearing types. Paderborn contributes 17 explicitly identified selected bearing archives and a first vibration-only leave-one-physical-bearing-out baseline. The nested Paderborn evaluation reaches pooled window Macro-F1 0.6403 for Gradient Boosting, but only 17 physical bearings and correlated windows limit conclusions. Historical CWRU/HUST results are retained and were checked with their repository verifiers; no unified cross-dataset model is claimed.

## Research question

How well do conventional ML models classify bearing condition when evaluation separates acquisition conditions, bearing types, or physical bearing identities? High window-level accuracy is insufficient if correlated windows or repeated bearing recordings cross partitions.

## Datasets and evidence

### CWRU
The project subset contains 16 Drive-End recordings: four healthy, four inner-race, four ball, and four outer-race recordings. Healthy records were resampled from 48 kHz to 12 kHz with polyphase anti-alias filtering; fault recordings were already 12 kHz. The 1024-sample feature workflow uses train stride 512 and validation/test stride 1024. Existing Step 1–5 verifiers passed in this checkpoint, including source keys, resampling and saved model checks. The frozen Load-3 Logistic Regression result is 1.000 accuracy/Macro-F1; Decision Tree is 0.9895 accuracy/0.9894 Macro-F1. Existing LOLO is a load/recording analysis and Step 6 reuses parameters selected with Load 2 validation, so that fold is not an independent nested estimate. The setup does not identify unseen physical bearings across loads.

### HUST v3
HUST v3 has 99 recordings, labels N/I/O/B/IO/IB/OB, and bearing-type groups 6204–6208. Existing evaluation holds out one complete bearing type at a time and selects models with grouped inner validation. The current independent verification gives Gradient Boosting v7 pooled outer Macro-F1 0.4328 and accuracy 0.4602; fold Macro-F1 mean is 0.3819 ± 0.1083. The historical six-model comparison is mixed-version (five v4 models and v7 Gradient Boosting); v4 Gradient Boosting has a different candidate grid and an archived 0.4580 Macro-F1 summary that is not independently verified by the current verifier. Do not treat that table as a like-for-like final model ranking. Existing grouped and transfer verifiers completed in this checkpoint. Bearing-type grouping is not confirmed individual physical-bearing grouping; only five outer groups are available.

### Paderborn
Seventeen selected archives (6 healthy, 6 real inner-race, 5 real outer-race) each list 80 MAT files and 2 PDFs. All archives passed `unrar t`. SciPy parsed all 1,360 MATLAB v5 files. The nested payload scan found 7 Y channels per file: vibration, two current phases, force, speed, torque, and bearing-module temperature. Raster labels and embedded logs support 64 kHz vibration/current, 4 kHz mechanical signals, and 1 Hz temperature. Sample counts vary; two KI16 captures have metadata durations 4.28333 s and 4.67245 s, consistent with their high-rate X timebase spans. All 9,520 Y.XIndex/raster/length references matched. The official operating-condition page resolves all four N/M/F code combinations. The six old `.rar.part` files are leftovers, excluded from the selected dataset.

## Paderborn method and results

For the first baseline, each MAT file was streamed from its RAR, vibration was anti-alias resampled from 64 kHz to 12 kHz using `resample_poly(3,16)`, then cut into non-overlapping 12,000-sample windows. Incomplete tails under one second were dropped. Features were calculated per window. Leave-One-Group-Out held out one physical bearing ID in each of 17 folds. Group disjointness was asserted; all 16 other bearings were used for training. Six classical models used fixed defaults; no tuning was conducted.

| Model | Window accuracy | Macro-precision | Macro-recall | Macro-F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.4768 | 0.4886 | 0.4759 | 0.4782 |
| SVM-RBF | 0.5702 | 0.5718 | 0.5661 | 0.5662 |
| Decision Tree | 0.5070 | 0.5035 | 0.5027 | 0.5029 |
| Random Forest | 0.5272 | 0.5306 | 0.5211 | 0.5231 |
| Extra Trees | 0.5564 | 0.5596 | 0.5498 | 0.5509 |
| Gradient Boosting | 0.6414 | 0.6504 | 0.6405 | 0.6403 |

The table above is the nested grouped evaluation, with two candidate configurations/model selected by three-fold grouped inner validation. The initial untuned baseline is separately retained in `experiments_out/paderborn_grouped_v1/`. The 5,440 windows came from 1,360 recordings and 17 bearings. Window metrics pool correlated observations; nested protocol, fold tables and confusion matrices are in `experiments_out/paderborn_grouped_nested_v2/`. Confusion-matrix totals independently reproduce pooled accuracies. Despite nested selection, 17 bearings and 6/6/5 class group counts limit precision; no stable winner claim is made.

## Cross-dataset results and interpretation

The saved exploratory four-class CWRU↔HUST transfer results report Macro-F1 0.3038 for CWRU→HUST and 0.3675 for HUST→CWRU; the repository transfer verifier passed. These results are limited and do not establish successful transfer.

No Paderborn transfer run is included. CWRU has a ball-fault class without a selected Paderborn counterpart; HUST has seven labels including combined faults while Paderborn has three selected classes. The projects also differ in fault mechanism, sensor mounting, signal units/calibration, sampling and feature pipeline. Existing CWRU↔HUST harmonization uses shared vibration features at 12 kHz; it does not resolve Paderborn compatibility. No Paderborn transfer score is claimed.

## Paderborn robustness and ablation

On the same bearing-grouped split, fixed-default frequency-only Gradient Boosting reached Macro-F1 0.6815 versus 0.5950 using all feature families; this is an exploratory, untuned family ablation. A recording-level channel comparison gave vibration Macro-F1 0.6781 and current phase 1 Macro-F1 0.2223 with Gradient Boosting, using the same 17-bearing LOGO split. Recording-level AWGN tests trained on clean records and tested held-out noisy records. Gradient Boosting Macro-F1 changed from 0.6713 clean to 0.6684 at 20 dB, 0.6570 at 10 dB and 0.5595 at 0 dB. SVM also fell at 0 dB; LR and Random Forest showed non-monotonic responses under one noise realization, so additional seeds are needed. The detailed analysis and confusion matrices are in `experiments_out/paderborn_robustness_v1/ROBUSTNESS_REPORT.md`.

## Reproducibility and outputs

- CWRU source and verification: `segmentation/`, `features/`, `modeling/`, `verification/`, `experiments_out/`.
- HUST manifest/results: `data/external/hust_bearing/`, `experiments_out/hust_v3_grouped_v*/`.
- Paderborn payload metadata: `experiments_out/paderborn_inspection_v1/`.
- Paderborn baseline code/results: `experiments/paderborn_v1/`, `experiments_out/paderborn_grouped_v1/`.
- Current audit status: `experiments_out/final_project_audit/FINAL_VERIFICATION_REPORT.md`.

## Limitations and remaining work

1. CWRU load-separated evaluation is not unseen physical-bearing evidence.
2. HUST grouping is by bearing type, not confirmed physical specimen, and has five groups.
3. Paderborn baseline is untuned, vibration-only, and uses a simple one-second segmentation/tail policy. Duration/timebase outliers, N/M/F semantics, units, and operating-condition-specific behavior need further investigation.
4. Paderborn has only 17 bearing groups (6/6/5 by class); uncertainty at the specimen level is material.
5. No duplicate/near-duplicate window audit or nested grouped tuning was completed for Paderborn.
6. Paderborn full extraction and preprocessing were not performed. The shared mount is read-only in the current Codex session; project disk space is inadequate for full extraction plus reserve.
7. MFPT was not evaluated. No Paderborn↔CWRU/HUST transfer claim is made.

## Conclusion

The work provides a reproducible CWRU benchmark, a conservative HUST bearing-type evaluation, and an initial Paderborn physical-bearing holdout baseline. The Paderborn baseline indicates that bearing identity is a more demanding split than random or within-bearing window evaluation can be, but its results are preliminary. Physical-bearing generalization is not established as a broad claim. Further grouped tuning, timebase/outlier resolution, preprocessing validation, and independent-bearing replication remain necessary.

# Step 6 Independent Validation Report

**Result: PASS for the checks listed below.** Validation was run against the
saved canonical artifacts in `experiments_out/step6_v1/`; it did not rerun model
training or noise experiments. Command:

```bash
/home/kumar-gaurav-patel/venv/bin/python experiments/step6_validate_results.py
```

The validator exited successfully and printed `Step 6 validation passed.`

## Results checked

| Check | Status | Evidence |
|---|---|---|
| LOLO folds, held-out recordings, train loads | PASS | Four folds match the Step 3 recording summary; held-out IDs are 97/105/118/130, 98/106/119/131, 99/107/120/132, and 100/108/121/133. Train load sets are the other three loads. |
| LOLO window counts | PASS | `(train, test)` counts are `(2839,415)`, `(2721,474)`, `(2723,473)`, `(2718,475)`. |
| Fold metric and confusion coverage | PASS | 20 model-fold rows; each fold confusion matrix is 4×4 and sums to the held-out window count. Fold metrics are finite. |
| Per-recording/per-class coverage | PASS | 80 per-recording rows and 100 per-class rows; metrics are finite. |
| Pooled metrics | PASS | Accuracy and Macro-F1 independently recomputed from each pooled OOF confusion matrix match `lolo_summary.csv` to 1e-12. |
| LOLO feature-group ablation | PASS | 80 rows cover time-only, frequency-only, envelope-only, and all 29 features. |
| Shape-only ablation | PASS | 20 fold rows, five model summaries; the summary lists exactly 21 retained features. The model feature schema contains 29 features. |
| Fault/load feature diagnostic | PASS | 29 rows and finite numeric values. |
| Cross-class load probe | PASS | 16 rows cover two feature sets, Logistic Regression and Random Forest, and four held-out fault classes. |
| Proportional noise | PASS | 310 rows cover two splits, seven conditions, five models; every noisy group has seeds 42–46 and clean has one deterministic reference. Metrics are finite. Maximum empirical target-SNR error: 0.0204 dB. |
| Fixed-floor noise | PASS | Same coverage and seed structure. Metrics are finite. Healthy-reference target-SNR error is at most 0.0231 dB. |
| Noisy-data retraining | PASS | Source inspection confirms Step 5 pipelines are loaded and used with `predict`/`predict_proba`; no fit call occurs in the noise loop. |
| Summary inventory/checksums | PASS | Summary lists all 48 non-summary output files; all stored SHA-256 prefixes match. |
| Step 3–5 current metadata hashes | PASS | Step 3 output refs 11/11, Step 4 output refs 17/17, Step 5 output refs 50/50 match. Step 4 and Step 5 input refs 9/9 each match. |
| Step 1–5 protection | PASS | Current snapshot covers 110 raw files, sources, configs, models, and outputs. No Step 1–5 files were changed during Step 6 completion. |

## Important interpretation constraints

- In the fixed-floor experiment, the named SNR is relative to the train
  healthy RMS reference. The empirical mean evaluation-window SNR differs; at
  -5 dB reference it is about +4.94 dB. Compare this with proportional SNR
  only with that definition in view.
- The clean condition uses one deterministic reference row. Five seeds are
  used for each noisy condition.
- The saved LOLO outputs contain aggregate/per-class/per-recording metrics and
  confusion matrices, but not every per-window prediction. Accuracy and
  Macro-F1 can be recomputed from confusion matrices; AUC cannot be fully
  independently reconstructed from the saved artifacts.
- Windows within each recording are correlated. The noise-seed standard
  deviations are not confidence intervals over independent recordings.

## Integrity snapshot scope

`step1_5_integrity_snapshot.json` records current SHA-256 hashes for 110 files
covering the raw MATLAB data, resampled data, Steps 3–5 outputs, relevant
scripts, verification scripts, and project notebook. Recorded Step 3–5
metadata checksums matched. No complete historical Step 1–5 hash manifest
exists, so this snapshot documents current integrity and cannot establish
historical integrity before this snapshot.

## Execution history and preserved partial outputs

The first run was interrupted before completing later stages; its files were
preserved under `experiments_out/step6_v1_partial_attempt1/`. A complete
canonical run was then performed in the now-populated
`experiments_out/step6_v1/`. The partial archive is retained for provenance
and is not included as a second source of results in the final analysis.

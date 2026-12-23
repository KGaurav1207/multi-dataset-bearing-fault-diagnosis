# CWRU original-split model comparison

All results use the frozen split (train loads 0–1, validation load 2, test load 3) and the 29 existing Step 4 features. Existing five-model results are from verified Step 5 artifacts; Decision Tree is from the separate Step 7 search. Hyperparameters were chosen using validation Macro-F1. Metrics in this table are Load 3 window-level results and are not specimen-generalization estimates.

| Model | Accuracy | Macro-F1 | Weighted-F1 | Balanced accuracy | Fit time (s) | Inference (ms/window) |
|---|---:|---:|---:|---:|---:|---:|
| logistic_regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0086 | 0.0010 |
| svm_rbf | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0389 | 0.0057 |
| random_forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2612 | 0.0259 |
| extra_trees | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.1023 | 0.0271 |
| gradient_boosting | 0.9516 | 0.9519 | 0.9519 | 0.9513 | 1.9961 | 0.0038 |
| decision_tree | 0.9895 | 0.9894 | 0.9895 | 0.9894 | 0.0121 | 0.0004 |

Weighted F1 for the established models was independently recalculated from saved Step 5 test predictions. Their other comparison fields are from the Step 5 table and passed the existing independent Step 5 verifier. Decision Tree metrics were independently recalculated from saved predictions by `verification/verify_cwru_step7_lr_dt.py`.

The best score on this fixed test set is not the generalization winner. Existing Step 6 LOLO results are reported separately in the research report. Its selected hyperparameters were inherited from Step 5 validation, which means the load-2 LOLO fold overlaps the earlier tuning condition; it is disclosed as supplemental, not a clean nested model-selection estimate.

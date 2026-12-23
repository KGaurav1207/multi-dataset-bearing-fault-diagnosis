# HUST Bearing v3 model comparison

Protocol: five outer leave-one-bearing-type-out folds; all records, classes, and load repeats for a bearing type remain in the same fold. Hyperparameters are selected by grouped inner validation within the other four types. The table reports pooled out-of-fold windows and a separate recording-majority result. The 23 HUST-only features are not comparable to the 29-feature CWRU/cross-transfer pipeline.

**Version caveat:** this table is a mixed-version descriptive comparison. Five model rows use `hust_v3_grouped_v4`; Gradient Boosting uses `hust_v3_grouped_v7` because that is the version covered by the current independent verifier. The v4 Gradient Boosting archived summary reports pooled Macro-F1 0.4580, but is not independently verified by that verifier and uses a different candidate grid. Do not interpret the table as one fully like-for-like run or claim a definitive model winner. See `experiments_out/final_project_audit/CWRU_HUST_RECONCILIATION.md`.

| Model | Mean inner val Macro-F1 | Pooled OOF accuracy | Pooled OOF Macro-F1 | Weighted-F1 | Balanced accuracy | Fold Macro-F1 mean ± SD | Recording vote accuracy | Recording vote Macro-F1 | Fit s (mean) | Inference µs/window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.3981 | 0.3996 | 0.3961 | 0.4004 | 0.3993 | 0.3301 ± 0.0907 | 0.4141 | 0.4089 | 0.398 | 0.001 |
| Decision Tree | 0.3807 | 0.3706 | 0.3260 | 0.3394 | 0.3623 | 0.2758 ± 0.0419 | 0.3636 | 0.3147 | 0.111 | 0.000 |
| Random Forest | 0.3421 | 0.4352 | 0.4138 | 0.4220 | 0.4393 | 0.3585 ± 0.0548 | 0.4343 | 0.4074 | 3.005 | 0.008 |
| SVM RBF | 0.3539 | 0.4282 | 0.4224 | 0.4321 | 0.4265 | 0.3371 ± 0.0701 | 0.4343 | 0.4150 | 0.254 | 0.078 |
| Extra Trees | 0.3567 | 0.4344 | 0.3940 | 0.3997 | 0.4430 | 0.3684 ± 0.1024 | 0.4646 | 0.4046 | 0.491 | 0.009 |
| Gradient Boosting | 0.3815 | 0.4602 | 0.4328 | 0.4499 | 0.4420 | 0.3819 ± 0.1083 | 0.4545 | 0.4265 | 3.187 | 0.001 |

The family comparison selected by validation favors Logistic Regression (highest mean selected inner-validation Macro-F1, 0.3981). Gradient Boosting has the highest observed pooled outer-fold metrics (accuracy 0.4602, Macro-F1 0.4328) and recording-majority Macro-F1 0.4265. The outer folds are final evaluation groups; the top observed test score is descriptive and is not used to retune a final model. Five bearing-type groups are insufficient to establish stable superiority.

## Pooled out-of-fold per-class F1

| Model | N | I | O | B | IO | IB | OB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.923 | 0.252 | 0.278 | 0.390 | 0.181 | 0.122 | 0.626 |
| Decision Tree | 0.996 | 0.089 | 0.353 | 0.226 | 0.213 | 0.003 | 0.401 |
| Random Forest | 0.998 | 0.382 | 0.303 | 0.390 | 0.120 | 0.006 | 0.698 |
| SVM RBF | 0.879 | 0.498 | 0.244 | 0.340 | 0.237 | 0.081 | 0.678 |
| Extra Trees | 0.999 | 0.295 | 0.174 | 0.386 | 0.159 | 0.002 | 0.741 |
| Gradient Boosting | 0.996 | 0.437 | 0.446 | 0.245 | 0.224 | 0.067 | 0.614 |

Class support is unbalanced because bearing type 6204 lacks B and IB. Window results are not independent physical bearings; fold variation is summarized across only five bearing-type groups. The recording-vote table counts each original recording once, not each window.

## Selected parameters by outer fold

| Model | 6204 | 6205 | 6206 | 6207 | 6208 |
|---|---|---|---|---|---|
| Logistic Regression |  |  |  |  |  |
| Decision Tree | class_weight=None, criterion=entropy, max_depth=8, min_samples_leaf=1 | class_weight=balanced, criterion=gini, max_depth=None, min_samples_leaf=1 | class_weight=None, criterion=gini, max_depth=3, min_samples_leaf=5 | class_weight=None, criterion=gini, max_depth=None, min_samples_leaf=5 | class_weight=None, criterion=gini, max_depth=None, min_samples_leaf=1 |
| Random Forest | class_weight=balanced_subsample, criterion=gini, max_depth=12, min_samples_leaf=1, n_estimators=200 | class_weight=balanced_subsample, criterion=gini, max_depth=12, min_samples_leaf=5, n_estimators=200 | class_weight=balanced_subsample, criterion=gini, max_depth=12, min_samples_leaf=1, n_estimators=200 | class_weight=balanced_subsample, criterion=gini, max_depth=12, min_samples_leaf=5, n_estimators=200 | class_weight=balanced_subsample, criterion=gini, max_depth=None, min_samples_leaf=1, n_estimators=200 |
| SVM RBF |  |  |  |  |  |
| Extra Trees | class_weight=balanced, criterion=gini, max_depth=None, min_samples_leaf=5, n_estimators=200 | class_weight=balanced, criterion=gini, max_depth=None, min_samples_leaf=1, n_estimators=200 | class_weight=balanced, criterion=gini, max_depth=None, min_samples_leaf=5, n_estimators=200 | class_weight=balanced, criterion=gini, max_depth=None, min_samples_leaf=5, n_estimators=200 | class_weight=balanced, criterion=gini, max_depth=None, min_samples_leaf=1, n_estimators=200 |
| Gradient Boosting | criterion=friedman_mse, learning_rate=0.1, max_depth=1, min_samples_leaf=1, n_estimators=20 | criterion=friedman_mse, learning_rate=0.1, max_depth=1, min_samples_leaf=1, n_estimators=20 | criterion=friedman_mse, learning_rate=0.1, max_depth=1, min_samples_leaf=1, n_estimators=20 | criterion=friedman_mse, learning_rate=0.1, max_depth=1, min_samples_leaf=1, n_estimators=20 | criterion=friedman_mse, learning_rate=0.1, max_depth=2, min_samples_leaf=1, n_estimators=20 |

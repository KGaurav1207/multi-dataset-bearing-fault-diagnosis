# Cross-dataset transfer results

Exploratory transfer for four broad shared labels (healthy/inner/ball/outer). Combination-fault HUST classes are excluded. CWRU→HUST uses CWRU validation only for tuning; HUST→CWRU uses HUST bearing-type grouped validation. Target labels are not used to select hyperparameters. These are domain-transfer results, not pooled-dataset scores.

| Direction | Model | Validation Macro-F1 | Target window Accuracy | Target window Macro-F1 | Target recording Accuracy | Target recording Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| CWRU_to_HUST | Decision Tree | 1.0000 | 0.3499 | 0.2327 | 0.3333 | 0.2267 |
| CWRU_to_HUST | Extra Trees | 1.0000 | 0.3943 | 0.2959 | 0.3684 | 0.2709 |
| CWRU_to_HUST | Gradient Boosting | 1.0000 | 0.2326 | 0.1979 | 0.1930 | 0.1654 |
| CWRU_to_HUST | Logistic Regression | 1.0000 | 0.3660 | 0.3038 | 0.3684 | 0.3115 |
| CWRU_to_HUST | Random Forest | 1.0000 | 0.3842 | 0.3015 | 0.3860 | 0.3006 |
| CWRU_to_HUST | SVM RBF | 1.0000 | 0.2699 | 0.1063 | 0.2632 | 0.1042 |
| HUST_to_CWRU | Decision Tree | 0.4844 | 0.2484 | 0.1245 | 0.2500 | 0.1250 |
| HUST_to_CWRU | Extra Trees | 0.3305 | 0.4968 | 0.3320 | 0.5000 | 0.3333 |
| HUST_to_CWRU | Gradient Boosting | 0.4385 | 0.2821 | 0.2002 | 0.2500 | 0.1667 |
| HUST_to_CWRU | Logistic Regression | 0.4837 | 0.4989 | 0.3675 | 0.5000 | 0.3750 |
| HUST_to_CWRU | Random Forest | 0.4062 | 0.4211 | 0.2945 | 0.5000 | 0.3333 |
| HUST_to_CWRU | SVM RBF | 0.3745 | 0.2484 | 0.0995 | 0.2500 | 0.1000 |

No model shows convincing transfer. The poor scores are consistent with substantial domain shift from bearing geometry, test rig, sensor position/orientation, operating-condition coverage, and damage-generation differences. Since the shared labels are broad anatomical categories rather than identical defect mechanisms/severity, this table is not a controlled benchmark of identical labels.

Independent verification: `verification/verify_cross_dataset_v1.py` and `reports/cross_dataset_validation.md`.

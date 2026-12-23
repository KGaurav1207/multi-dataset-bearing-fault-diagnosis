# Resume Project Description

## Title

Multi-Dataset Bearing Fault Diagnosis Using Machine Learning and Vibration Signal Analysis

## Two-line summary

Built separate vibration feature pipelines for a verified CWRU subset and HUST Bearing v3, preserving the original CWRU load split and using conservative bearing-type grouped evaluation for HUST.
Compared six classical classifiers, independently recalculated saved predictions, and ran two-direction CWRU↔HUST transfer tests; grouped HUST performance is modest and varies across five held-out bearing types.

## Resume bullets

- Preserved and independently verified the CWRU baseline; evaluated Logistic Regression and a depth-3 Decision Tree at 1.000/1.000 and 0.9895/0.9894 accuracy/Macro-F1 on its frozen Load 3 window split (not an unseen-bearing estimate).
- Built a 23-feature HUST pipeline and nested five-fold leave-one-bearing-type-out comparison across six classifiers; highest observed pooled outer-fold score was Gradient Boosting at 0.4602 accuracy and 0.4328 Macro-F1, with fold Macro-F1 0.3819 ± 0.1083.
- Ran CWRU↔HUST four-class transfer with a shared 29-feature extractor and target-label-independent selection; best observed Macro-F1 was 0.3038 CWRU→HUST and 0.3675 HUST→CWRU, documenting substantial domain shift.

## Skills and tools

Python, NumPy, SciPy, pandas, scikit-learn, MATLAB signal loading, polyphase resampling, FFT and Hilbert-envelope features, feature engineering, Logistic Regression, Decision Tree, SVM, Random Forest, Extra Trees, Gradient Boosting, grouped validation, data-leakage prevention, confusion-matrix analysis, independent metric verification.

## Internship interview explanation

I began with the verified CWRU load-separated baseline, then acquired HUST Bearing v3 and grouped every record from one bearing type into the same outer fold. I compared six classical models and independently recalculated all saved predictions. HUST grouped Macro-F1 ranged across folds, and the best observed pooled score was only 0.433, so I do not present the near-perfect CWRU Load 3 score as unseen-bearing accuracy. Direct transfer between CWRU and HUST was also poor. The next step is specimen-factsheet evaluation on Paderborn once there is enough safe storage.

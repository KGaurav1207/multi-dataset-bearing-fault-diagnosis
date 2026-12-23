# HUST v3 grouped evaluation independent verification

Verifier recalculates metrics from saved fold prediction CSVs; it does not import the trainer metric function.

## LogisticRegression

- **PASS:** 5 outer groups, 11933 unique out-of-fold windows, 99 recordings.
- **PASS:** group and recording IDs align; all test records are in exactly one held-out fold.
- **PASS:** independent window metrics and fixed-label confusion matrix match stored metrics to 1e-10.
- **PASS:** pooled metrics independently match trainer summary JSON.
- Mean selected inner validation Macro-F1: 0.398101.
- **PASS:** tuning candidate/selected-score records align; outer test type is outside every training/validation group.
- Outer bearing-type fold Macro-F1 mean ± SD: 0.330065 ± 0.090696.
- Pooled window accuracy / Macro-F1: 0.399564 / 0.396139.
- Recording-majority accuracy / Macro-F1: 0.414141 / 0.408918.
- Per-class pooled window F1: N 0.9225 (n=1875), I 0.2523 (n=1875), O 0.2784 (n=1875), B 0.3900 (n=1273), IO 0.1813 (n=1875), IB 0.1222 (n=1512), OB 0.6262 (n=1648).

## DecisionTree

- **PASS:** 5 outer groups, 11933 unique out-of-fold windows, 99 recordings.
- **PASS:** group and recording IDs align; all test records are in exactly one held-out fold.
- **PASS:** independent window metrics and fixed-label confusion matrix match stored metrics to 1e-10.
- **PASS:** pooled metrics independently match trainer summary JSON.
- Mean selected inner validation Macro-F1: 0.380662.
- **PASS:** tuning candidate/selected-score records align; outer test type is outside every training/validation group.
- Outer bearing-type fold Macro-F1 mean ± SD: 0.275825 ± 0.041931.
- Pooled window accuracy / Macro-F1: 0.370569 / 0.325975.
- Recording-majority accuracy / Macro-F1: 0.363636 / 0.314684.
- Per-class pooled window F1: N 0.9963 (n=1875), I 0.0893 (n=1875), O 0.3528 (n=1875), B 0.2263 (n=1273), IO 0.2129 (n=1875), IB 0.0029 (n=1512), OB 0.4014 (n=1648).

## SVM_RBF

- **PASS:** 5 outer groups, 11933 unique out-of-fold windows, 99 recordings.
- **PASS:** group and recording IDs align; all test records are in exactly one held-out fold.
- **PASS:** independent window metrics and fixed-label confusion matrix match stored metrics to 1e-10.
- **PASS:** pooled metrics independently match trainer summary JSON.
- Mean selected inner validation Macro-F1: 0.353897.
- **PASS:** tuning candidate/selected-score records align; outer test type is outside every training/validation group.
- Outer bearing-type fold Macro-F1 mean ± SD: 0.337094 ± 0.070101.
- Pooled window accuracy / Macro-F1: 0.428224 / 0.422426.
- Recording-majority accuracy / Macro-F1: 0.434343 / 0.414971.
- Per-class pooled window F1: N 0.8787 (n=1875), I 0.4979 (n=1875), O 0.2439 (n=1875), B 0.3403 (n=1273), IO 0.2372 (n=1875), IB 0.0807 (n=1512), OB 0.6782 (n=1648).

## RandomForest

- **PASS:** 5 outer groups, 11933 unique out-of-fold windows, 99 recordings.
- **PASS:** group and recording IDs align; all test records are in exactly one held-out fold.
- **PASS:** independent window metrics and fixed-label confusion matrix match stored metrics to 1e-10.
- **PASS:** pooled metrics independently match trainer summary JSON.
- Mean selected inner validation Macro-F1: 0.342051.
- **PASS:** tuning candidate/selected-score records align; outer test type is outside every training/validation group.
- Outer bearing-type fold Macro-F1 mean ± SD: 0.358509 ± 0.054845.
- Pooled window accuracy / Macro-F1: 0.435180 / 0.413837.
- Recording-majority accuracy / Macro-F1: 0.434343 / 0.407354.
- Per-class pooled window F1: N 0.9976 (n=1875), I 0.3822 (n=1875), O 0.3029 (n=1875), B 0.3901 (n=1273), IO 0.1200 (n=1875), IB 0.0063 (n=1512), OB 0.6978 (n=1648).

## ExtraTrees

- **PASS:** 5 outer groups, 11933 unique out-of-fold windows, 99 recordings.
- **PASS:** group and recording IDs align; all test records are in exactly one held-out fold.
- **PASS:** independent window metrics and fixed-label confusion matrix match stored metrics to 1e-10.
- **PASS:** pooled metrics independently match trainer summary JSON.
- Mean selected inner validation Macro-F1: 0.356706.
- **PASS:** tuning candidate/selected-score records align; outer test type is outside every training/validation group.
- Outer bearing-type fold Macro-F1 mean ± SD: 0.368401 ± 0.102423.
- Pooled window accuracy / Macro-F1: 0.434426 / 0.393954.
- Recording-majority accuracy / Macro-F1: 0.464646 / 0.404612.
- Per-class pooled window F1: N 0.9995 (n=1875), I 0.2955 (n=1875), O 0.1742 (n=1875), B 0.3861 (n=1273), IO 0.1589 (n=1875), IB 0.0021 (n=1512), OB 0.7414 (n=1648).

## GradientBoosting

- **PASS:** 5 outer groups, 11933 unique out-of-fold windows, 99 recordings.
- **PASS:** group and recording IDs align; all test records are in exactly one held-out fold.
- **PASS:** independent window metrics and fixed-label confusion matrix match stored metrics to 1e-10.
- **PASS:** pooled metrics independently aggregated from all five saved fold prediction files.
- Mean selected inner validation Macro-F1: 0.381527.
- **PASS:** tuning candidate/selected-score records align; outer test type is outside every training/validation group.
- Outer bearing-type fold Macro-F1 mean ± SD: 0.381865 ± 0.108274.
- Pooled window accuracy / Macro-F1: 0.460153 / 0.432815.
- Recording-majority accuracy / Macro-F1: 0.454545 / 0.426526.
- Per-class pooled window F1: N 0.9963 (n=1875), I 0.4370 (n=1875), O 0.4457 (n=1875), B 0.2454 (n=1273), IO 0.2242 (n=1875), IB 0.0670 (n=1512), OB 0.6142 (n=1648).

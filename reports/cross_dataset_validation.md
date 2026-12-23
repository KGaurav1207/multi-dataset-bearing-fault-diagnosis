# CWRU–HUST transfer independent validation

Metrics were recalculated directly from target prediction CSVs. No target labels are used in model selection in either direction.

## CWRU_to_HUST

- **PASS DecisionTree:** 6457 unique windows / 57 recordings; recalculated window accuracy 0.3499, Macro-F1 0.2327; recording-majority accuracy 0.3333, Macro-F1 0.2267.

- **PASS ExtraTrees:** 6457 unique windows / 57 recordings; recalculated window accuracy 0.3943, Macro-F1 0.2959; recording-majority accuracy 0.3684, Macro-F1 0.2709.

- **PASS GradientBoosting:** 6457 unique windows / 57 recordings; recalculated window accuracy 0.2326, Macro-F1 0.1979; recording-majority accuracy 0.1930, Macro-F1 0.1654.

- **PASS LogisticRegression:** 6457 unique windows / 57 recordings; recalculated window accuracy 0.3660, Macro-F1 0.3038; recording-majority accuracy 0.3684, Macro-F1 0.3115.

- **PASS RandomForest:** 6457 unique windows / 57 recordings; recalculated window accuracy 0.3842, Macro-F1 0.3015; recording-majority accuracy 0.3860, Macro-F1 0.3006.

- **PASS SVM_RBF:** 6457 unique windows / 57 recordings; recalculated window accuracy 0.2699, Macro-F1 0.1063; recording-majority accuracy 0.2632, Macro-F1 0.1042.

## HUST_to_CWRU

- **PASS DecisionTree:** 475 unique windows / 4 recordings; recalculated window accuracy 0.2484, Macro-F1 0.1245; recording-majority accuracy 0.2500, Macro-F1 0.1250.

- **PASS ExtraTrees:** 475 unique windows / 4 recordings; recalculated window accuracy 0.4968, Macro-F1 0.3320; recording-majority accuracy 0.5000, Macro-F1 0.3333.

- **PASS GradientBoosting:** 475 unique windows / 4 recordings; recalculated window accuracy 0.2821, Macro-F1 0.2002; recording-majority accuracy 0.2500, Macro-F1 0.1667.

- **PASS LogisticRegression:** 475 unique windows / 4 recordings; recalculated window accuracy 0.4989, Macro-F1 0.3675; recording-majority accuracy 0.5000, Macro-F1 0.3750.

- **PASS RandomForest:** 475 unique windows / 4 recordings; recalculated window accuracy 0.4211, Macro-F1 0.2945; recording-majority accuracy 0.5000, Macro-F1 0.3333.

- **PASS SVM_RBF:** 475 unique windows / 4 recordings; recalculated window accuracy 0.2484, Macro-F1 0.0995; recording-majority accuracy 0.2500, Macro-F1 0.1000.

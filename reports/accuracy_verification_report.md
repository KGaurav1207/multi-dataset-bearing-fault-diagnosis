# CWRU Step 7 Accuracy Verification

Independent recalculation from saved predictions and frozen Step 4 labels.

| Model | Accuracy | Macro-F1 | Weighted-F1 | Confusion total | Status |
|---|---:|---:|---:|---:|---|
| logistic_regression | 1.000000 | 1.000000 | 1.000000 | 475 | PASS |
| decision_tree | 0.989474 | 0.989402 | 0.989469 | 475 | PASS |

Checks: validation and test prediction alignment with frozen labels and recording IDs; unique row indices; class coverage; metric recalculation; per-class metric agreement; confusion matrix agreement and totals; and explicit validation-only selection metadata.

Hyperparameter search table contains validation Macro-F1 only. The experiment configuration records `test_used_for_tuning: false`. The training script loads test arrays after both validation searches have completed.

Step 7 artifact SHA-256 (full digests):

- `decision_tree.joblib`: `d0317ce6b42ff3232a5645e99ebdd0af5d433f7580ff98ff854b8fb20d347475`
- `decision_tree.txt`: `4a8db3ea3c47f38a8309e4fb8dff2bb94197983db6a2402888499673c5e43821`
- `decision_tree_depth4_visualization.png`: `e4645ab5a292721e2cb7c0320fc5f148497c1ac0c3f2b9dfddaad450a8e64dba`
- `decision_tree_feature_importance.csv`: `b9abc32093881a5f9b7f045982c1635fd85bf6f6505618e1d8f8eb839d214b55`
- `decision_tree_test_confusion_matrix.csv`: `28b94ac0656b661a0f11e0ef318b95e948949d4fd6382653afefeb7e7026e38b`
- `decision_tree_test_predictions.npz`: `2aebf3ecee840ba0be6139bd47e6b34cd5e081226adf59ad0fe06903286c5101`
- `decision_tree_val_predictions.npz`: `48f7bc49b015ca4d6ae00f7ba31410124cbfa359252c8de364cde8a9289948bb`
- `logistic_regression.joblib`: `70035f93f15565c69b752068233c4d3e271525704c1bdc84068b34e1a77a1e0f`
- `logistic_regression_test_confusion_matrix.csv`: `a4d4f08b799c7d61c910e8effd7e776cb97e63137d3668262635a08006f89445`
- `logistic_regression_test_predictions.npz`: `760cdecc198995f66bbc463b90c7826916091218b84c91d615c05ba94f2b4133`
- `logistic_regression_val_predictions.npz`: `48f7bc49b015ca4d6ae00f7ba31410124cbfa359252c8de364cde8a9289948bb`
- `results.json`: `aa9282df7660aafd533e4f0c48db238d7a62b0c80cae2268da57dbf4959f217e`
- `test_predictions.csv`: `a6ac5792e877e2738081908b1bdb79a0ddd402413019fc214887cca8bec4b9d6`
- `validation_tuning.csv`: `dab7606b37729e19380b3e175d0d1fcc6b147bca7d1e7adb8bbd932e7c9d1b43`

"""Build a comparable original-split CWRU table from saved verified artifacts."""
import json
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
old = pd.read_csv(ROOT / "models/step5_v1/model_comparison.csv").set_index("model")
new = json.loads((ROOT / "experiments_out/cwru_step7_v1/results.json").read_text())
rows = []
for model, r in old.iterrows():
    pred = np.load(ROOT / f"models/step5_v1/predictions/{model}_test_preds.npz")
    weighted_f1 = f1_score(pred["y_true"], pred["y_pred"], average="weighted", zero_division=0)
    rows.append({"model": model, "test_accuracy": r.test_accuracy, "macro_f1": r.test_macro_f1,
        "weighted_f1": weighted_f1, "balanced_accuracy": r.test_balanced_accuracy,
        "fit_time_s": r.fit_time_s, "inference_ms_per_window": r.test_infer_ms_per_win,
        "selection_source": "verified Step 5 Load 2 validation"})
for model, r in new["models"].items():
    if model == "decision_tree":
        rows.append({"model": model, "test_accuracy": r["test"]["accuracy"], "macro_f1": r["test"]["macro_f1"],
            "weighted_f1": r["test"]["weighted_f1"], "balanced_accuracy": r["test"]["balanced_accuracy"],
            "fit_time_s": r["training_time_s"], "inference_ms_per_window": r["inference_time_ms_per_sample"],
            "selection_source": "Step 7 Load 2 validation"})
df = pd.DataFrame(rows)
df.to_csv(ROOT / "reports/cwru_original_split_model_comparison.csv", index=False)
lines = ["# CWRU original-split model comparison", "", "All results use the frozen split (train loads 0–1, validation load 2, test load 3) and the 29 existing Step 4 features. Existing five-model results are from verified Step 5 artifacts; Decision Tree is from the separate Step 7 search. Hyperparameters were chosen using validation Macro-F1. Metrics in this table are Load 3 window-level results and are not specimen-generalization estimates.", "", "| Model | Accuracy | Macro-F1 | Weighted-F1 | Balanced accuracy | Fit time (s) | Inference (ms/window) |", "|---|---:|---:|---:|---:|---:|---:|"]
for row in rows:
    lines.append(f"| {row['model']} | {row['test_accuracy']:.4f} | {row['macro_f1']:.4f} | {row['weighted_f1'] if row['weighted_f1'] is not None else float('nan'):.4f} | {row['balanced_accuracy']:.4f} | {row['fit_time_s']:.4f} | {row['inference_ms_per_window']:.4f} |")
lines += ["", "Weighted F1 for the established models was independently recalculated from saved Step 5 test predictions. Their other comparison fields are from the Step 5 table and passed the existing independent Step 5 verifier. Decision Tree metrics were independently recalculated from saved predictions by `verification/verify_cwru_step7_lr_dt.py`.", "", "The best score on this fixed test set is not the generalization winner. Existing Step 6 LOLO results are reported separately in the research report. Its selected hyperparameters were inherited from Step 5 validation, which means the load-2 LOLO fold overlaps the earlier tuning condition; it is disclosed as supplemental, not a clean nested model-selection estimate.", ""]
(ROOT / "reports/model_comparison.md").write_text("\n".join(lines), encoding="utf-8")

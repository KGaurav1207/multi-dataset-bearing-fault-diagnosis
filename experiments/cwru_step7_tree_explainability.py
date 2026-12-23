"""Post-hoc Decision Tree importance; never used for model selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments_out/cwru_step7_v1"
DATA = ROOT / "processed/features/step4_v1"
pipe = joblib.load(OUT / "decision_tree.joblib")
X = np.load(DATA / "test_features.npy")
y = np.load(DATA / "test_labels.npy")
names = json.loads((DATA / "feature_names.json").read_text())["model_features_ordered"]
pi = permutation_importance(pipe, X, y, scoring="f1_macro", n_repeats=20, random_state=42, n_jobs=1)
clf = pipe.named_steps["clf"]
table = pd.DataFrame({"feature": names, "tree_importance": clf.feature_importances_,
    "test_permutation_macro_f1_mean": pi.importances_mean,
    "test_permutation_macro_f1_std": pi.importances_std}).sort_values("tree_importance", ascending=False)
table.to_csv(OUT / "decision_tree_feature_importance.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 5.5))
top = table.head(12).sort_values("tree_importance")
ax.barh(top["feature"], top["tree_importance"], color="#4472C4")
ax.set_xlabel("Decision Tree split importance")
ax.set_title("CWRU Decision Tree feature importance (post-hoc)")
fig.tight_layout()
fig.savefig(ROOT / "reports/figures/cwru_decision_tree_feature_importance.png", dpi=180)
plt.close(fig)
print("Saved post-hoc feature importance; not used in model selection.")

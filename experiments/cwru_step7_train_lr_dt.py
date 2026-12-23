"""Versioned CWRU LR/Decision Tree evaluation on the frozen Step 5 split.

Writes only to experiments_out/cwru_step7_v1 and refuses to overwrite it.
The test arrays are loaded only after validation-based hyperparameter selection.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    classification_report, confusion_matrix, precision_recall_fscore_support)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "processed/features/step4_v1"
OUT = ROOT / "experiments_out/cwru_step7_v1"
SEED = 42
LABELS = [0, 1, 2, 3]
CLASS_NAMES = ["healthy", "inner_race", "ball", "outer_race"]


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    pm, rm, fm, _ = precision_recall_fscore_support(y, p, labels=LABELS, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, p, labels=LABELS, average="weighted", zero_division=0)
    pc, rc, fc, sup = precision_recall_fscore_support(y, p, labels=LABELS, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, p)), "macro_precision": float(pm),
        "macro_recall": float(rm), "macro_f1": float(fm),
        "weighted_precision": float(pw), "weighted_recall": float(rw),
        "weighted_f1": float(fw), "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "per_class": {CLASS_NAMES[i]: {"precision": float(pc[i]), "recall": float(rc[i]), "f1": float(fc[i]), "support": int(sup[i])} for i in range(4)},
    }


def model_grid():
    return {
        "logistic_regression": [
            {"clf__C": c} for c in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        ],
        "decision_tree": [
            dict(zip(["clf__criterion", "clf__max_depth", "clf__min_samples_split", "clf__min_samples_leaf", "clf__class_weight"], vals))
            for vals in itertools.product(["gini", "entropy", "log_loss"], [None, 3, 5, 8, 12, 20], [2, 5, 10], [1, 2, 5], [None, "balanced"])
        ],
    }


def build(name: str, params: dict):
    if name == "logistic_regression":
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED))])
    else:
        pipe = Pipeline([("clf", DecisionTreeClassifier(random_state=SEED))])
    pipe.set_params(**params)
    return pipe


def save_predictions(path: Path, y: np.ndarray, p: np.ndarray, rec: np.ndarray, indices: np.ndarray):
    np.savez_compressed(path, y_true=y, y_pred=p, recording_ids=rec, sample_index=indices)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=False)
    Xtr = np.load(DATA / "train_features.npy")
    ytr = np.load(DATA / "train_labels.npy")
    Xva = np.load(DATA / "val_features.npy")
    yva = np.load(DATA / "val_labels.npy")
    rtr = np.load(DATA / "train_recording_ids.npy")
    rva = np.load(DATA / "val_recording_ids.npy")
    grids = model_grid()
    selected = {}
    tuning_rows = []

    for name, candidates in grids.items():
        best = None
        for order, params in enumerate(candidates):
            pipe = build(name, params)
            t0 = time.perf_counter()
            pipe.fit(Xtr, ytr)
            fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            pred = pipe.predict(Xva)
            infer_s = (time.perf_counter() - t0) / len(yva)
            score = metrics(yva, pred)["macro_f1"]
            row = {"model": name, "candidate_order": order, "params": json.dumps(params, sort_keys=True), "val_macro_f1": score, "fit_time_s": fit_s, "val_inference_s_per_sample": infer_s}
            tuning_rows.append(row)
            complexity = (params.get("clf__max_depth") or 10**6, params.get("clf__min_samples_leaf", 1), params.get("clf__min_samples_split", 2))
            key = (score, tuple(-x for x in complexity)) if name == "decision_tree" else (score, -order)
            if best is None or key > best[0]:
                best = (key, params)
        selected[name] = best[1]

    pd.DataFrame(tuning_rows).to_csv(OUT / "validation_tuning.csv", index=False)
    # Test arrays are intentionally opened only after all model choices are frozen.
    Xte = np.load(DATA / "test_features.npy")
    yte = np.load(DATA / "test_labels.npy")
    rte = np.load(DATA / "test_recording_ids.npy")
    summaries = {}
    pred_rows = []
    for name, params in selected.items():
        pipe = build(name, params)
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr)
        train_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = pipe.predict(Xte)
        infer_s = time.perf_counter() - t0
        summaries[name] = {"selected_params": params, "validation_selection_metric": "macro_f1", "validation_only_selection": True,
                           "training_time_s": train_s, "inference_time_s": infer_s,
                           "inference_time_ms_per_sample": 1000.0 * infer_s / len(yte), "feature_count": int(Xtr.shape[1]),
                           "test": metrics(yte, pred), "classification_report": classification_report(yte, pred, labels=LABELS, target_names=CLASS_NAMES, output_dict=True, zero_division=0)}
        cm = confusion_matrix(yte, pred, labels=LABELS)
        pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(OUT / f"{name}_test_confusion_matrix.csv")
        save_predictions(OUT / f"{name}_test_predictions.npz", yte, pred, rte, np.arange(len(yte)))
        np.savez_compressed(OUT / f"{name}_val_predictions.npz", y_true=yva, y_pred=build(name, params).fit(Xtr, ytr).predict(Xva), recording_ids=rva, sample_index=np.arange(len(yva)))
        joblib.dump(pipe, OUT / f"{name}.joblib")
        pred_rows.extend({"model": name, "row": i, "recording_id": int(rte[i]), "y_true": int(yte[i]), "y_pred": int(pred[i])} for i in range(len(yte)))
        if name == "decision_tree":
            (OUT / "decision_tree.txt").write_text(export_text(pipe.named_steps["clf"], feature_names=list(json.loads((DATA / "feature_names.json").read_text())["model_features_ordered"])), encoding="utf-8")
            fig, ax = plt.subplots(figsize=(24, 14))
            plot_tree(pipe.named_steps["clf"], feature_names=list(json.loads((DATA / "feature_names.json").read_text())["model_features_ordered"]), class_names=CLASS_NAMES, filled=True, rounded=True, max_depth=4, ax=ax, fontsize=7)
            fig.tight_layout(); fig.savefig(OUT / "decision_tree_depth4_visualization.png", dpi=160); plt.close(fig)
    pd.DataFrame(pred_rows).to_csv(OUT / "test_predictions.csv", index=False)
    (OUT / "results.json").write_text(json.dumps({"seed": SEED, "split": "frozen Step 5: train loads 0-1, validation load 2, test load 3", "tuning_metric": "validation Macro-F1", "test_used_for_tuning": False, "sklearn_version": sklearn.__version__, "feature_count": int(Xtr.shape[1]), "sample_counts": {"train": len(ytr), "validation": len(yva), "test": len(yte)}, "models": summaries}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

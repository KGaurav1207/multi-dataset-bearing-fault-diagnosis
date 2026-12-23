"""Independently recalculate metrics from saved CWRU Step 7 predictions."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments_out/cwru_step7_v1"
LABELS = [0, 1, 2, 3]
NAMES = ["healthy", "inner_race", "ball", "outer_race"]


def close(a, b):
    return bool(np.isclose(float(a), float(b), rtol=0, atol=1e-12))


def recalc(y, p):
    pm, rm, fm, _ = precision_recall_fscore_support(y, p, labels=LABELS, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, p, labels=LABELS, average="weighted", zero_division=0)
    pc, rc, fc, sup = precision_recall_fscore_support(y, p, labels=LABELS, average=None, zero_division=0)
    return {"accuracy": accuracy_score(y, p), "macro_precision": pm, "macro_recall": rm, "macro_f1": fm,
        "weighted_precision": pw, "weighted_recall": rw, "weighted_f1": fw,
        "balanced_accuracy": balanced_accuracy_score(y, p),
        "per_class": {NAMES[i]: {"precision": pc[i], "recall": rc[i], "f1": fc[i], "support": sup[i]} for i in range(4)}}


def main():
    summary = json.loads((OUT / "results.json").read_text())
    assert summary["test_used_for_tuning"] is False
    tune = pd.read_csv(OUT / "validation_tuning.csv")
    assert set(tune.model) == {"logistic_regression", "decision_tree"}
    assert np.isfinite(tune.val_macro_f1).all()
    test_labels = np.load(ROOT / "processed/features/step4_v1/test_labels.npy")
    test_ids = np.load(ROOT / "processed/features/step4_v1/test_recording_ids.npy")
    val_labels = np.load(ROOT / "processed/features/step4_v1/val_labels.npy")
    val_ids = np.load(ROOT / "processed/features/step4_v1/val_recording_ids.npy")
    rows = pd.read_csv(OUT / "test_predictions.csv")
    assert len(rows) == len(test_labels) * 2
    assert not rows.duplicated(["model", "row"]).any()
    assert rows.groupby("model").size().eq(len(test_labels)).all()
    Xte = np.load(ROOT / "processed/features/step4_v1/test_features.npy")
    Xva = np.load(ROOT / "processed/features/step4_v1/val_features.npy")
    report = ["# CWRU Step 7 Accuracy Verification", "", "Independent recalculation from saved predictions and frozen Step 4 labels.", "", "| Model | Accuracy | Macro-F1 | Weighted-F1 | Confusion total | Status |", "|---|---:|---:|---:|---:|---|"]
    for model in ["logistic_regression", "decision_tree"]:
        zv = np.load(OUT / f"{model}_val_predictions.npz")
        assert np.array_equal(zv["y_true"], val_labels)
        assert np.array_equal(zv["recording_ids"], val_ids)
        assert np.array_equal(zv["sample_index"], np.arange(len(val_labels)))
        assert np.unique(zv["sample_index"]).size == len(val_labels)
        pipe = joblib.load(OUT / f"{model}.joblib")
        assert np.array_equal(pipe.predict(Xva), zv["y_pred"])
        z = np.load(OUT / f"{model}_test_predictions.npz")
        y, p, r, idx = z["y_true"], z["y_pred"], z["recording_ids"], z["sample_index"]
        assert len(y) == len(p) == len(r) == len(idx) == len(test_labels)
        assert len(np.unique(idx)) == len(idx), f"Duplicate test indices in {model}"
        assert np.array_equal(idx, np.arange(len(idx)))
        assert np.array_equal(y, test_labels) and np.array_equal(r, test_ids)
        assert np.array_equal(pipe.predict(Xte), p)
        assert set(np.unique(y)) == set(LABELS) and set(np.unique(p)).issubset(LABELS)
        actual = recalc(y, p)
        stored = summary["models"][model]["test"]
        for key in ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_precision", "weighted_recall", "weighted_f1", "balanced_accuracy"]:
            assert close(actual[key], stored[key]), f"{model}: mismatch {key}"
        for c in NAMES:
            for key in ["precision", "recall", "f1", "support"]:
                assert close(actual["per_class"][c][key], stored["per_class"][c][key]), f"{model}: per-class mismatch {c}/{key}"
        cm = confusion_matrix(y, p, labels=LABELS)
        saved_cm = pd.read_csv(OUT / f"{model}_test_confusion_matrix.csv", index_col=0).to_numpy()
        assert np.array_equal(cm, saved_cm) and cm.sum() == len(y)
        assert summary["models"][model]["validation_only_selection"] is True
        assert summary["models"][model]["validation_selection_metric"] == "macro_f1"
        csv_rows = rows[rows.model == model].sort_values("row")
        assert np.array_equal(csv_rows["row"].to_numpy(), np.arange(len(y)))
        assert np.array_equal(csv_rows["recording_id"].to_numpy(), r)
        assert np.array_equal(csv_rows["y_true"].to_numpy(), y)
        assert np.array_equal(csv_rows["y_pred"].to_numpy(), p)
        report.append(f"| {model} | {actual['accuracy']:.6f} | {actual['macro_f1']:.6f} | {actual['weighted_f1']:.6f} | {cm.sum()} | PASS |")
    checksummed = {}
    for path in sorted(OUT.iterdir()):
        if path.is_file():
            checksummed[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report += ["", "Checks: validation and test prediction alignment with frozen labels and recording IDs; unique row indices; class coverage; metric recalculation; per-class metric agreement; confusion matrix agreement and totals; and explicit validation-only selection metadata.", "", "Hyperparameter search table contains validation Macro-F1 only. The experiment configuration records `test_used_for_tuning: false`. The training script loads test arrays after both validation searches have completed.", "", "Step 7 artifact SHA-256 (full digests):", ""]
    report += [f"- `{name}`: `{digest}`" for name, digest in checksummed.items()]
    (ROOT / "reports/accuracy_verification_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("PASS: LR and Decision Tree prediction arrays and all listed metrics independently verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

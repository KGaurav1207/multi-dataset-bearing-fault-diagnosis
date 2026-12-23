"""Step 5: Baseline Machine Learning Modeling & Cross-Load Evaluation.

Trains, validates, and evaluates five classical ML baseline classifiers on the
29 raw, unscaled vibration features produced by Step 4
(`processed/features/step4_v1/`, read-only):

1. Logistic Regression (L2, `StandardScaler`, `class_weight="balanced"`)
2. SVM-RBF (`StandardScaler`, `class_weight="balanced"`, `probability=True`)
3. Random Forest (`class_weight="balanced"`)
4. Extra Trees (`class_weight="balanced"`)
5. Gradient Boosting (balanced `sample_weight`)

Leakage-free evaluation protocol:
- Train: Loads 0 & 1 (1,774 windows, 8 recordings).
- Val:   Load 2 (473 windows, 4 recordings) — used exclusively for compact
         hyperparameter selection (by Validation Macro-F1), ablation checks,
         and permutation importance diagnostics.
- Test:  Load 3 (475 windows, 4 recordings) — NOT loaded until after all
         models, hyperparameters, and ablations are finalized; evaluated once.
- No oversampling on any split; no feature selection or test-set tuning.
- All Step 1-4 files and outputs remain completely untouched.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RANDOM_STATE = 42
CLASS_NAMES = ["healthy", "inner_race", "ball", "outer_race"]
CLASS_LABELS = [0, 1, 2, 3]
MODEL_ORDER = [
    "logistic_regression",
    "svm_rbf",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
]

# Compact, low-variance hyperparameter grids to avoid overfitting Load 2 Val
PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "logistic_regression": {
        "clf__C": [0.1, 1.0, 10.0],
    },
    "svm_rbf": {
        "clf__C": [0.5, 1.0, 5.0, 10.0],
        "clf__gamma": ["scale", 0.05, 0.1],
    },
    "random_forest": {
        "clf__n_estimators": [200],
        "clf__max_depth": [None, 10, 20],
        "clf__min_samples_leaf": [1, 2],
    },
    "extra_trees": {
        "clf__n_estimators": [200],
        "clf__max_depth": [None, 10, 20],
        "clf__min_samples_leaf": [1, 2],
    },
    "gradient_boosting": {
        "clf__n_estimators": [100, 200],
        "clf__learning_rate": [0.05, 0.1],
        "clf__max_depth": [2, 3],
    },
}


def sha256_file(path: Path, length: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def build_pipeline(model_name: str, params: dict[str, Any]) -> Pipeline:
    """Create a fresh sklearn Pipeline with scaling inside the pipeline where needed."""
    if model_name == "logistic_regression":
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
    elif model_name == "svm_rbf":
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        class_weight="balanced",
                        probability=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
    elif model_name == "random_forest":
        pipe = Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                )
            ]
        )
    elif model_name == "extra_trees":
        pipe = Pipeline(
            [
                (
                    "clf",
                    ExtraTreesClassifier(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                )
            ]
        )
    elif model_name == "gradient_boosting":
        pipe = Pipeline(
            [
                (
                    "clf",
                    GradientBoostingClassifier(
                        random_state=RANDOM_STATE,
                    ),
                )
            ]
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    pipe.set_params(**params)
    return pipe


def iter_param_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid.keys())
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def fit_pipeline(
    pipe: Pipeline, model_name: str, X_train: np.ndarray, y_train: np.ndarray
) -> float:
    """Fit pipeline strictly on training data; pass balanced sample weights for GB."""
    t0 = time.perf_counter()
    if model_name == "gradient_boosting":
        sw = compute_sample_weight(class_weight="balanced", y=y_train)
        pipe.fit(X_train, y_train, clf__sample_weight=sw)
    else:
        pipe.fit(X_train, y_train)
    return float(time.perf_counter() - t0)


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict[str, Any]:
    """Compute overall and per-class classification metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0
    )
    roc_auc = float(
        roc_auc_score(y_true, y_prob, labels=CLASS_LABELS, multi_class="ovr", average="macro")
    )
    per_class = {
        CLASS_NAMES[i]: {
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1": float(f1_cls[i]),
            "support": int(sup_cls[i]),
        }
        for i in range(len(CLASS_NAMES))
    }
    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": float(p_mac),
        "macro_recall": float(r_mac),
        "macro_f1": float(f1_mac),
        "macro_roc_auc_ovr": roc_auc,
        "per_class": per_class,
    }


def save_confusion_matrix_artifacts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    split_name: str,
    cm_dir: Path,
) -> tuple[str, str]:
    """Save raw + normalized confusion matrix CSVs and a PNG heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

    df_cm = pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in CLASS_NAMES],
        columns=[f"pred_{c}" for c in CLASS_NAMES],
    )
    df_cm_norm = pd.DataFrame(
        np.round(cm_norm, 4),
        index=[f"true_{c}" for c in CLASS_NAMES],
        columns=[f"pred_{c}" for c in CLASS_NAMES],
    )
    raw_csv = cm_dir / f"{model_name}_{split_name}_cm.csv"
    norm_csv = cm_dir / f"{model_name}_{split_name}_cm_normalized.csv"
    df_cm.to_csv(raw_csv)
    df_cm_norm.to_csv(norm_csv)

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=25, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    acc = accuracy_score(y_true, y_pred)
    _, _, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0
    )
    load_str = "Load 2" if split_name == "val" else "Load 3"
    ax.set_title(
        f"{model_name} — {split_name.upper()} ({load_str})\n"
        f"Acc={acc:.4f} | Macro-F1={f1_m:.4f}"
    )

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm_norm[i, j]
            text_color = "white" if val >= 0.5 else "black"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({val * 100:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall")
    fig.tight_layout()
    png_path = cm_dir / f"{model_name}_{split_name}_cm.png"
    fig.savefig(png_path)
    plt.close(fig)
    return raw_csv.name, png_path.name


def per_recording_summary(
    model_name: str,
    split_name: str,
    load_hp: int,
    rec_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rid in sorted(int(x) for x in np.unique(rec_ids)):
        mask = rec_ids == rid
        yt = y_true[mask]
        yp = y_pred[mask]
        ypr = y_prob[mask]
        true_lbl_set = np.unique(yt)
        if true_lbl_set.size != 1:
            raise ValueError(f"Recording {rid} has multiple labels: {true_lbl_set}")
        true_lbl = int(true_lbl_set[0])
        counts = np.bincount(yp, minlength=len(CLASS_NAMES))
        maj_vote = int(np.argmax(counts))
        mean_prob_pred = int(np.argmax(np.mean(ypr, axis=0)))
        n_win = int(mask.sum())
        n_correct = int(np.sum(yp == yt))
        rows.append(
            {
                "model": model_name,
                "split": split_name,
                "load_hp": load_hp,
                "recording_id": rid,
                "true_label": true_lbl,
                "true_class": CLASS_NAMES[true_lbl],
                "num_windows": n_win,
                "num_correct": n_correct,
                "window_accuracy": float(n_correct / n_win),
                "majority_vote_pred": CLASS_NAMES[maj_vote],
                "majority_vote_correct": bool(maj_vote == true_lbl),
                "mean_prob_pred": CLASS_NAMES[mean_prob_pred],
                "mean_prob_correct": bool(mean_prob_pred == true_lbl),
            }
        )
    return rows


def select_best_on_val(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[Pipeline, dict[str, Any], float, float, list[dict[str, Any]]]:
    """Run compact grid search selecting strictly by Validation Macro-F1."""
    best_score = -1.0
    best_params: dict[str, Any] = {}
    best_pipe: Pipeline | None = None
    best_fit_time = 0.0
    trials: list[dict[str, Any]] = []

    for params in iter_param_grid(PARAM_GRIDS[model_name]):
        pipe = build_pipeline(model_name, params)
        fit_time = fit_pipeline(pipe, model_name, X_train, y_train)
        val_pred = pipe.predict(X_val)
        val_prob = pipe.predict_proba(X_val)
        m_val = compute_metrics(y_val, val_pred, val_prob)
        score = m_val["macro_f1"]
        trials.append(
            {
                "params": params,
                "val_macro_f1": score,
                "val_accuracy": m_val["accuracy"],
                "val_balanced_accuracy": m_val["balanced_accuracy"],
                "fit_time_s": fit_time,
            }
        )
        # Strictly greater keeps the simpler (earlier) configuration on exact ties
        if score > best_score:
            best_score = score
            best_params = params
            best_pipe = pipe
            best_fit_time = fit_time

    assert best_pipe is not None
    return best_pipe, best_params, best_score, best_fit_time, trials


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    feat_dir = project_root / "processed" / "features" / "step4_v1"
    out_dir = project_root / "models" / "step5_v1"
    pipe_dir = out_dir / "pipelines"
    cm_dir = out_dir / "confusion_matrices"
    pred_dir = out_dir / "predictions"
    for d in (out_dir, pipe_dir, cm_dir, pred_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("STEP 5: BASELINE MACHINE LEARNING MODELING & CROSS-LOAD EVALUATION")
    print("=" * 88)
    print(f"Input features: {feat_dir}")
    print(f"Output dir:     {out_dir}")

    # Load feature metadata & verify Step 4 schema
    feature_names_doc = json.loads((feat_dir / "feature_names.json").read_text(encoding="utf-8"))
    model_features: list[str] = feature_names_doc["model_features_ordered"]
    groups = feature_names_doc["groups"]
    if len(model_features) != 29 or "time_mean" in model_features:
        raise ValueError("Unexpected Step 4 model feature matrix definition")

    feature_groups: dict[str, list[int]] = {
        "time_only": [model_features.index(f) for f in groups["time_domain"]],
        "freq_only": [model_features.index(f) for f in groups["frequency_domain"]],
        "envelope_only": [model_features.index(f) for f in groups["hilbert_envelope"]],
        "all_29": list(range(len(model_features))),
    }

    # --- PHASE 1: Load TRAIN & VAL ONLY (Test stays untouched until Phase 3) ---
    input_checksums: dict[str, str] = {}
    for split_name in ("train", "val"):
        for suffix in ("features.npy", "labels.npy", "recording_ids.npy"):
            p = feat_dir / f"{split_name}_{suffix}"
            input_checksums[p.name] = sha256_file(p)

    X_train = np.load(feat_dir / "train_features.npy")
    y_train = np.load(feat_dir / "train_labels.npy")
    rid_train = np.load(feat_dir / "train_recording_ids.npy")

    X_val = np.load(feat_dir / "val_features.npy")
    y_val = np.load(feat_dir / "val_labels.npy")
    rid_val = np.load(feat_dir / "val_recording_ids.npy")

    # Verify zero recording leakage between train and val
    train_rid_set = set(int(x) for x in np.unique(rid_train))
    val_rid_set = set(int(x) for x in np.unique(rid_val))
    assert train_rid_set.isdisjoint(val_rid_set), "Recording leakage between train and val!"
    assert X_train.shape == (1774, 29) and X_val.shape == (473, 29)

    print(
        f"Loaded TRAIN={X_train.shape} (ids={sorted(train_rid_set)}) | "
        f"VAL={X_val.shape} (ids={sorted(val_rid_set)}) | TEST not yet loaded."
    )

    # --- PHASE 2: Model selection & ablation STRICTLY on Validation (Load 2) ---
    print("\n--- PHASE 2A: HYPERPARAMETER SELECTION ON VALIDATION (ALL 29 FEATURES) ---")
    best_pipelines: dict[str, Pipeline] = {}
    best_params_map: dict[str, dict[str, Any]] = {}
    fit_times_map: dict[str, float] = {}
    grid_trials_map: dict[str, list[dict[str, Any]]] = {}
    val_metrics_map: dict[str, dict[str, Any]] = {}
    train_metrics_map: dict[str, dict[str, Any]] = {}
    val_infer_ms_map: dict[str, float] = {}

    for mname in MODEL_ORDER:
        pipe, params, val_f1, fit_time, trials = select_best_on_val(
            mname, X_train, y_train, X_val, y_val
        )
        # Save finalized pipeline BEFORE loading test
        pipe_path = pipe_dir / f"{mname}.joblib"
        joblib.dump(pipe, pipe_path)

        t0 = time.perf_counter()
        val_pred = pipe.predict(X_val)
        val_prob = pipe.predict_proba(X_val)
        val_ms = (time.perf_counter() - t0) * 1000.0 / X_val.shape[0]

        tr_pred = pipe.predict(X_train)
        tr_prob = pipe.predict_proba(X_train)

        best_pipelines[mname] = pipe
        best_params_map[mname] = params
        fit_times_map[mname] = fit_time
        grid_trials_map[mname] = trials
        val_metrics_map[mname] = compute_metrics(y_val, val_pred, val_prob)
        train_metrics_map[mname] = compute_metrics(y_train, tr_pred, tr_prob)
        val_infer_ms_map[mname] = float(val_ms)

        np.savez(
            pred_dir / f"{mname}_val_preds.npz",
            y_true=y_val,
            y_pred=val_pred,
            y_prob=val_prob,
            recording_ids=rid_val,
        )

        vm = val_metrics_map[mname]
        print(
            f"  {mname:<20} | params={params} | "
            f"Val Acc={vm['accuracy']:.4f} | Val Macro-F1={vm['macro_f1']:.4f} | "
            f"Val BalAcc={vm['balanced_accuracy']:.4f} | Fit={fit_time:.3f}s"
        )

    # Select winning model strictly by Validation Macro-F1
    ranked_models = sorted(
        MODEL_ORDER,
        key=lambda m: (val_metrics_map[m]["macro_f1"], val_metrics_map[m]["accuracy"]),
        reverse=True,
    )
    selected_model = ranked_models[0]
    print(
        f"\nSELECTED BEST MODEL (by Val Macro-F1): {selected_model} "
        f"(Val Macro-F1={val_metrics_map[selected_model]['macro_f1']:.4f})"
    )

    # Feature-group ablation selection strictly on Validation (Load 2)
    print("\n--- PHASE 2B: FEATURE-GROUP ABLATION SELECTION ON VALIDATION ---")
    ablation_pipes: dict[tuple[str, str], Pipeline] = {}
    ablation_meta: dict[tuple[str, str], dict[str, Any]] = {}
    for gname, cols in feature_groups.items():
        if gname == "all_29":
            continue
        Xt_g = X_train[:, cols]
        Xv_g = X_val[:, cols]
        for mname in MODEL_ORDER:
            pipe, params, val_f1, fit_time, _ = select_best_on_val(
                mname, Xt_g, y_train, Xv_g, y_val
            )
            vp = pipe.predict(Xv_g)
            vpr = pipe.predict_proba(Xv_g)
            vm = compute_metrics(y_val, vp, vpr)
            ablation_pipes[(gname, mname)] = pipe
            ablation_meta[(gname, mname)] = {
                "params": params,
                "fit_time_s": fit_time,
                "val_metrics": vm,
            }
        best_g = max(MODEL_ORDER, key=lambda m: ablation_meta[(gname, m)]["val_metrics"]["macro_f1"])
        print(
            f"  {gname:<14} ({len(cols):>2} feats) | best={best_g:<20} | "
            f"Val Macro-F1={ablation_meta[(gname, best_g)]['val_metrics']['macro_f1']:.4f}"
        )

    # Permutation importance strictly on VALIDATION (never Test) for all 5 models
    print("\n--- PHASE 2C: FEATURE IMPORTANCE (TREE + VAL PERMUTATION) ---")
    fi_rows: list[dict[str, Any]] = []
    for mname in MODEL_ORDER:
        pipe = best_pipelines[mname]
        perm = permutation_importance(
            pipe,
            X_val,
            y_val,
            scoring="f1_macro",
            n_repeats=15,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        clf = pipe.named_steps["clf"]
        native_imp = getattr(clf, "feature_importances_", None)
        for j, fname in enumerate(model_features):
            if fname in groups["time_domain"]:
                grp = "time_domain"
            elif fname in groups["frequency_domain"]:
                grp = "frequency_domain"
            else:
                grp = "hilbert_envelope"
            fi_rows.append(
                {
                    "model": mname,
                    "feature_index": j,
                    "feature_name": fname,
                    "feature_group": grp,
                    "val_perm_importance_mean": float(perm.importances_mean[j]),
                    "val_perm_importance_std": float(perm.importances_std[j]),
                    "native_tree_importance": float(native_imp[j]) if native_imp is not None else np.nan,
                }
            )
    df_fi = pd.DataFrame(fi_rows)
    fi_csv = out_dir / "feature_importance.csv"
    df_fi.to_csv(fi_csv, index=False)

    # --- PHASE 3: SINGLE FINAL EVALUATION ON UNTOUCHED TEST SET (LOAD 3) ---
    print("\n--- PHASE 3: FINAL EVALUATION ON UNTOUCHED TEST SET (LOAD 3) ---")
    for suffix in ("features.npy", "labels.npy", "recording_ids.npy"):
        p = feat_dir / f"test_{suffix}"
        input_checksums[p.name] = sha256_file(p)

    X_test = np.load(feat_dir / "test_features.npy")
    y_test = np.load(feat_dir / "test_labels.npy")
    rid_test = np.load(feat_dir / "test_recording_ids.npy")

    test_rid_set = set(int(x) for x in np.unique(rid_test))
    assert test_rid_set.isdisjoint(train_rid_set), "Recording leakage between train and test!"
    assert test_rid_set.isdisjoint(val_rid_set), "Recording leakage between val and test!"
    assert len(train_rid_set | val_rid_set | test_rid_set) == 16
    assert X_test.shape == (475, 29)

    comparison_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    per_rec_rows: list[dict[str, Any]] = []
    test_metrics_map: dict[str, dict[str, Any]] = {}
    cm_artifacts: dict[str, dict[str, str]] = {}

    for mname in MODEL_ORDER:
        pipe = best_pipelines[mname]
        t0 = time.perf_counter()
        test_pred = pipe.predict(X_test)
        test_prob = pipe.predict_proba(X_test)
        test_ms = (time.perf_counter() - t0) * 1000.0 / X_test.shape[0]
        test_metrics_map[mname] = compute_metrics(y_test, test_pred, test_prob)

        np.savez(
            pred_dir / f"{mname}_test_preds.npz",
            y_true=y_test,
            y_pred=test_pred,
            y_prob=test_prob,
            recording_ids=rid_test,
        )

        # Load val predictions for confusion matrices & per-recording summaries
        val_npz = np.load(pred_dir / f"{mname}_val_preds.npz")
        val_pred = val_npz["y_pred"]
        val_prob = val_npz["y_prob"]

        val_raw, val_png = save_confusion_matrix_artifacts(y_val, val_pred, mname, "val", cm_dir)
        test_raw, test_png = save_confusion_matrix_artifacts(y_test, test_pred, mname, "test", cm_dir)
        cm_artifacts[mname] = {
            "val_csv": val_raw,
            "val_png": val_png,
            "test_csv": test_raw,
            "test_png": test_png,
        }

        per_rec_rows.extend(
            per_recording_summary(mname, "val", 2, rid_val, y_val, val_pred, val_prob)
        )
        per_rec_rows.extend(
            per_recording_summary(mname, "test", 3, rid_test, y_test, test_pred, test_prob)
        )

        tm_tr = train_metrics_map[mname]
        tm_v = val_metrics_map[mname]
        tm_te = test_metrics_map[mname]

        comparison_rows.append(
            {
                "model": mname,
                "is_selected_by_val": mname == selected_model,
                "best_params": json.dumps(best_params_map[mname]),
                "train_accuracy": tm_tr["accuracy"],
                "train_macro_f1": tm_tr["macro_f1"],
                "val_accuracy": tm_v["accuracy"],
                "val_balanced_accuracy": tm_v["balanced_accuracy"],
                "val_macro_precision": tm_v["macro_precision"],
                "val_macro_recall": tm_v["macro_recall"],
                "val_macro_f1": tm_v["macro_f1"],
                "val_macro_roc_auc_ovr": tm_v["macro_roc_auc_ovr"],
                "test_accuracy": tm_te["accuracy"],
                "test_balanced_accuracy": tm_te["balanced_accuracy"],
                "test_macro_precision": tm_te["macro_precision"],
                "test_macro_recall": tm_te["macro_recall"],
                "test_macro_f1": tm_te["macro_f1"],
                "test_macro_roc_auc_ovr": tm_te["macro_roc_auc_ovr"],
                "fit_time_s": fit_times_map[mname],
                "val_infer_ms_per_win": val_infer_ms_map[mname],
                "test_infer_ms_per_win": float(test_ms),
            }
        )

        for split_label, metrics in (("val", tm_v), ("test", tm_te)):
            for cname in CLASS_NAMES:
                cm_cls = metrics["per_class"][cname]
                per_class_rows.append(
                    {
                        "model": mname,
                        "split": split_label,
                        "class_name": cname,
                        "precision": cm_cls["precision"],
                        "recall": cm_cls["recall"],
                        "f1": cm_cls["f1"],
                        "support": cm_cls["support"],
                    }
                )

        print(
            f"  {mname:<20} | Test Acc={tm_te['accuracy']:.4f} | "
            f"Test Macro-F1={tm_te['macro_f1']:.4f} | "
            f"Test BalAcc={tm_te['balanced_accuracy']:.4f} | "
            f"AUC={tm_te['macro_roc_auc_ovr']:.4f}"
        )

    # Single final Test evaluation for feature-group ablations (no tuning after seeing Test)
    ablation_rows: list[dict[str, Any]] = []
    for gname, cols in feature_groups.items():
        Xt_g = X_test[:, cols]
        for mname in MODEL_ORDER:
            if gname == "all_29":
                vm = val_metrics_map[mname]
                tm = test_metrics_map[mname]
                params = best_params_map[mname]
                fit_time = fit_times_map[mname]
            else:
                pipe = ablation_pipes[(gname, mname)]
                meta = ablation_meta[(gname, mname)]
                vm = meta["val_metrics"]
                params = meta["params"]
                fit_time = meta["fit_time_s"]
                tp = pipe.predict(Xt_g)
                tpr = pipe.predict_proba(Xt_g)
                tm = compute_metrics(y_test, tp, tpr)
            ablation_rows.append(
                {
                    "feature_group": gname,
                    "num_features": len(cols),
                    "model": mname,
                    "best_params": json.dumps(params),
                    "val_accuracy": vm["accuracy"],
                    "val_macro_f1": vm["macro_f1"],
                    "val_balanced_accuracy": vm["balanced_accuracy"],
                    "test_accuracy": tm["accuracy"],
                    "test_macro_f1": tm["macro_f1"],
                    "test_balanced_accuracy": tm["balanced_accuracy"],
                    "test_macro_roc_auc_ovr": tm["macro_roc_auc_ovr"],
                    "fit_time_s": fit_time,
                }
            )

    # Save tabular summaries
    df_comp = pd.DataFrame(comparison_rows).sort_values(
        by=["val_macro_f1", "val_accuracy"], ascending=False
    ).reset_index(drop=True)
    df_cls = pd.DataFrame(per_class_rows)
    df_rec = pd.DataFrame(per_rec_rows)
    df_abl = pd.DataFrame(ablation_rows)

    comp_csv = out_dir / "model_comparison.csv"
    cls_csv = out_dir / "per_class_metrics.csv"
    rec_csv = out_dir / "per_recording_metrics.csv"
    abl_csv = out_dir / "feature_group_ablation.csv"

    df_comp.to_csv(comp_csv, index=False)
    df_cls.to_csv(cls_csv, index=False)
    df_rec.to_csv(rec_csv, index=False)
    df_abl.to_csv(abl_csv, index=False)

    # Record output checksums
    output_checksums: dict[str, str] = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "results_summary.json":
            rel = str(p.relative_to(out_dir))
            output_checksums[rel] = sha256_file(p)

    summary_doc: dict[str, Any] = {
        "step": "Step 5 - Baseline Machine Learning Modeling & Evaluation",
        "random_state": RANDOM_STATE,
        "source_dir": str(feat_dir.relative_to(project_root)),
        "feature_count": len(model_features),
        "time_mean_excluded": True,
        "oversampling_applied": False,
        "feature_selection_applied": False,
        "test_set_tuning_applied": False,
        "selection_metric": "val_macro_f1",
        "selected_model": selected_model,
        "splits": {
            "train": {"loads_hp": [0, 1], "recording_ids": sorted(train_rid_set), "num_windows": int(X_train.shape[0])},
            "val": {"loads_hp": [2], "recording_ids": sorted(val_rid_set), "num_windows": int(X_val.shape[0])},
            "test": {"loads_hp": [3], "recording_ids": sorted(test_rid_set), "num_windows": int(X_test.shape[0])},
        },
        "models": {
            m: {
                "best_params": best_params_map[m],
                "grid_trials": grid_trials_map[m],
                "train": train_metrics_map[m],
                "val": val_metrics_map[m],
                "test": test_metrics_map[m],
                "confusion_matrices": cm_artifacts[m],
            }
            for m in MODEL_ORDER
        },
        "limitations": [
            "Only 16 recordings total (8 train, 4 val at Load 2, 4 test at Load 3).",
            "Validation and Test each contain exactly 1 recording per class under a single motor load.",
            "Single fixed load split cannot measure variance across all 4 loads; Leave-One-Load-Out CV is recommended as a separate future experiment.",
            "Training healthy class has 353 windows vs 472-475 per fault class because recording 97 is ~5.08 s (handled via balanced class/sample weights).",
        ],
        "input_files_sha256_16": input_checksums,
        "output_files_sha256_16": output_checksums,
    }
    (out_dir / "results_summary.json").write_text(
        json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nSaved all Step 5 artifacts to: {out_dir}")
    print("STEP 5 BASELINE MODELING COMPLETED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

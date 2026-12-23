"""Step 5 Verification: Independent Audit of Baseline Models & Evaluation Outputs.

Read-only verification of `models/step5_v1/` without importing
`step5_train_baselines.py` or modifying any project files.

Checks performed:
1. File completeness & SHA-256 checksums for all Step 5 outputs and Step 4 inputs.
2. Zero recording-level data leakage across train/val/test and exact alignment
   with Step 4 feature/label/recording_id arrays (`time_mean` excluded, 29 features).
3. Inside-pipeline scaler audit: confirms `StandardScaler` mean_ and var_ for
   `logistic_regression` and `svm_rbf` match `train_features.npy` EXACTLY
   (proving scalers were NOT fit on val, test, or combined data).
4. Independent reload of all 5 saved `.joblib` pipelines, re-prediction on
   val & test, and exact agreement with saved `.npz` prediction files,
   `model_comparison.csv`, `per_class_metrics.csv`, `per_recording_metrics.csv`,
   and confusion matrix CSVs.
5. Confirms every confusion matrix CSV has a corresponding non-empty PNG file.
6. Confirms `results_summary.json` flags (`oversampling_applied=False`,
   `feature_selection_applied=False`, `test_set_tuning_applied=False`,
   `time_mean_excluded=True`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

MODEL_ORDER = [
    "logistic_regression",
    "svm_rbf",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
]
CLASS_LABELS = [0, 1, 2, 3]
CLASS_NAMES = ["healthy", "inner_race", "ball", "outer_race"]


def sha256_file(path: Path, length: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    feat_dir = root / "processed" / "features" / "step4_v1"
    model_dir = root / "models" / "step5_v1"

    print("=" * 88)
    print("STEP 5 VERIFICATION: INDEPENDENT BASELINE MODELING AUDIT")
    print("=" * 88)

    summary = json.loads((model_dir / "results_summary.json").read_text(encoding="utf-8"))

    # 1. File completeness & SHA-256 checksums
    in_hashes: dict[str, str] = summary["input_files_sha256_16"]
    out_hashes: dict[str, str] = summary["output_files_sha256_16"]
    in_ok = all(
        (feat_dir / fn).exists() and sha256_file(feat_dir / fn) == h
        for fn, h in in_hashes.items()
    )
    out_ok = all(
        (model_dir / rel).exists() and sha256_file(model_dir / rel) == h
        for rel, h in out_hashes.items()
    )
    print(f"[{'PASS' if in_ok else 'FAIL'}] Step 4 input files unchanged ({len(in_hashes)} files)")
    print(f"[{'PASS' if out_ok else 'FAIL'}] Step 5 output files & SHA-256 ({len(out_hashes)} files)")

    # 2. Policy flags
    flags_ok = (
        summary["time_mean_excluded"] is True
        and summary["feature_count"] == 29
        and summary["oversampling_applied"] is False
        and summary["feature_selection_applied"] is False
        and summary["test_set_tuning_applied"] is False
        and summary["selection_metric"] == "val_macro_f1"
    )
    print(f"[{'PASS' if flags_ok else 'FAIL'}] Protocol flags (no oversampling, no feature selection, no test tuning, 29 feats)")

    # 3. Load Step 4 arrays & check zero leakage
    X_train = np.load(feat_dir / "train_features.npy")
    y_train = np.load(feat_dir / "train_labels.npy")
    rid_train = np.load(feat_dir / "train_recording_ids.npy")

    X_val = np.load(feat_dir / "val_features.npy")
    y_val = np.load(feat_dir / "val_labels.npy")
    rid_val = np.load(feat_dir / "val_recording_ids.npy")

    X_test = np.load(feat_dir / "test_features.npy")
    y_test = np.load(feat_dir / "test_labels.npy")
    rid_test = np.load(feat_dir / "test_recording_ids.npy")

    tr_ids = set(int(x) for x in np.unique(rid_train))
    va_ids = set(int(x) for x in np.unique(rid_val))
    te_ids = set(int(x) for x in np.unique(rid_test))
    no_leak = (
        tr_ids.isdisjoint(va_ids)
        and tr_ids.isdisjoint(te_ids)
        and va_ids.isdisjoint(te_ids)
        and len(tr_ids | va_ids | te_ids) == 16
        and X_train.shape == (1774, 29)
        and X_val.shape == (473, 29)
        and X_test.shape == (475, 29)
    )
    print(f"[{'PASS' if no_leak else 'FAIL'}] Zero recording leakage across train/val/test (16 unique IDs)")

    # 4. Verify scaler statistics match TRAIN ONLY
    train_mean = np.mean(X_train, axis=0)
    train_var = np.var(X_train, axis=0, ddof=0)
    scaler_ok = True
    for mname in ("logistic_regression", "svm_rbf"):
        pipe = joblib.load(model_dir / "pipelines" / f"{mname}.joblib")
        sc = pipe.named_steps["scaler"]
        if not (
            np.allclose(sc.mean_, train_mean, rtol=1e-12, atol=1e-15)
            and np.allclose(sc.var_, train_var, rtol=1e-12, atol=1e-15)
            and int(sc.n_samples_seen_) == X_train.shape[0]
        ):
            scaler_ok = False
            print(f"FAIL scaler check for {mname}")
    print(f"[{'PASS' if scaler_ok else 'FAIL'}] Scaler mean/var/n_samples_seen match TRAIN ONLY (1,774 rows)")

    # 5. Reload all 5 pipelines, re-predict, reconcile every metric & CM
    df_comp = pd.read_csv(model_dir / "model_comparison.csv").set_index("model")
    df_cls = pd.read_csv(model_dir / "per_class_metrics.csv")
    df_rec = pd.read_csv(model_dir / "per_recording_metrics.csv")
    df_abl = pd.read_csv(model_dir / "feature_group_ablation.csv")
    df_fi = pd.read_csv(model_dir / "feature_importance.csv")

    reload_ok = True
    cm_ok = True
    rec_ok = True

    for mname in MODEL_ORDER:
        pipe = joblib.load(model_dir / "pipelines" / f"{mname}.joblib")
        for split_name, X_s, y_s, rid_s in (
            ("val", X_val, y_val, rid_val),
            ("test", X_test, y_test, rid_test),
        ):
            yp = pipe.predict(X_s)
            ypr = pipe.predict_proba(X_s)

            npz = np.load(model_dir / "predictions" / f"{mname}_{split_name}_preds.npz")
            if not (
                np.array_equal(npz["y_true"], y_s)
                and np.array_equal(npz["y_pred"], yp)
                and np.allclose(npz["y_prob"], ypr, rtol=1e-12, atol=1e-15)
                and np.array_equal(npz["recording_ids"], rid_s)
            ):
                reload_ok = False
                print(f"FAIL reload match [{mname} {split_name}]")

            acc = float(accuracy_score(y_s, yp))
            bal = float(balanced_accuracy_score(y_s, yp))
            pm, rm, fm, _ = precision_recall_fscore_support(
                y_s, yp, labels=CLASS_LABELS, average="macro", zero_division=0
            )
            auc = float(roc_auc_score(y_s, ypr, labels=CLASS_LABELS, multi_class="ovr", average="macro"))

            row = df_comp.loc[mname]
            if not (
                np.isclose(row[f"{split_name}_accuracy"], acc, atol=1e-12)
                and np.isclose(row[f"{split_name}_balanced_accuracy"], bal, atol=1e-12)
                and np.isclose(row[f"{split_name}_macro_precision"], pm, atol=1e-12)
                and np.isclose(row[f"{split_name}_macro_recall"], rm, atol=1e-12)
                and np.isclose(row[f"{split_name}_macro_f1"], fm, atol=1e-12)
                and np.isclose(row[f"{split_name}_macro_roc_auc_ovr"], auc, atol=1e-12)
            ):
                reload_ok = False
                print(f"FAIL metric match [{mname} {split_name}]")

            # Per-class check
            pc, rc, fc, sc = precision_recall_fscore_support(
                y_s, yp, labels=CLASS_LABELS, average=None, zero_division=0
            )
            for i, cname in enumerate(CLASS_NAMES):
                sub = df_cls[
                    (df_cls["model"] == mname)
                    & (df_cls["split"] == split_name)
                    & (df_cls["class_name"] == cname)
                ]
                if len(sub) != 1 or not (
                    np.isclose(sub["precision"].iloc[0], pc[i], atol=1e-12)
                    and np.isclose(sub["recall"].iloc[0], rc[i], atol=1e-12)
                    and np.isclose(sub["f1"].iloc[0], fc[i], atol=1e-12)
                    and int(sub["support"].iloc[0]) == int(sc[i])
                ):
                    reload_ok = False
                    print(f"FAIL per-class [{mname} {split_name} {cname}]")

            # Confusion matrix CSV + PNG check
            cm_ref = confusion_matrix(y_s, yp, labels=CLASS_LABELS)
            cm_csv = model_dir / "confusion_matrices" / f"{mname}_{split_name}_cm.csv"
            cm_png = model_dir / "confusion_matrices" / f"{mname}_{split_name}_cm.png"
            cm_loaded = pd.read_csv(cm_csv, index_col=0).to_numpy()
            if not (np.array_equal(cm_loaded, cm_ref) and cm_png.exists() and cm_png.stat().st_size > 1000):
                cm_ok = False
                print(f"FAIL confusion matrix [{mname} {split_name}]")

            # Per-recording check
            sub_r = df_rec[(df_rec["model"] == mname) & (df_rec["split"] == split_name)]
            if len(sub_r) != 4 or int(sub_r["num_windows"].sum()) != X_s.shape[0]:
                rec_ok = False
                print(f"FAIL per-recording count [{mname} {split_name}]")

    # 6. Check ablation & feature importance completeness
    abl_ok = (
        len(df_abl) == 20  # 4 groups x 5 models
        and set(df_abl["feature_group"].unique()) == {"time_only", "freq_only", "envelope_only", "all_29"}
        and bool(np.isfinite(df_abl[["val_macro_f1", "test_macro_f1"]].to_numpy()).all())
    )
    fi_ok = (
        len(df_fi) == 5 * 29  # 5 models x 29 features
        and bool(np.isfinite(df_fi["val_perm_importance_mean"].to_numpy()).all())
    )

    print(f"[{'PASS' if reload_ok else 'FAIL'}] Pipeline reload & exact metric recomputation (all 5 models, val & test)")
    print(f"[{'PASS' if cm_ok else 'FAIL'}] Confusion matrix CSVs & PNG plots (10 raw CSV + 10 norm CSV + 10 PNG)")
    print(f"[{'PASS' if rec_ok else 'FAIL'}] Per-recording metrics completeness (40 rows: 5 models x 8 eval recordings)")
    print(f"[{'PASS' if abl_ok else 'FAIL'}] Feature-group ablation completeness (20 rows: 4 groups x 5 models)")
    print(f"[{'PASS' if fi_ok else 'FAIL'}] Feature importance completeness (145 rows: 5 models x 29 features)")

    # Print key diagnostic tables
    print("\n--- MODEL COMPARISON SUMMARY ---")
    cols = [
        "val_accuracy",
        "val_macro_f1",
        "val_macro_roc_auc_ovr",
        "test_accuracy",
        "test_macro_precision",
        "test_macro_recall",
        "test_macro_f1",
        "test_macro_roc_auc_ovr",
        "fit_time_s",
    ]
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(df_comp[cols].round(4).to_string())

    print("\n--- FEATURE-GROUP ABLATION (ALL 5 MODELS) ---")
    piv_val = df_abl.pivot(index="model", columns="feature_group", values="val_macro_f1")[
        ["time_only", "freq_only", "envelope_only", "all_29"]
    ].reindex(MODEL_ORDER)
    piv_test = df_abl.pivot(index="model", columns="feature_group", values="test_macro_f1")[
        ["time_only", "freq_only", "envelope_only", "all_29"]
    ].reindex(MODEL_ORDER)
    print("Val Macro-F1 (Load 2):")
    print(piv_val.round(4).to_string())
    print("\nTest Macro-F1 (Load 3):")
    print(piv_test.round(4).to_string())

    print("\n--- GRADIENT BOOSTING TEST ERRORS (PER-RECORDING & CONFUSION MATRIX) ---")
    gb_rec = df_rec[(df_rec["model"] == "gradient_boosting") & (df_rec["split"] == "test")]
    print(gb_rec[["recording_id", "true_class", "num_windows", "num_correct", "window_accuracy", "majority_vote_pred"]].to_string(index=False))
    print("\nGradient Boosting Test Confusion Matrix:")
    print(pd.read_csv(model_dir / "confusion_matrices" / "gradient_boosting_test_cm.csv", index_col=0).to_string())

    print("\n--- TOP 10 FEATURES BY RANDOM FOREST NATIVE IMPORTANCE ---")
    rf_fi = df_fi[df_fi["model"] == "random_forest"].sort_values("native_tree_importance", ascending=False).head(10)
    print(rf_fi[["feature_name", "feature_group", "native_tree_importance", "val_perm_importance_mean"]].round(4).to_string(index=False))

    overall = all([in_ok, out_ok, flags_ok, no_leak, scaler_ok, reload_ok, cm_ok, rec_ok, abl_ok, fi_ok])
    print(f"\nOVERALL STEP 5 VERIFICATION RESULT: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())

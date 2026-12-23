"""Step 6: Supplemental Generalization, Noise Robustness & Diagnostic Experiments.

IMPORTANT: All outputs are SUPPLEMENTAL diagnostics saved exclusively under
`experiments_out/step6_v1/`. They do NOT overwrite, alter, or re-tune the
frozen Step 5 baseline Test (Load 3) results in `models/step5_v1/`.

Experiments implemented:
- 6A: 4-Fold Leave-One-Load-Out (LOLO) CV using fixed Step 5 winning
      hyperparameters (disclosed as selected on Load 2 in Step 5). Held-out
      test folds always use 0% overlap (stride=1024); train folds use 50%
      overlap (stride=512). All preprocessing is fit strictly inside each fold.
      Includes a separate neutral-default sensitivity comparison and a 4-group
      feature ablation across all 4 folds.
- 6B: Controlled Additive White Gaussian Noise (AWGN) robustness testing on the
      FROZEN Step 5 pipelines (read-only; no retraining on noisy data):
      - Mode 1: Per-window proportional SNR (constant dB relative to window AC power)
      - Mode 2: Fixed global noise floor scaled relative to Train healthy mean AC RMS
      SNR levels: Clean (inf), 20, 15, 10, 5, 0, -5 dB across 5 random seeds.
      Records realized empirical SNR for every noisy evaluation.
- 6C: Genuine fault characteristics vs load-specific patterns diagnostics:
      1. Between-class variance vs within-class load-drift ratio (29 features)
      2. 21-feature amplitude-invariant (shape-only) 4-fold LOLO ablation
      3. Leave-One-Class-Out load-prediction probe (cross-class load leakage check)
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from features.step4_extract_features import (  # noqa: E402
    MODEL_FEATURES,
    WINDOW_SIZE,
    extract_window_features,
)

RANDOM_STATE = 42
NOISE_SEEDS = [42, 43, 44, 45, 46]
SNR_LEVELS_DB: list[float | None] = [None, 20.0, 15.0, 10.0, 5.0, 0.0, -5.0]  # None = Clean
TRAIN_STRIDE = 512   # 50% overlap on training folds
TEST_STRIDE = 1024   # 0% overlap on held-out test folds
CLASS_LABELS = [0, 1, 2, 3]
CLASS_NAMES = ["healthy", "inner_race", "ball", "outer_race"]
MODEL_ORDER = [
    "logistic_regression",
    "svm_rbf",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
]

# Raw-amplitude features excluded in the 21-feature shape-only ablation
RAW_AMPLITUDE_FEATURES = [
    "time_rms",
    "time_std",
    "time_var",
    "time_peak",
    "time_peak_to_peak",
    "freq_peak_magnitude",
    "freq_spectral_energy",
    "env_rms",
]
SHAPE_ONLY_FEATURES = [f for f in MODEL_FEATURES if f not in RAW_AMPLITUDE_FEATURES]

# Neutral sklearn default hyperparameters for separate sensitivity comparison
NEUTRAL_DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "logistic_regression": {"clf__C": 1.0},
    "svm_rbf": {"clf__C": 1.0, "clf__gamma": "scale"},
    "random_forest": {"clf__n_estimators": 100, "clf__max_depth": None, "clf__min_samples_leaf": 1},
    "extra_trees": {"clf__n_estimators": 100, "clf__max_depth": None, "clf__min_samples_leaf": 1},
    "gradient_boosting": {"clf__n_estimators": 100, "clf__learning_rate": 0.1, "clf__max_depth": 3},
}


def sha256_file(path: Path, length: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def build_pipeline(model_name: str, params: dict[str, Any]) -> Pipeline:
    if model_name == "logistic_regression":
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        )
    elif model_name == "svm_rbf":
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE)),
            ]
        )
    elif model_name == "random_forest":
        pipe = Pipeline([("clf", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1))])
    elif model_name == "extra_trees":
        pipe = Pipeline([("clf", ExtraTreesClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1))])
    elif model_name == "gradient_boosting":
        pipe = Pipeline([("clf", GradientBoostingClassifier(random_state=RANDOM_STATE))])
    else:
        raise ValueError(f"Unknown model: {model_name}")
    pipe.set_params(**params)
    return pipe


def fit_pipeline(pipe: Pipeline, model_name: str, X_tr: np.ndarray, y_tr: np.ndarray) -> float:
    t0 = time.perf_counter()
    if model_name == "gradient_boosting":
        sw = compute_sample_weight(class_weight="balanced", y=y_tr)
        pipe.fit(X_tr, y_tr, clf__sample_weight=sw)
    else:
        pipe.fit(X_tr, y_tr)
    return float(time.perf_counter() - t0)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    bal = float(balanced_accuracy_score(y_true, y_pred))
    pm, rm, fm, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0
    )
    pc, rc, fc, sc = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0
    )
    auc = float(roc_auc_score(y_true, y_prob, labels=CLASS_LABELS, multi_class="ovr", average="macro"))
    return {
        "accuracy": acc,
        "balanced_accuracy": bal,
        "macro_precision": float(pm),
        "macro_recall": float(rm),
        "macro_f1": float(fm),
        "macro_roc_auc_ovr": auc,
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(pc[i]),
                "recall": float(rc[i]),
                "f1": float(fc[i]),
                "support": int(sc[i]),
            }
            for i in range(len(CLASS_NAMES))
        },
    }


def segment_and_extract(
    signal_12k: np.ndarray, stride: int, rec_id: int
) -> tuple[np.ndarray, np.ndarray]:
    """Segment a 12 kHz signal into unpadded windows and extract 29 Step 4 features."""
    n = int(signal_12k.size)
    k = (n - WINDOW_SIZE) // stride + 1
    windows = np.stack([signal_12k[i * stride : i * stride + WINDOW_SIZE] for i in range(k)], axis=0).astype(
        np.float64, copy=False
    )
    feats = np.empty((k, len(MODEL_FEATURES)), dtype=np.float64)
    for i in range(k):
        _, vec = extract_window_features(windows[i], context=f"lolo rec={rec_id} stride={stride} i={i}")
        feats[i] = vec
    return windows, feats


def save_cm_plot_and_csv(
    y_true: np.ndarray, y_pred: np.ndarray, title: str, out_prefix: Path
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

    pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in CLASS_NAMES],
        columns=[f"pred_{c}" for c in CLASS_NAMES],
    ).to_csv(out_prefix.with_suffix(".csv"))

    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=150)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(CLASS_NAMES, rotation=25, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)
    for i in range(4):
        for j in range(4):
            val = cm_norm[i, j]
            ax.text(
                j, i, f"{cm[i, j]}\n({val * 100:.1f}%)",
                ha="center", va="center", color="white" if val >= 0.5 else "black", fontsize=9,
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall")
    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".png"))
    plt.close(fig)


def extract_batch_features(windows: np.ndarray, ctx_prefix: str) -> np.ndarray:
    feats = np.empty((windows.shape[0], len(MODEL_FEATURES)), dtype=np.float64)
    for i in range(windows.shape[0]):
        _, vec = extract_window_features(windows[i], context=f"{ctx_prefix}[{i}]")
        feats[i] = vec
    return feats


def add_awgn_proportional(
    windows: np.ndarray, snr_db: float, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    """Add per-window AWGN at target SNR_dB relative to each window's AC power."""
    x_ac = windows - np.mean(windows, axis=1, keepdims=True)
    sig_power = np.var(x_ac, axis=1, ddof=0, keepdims=True)
    noise_std = np.sqrt(sig_power / (10.0 ** (snr_db / 10.0)))
    noise = rng.normal(loc=0.0, scale=1.0, size=windows.shape) * noise_std
    emp_power_noise = np.mean(noise ** 2, axis=1, keepdims=True)
    emp_snr_db = float(np.mean(10.0 * np.log10(sig_power / np.maximum(emp_power_noise, 1e-30))))
    return windows + noise, emp_snr_db


def add_awgn_fixed_floor(
    windows: np.ndarray, ref_rms: float, snr_db: float, rng: np.random.Generator
) -> tuple[np.ndarray, float, float]:
    """Add global constant-variance AWGN scaled relative to Train healthy mean AC RMS."""
    noise_std = ref_rms / (10.0 ** (snr_db / 20.0))
    noise = rng.normal(loc=0.0, scale=noise_std, size=windows.shape)
    x_ac = windows - np.mean(windows, axis=1, keepdims=True)
    sig_power = np.var(x_ac, axis=1, ddof=0)
    emp_noise_power = np.mean(noise ** 2, axis=1)
    emp_snr_mean_db = float(np.mean(10.0 * np.log10(sig_power / np.maximum(emp_noise_power, 1e-30))))
    emp_ref_snr_db = float(10.0 * np.log10((ref_rms ** 2) / np.maximum(np.mean(noise ** 2), 1e-30)))
    return windows + noise, emp_ref_snr_db, emp_snr_mean_db


def run_lolo_block(
    rec_cache: dict[int, dict[str, Any]],
    params_map: dict[str, dict[str, Any]],
    feature_cols: list[int],
    model_names: list[str],
    label_tag: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Execute strict 4-fold Leave-One-Load-Out CV on the given feature indices."""
    fold_rows: list[dict[str, Any]] = []
    per_cls_rows: list[dict[str, Any]] = []
    per_rec_rows: list[dict[str, Any]] = []
    oof_store: dict[str, dict[str, list[np.ndarray]]] = {
        m: {"y_true": [], "y_pred": [], "y_prob": [], "rids": [], "loads": []} for m in model_names
    }

    for test_load in range(4):
        tr_recs = sorted(
            (r for r in rec_cache.values() if r["load_hp"] != test_load),
            key=lambda r: r["recording_id"],
        )
        te_recs = sorted(
            (r for r in rec_cache.values() if r["load_hp"] == test_load),
            key=lambda r: r["recording_id"],
        )

        tr_ids = {r["recording_id"] for r in tr_recs}
        te_ids = {r["recording_id"] for r in te_recs}
        tr_loads = {r["load_hp"] for r in tr_recs}
        assert tr_ids.isdisjoint(te_ids), f"Recording leakage in fold {test_load}!"
        assert test_load not in tr_loads, f"Load leakage in fold {test_load}!"

        X_tr = np.concatenate([r["feats_train"][:, feature_cols] for r in tr_recs], axis=0)
        y_tr = np.concatenate([np.full(r["feats_train"].shape[0], r["class_label"], dtype=np.int64) for r in tr_recs])

        X_te = np.concatenate([r["feats_test"][:, feature_cols] for r in te_recs], axis=0)
        y_te = np.concatenate([np.full(r["feats_test"].shape[0], r["class_label"], dtype=np.int64) for r in te_recs])
        rid_te = np.concatenate([np.full(r["feats_test"].shape[0], r["recording_id"], dtype=np.int64) for r in te_recs])
        ld_te = np.full(y_te.shape[0], test_load, dtype=np.int64)

        for mname in model_names:
            pipe = build_pipeline(mname, params_map[mname])
            fit_time = fit_pipeline(pipe, mname, X_tr, y_tr)
            yp = pipe.predict(X_te)
            ypr = pipe.predict_proba(X_te)
            m = compute_metrics(y_te, yp, ypr)

            oof_store[mname]["y_true"].append(y_te)
            oof_store[mname]["y_pred"].append(yp)
            oof_store[mname]["y_prob"].append(ypr)
            oof_store[mname]["rids"].append(rid_te)
            oof_store[mname]["loads"].append(ld_te)

            fold_rows.append(
                {
                    "experiment_type": "supplemental_step6",
                    "variant": label_tag,
                    "fold": test_load,
                    "test_load_hp": test_load,
                    "train_loads": str(sorted(tr_loads)),
                    "train_windows": int(X_tr.shape[0]),
                    "test_windows": int(X_te.shape[0]),
                    "model": mname,
                    "params": json.dumps(params_map[mname]),
                    "accuracy": m["accuracy"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"],
                    "macro_f1": m["macro_f1"],
                    "macro_roc_auc_ovr": m["macro_roc_auc_ovr"],
                    "fit_time_s": fit_time,
                }
            )
            for cname in CLASS_NAMES:
                cm_c = m["per_class"][cname]
                per_cls_rows.append(
                    {
                        "experiment_type": "supplemental_step6",
                        "variant": label_tag,
                        "scope": f"fold_{test_load}",
                        "model": mname,
                        "class_name": cname,
                        "precision": cm_c["precision"],
                        "recall": cm_c["recall"],
                        "f1": cm_c["f1"],
                        "support": cm_c["support"],
                    }
                )
            for r in te_recs:
                rid = r["recording_id"]
                mask = rid_te == rid
                yt_r = y_te[mask]
                yp_r = yp[mask]
                maj = int(np.argmax(np.bincount(yp_r, minlength=4)))
                per_rec_rows.append(
                    {
                        "experiment_type": "supplemental_step6",
                        "variant": label_tag,
                        "fold": test_load,
                        "load_hp": test_load,
                        "recording_id": rid,
                        "true_class": r["class_name"],
                        "model": mname,
                        "num_windows": int(mask.sum()),
                        "num_correct": int(np.sum(yp_r == yt_r)),
                        "window_accuracy": float(np.mean(yp_r == yt_r)),
                        "majority_vote_pred": CLASS_NAMES[maj],
                        "majority_vote_correct": bool(maj == r["class_label"]),
                    }
                )

    oof_arrays: dict[str, dict[str, np.ndarray]] = {}
    for mname in model_names:
        oof_arrays[mname] = {k: np.concatenate(v, axis=0) for k, v in oof_store[mname].items()}
    return fold_rows, per_cls_rows, per_rec_rows, oof_arrays


def main() -> int:
    out_dir = PROJECT_ROOT / "experiments_out" / "step6_v1"
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(
            f"Step 6 output directory already exists: {out_dir}. "
            "Refusing to overwrite existing results."
        )
    # Claim the output root atomically so a concurrent run cannot slip past
    # the existence check and write into the same results directory.
    out_dir.mkdir(parents=True, exist_ok=False)

    lolo_dir = out_dir / "lolo"
    lolo_cm_dir = lolo_dir / "confusion_matrices"
    noise_dir = out_dir / "noise_robustness"
    noise_plot_dir = noise_dir / "plots"
    diag_dir = out_dir / "diagnostics"
    diag_plot_dir = diag_dir / "plots"
    for d in (lolo_dir, lolo_cm_dir, noise_dir, noise_plot_dir, diag_dir, diag_plot_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("STEP 6: SUPPLEMENTAL LOLO CV, NOISE ROBUSTNESS & DIAGNOSTIC EXPERIMENTS")
    print("=" * 88)
    print("NOTE: Supplemental only — frozen Step 5 baseline results remain untouched.")

    step3_dir = PROJECT_ROOT / "processed" / "segments" / "step3_w1024"
    step4_dir = PROJECT_ROOT / "processed" / "features" / "step4_v1"
    step5_dir = PROJECT_ROOT / "models" / "step5_v1"

    step4_cfg = json.loads((step4_dir / "config.json").read_text(encoding="utf-8"))
    step5_sum = json.loads((step5_dir / "results_summary.json").read_text(encoding="utf-8"))
    fnames_doc = json.loads((step4_dir / "feature_names.json").read_text(encoding="utf-8"))
    groups = fnames_doc["groups"]

    # Record checksums of frozen Step 4 & Step 5 artifacts (read-only verification reference)
    frozen_refs: dict[str, dict[str, str]] = {"step4": {}, "step5": {}}
    for fn in step4_cfg["output_files_sha256_16"]:
        frozen_refs["step4"][fn] = sha256_file(step4_dir / fn)
    for rel in step5_sum["output_files_sha256_16"]:
        frozen_refs["step5"][rel] = sha256_file(step5_dir / rel)

    step5_params: dict[str, dict[str, Any]] = {
        m: step5_sum["models"][m]["best_params"] for m in MODEL_ORDER
    }

    # --- Load all 16 raw 12 kHz signals & cache train (50%) and test (0%) features ---
    rec_summary = pd.read_csv(step3_dir / "recording_summary.csv")
    rec_cache: dict[int, dict[str, Any]] = {}
    for _, row in rec_summary.iterrows():
        rid = int(row["recording_id"])
        src = PROJECT_ROOT / str(row["source_file"])
        if src.suffix == ".npy":
            sig = np.load(src)
        else:
            sig = np.asarray(loadmat(src)[str(row["de_key"])]).squeeze()
        win_tr, feat_tr = segment_and_extract(sig, TRAIN_STRIDE, rid)
        win_te, feat_te = segment_and_extract(sig, TEST_STRIDE, rid)
        rec_cache[rid] = {
            "recording_id": rid,
            "class_label": int(row["class_label"]),
            "class_name": str(row["class_name"]),
            "load_hp": int(row["verified_load_hp"]),
            "win_train": win_tr,
            "feats_train": feat_tr,
            "win_test": win_te,
            "feats_test": feat_te,
        }

    # =========================================================================
    # 6A. 4-FOLD LEAVE-ONE-LOAD-OUT CROSS-VALIDATION
    # =========================================================================
    print("\n--- 6A: 4-FOLD LEAVE-ONE-LOAD-OUT CV (FIXED STEP 5 PARAMS, ALL 29 FEATS) ---")
    all_cols = list(range(len(MODEL_FEATURES)))
    fold_rows, per_cls_rows, per_rec_rows, oof_arrays = run_lolo_block(
        rec_cache, step5_params, all_cols, MODEL_ORDER, "step5_fixed_params_all29"
    )

    df_lolo_folds = pd.DataFrame(fold_rows)
    df_lolo_rec = pd.DataFrame(per_rec_rows)

    summary_rows: list[dict[str, Any]] = []
    for mname in MODEL_ORDER:
        sub = df_lolo_folds[df_lolo_folds["model"] == mname]
        oof = oof_arrays[mname]
        m_oof = compute_metrics(oof["y_true"], oof["y_pred"], oof["y_prob"])
        summary_rows.append(
            {
                "experiment_type": "supplemental_step6",
                "variant": "step5_fixed_params_all29",
                "model": mname,
                "fold_acc_mean": float(sub["accuracy"].mean()),
                "fold_acc_std": float(sub["accuracy"].std(ddof=0)),
                "fold_bal_acc_mean": float(sub["balanced_accuracy"].mean()),
                "fold_bal_acc_std": float(sub["balanced_accuracy"].std(ddof=0)),
                "fold_macro_f1_mean": float(sub["macro_f1"].mean()),
                "fold_macro_f1_std": float(sub["macro_f1"].std(ddof=0)),
                "fold_macro_prec_mean": float(sub["macro_precision"].mean()),
                "fold_macro_rec_mean": float(sub["macro_recall"].mean()),
                "fold_macro_auc_mean": float(sub["macro_roc_auc_ovr"].mean()),
                "oof_total_windows": int(oof["y_true"].size),
                "oof_accuracy": m_oof["accuracy"],
                "oof_balanced_accuracy": m_oof["balanced_accuracy"],
                "oof_macro_precision": m_oof["macro_precision"],
                "oof_macro_recall": m_oof["macro_recall"],
                "oof_macro_f1": m_oof["macro_f1"],
                "oof_macro_roc_auc_ovr": m_oof["macro_roc_auc_ovr"],
                "oof_recordings_correct_maj_vote": int(
                    df_lolo_rec[df_lolo_rec["model"] == mname]["majority_vote_correct"].sum()
                ),
            }
        )
        for cname in CLASS_NAMES:
            cm_c = m_oof["per_class"][cname]
            per_cls_rows.append(
                {
                    "experiment_type": "supplemental_step6",
                    "variant": "step5_fixed_params_all29",
                    "scope": "pooled_oof",
                    "model": mname,
                    "class_name": cname,
                    "precision": cm_c["precision"],
                    "recall": cm_c["recall"],
                    "f1": cm_c["f1"],
                    "support": cm_c["support"],
                }
            )

        save_cm_plot_and_csv(
            oof["y_true"],
            oof["y_pred"],
            f"SUPPLEMENTAL LOLO OOF — {mname}\nAcc={m_oof['accuracy']:.4f} | Macro-F1={m_oof['macro_f1']:.4f}",
            lolo_cm_dir / f"{mname}_lolo_oof_cm",
        )
        for fold in range(4):
            fm = oof["loads"] == fold
            pd.DataFrame(
                confusion_matrix(oof["y_true"][fm], oof["y_pred"][fm], labels=CLASS_LABELS),
                index=[f"true_{c}" for c in CLASS_NAMES],
                columns=[f"pred_{c}" for c in CLASS_NAMES],
            ).to_csv(lolo_cm_dir / f"{mname}_fold{fold}_cm.csv")

        s = summary_rows[-1]
        print(
            f"  {mname:<20} | F1={s['fold_macro_f1_mean']:.4f}±{s['fold_macro_f1_std']:.4f} | "
            f"BalAcc={s['fold_bal_acc_mean']:.4f}±{s['fold_bal_acc_std']:.4f} | "
            f"OOF_F1={s['oof_macro_f1']:.4f} | MajVote={s['oof_recordings_correct_maj_vote']}/16"
        )

    df_lolo_sum = pd.DataFrame(summary_rows)
    df_lolo_cls = pd.DataFrame(per_cls_rows)
    df_lolo_folds.to_csv(lolo_dir / "lolo_fold_metrics.csv", index=False)
    df_lolo_sum.to_csv(lolo_dir / "lolo_summary.csv", index=False)
    df_lolo_cls.to_csv(lolo_dir / "lolo_per_class_metrics.csv", index=False)
    df_lolo_rec.to_csv(lolo_dir / "lolo_per_recording_metrics.csv", index=False)

    # Separate neutral-default sensitivity comparison (keeps primary LOLO distinct)
    print("\n--- 6A-SENS: NEUTRAL DEFAULT HYPERPARAMETERS SENSITIVITY ---")
    nd_rows, _, _, nd_oof = run_lolo_block(
        rec_cache, NEUTRAL_DEFAULT_PARAMS, all_cols, MODEL_ORDER, "neutral_defaults_all29"
    )
    nd_sum_rows = []
    df_nd = pd.DataFrame(nd_rows)
    for mname in MODEL_ORDER:
        sub = df_nd[df_nd["model"] == mname]
        mo = compute_metrics(nd_oof[mname]["y_true"], nd_oof[mname]["y_pred"], nd_oof[mname]["y_prob"])
        nd_sum_rows.append(
            {
                "experiment_type": "supplemental_step6_sensitivity",
                "model": mname,
                "params": json.dumps(NEUTRAL_DEFAULT_PARAMS[mname]),
                "fold_macro_f1_mean": float(sub["macro_f1"].mean()),
                "fold_macro_f1_std": float(sub["macro_f1"].std(ddof=0)),
                "fold_bal_acc_mean": float(sub["balanced_accuracy"].mean()),
                "oof_macro_f1": mo["macro_f1"],
                "oof_accuracy": mo["accuracy"],
            }
        )
        print(
            f"  {mname:<20} | F1={nd_sum_rows[-1]['fold_macro_f1_mean']:.4f}±"
            f"{nd_sum_rows[-1]['fold_macro_f1_std']:.4f} | OOF_F1={mo['macro_f1']:.4f}"
        )
    pd.DataFrame(nd_sum_rows).to_csv(lolo_dir / "lolo_neutral_defaults_sensitivity.csv", index=False)

    # 4-group feature ablation inside LOLO
    print("\n--- 6A-ABL: FEATURE-GROUP ABLATION ACROSS 4 LOLO FOLDS ---")
    abl_groups = {
        "time_only": [MODEL_FEATURES.index(f) for f in groups["time_domain"]],
        "freq_only": [MODEL_FEATURES.index(f) for f in groups["frequency_domain"]],
        "envelope_only": [MODEL_FEATURES.index(f) for f in groups["hilbert_envelope"]],
        "all_29": all_cols,
    }
    abl_rows: list[dict[str, Any]] = []
    for gname, cols in abl_groups.items():
        if gname == "all_29":
            fr = fold_rows
        else:
            fr, _, _, _ = run_lolo_block(rec_cache, step5_params, cols, MODEL_ORDER, f"ablation_{gname}")
        df_g = pd.DataFrame(fr)
        for _, r in df_g.iterrows():
            abl_rows.append(
                {
                    "experiment_type": "supplemental_step6",
                    "feature_group": gname,
                    "num_features": len(cols),
                    "fold": int(r["fold"]),
                    "model": str(r["model"]),
                    "accuracy": float(r["accuracy"]),
                    "balanced_accuracy": float(r["balanced_accuracy"]),
                    "macro_f1": float(r["macro_f1"]),
                    "macro_roc_auc_ovr": float(r["macro_roc_auc_ovr"]),
                }
            )
    df_lolo_abl = pd.DataFrame(abl_rows)
    df_lolo_abl.to_csv(lolo_dir / "lolo_ablation.csv", index=False)
    print(
        df_lolo_abl.groupby(["model", "feature_group"])["macro_f1"]
        .mean()
        .unstack()[["time_only", "freq_only", "envelope_only", "all_29"]]
        .reindex(MODEL_ORDER)
        .round(4)
        .to_string()
    )

    # =========================================================================
    # 6B. CONTROLLED AWGN NOISE ROBUSTNESS ON FROZEN STEP 5 PIPELINES
    # =========================================================================
    print("\n--- 6B: NOISE ROBUSTNESS (FROZEN STEP 5 MODELS, 2 MODES x 7 SNRs x 5 SEEDS) ---")
    frozen_pipes = {m: joblib.load(step5_dir / "pipelines" / f"{m}.joblib") for m in MODEL_ORDER}

    # Load Step 3 raw windows & labels for val (Load 2) and test (Load 3)
    w_train = np.load(step3_dir / "train_segments.npy")
    y_train_s3 = np.load(step3_dir / "train_labels.npy")
    eval_data = {
        "val": (np.load(step3_dir / "val_segments.npy"), np.load(step3_dir / "val_labels.npy")),
        "test": (np.load(step3_dir / "test_segments.npy"), np.load(step3_dir / "test_labels.npy")),
    }
    # Global fixed noise floor reference: Train healthy (label 0) mean AC RMS
    w_tr_healthy = w_train[y_train_s3 == 0]
    healthy_ref_rms = float(np.mean(np.std(w_tr_healthy, axis=1, ddof=0)))
    print(f"Train healthy mean AC RMS (fixed-floor reference): {healthy_ref_rms:.6f}")

    prop_raw_rows: list[dict[str, Any]] = []
    floor_raw_rows: list[dict[str, Any]] = []
    noise_cls_rows: list[dict[str, Any]] = []

    for mode in ("proportional", "fixed_floor"):
        for snr_db in SNR_LEVELS_DB:
            snr_label = "clean" if snr_db is None else f"{int(snr_db)}dB"
            seeds = [RANDOM_STATE] if snr_db is None else NOISE_SEEDS
            for split_name in ("val", "test"):
                w_clean, y_eval = eval_data[split_name]
                for seed in seeds:
                    if snr_db is None:
                        X_ev = np.load(step4_dir / f"{split_name}_features.npy")
                        emp_snr_val = float("inf")
                        emp_ref_snr = float("inf")
                    else:
                        rng = np.random.default_rng(seed + (0 if mode == "proportional" else 1000) + int((snr_db + 10) * 10) + (0 if split_name == "val" else 5000))
                        if mode == "proportional":
                            w_noisy, emp_snr_val = add_awgn_proportional(w_clean, snr_db, rng)
                            emp_ref_snr = emp_snr_val
                        else:
                            w_noisy, emp_ref_snr, emp_snr_val = add_awgn_fixed_floor(w_clean, healthy_ref_rms, snr_db, rng)
                        X_ev = extract_batch_features(w_noisy, f"{mode}_{split_name}_{snr_label}_s{seed}")

                    if not np.isfinite(X_ev).all():
                        raise ValueError(f"Non-finite features under AWGN: {mode} {split_name} {snr_label} s{seed}")

                    for mname in MODEL_ORDER:
                        pipe = frozen_pipes[mname]
                        yp = pipe.predict(X_ev)
                        ypr = pipe.predict_proba(X_ev)
                        m = compute_metrics(y_eval, yp, ypr)
                        row = {
                            "experiment_type": "supplemental_step6",
                            "noise_mode": mode,
                            "split": split_name,
                            "target_snr_db": "clean" if snr_db is None else snr_db,
                            "snr_sort_key": 999.0 if snr_db is None else snr_db,
                            "seed": seed,
                            "empirical_ref_snr_db": emp_ref_snr,
                            "empirical_mean_window_snr_db": emp_snr_val,
                            "model": mname,
                            "accuracy": m["accuracy"],
                            "balanced_accuracy": m["balanced_accuracy"],
                            "macro_precision": m["macro_precision"],
                            "macro_recall": m["macro_recall"],
                            "macro_f1": m["macro_f1"],
                            "macro_roc_auc_ovr": m["macro_roc_auc_ovr"],
                        }
                        if mode == "proportional":
                            prop_raw_rows.append(row)
                        else:
                            floor_raw_rows.append(row)

                        if split_name == "test":
                            for cname in CLASS_NAMES:
                                c = m["per_class"][cname]
                                noise_cls_rows.append(
                                    {
                                        "experiment_type": "supplemental_step6",
                                        "noise_mode": mode,
                                        "target_snr_db": "clean" if snr_db is None else snr_db,
                                        "snr_sort_key": 999.0 if snr_db is None else snr_db,
                                        "seed": seed,
                                        "model": mname,
                                        "class_name": cname,
                                        "precision": c["precision"],
                                        "recall": c["recall"],
                                        "f1": c["f1"],
                                        "support": c["support"],
                                    }
                                )

    def summarize_noise(raw_rows: list[dict[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame(raw_rows)
        grp = (
            df.groupby(["noise_mode", "split", "target_snr_db", "snr_sort_key", "model"], as_index=False)
            .agg(
                n_seeds=("seed", "count"),
                emp_snr_mean_db=("empirical_mean_window_snr_db", "mean"),
                emp_ref_snr_mean_db=("empirical_ref_snr_db", "mean"),
                acc_mean=("accuracy", "mean"),
                acc_std=("accuracy", "std"),
                bal_acc_mean=("balanced_accuracy", "mean"),
                bal_acc_std=("balanced_accuracy", "std"),
                macro_prec_mean=("macro_precision", "mean"),
                macro_rec_mean=("macro_recall", "mean"),
                macro_f1_mean=("macro_f1", "mean"),
                macro_f1_std=("macro_f1", "std"),
                auc_mean=("macro_roc_auc_ovr", "mean"),
            )
            .fillna(0.0)
            .sort_values(["split", "model", "snr_sort_key"], ascending=[True, True, False])
        )
        return grp

    df_prop_raw = pd.DataFrame(prop_raw_rows)
    df_floor_raw = pd.DataFrame(floor_raw_rows)
    df_prop_sum = summarize_noise(prop_raw_rows)
    df_floor_sum = summarize_noise(floor_raw_rows)
    df_noise_cls = pd.DataFrame(noise_cls_rows)

    df_prop_raw.to_csv(noise_dir / "noise_proportional_raw.csv", index=False)
    df_prop_sum.to_csv(noise_dir / "noise_proportional_summary.csv", index=False)
    df_floor_raw.to_csv(noise_dir / "noise_fixed_floor_raw.csv", index=False)
    df_floor_sum.to_csv(noise_dir / "noise_fixed_floor_summary.csv", index=False)
    df_noise_cls.to_csv(noise_dir / "noise_per_class_metrics.csv", index=False)

    # Print concise Test-split noise Macro-F1 tables
    for label, df_s in (("PROPORTIONAL SNR (TEST Load 3)", df_prop_sum), ("FIXED HEALTHY-RMS FLOOR (TEST Load 3)", df_floor_sum)):
        print(f"\n{label} — Macro-F1 Mean:")
        sub = df_s[df_s["split"] == "test"]
        piv = sub.pivot(index="model", columns="target_snr_db", values="macro_f1_mean")[
            ["clean", 20.0, 15.0, 10.0, 5.0, 0.0, -5.0]
        ].reindex(MODEL_ORDER)
        print(piv.round(4).to_string())

    # Plot Macro-F1 vs SNR curves (Test split)
    order_labels = ["clean", "20", "15", "10", "5", "0", "-5"]
    order_keys = ["clean", 20.0, 15.0, 10.0, 5.0, 0.0, -5.0]
    x_pos = np.arange(len(order_keys))
    for mode, df_s, fname, title in (
        (
            "proportional",
            df_prop_sum,
            "noise_proportional_macro_f1.png",
            "SUPPLEMENTAL: Per-Window Proportional AWGN Robustness (Test Load 3, Frozen Step 5)",
        ),
        (
            "fixed_floor",
            df_floor_sum,
            "noise_fixed_floor_macro_f1.png",
            "SUPPLEMENTAL: Fixed Healthy-RMS Noise Floor Robustness (Test Load 3, Frozen Step 5)",
        ),
    ):
        fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
        sub_t = df_s[df_s["split"] == "test"]
        for mname in MODEL_ORDER:
            m_df = sub_t[sub_t["model"] == mname].set_index("target_snr_db")
            means = [float(m_df.loc[k, "macro_f1_mean"]) for k in order_keys]
            stds = [float(m_df.loc[k, "macro_f1_std"]) for k in order_keys]
            ax.errorbar(x_pos, means, yerr=stds, marker="o", capsize=3, linewidth=1.8, label=mname)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(order_labels)
        ax.set_xlabel("Target SNR (dB)" if mode == "proportional" else "Healthy-Ref SNR (dB)")
        ax.set_ylabel("Macro-F1 (mean ± std, 5 seeds)")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left", fontsize=8.5)
        ax.set_title(title, fontsize=10.5)
        fig.tight_layout()
        fig.savefig(noise_plot_dir / fname)
        plt.close(fig)

    # =========================================================================
    # 6C. DIAGNOSTICS: GENUINE FAULT CHARACTERISTICS VS LOAD-SPECIFIC PATTERNS
    # =========================================================================
    print("\n--- 6C-1: FAULT-CLASS SEPARATION VS WITHIN-CLASS LOAD DRIFT ---")
    # Use clean non-overlapping windows (stride=1024) from all 16 recordings (1,837 windows)
    X_all = np.concatenate([rec_cache[r]["feats_test"] for r in sorted(rec_cache)], axis=0)
    y_all = np.concatenate([np.full(rec_cache[r]["feats_test"].shape[0], rec_cache[r]["class_label"], dtype=np.int64) for r in sorted(rec_cache)])
    l_all = np.concatenate([np.full(rec_cache[r]["feats_test"].shape[0], rec_cache[r]["load_hp"], dtype=np.int64) for r in sorted(rec_cache)])

    ratio_rows: list[dict[str, Any]] = []
    for j, fname in enumerate(MODEL_FEATURES):
        col = X_all[:, j]
        mu_total = float(np.mean(col))
        tot_var = float(np.var(col, ddof=0))
        # Between-class variance (weighted by class count)
        between_cls = sum(
            float(np.mean(y_all == c)) * (float(np.mean(col[y_all == c])) - mu_total) ** 2
            for c in range(4)
        )
        # Within-class load variance (mean variance explained by load inside each class)
        within_cls_load = 0.0
        for c in range(4):
            cm = y_all == c
            mu_c = float(np.mean(col[cm]))
            w_c = float(np.mean(cm))
            load_var_c = sum(
                float(np.mean(l_all[cm] == ld)) * (float(np.mean(col[cm & (l_all == ld)])) - mu_c) ** 2
                for ld in range(4)
            )
            within_cls_load += w_c * load_var_c
        ratio = between_cls / max(within_cls_load, 1e-30)
        grp = (
            "time_domain" if fname in groups["time_domain"]
            else "frequency_domain" if fname in groups["frequency_domain"]
            else "hilbert_envelope"
        )
        ratio_rows.append(
            {
                "experiment_type": "supplemental_step6",
                "feature_name": fname,
                "feature_group": grp,
                "is_raw_amplitude": fname in RAW_AMPLITUDE_FEATURES,
                "total_variance": tot_var,
                "between_class_variance": between_cls,
                "within_class_load_variance": within_cls_load,
                "eta_sq_class": between_cls / max(tot_var, 1e-30),
                "eta_sq_within_class_load": within_cls_load / max(tot_var, 1e-30),
                "fault_to_load_ratio": ratio,
            }
        )
    df_ratio = pd.DataFrame(ratio_rows).sort_values("fault_to_load_ratio", ascending=False).reset_index(drop=True)
    df_ratio.to_csv(diag_dir / "feature_fault_vs_load_ratio.csv", index=False)

    print("Top 5 fault-dominant features (highest fault/load ratio):")
    print(df_ratio[["feature_name", "eta_sq_class", "eta_sq_within_class_load", "fault_to_load_ratio"]].head(5).round(3).to_string(index=False))
    print("Bottom 5 load-sensitive features (lowest fault/load ratio):")
    print(df_ratio[["feature_name", "eta_sq_class", "eta_sq_within_class_load", "fault_to_load_ratio"]].tail(5).round(3).to_string(index=False))

    # Plot fault-to-load ratio (log10 scale)
    fig, ax = plt.subplots(figsize=(9.5, 6.5), dpi=150)
    df_p = df_ratio.sort_values("fault_to_load_ratio", ascending=True)
    colors = ["#2b8cbe" if not ra else "#d95f0e" for ra in df_p["is_raw_amplitude"]]
    ax.barh(df_p["feature_name"], np.log10(np.maximum(df_p["fault_to_load_ratio"], 1e-6)), color=colors)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, label="Ratio = 1 (equal fault & load var)")
    ax.set_xlabel("log10(Between-Class Variance / Within-Class Load Variance)")
    ax.set_title("SUPPLEMENTAL: Fault Separation vs Within-Class Load Drift (Orange = Raw Amplitude)")
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(diag_plot_dir / "fault_vs_load_ratio.png")
    plt.close(fig)

    print("\n--- 6C-2: 21-FEATURE AMPLITUDE-INVARIANT (SHAPE-ONLY) LOLO ABLATION ---")
    shape_cols = [MODEL_FEATURES.index(f) for f in SHAPE_ONLY_FEATURES]
    assert len(shape_cols) == 21
    sh_folds, _, _, sh_oof = run_lolo_block(
        rec_cache, step5_params, shape_cols, MODEL_ORDER, "shape_only_21_lolo"
    )
    df_sh_folds = pd.DataFrame(sh_folds)
    df_sh_folds.to_csv(diag_dir / "shape_only_21_lolo_fold_metrics.csv", index=False)
    sh_sum_rows = []
    for mname in MODEL_ORDER:
        sub = df_sh_folds[df_sh_folds["model"] == mname]
        mo = compute_metrics(sh_oof[mname]["y_true"], sh_oof[mname]["y_pred"], sh_oof[mname]["y_prob"])
        sh_sum_rows.append(
            {
                "experiment_type": "supplemental_step6",
                "feature_set": "shape_only_21",
                "model": mname,
                "fold_macro_f1_mean": float(sub["macro_f1"].mean()),
                "fold_macro_f1_std": float(sub["macro_f1"].std(ddof=0)),
                "fold_bal_acc_mean": float(sub["balanced_accuracy"].mean()),
                "oof_accuracy": mo["accuracy"],
                "oof_balanced_accuracy": mo["balanced_accuracy"],
                "oof_macro_f1": mo["macro_f1"],
                "oof_macro_roc_auc_ovr": mo["macro_roc_auc_ovr"],
            }
        )
        print(
            f"  {mname:<20} | Shape21 F1={sh_sum_rows[-1]['fold_macro_f1_mean']:.4f}±"
            f"{sh_sum_rows[-1]['fold_macro_f1_std']:.4f} | OOF_F1={mo['macro_f1']:.4f}"
        )
    pd.DataFrame(sh_sum_rows).to_csv(diag_dir / "shape_only_21_lolo_summary.csv", index=False)

    print("\n--- 6C-3: LEAVE-ONE-CLASS-OUT LOAD-PREDICTION PROBE (CHANCE = 0.25) ---")
    probe_rows: list[dict[str, Any]] = []
    for fset_name, cols in (("all_29", all_cols), ("shape_only_21", shape_cols)):
        for mname in ("logistic_regression", "random_forest"):
            fold_accs, fold_f1s = [], []
            for held_cls in range(4):
                tr_m = y_all != held_cls
                te_m = y_all == held_cls
                pipe = build_pipeline(mname, NEUTRAL_DEFAULT_PARAMS[mname])
                fit_pipeline(pipe, mname, X_all[tr_m][:, cols], l_all[tr_m])
                lp = pipe.predict(X_all[te_m][:, cols])
                lpr = pipe.predict_proba(X_all[te_m][:, cols])
                lm = compute_metrics(l_all[te_m], lp, lpr)
                fold_accs.append(lm["accuracy"])
                fold_f1s.append(lm["macro_f1"])
                probe_rows.append(
                    {
                        "experiment_type": "supplemental_step6",
                        "feature_set": fset_name,
                        "num_features": len(cols),
                        "model": mname,
                        "held_out_class": CLASS_NAMES[held_cls],
                        "load_accuracy": lm["accuracy"],
                        "load_macro_f1": lm["macro_f1"],
                        "chance_baseline": 0.25,
                    }
                )
            print(
                f"  {fset_name:<14} | {mname:<20} | Cross-Class Load Acc={np.mean(fold_accs):.4f} "
                f"| Load Macro-F1={np.mean(fold_f1s):.4f} (chance=0.25)"
            )
    pd.DataFrame(probe_rows).to_csv(diag_dir / "load_probe_results.csv", index=False)

    # Save master experiment summary with SHA-256 checksums
    output_checksums: dict[str, str] = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "experiment_summary.json":
            output_checksums[str(p.relative_to(out_dir))] = sha256_file(p)

    exp_summary: dict[str, Any] = {
        "step": "Step 6 - Supplemental LOLO CV, Noise Robustness & Diagnostics",
        "experiment_type": "supplemental_step6",
        "reference_baseline": "models/step5_v1 (frozen, unmodified)",
        "hyperparameter_disclosure": "Primary LOLO uses fixed winning hyperparameters from Step 5 (selected using Load 2 validation). No tuning was performed on held-out LOLO folds. Separate neutral-default sensitivity comparison is stored in lolo/lolo_neutral_defaults_sensitivity.csv.",
        "noise_config": {
            "modes": ["proportional", "fixed_floor"],
            "snr_levels_db": ["clean" if s is None else s for s in SNR_LEVELS_DB],
            "seeds": NOISE_SEEDS,
            "fixed_floor_healthy_ref_rms": healthy_ref_rms,
            "models_frozen": True,
        },
        "shape_only_features_excluded_8": RAW_AMPLITUDE_FEATURES,
        "shape_only_features_retained_21": SHAPE_ONLY_FEATURES,
        "limitations": [
            "Dataset contains only 16 recordings across 4 motor loads (0-3 HP) with a single fault size (0.007 in).",
            "Synthetic AWGN does not capture non-Gaussian, impulsive, colored, or structural industrial noise; AWGN results must NOT be interpreted as proof of real-world industrial robustness.",
            "Recording 97 (healthy, Load 0) is ~5.08 s (59 test windows at 0% overlap vs 118-120 for other recordings).",
            "Primary LOLO hyperparameters were inherited from Step 5 (selected on Load 2); consult lolo_neutral_defaults_sensitivity.csv for hyperparameter-neutral confirmation.",
        ],
        "frozen_input_checksums": frozen_refs,
        "output_files_sha256_16": output_checksums,
    }
    (out_dir / "experiment_summary.json").write_text(
        json.dumps(exp_summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nAll Step 6 supplemental outputs saved to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

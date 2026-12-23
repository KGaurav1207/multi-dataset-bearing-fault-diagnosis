"""Independent structural and numeric checks for saved Step 6 artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments_out" / "step6_v1"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    require(OUT.is_dir(), f"Missing Step 6 output directory: {OUT}")
    summary = json.loads((OUT / "experiment_summary.json").read_text(encoding="utf-8"))
    recording = pd.read_csv(ROOT / "processed/segments/step3_w1024/recording_summary.csv")
    fold = pd.read_csv(OUT / "lolo/lolo_fold_metrics.csv")
    expected = {
        0: (2839, 415, [97, 105, 118, 130]),
        1: (2721, 474, [98, 106, 119, 131]),
        2: (2723, 473, [99, 107, 120, 132]),
        3: (2718, 475, [100, 108, 121, 133]),
    }
    for load, (n_train, n_test, ids) in expected.items():
        rows = fold[fold["test_load_hp"] == load]
        actual_ids = sorted(recording.loc[recording["verified_load_hp"] == load, "recording_id"].tolist())
        require(actual_ids == ids, f"Held-out recording IDs differ for load {load}: {actual_ids}")
        require(len(rows) == 5, f"Expected five model rows for load {load}")
        require(rows["train_windows"].eq(n_train).all(), f"Train window count mismatch for load {load}")
        require(rows["test_windows"].eq(n_test).all(), f"Test window count mismatch for load {load}")
        train_loads = str(sorted(set(range(4)) - {load}))
        require(rows["train_loads"].eq(train_loads).all(), f"Train-load assignment mismatch for load {load}")
        for model in rows["model"].unique():
            cm = pd.read_csv(
                OUT / f"lolo/confusion_matrices/{model}_fold{load}_cm.csv", index_col=0
            ).to_numpy()
            require(cm.shape == (4, 4) and cm.sum() == n_test, f"Bad fold confusion matrix {model}/{load}")
    require(len(fold) == 20, "LOLO fold table must have 20 rows")
    numeric = fold.select_dtypes(include="number").to_numpy()
    require(np.isfinite(numeric).all(), "Non-finite LOLO metrics")
    per_recording = pd.read_csv(OUT / "lolo/lolo_per_recording_metrics.csv")
    per_class = pd.read_csv(OUT / "lolo/lolo_per_class_metrics.csv")
    require(len(per_recording) == 80, "Unexpected per-recording row count")
    require(len(per_class) == 100, "Unexpected per-class row count")

    pooled = pd.read_csv(OUT / "lolo/lolo_summary.csv")
    for row in pooled.itertuples():
        cm = pd.read_csv(OUT / f"lolo/confusion_matrices/{row.model}_lolo_oof_cm.csv", index_col=0).to_numpy()
        accuracy = np.trace(cm) / cm.sum()
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(4), where=(2 * tp + fp + fn) != 0).mean()
        require(abs(accuracy - row.oof_accuracy) < 1e-12, f"OOF accuracy mismatch for {row.model}")
        require(abs(f1 - row.oof_macro_f1) < 1e-12, f"OOF macro-F1 mismatch for {row.model}")

    ablation = pd.read_csv(OUT / "lolo/lolo_ablation.csv")
    require(len(ablation) == 80, "LOLO ablation should contain 80 rows")
    require(set(ablation["feature_group"]) == {"time_only", "freq_only", "envelope_only", "all_29"}, "Bad ablation groups")
    shape = pd.read_csv(OUT / "diagnostics/shape_only_21_lolo_fold_metrics.csv")
    require(len(shape) == 20 and set(shape["variant"]) == {"shape_only_21_lolo"}, "Bad shape-only LOLO rows")
    require(len(summary["shape_only_features_retained_21"]) == 21, "Shape-only list is not 21 features")
    ratios = pd.read_csv(OUT / "diagnostics/feature_fault_vs_load_ratio.csv")
    require(len(ratios) == 29 and np.isfinite(ratios.select_dtypes(include="number").to_numpy()).all(), "Bad feature/load diagnostics")
    probe = pd.read_csv(OUT / "diagnostics/load_probe_results.csv")
    require(len(probe) == 16, "Cross-class load probe should have 16 rows")
    require(set(probe["feature_set"]) == {"all_29", "shape_only_21"}, "Bad probe feature sets")
    require(set(probe["model"]) == {"logistic_regression", "random_forest"}, "Bad probe models")
    require(probe["held_out_class"].nunique() == 4, "Probe does not cover four held-out fault classes")

    for mode in ("proportional", "fixed_floor"):
        raw = pd.read_csv(OUT / f"noise_robustness/noise_{mode}_raw.csv")
        require(len(raw) == 310, f"Unexpected row count for {mode} noise results")
        require(set(raw["split"]) == {"val", "test"}, f"Missing split for {mode}")
        require(raw["target_snr_db"].nunique() == 7, f"Missing SNR level for {mode}")
        metrics = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_roc_auc_ovr"]
        require(np.isfinite(raw[metrics].to_numpy()).all(), f"Non-finite metrics for {mode}")
        for (split, snr, model), group in raw.groupby(["split", "target_snr_db", "model"]):
            n = 1 if snr == "clean" else 5
            require(len(group) == n and group["seed"].nunique() == n, f"Seed coverage issue: {mode}/{split}/{snr}/{model}")
        noisy = raw[raw["target_snr_db"] != "clean"]
        if mode == "proportional":
            error = np.abs(noisy["empirical_mean_window_snr_db"].to_numpy() - noisy["target_snr_db"].astype(float).to_numpy())
            require(float(error.max()) < 1.0, "Proportional empirical SNR deviates by at least 1 dB")
        else:
            error = np.abs(noisy["empirical_ref_snr_db"].to_numpy() - noisy["target_snr_db"].astype(float).to_numpy())
            require(float(error.max()) < 0.1, "Fixed-floor reference SNR deviates by at least 0.1 dB")
        print(f"PASS noise {mode}: 310 rows, complete seeds, finite metrics; max SNR error={error.max():.4f} dB")

    recorded = summary["output_files_sha256_16"]
    actual = {
        p.relative_to(OUT).as_posix()
        for p in OUT.rglob("*") if p.is_file() and p.name != "experiment_summary.json"
    }
    require(set(recorded) == actual and len(recorded) == 48, "Summary output inventory differs from files")
    for relative, expected_hash in recorded.items():
        actual_hash = hashlib.sha256((OUT / relative).read_bytes()).hexdigest()[:16]
        require(actual_hash == expected_hash, f"Output checksum mismatch: {relative}")
    print("PASS LOLO: IDs, fold sizes, model rows, confusion counts, finite metrics")
    print("PASS pooled metrics: accuracy and macro-F1 independently recomputed from confusion matrices")
    print("PASS ablations and diagnostics: expected groups, feature sets, models, and row counts")
    print("PASS summary: all 48 artifact hashes match")
    print("Step 6 validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Step 4 Verification: Independent Audit of Extracted Bearing Fault Features.

Read-only, independent verification of `processed/features/step4_v1/` without
importing `step4_extract_features.py` or modifying any files.

Checks performed:
1. File completeness & SHA-256 checksums for all Step 4 outputs and Step 3 inputs.
2. Exact dimensions, `float64`/`int64` dtypes, and feature ordering consistency
   across `feature_names.json`, `*_features.npy`, and `*_features.csv`.
3. Confirmation that `time_mean` is preserved in diagnostics/CSVs and excluded
   from the 29-column model input matrix.
4. Zero NaN, zero Inf, zero-variance checks across all splits.
5. Physical and mathematical invariants on all 2,722 segments (e.g. RMS identity,
   crest/shape/impulse inequalities, entropy bounds, band-ratio sum == 1.0,
   non-DC envelope dominant frequency, unscaled raw magnitudes).
6. Exact preservation of recording IDs, labels, and disjoint split assignments
   against Step 3 outputs.
7. Exact `.npy` vs `.csv` numerical agreement.
8. Independent recomputation spot-check on selected recordings across all 4
   classes and all 3 splits (97, 105, 118, 130, 99, 107, 100, 133).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import hilbert
from scipy.stats import kurtosis, skew

FS = 12000.0
W = 1024
EXPECTED_MODEL_ORDER = [
    # Time-domain (11)
    "time_rms",
    "time_std",
    "time_var",
    "time_peak",
    "time_peak_to_peak",
    "time_skewness",
    "time_kurtosis",
    "time_crest_factor",
    "time_shape_factor",
    "time_impulse_factor",
    "time_clearance_factor",
    # Frequency-domain (12)
    "freq_centroid",
    "freq_spread",
    "freq_skewness",
    "freq_kurtosis",
    "freq_entropy",
    "freq_dominant",
    "freq_peak_magnitude",
    "freq_spectral_energy",
    "freq_band_ratio_0_1000",
    "freq_band_ratio_1000_2500",
    "freq_band_ratio_2500_4000",
    "freq_band_ratio_4000_6000",
    # Hilbert envelope (6)
    "env_rms",
    "env_kurtosis",
    "env_crest_factor",
    "env_spec_centroid",
    "env_spec_dominant_freq",
    "env_spec_entropy",
]
SPOT_CHECK_IDS = {
    "train": [97, 105, 118, 130],
    "val": [99, 107],
    "test": [100, 133],
}


def sha256_file(path: Path, length: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def independent_compute(x: np.ndarray) -> tuple[float, np.ndarray]:
    """Independent reference implementation of the 30 features (1 diag + 29 model)."""
    freqs = np.fft.rfftfreq(W, d=1.0 / FS)
    win = np.hanning(W)
    win_sum = np.sum(win)
    win_sq_sum = np.sum(win ** 2)

    mu = float(np.mean(x))
    x0 = x - mu
    var = float(np.var(x, ddof=0))
    sd = float(np.sqrt(var))
    rms = float(np.sqrt(np.mean(x * x)))
    pk = float(np.max(np.abs(x)))
    ptp = float(np.max(x) - np.min(x))
    mabs = float(np.mean(np.abs(x)))
    msq = float(np.mean(np.sqrt(np.abs(x))))
    sk = float(skew(x, bias=False))
    ku = float(kurtosis(x, fisher=True, bias=False))

    def spec(sig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ft = np.fft.rfft(sig * win)
        mag = np.abs(ft) / (win_sum / 2.0)
        mag[0] *= 0.5
        mag[-1] *= 0.5
        psd = (np.abs(ft) ** 2) / (FS * win_sq_sum)
        psd[1:-1] *= 2.0
        return mag, psd

    mag, psd = spec(x0)
    psum = float(np.sum(psd))
    p = psd / psum
    fc = float(np.sum(freqs * p))
    fspr = float(np.sqrt(np.sum(((freqs - fc) ** 2) * p)))
    fsk = float(np.sum((((freqs - fc) / fspr) ** 3) * p))
    fku = float(np.sum((((freqs - fc) / fspr) ** 4) * p) - 3.0)
    pnz = p[p > 0]
    fent = float(-np.sum(pnz * np.log(pnz)) / np.log(freqs.size))
    fdom = float(freqs[np.argmax(mag)])
    fpeak = float(np.max(mag))
    feng = float(np.trapezoid(psd, freqs))
    b1 = float(np.sum(psd[(freqs >= 0) & (freqs < 1000)]) / psum)
    b2 = float(np.sum(psd[(freqs >= 1000) & (freqs < 2500)]) / psum)
    b3 = float(np.sum(psd[(freqs >= 2500) & (freqs < 4000)]) / psum)
    b4 = float(np.sum(psd[(freqs >= 4000) & (freqs <= 6000)]) / psum)

    env = np.abs(hilbert(x0))
    erms = float(np.sqrt(np.mean(env * env)))
    e0 = env - np.mean(env)
    eku = float(kurtosis(e0, fisher=True, bias=False))
    ecr = float(np.max(env) / erms)
    emag, epsd = spec(e0)
    ep = epsd / np.sum(epsd)
    efc = float(np.sum(freqs * ep))
    edom = float(freqs[1 + int(np.argmax(emag[1:]))])
    epnz = ep[ep > 0]
    eent = float(-np.sum(epnz * np.log(epnz)) / np.log(freqs.size))

    vec = np.array(
        [
            rms, sd, var, pk, ptp, sk, ku, pk / rms, rms / mabs, pk / mabs, pk / (msq ** 2),
            fc, fspr, fsk, fku, fent, fdom, fpeak, feng, b1, b2, b3, b4,
            erms, eku, ecr, efc, edom, eent,
        ],
        dtype=np.float64,
    )
    return mu, vec


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    seg_dir = root / "processed" / "segments" / "step3_w1024"
    feat_dir = root / "processed" / "features" / "step4_v1"

    print("=" * 84)
    print("STEP 4 VERIFICATION: INDEPENDENT FEATURE EXTRACTION AUDIT")
    print("=" * 84)

    config = json.loads((feat_dir / "config.json").read_text(encoding="utf-8"))
    fnames = json.loads((feat_dir / "feature_names.json").read_text(encoding="utf-8"))

    # 1. File completeness & SHA-256 checksums (outputs + Step 3 inputs)
    out_hashes: dict[str, str] = config["output_files_sha256_16"]
    in_hashes: dict[str, str] = config["input_files_sha256_16"]

    out_ok = all(
        (feat_dir / fn).exists() and sha256_file(feat_dir / fn) == h
        for fn, h in out_hashes.items()
    )
    in_ok = all(
        (seg_dir / fn).exists() and sha256_file(seg_dir / fn) == h
        for fn, h in in_hashes.items()
    )
    print(f"[{'PASS' if out_ok else 'FAIL'}] Step 4 output files & SHA-256 ({len(out_hashes)} files)")
    print(f"[{'PASS' if in_ok else 'FAIL'}] Step 3 input files unchanged ({len(in_hashes)} files)")

    # 2. Feature names, ordering, group counts, and mean exclusion
    order_ok = (
        fnames["model_features_ordered"] == EXPECTED_MODEL_ORDER
        and fnames["model_feature_count"] == 29
        and fnames["diagnostic_feature_count"] == 1
        and fnames["total_computed_features"] == 30
        and fnames["diagnostic_features_excluded_from_model_matrix"] == ["time_mean"]
        and "time_mean" not in fnames["model_features_ordered"]
        and config["scaling_applied"] is False
        and config["normalization_applied"] is False
        and config["pca_applied"] is False
        and config["feature_selection_applied"] is False
        and config["oversampling_applied"] is False
    )
    print(f"[{'PASS' if order_ok else 'FAIL'}] Feature ordering (29 model + 1 diag = 30 total; time_mean excluded; raw unscaled)")

    # 3. Per-split checks
    idx = {name: i for i, name in enumerate(EXPECTED_MODEL_ORDER)}
    split_ids: dict[str, set[int]] = {}
    all_splits_ok = True
    invariants_ok = True
    csv_match_ok = True
    spot_ok = True
    max_spot_err = 0.0
    spot_checked = 0

    for split_name, expected_n in (("train", 1774), ("val", 473), ("test", 475)):
        segs = np.load(seg_dir / f"{split_name}_segments.npy")
        s3_lbls = np.load(seg_dir / f"{split_name}_labels.npy")
        s3_rids = np.load(seg_dir / f"{split_name}_recording_ids.npy")

        feats = np.load(feat_dir / f"{split_name}_features.npy")
        lbls = np.load(feat_dir / f"{split_name}_labels.npy")
        rids = np.load(feat_dir / f"{split_name}_recording_ids.npy")
        means = np.load(feat_dir / f"{split_name}_mean_diagnostic.npy")
        df_csv = pd.read_csv(feat_dir / f"{split_name}_features.csv")

        split_ids[split_name] = set(int(x) for x in np.unique(rids))

        shape_dtype_ok = (
            feats.shape == (expected_n, 29)
            and feats.dtype == np.float64
            and means.shape == (expected_n,)
            and means.dtype == np.float64
            and lbls.shape == (expected_n,)
            and lbls.dtype == np.int64
            and rids.shape == (expected_n,)
            and rids.dtype == np.int64
            and np.array_equal(lbls, s3_lbls)
            and np.array_equal(rids, s3_rids)
            and len(df_csv) == expected_n
        )
        finite_var_ok = (
            bool(np.isfinite(feats).all())
            and bool(np.isfinite(means).all())
            and bool((np.var(feats, axis=0, ddof=0) > 0.0).all())
        )
        if not (shape_dtype_ok and finite_var_ok):
            all_splits_ok = False
            print(f"FAIL [{split_name}]: shape_dtype_ok={shape_dtype_ok}, finite_var_ok={finite_var_ok}")

        # CSV column ordering & exact numeric match
        csv_feat_cols = list(df_csv.columns[-29:])
        csv_feats = df_csv[EXPECTED_MODEL_ORDER].to_numpy(dtype=np.float64)
        csv_means = df_csv["time_mean"].to_numpy(dtype=np.float64)
        if not (
            csv_feat_cols == EXPECTED_MODEL_ORDER
            and "time_mean" in df_csv.columns
            and np.allclose(csv_feats, feats, rtol=1e-14, atol=1e-15)
            and np.allclose(csv_means, means, rtol=1e-14, atol=1e-15)
            and np.array_equal(df_csv["class_label"].to_numpy(dtype=np.int64), s3_lbls)
            and np.array_equal(df_csv["recording_id"].to_numpy(dtype=np.int64), s3_rids)
        ):
            csv_match_ok = False
            print(f"FAIL [{split_name}]: CSV mismatch vs .npy")

        # Mathematical invariants on ALL rows
        rms = feats[:, idx["time_rms"]]
        std = feats[:, idx["time_std"]]
        var = feats[:, idx["time_var"]]
        crest = feats[:, idx["time_crest_factor"]]
        shape = feats[:, idx["time_shape_factor"]]
        imp = feats[:, idx["time_impulse_factor"]]
        fent = feats[:, idx["freq_entropy"]]
        fdom = feats[:, idx["freq_dominant"]]
        fc = feats[:, idx["freq_centroid"]]
        band_sum = (
            feats[:, idx["freq_band_ratio_0_1000"]]
            + feats[:, idx["freq_band_ratio_1000_2500"]]
            + feats[:, idx["freq_band_ratio_2500_4000"]]
            + feats[:, idx["freq_band_ratio_4000_6000"]]
        )
        ecrest = feats[:, idx["env_crest_factor"]]
        erms = feats[:, idx["env_rms"]]
        edom = feats[:, idx["env_spec_dominant_freq"]]
        eent = feats[:, idx["env_spec_entropy"]]

        inv_this = (
            np.allclose(std ** 2, var, rtol=1e-12, atol=1e-15)
            and np.allclose(rms ** 2, var + means ** 2, rtol=1e-12, atol=1e-15)
            and bool(np.all(crest >= 1.0 - 1e-12))
            and bool(np.all(shape >= 1.0 - 1e-12))
            and bool(np.all(imp >= crest - 1e-12))
            and bool(np.all((fent >= 0.0) & (fent <= 1.0 + 1e-12)))
            and bool(np.all((eent >= 0.0) & (eent <= 1.0 + 1e-12)))
            and np.allclose(band_sum, 1.0, rtol=0.0, atol=1e-12)
            and bool(np.all((fdom >= 0.0) & (fdom <= 6000.0)))
            and bool(np.all((edom > 0.0) & (edom <= 6000.0)))
            and bool(np.all(ecrest >= 1.0 - 1e-12))
            and bool(np.all(erms > 0.0))
            # Unscaled physical sanity: spectral centroid in Hz is >> 100 Hz
            and bool(np.all(fc > 100.0))
        )
        if not inv_this:
            invariants_ok = False
            print(f"FAIL [{split_name}]: mathematical invariant violation")

        # Independent spot-check on selected recordings (first, middle, last window each)
        for target_rid in SPOT_CHECK_IDS[split_name]:
            matching = np.where(rids == target_rid)[0]
            sample_indices = sorted({int(matching[0]), int(matching[len(matching) // 2]), int(matching[-1])})
            for k in sample_indices:
                ref_mu, ref_vec = independent_compute(segs[k])
                err_mu = abs(ref_mu - means[k])
                err_vec = float(np.max(np.abs(ref_vec - feats[k]) / np.maximum(np.abs(ref_vec), 1.0)))
                max_spot_err = max(max_spot_err, err_mu, err_vec)
                spot_checked += 1
                if err_mu > 1e-12 or err_vec > 1e-11:
                    spot_ok = False
                    print(f"FAIL spot-check [{split_name} rid={target_rid} idx={k}]: err_mu={err_mu}, err_vec={err_vec}")

        print(
            f"[{'PASS' if (shape_dtype_ok and finite_var_ok) else 'FAIL'}] "
            f"{split_name.upper():<5}: shape={feats.shape} {feats.dtype}, "
            f"NaN=0, Inf=0, ZeroVar=0, band_sum=[{band_sum.min():.15f}, {band_sum.max():.15f}]"
        )

    no_leak = (
        split_ids["train"].isdisjoint(split_ids["val"])
        and split_ids["train"].isdisjoint(split_ids["test"])
        and split_ids["val"].isdisjoint(split_ids["test"])
        and len(split_ids["train"] | split_ids["val"] | split_ids["test"]) == 16
    )

    print(f"[{'PASS' if no_leak else 'FAIL'}] Recording IDs disjoint across splits (16 unique)")
    print(f"[{'PASS' if csv_match_ok else 'FAIL'}] CSV column ordering & exact numeric match vs .npy")
    print(f"[{'PASS' if invariants_ok else 'FAIL'}] Mathematical/physical invariants on all 2,722 segments")
    print(f"[{'PASS' if spot_ok else 'FAIL'}] Independent recomputation ({spot_checked} windows, 8 recordings, max rel err={max_spot_err:.3e})")

    # Print class-wise mean of key diagnostic features on TRAIN split
    df_tr = pd.read_csv(feat_dir / "train_features.csv")
    print("\n--- SAMPLE PHYSICAL SANITY: TRAIN SPLIT CLASS MEANS (RAW, UNSCALED) ---")
    key_cols = [
        "time_mean",
        "time_rms",
        "time_kurtosis",
        "time_crest_factor",
        "freq_centroid",
        "freq_band_ratio_2500_4000",
        "env_rms",
        "env_kurtosis",
        "env_spec_dominant_freq",
    ]
    with pd.option_context("display.max_columns", None, "display.width", 180):
        print(df_tr.groupby("class_name")[key_cols].mean().reindex(["healthy", "inner_race", "ball", "outer_race"]).round(4).to_string())

    overall = all([out_ok, in_ok, order_ok, all_splits_ok, invariants_ok, csv_match_ok, spot_ok, no_leak])
    print(f"\nOVERALL STEP 4 VERIFICATION RESULT: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())

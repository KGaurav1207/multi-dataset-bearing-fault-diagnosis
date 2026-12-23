"""Step 4: Stateless Time-, Frequency-, and Hilbert-Envelope Feature Extraction.

Reads the validated `float64` segmented signals from
`processed/segments/step3_w1024/` (read-only) and computes 30 physically
meaningful features per 1024-sample window without modifying any Step 1-3 files:

- Diagnostic feature (1, preserved in CSV metadata, EXCLUDED from `*_features.npy`):
    1. `time_mean` (excluded from model matrix to avoid sensor DC-offset leakage)
- Model input features (29, stored in `*_features.npy` in exact documented order):
    - Time-domain (11): rms, std, var, peak, peak_to_peak, skewness, kurtosis,
      crest_factor, shape_factor, impulse_factor, clearance_factor
    - Frequency-domain (12): spectral centroid, spread, skewness, kurtosis,
      entropy, dominant freq, peak magnitude, spectral energy, and 4 exact-tiling
      band-energy ratios ([0,1000), [1000,2500), [2500,4000), [4000,6000] Hz)
    - Hilbert envelope (6): env_rms, env_kurtosis, env_crest_factor,
      env_spec_centroid, env_spec_dominant_freq (non-DC), env_spec_entropy

Pipeline guarantees:
- Every window is processed independently (zero cross-split or cross-recording leakage).
- No scaling, normalization, PCA, feature selection, or oversampling is applied.
- Retains `float64` precision throughout (`.npy` and `.csv`).
- Fails loudly on any NaN, Inf, zero denominator, or invalid calculation; never
  silently discards any segment.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import hilbert
from scipy.stats import kurtosis, skew

FS_HZ = 12000.0
WINDOW_SIZE = 1024
EPS_DENOM = 1e-30

DIAGNOSTIC_FEATURES: list[str] = ["time_mean"]

TIME_DOMAIN_FEATURES: list[str] = [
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
]

FREQ_DOMAIN_FEATURES: list[str] = [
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
]

HILBERT_ENVELOPE_FEATURES: list[str] = [
    "env_rms",
    "env_kurtosis",
    "env_crest_factor",
    "env_spec_centroid",
    "env_spec_dominant_freq",
    "env_spec_entropy",
]

MODEL_FEATURES: list[str] = (
    TIME_DOMAIN_FEATURES + FREQ_DOMAIN_FEATURES + HILBERT_ENVELOPE_FEATURES
)
ALL_COMPUTED_FEATURES: list[str] = DIAGNOSTIC_FEATURES + MODEL_FEATURES

# Non-overlapping frequency bands tiling [0, FS_HZ / 2] = [0, 6000] Hz
FREQ_BANDS: list[tuple[str, float, float, bool]] = [
    ("freq_band_ratio_0_1000", 0.0, 1000.0, False),
    ("freq_band_ratio_1000_2500", 1000.0, 2500.0, False),
    ("freq_band_ratio_2500_4000", 2500.0, 4000.0, False),
    ("freq_band_ratio_4000_6000", 4000.0, 6000.0, True),
]

# Precomputed Hann window and frequency axis for W=1024, Fs=12000 Hz
HANN_WINDOW = np.hanning(WINDOW_SIZE).astype(np.float64)
HANN_SUM = float(np.sum(HANN_WINDOW))
HANN_SQ_SUM = float(np.sum(HANN_WINDOW ** 2))
FREQS_HZ = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / FS_HZ).astype(np.float64)
LOG_NUM_BINS = float(np.log(FREQS_HZ.size))


def sha256_file(path: Path, length: int = 16) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def _check_positive_denom(val: float, name: str, context: str) -> None:
    if not np.isfinite(val) or val <= EPS_DENOM:
        raise ValueError(f"Invalid denominator '{name}'={val!r} at {context}")


def _single_sided_spectrum(signal_ac: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return amplitude-corrected magnitude spectrum and one-sided PSD."""
    spec_complex = np.fft.rfft(signal_ac * HANN_WINDOW)
    abs_spec = np.abs(spec_complex)

    mag = abs_spec / (HANN_SUM / 2.0)
    mag[0] *= 0.5
    mag[-1] *= 0.5

    psd = (abs_spec ** 2) / (FS_HZ * HANN_SQ_SUM)
    psd[1:-1] *= 2.0
    return mag, psd


def extract_window_features(
    window: np.ndarray, context: str
) -> tuple[float, np.ndarray]:
    """Extract (time_mean_diag, 29-element float64 model feature vector)."""
    if window.shape != (WINDOW_SIZE,) or window.dtype != np.float64:
        raise ValueError(
            f"Expected float64 shape ({WINDOW_SIZE},), got {window.dtype} {window.shape} at {context}"
        )
    if not np.isfinite(window).all():
        raise ValueError(f"Non-finite input samples detected at {context}")

    # --- Diagnostic + Time-domain features ---
    x = window
    abs_x = np.abs(x)
    time_mean = float(np.mean(x))
    x_ac = x - time_mean

    time_var = float(np.var(x, ddof=0))
    time_std = float(np.sqrt(time_var))
    time_rms = float(np.sqrt(np.mean(x ** 2)))
    time_peak = float(np.max(abs_x))
    time_ptp = float(np.max(x) - np.min(x))
    mean_abs = float(np.mean(abs_x))
    mean_sqrt_abs = float(np.mean(np.sqrt(abs_x)))

    _check_positive_denom(time_std, "time_std", context)
    _check_positive_denom(time_rms, "time_rms", context)
    _check_positive_denom(mean_abs, "mean_abs", context)
    _check_positive_denom(mean_sqrt_abs ** 2, "mean_sqrt_abs^2", context)

    time_skew = float(skew(x, bias=False))
    time_kurt = float(kurtosis(x, fisher=True, bias=False))
    crest_factor = time_peak / time_rms
    shape_factor = time_rms / mean_abs
    impulse_factor = time_peak / mean_abs
    clearance_factor = time_peak / (mean_sqrt_abs ** 2)

    time_feats = [
        time_rms,
        time_std,
        time_var,
        time_peak,
        time_ptp,
        time_skew,
        time_kurt,
        crest_factor,
        shape_factor,
        impulse_factor,
        clearance_factor,
    ]

    # --- Frequency-domain features (DC removed, Hann-windowed) ---
    mag, psd = _single_sided_spectrum(x_ac)
    psd_sum = float(np.sum(psd))
    _check_positive_denom(psd_sum, "psd_sum", context)
    p = psd / psd_sum

    freq_centroid = float(np.sum(FREQS_HZ * p))
    freq_var = float(np.sum(((FREQS_HZ - freq_centroid) ** 2) * p))
    _check_positive_denom(freq_var, "freq_var", context)
    freq_spread = float(np.sqrt(freq_var))
    z = (FREQS_HZ - freq_centroid) / freq_spread
    freq_skew = float(np.sum((z ** 3) * p))
    freq_kurt = float(np.sum((z ** 4) * p) - 3.0)

    p_nz = p[p > 0.0]
    freq_entropy = float(-np.sum(p_nz * np.log(p_nz)) / LOG_NUM_BINS)
    dom_idx = int(np.argmax(mag))
    freq_dominant = float(FREQS_HZ[dom_idx])
    freq_peak_mag = float(mag[dom_idx])
    freq_energy = float(np.trapezoid(psd, FREQS_HZ))

    band_ratios: list[float] = []
    for _, f_lo, f_hi, include_hi in FREQ_BANDS:
        if include_hi:
            mask = (FREQS_HZ >= f_lo) & (FREQS_HZ <= f_hi)
        else:
            mask = (FREQS_HZ >= f_lo) & (FREQS_HZ < f_hi)
        band_ratios.append(float(np.sum(psd[mask]) / psd_sum))

    freq_feats = [
        freq_centroid,
        freq_spread,
        freq_skew,
        freq_kurt,
        freq_entropy,
        freq_dominant,
        freq_peak_mag,
        freq_energy,
        *band_ratios,
    ]

    # --- Hilbert envelope features (on DC-removed signal) ---
    env = np.abs(hilbert(x_ac)).astype(np.float64, copy=False)
    env_rms = float(np.sqrt(np.mean(env ** 2)))
    _check_positive_denom(env_rms, "env_rms", context)
    env_ac = env - float(np.mean(env))
    env_std = float(np.std(env_ac, ddof=0))
    _check_positive_denom(env_std, "env_std", context)

    env_kurt = float(kurtosis(env_ac, fisher=True, bias=False))
    env_crest = float(np.max(env) / env_rms)

    env_mag, env_psd = _single_sided_spectrum(env_ac)
    env_psd_sum = float(np.sum(env_psd))
    _check_positive_denom(env_psd_sum, "env_psd_sum", context)
    p_env = env_psd / env_psd_sum

    env_spec_centroid = float(np.sum(FREQS_HZ * p_env))
    # Exclude DC bin (index 0) so windowing leakage cannot mask modulation peak
    env_dom_idx = 1 + int(np.argmax(env_mag[1:]))
    env_spec_dom_freq = float(FREQS_HZ[env_dom_idx])
    p_env_nz = p_env[p_env > 0.0]
    env_spec_entropy = float(-np.sum(p_env_nz * np.log(p_env_nz)) / LOG_NUM_BINS)

    env_feats = [
        env_rms,
        env_kurt,
        env_crest,
        env_spec_centroid,
        env_spec_dom_freq,
        env_spec_entropy,
    ]

    vec = np.asarray(time_feats + freq_feats + env_feats, dtype=np.float64)
    if vec.shape != (len(MODEL_FEATURES),):
        raise ValueError(f"Unexpected feature count {vec.shape} at {context}")
    if not np.isfinite(time_mean) or not np.isfinite(vec).all():
        raise ValueError(f"Non-finite extracted feature(s) at {context}")
    return time_mean, vec


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    seg_dir = project_root / "processed" / "segments" / "step3_w1024"
    out_dir = project_root / "processed" / "features" / "step4_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 84)
    print("STEP 4: TIME-, FREQUENCY-, AND HILBERT-ENVELOPE FEATURE EXTRACTION")
    print("=" * 84)
    print(f"Input dir:  {seg_dir}")
    print(f"Output dir: {out_dir}")
    print(
        f"Features:   {len(ALL_COMPUTED_FEATURES)} total "
        f"({len(MODEL_FEATURES)} model inputs + {len(DIAGNOSTIC_FEATURES)} diagnostic excluded)"
    )

    step3_config = json.loads((seg_dir / "config.json").read_text(encoding="utf-8"))
    if int(step3_config["sampling_rate_hz"]) != int(FS_HZ):
        raise ValueError("Sampling rate mismatch vs Step 3 config")
    if int(step3_config["window_size"]) != WINDOW_SIZE:
        raise ValueError("Window size mismatch vs Step 3 config")

    class_map: dict[int, str] = {
        int(k): str(v["name"]) for k, v in step3_config["class_map"].items()
    }
    step3_meta = pd.read_csv(seg_dir / "metadata.csv")

    output_checksums: dict[str, str] = {}
    input_checksums: dict[str, str] = {}
    split_summary: dict[str, Any] = {}
    stats_rows: list[dict[str, Any]] = []

    for split_name in ("train", "val", "test"):
        seg_path = seg_dir / f"{split_name}_segments.npy"
        lbl_path = seg_dir / f"{split_name}_labels.npy"
        rid_path = seg_dir / f"{split_name}_recording_ids.npy"

        input_checksums[seg_path.name] = sha256_file(seg_path)
        input_checksums[lbl_path.name] = sha256_file(lbl_path)
        input_checksums[rid_path.name] = sha256_file(rid_path)

        segments = np.load(seg_path)
        labels = np.load(lbl_path)
        rec_ids = np.load(rid_path)

        df_s_meta = (
            step3_meta[step3_meta["split"] == split_name]
            .sort_values("split_segment_idx")
            .reset_index(drop=True)
        )
        n_seg = int(segments.shape[0])
        if segments.shape != (n_seg, WINDOW_SIZE) or segments.dtype != np.float64:
            raise ValueError(f"Unexpected {split_name} segments shape/dtype: {segments.shape} {segments.dtype}")
        if labels.shape != (n_seg,) or rec_ids.shape != (n_seg,) or len(df_s_meta) != n_seg:
            raise ValueError(f"Alignment mismatch in split '{split_name}'")
        if not np.array_equal(labels, df_s_meta["class_label"].to_numpy(dtype=np.int64)):
            raise ValueError(f"Label mismatch vs Step 3 metadata in split '{split_name}'")
        if not np.array_equal(rec_ids, df_s_meta["recording_id"].to_numpy(dtype=np.int64)):
            raise ValueError(f"Recording ID mismatch vs Step 3 metadata in split '{split_name}'")

        feat_mat = np.empty((n_seg, len(MODEL_FEATURES)), dtype=np.float64)
        mean_diag = np.empty(n_seg, dtype=np.float64)

        for i in range(n_seg):
            ctx = f"split={split_name}, idx={i}, rec_id={int(rec_ids[i])}"
            t_mean, vec = extract_window_features(segments[i], context=ctx)
            mean_diag[i] = t_mean
            feat_mat[i] = vec

        # Save .npy outputs (float64 features; int64 labels & recording IDs)
        f_npy = out_dir / f"{split_name}_features.npy"
        l_npy = out_dir / f"{split_name}_labels.npy"
        r_npy = out_dir / f"{split_name}_recording_ids.npy"
        m_npy = out_dir / f"{split_name}_mean_diagnostic.npy"

        np.save(f_npy, feat_mat)
        np.save(l_npy, labels.astype(np.int64, copy=False))
        np.save(r_npy, rec_ids.astype(np.int64, copy=False))
        np.save(m_npy, mean_diag)

        # Save human-readable CSV with metadata + diagnostic time_mean + 29 model features
        df_out = pd.DataFrame(
            {
                "split": split_name,
                "split_segment_idx": df_s_meta["split_segment_idx"].to_numpy(dtype=np.int64),
                "recording_segment_idx": df_s_meta["recording_segment_idx"].to_numpy(dtype=np.int64),
                "recording_id": rec_ids.astype(np.int64),
                "verified_load_hp": df_s_meta["verified_load_hp"].to_numpy(dtype=np.int64),
                "class_label": labels.astype(np.int64),
                "class_name": [class_map[int(lbl)] for lbl in labels],
                "time_mean": mean_diag,
            }
        )
        df_feats = pd.DataFrame(feat_mat, columns=MODEL_FEATURES)
        df_full = pd.concat([df_out, df_feats], axis=1)
        csv_path = out_dir / f"{split_name}_features.csv"
        df_full.to_csv(csv_path, index=False, float_format="%.17g")

        for p in (f_npy, l_npy, r_npy, m_npy, csv_path):
            output_checksums[p.name] = sha256_file(p)

        # Feature variance & sanity diagnostics (report-only; no dropping or scaling)
        col_vars = np.var(feat_mat, axis=0, ddof=0)
        zero_var_cols = [
            MODEL_FEATURES[j] for j in range(len(MODEL_FEATURES)) if col_vars[j] <= 0.0
        ]
        nan_count = int(np.isnan(feat_mat).sum())
        inf_count = int(np.isinf(feat_mat).sum())

        for j, fname in enumerate(MODEL_FEATURES):
            col = feat_mat[:, j]
            stats_rows.append(
                {
                    "split": split_name,
                    "feature_index": j,
                    "feature_name": fname,
                    "min": float(np.min(col)),
                    "max": float(np.max(col)),
                    "mean": float(np.mean(col)),
                    "std": float(np.std(col, ddof=0)),
                    "variance": float(col_vars[j]),
                    "is_zero_var": bool(col_vars[j] <= 0.0),
                }
            )
        stats_rows.append(
            {
                "split": split_name,
                "feature_index": -1,
                "feature_name": "time_mean (diagnostic_only)",
                "min": float(np.min(mean_diag)),
                "max": float(np.max(mean_diag)),
                "mean": float(np.mean(mean_diag)),
                "std": float(np.std(mean_diag, ddof=0)),
                "variance": float(np.var(mean_diag, ddof=0)),
                "is_zero_var": bool(np.var(mean_diag, ddof=0) <= 0.0),
            }
        )

        split_summary[split_name] = {
            "num_segments": n_seg,
            "feature_shape": list(feat_mat.shape),
            "dtype": str(feat_mat.dtype),
            "nan_count": nan_count,
            "inf_count": inf_count,
            "zero_variance_features": zero_var_cols,
            "recording_ids": sorted(int(x) for x in np.unique(rec_ids)),
            "class_counts": {
                class_map[lbl]: int(np.sum(labels == lbl)) for lbl in sorted(class_map)
            },
        }
        print(
            f"{split_name.upper():<5} | shape={feat_mat.shape} {feat_mat.dtype} | "
            f"NaN={nan_count} Inf={inf_count} ZeroVar={len(zero_var_cols)} | "
            f"time_mean=[{mean_diag.min():.6f}, {mean_diag.max():.6f}]"
        )

    # Save feature_summary.csv
    summary_csv = out_dir / "feature_summary.csv"
    pd.DataFrame(stats_rows).to_csv(summary_csv, index=False)
    output_checksums[summary_csv.name] = sha256_file(summary_csv)

    # Save feature_names.json with clear group definitions
    feature_names_doc: dict[str, Any] = {
        "total_computed_features": len(ALL_COMPUTED_FEATURES),
        "model_feature_count": len(MODEL_FEATURES),
        "diagnostic_feature_count": len(DIAGNOSTIC_FEATURES),
        "model_features_ordered": MODEL_FEATURES,
        "diagnostic_features_excluded_from_model_matrix": DIAGNOSTIC_FEATURES,
        "exclusion_reason": "time_mean excluded from *_features.npy to prevent sensor DC-offset leakage; preserved in *_features.csv and *_mean_diagnostic.npy.",
        "groups": {
            "diagnostic": DIAGNOSTIC_FEATURES,
            "time_domain": TIME_DOMAIN_FEATURES,
            "frequency_domain": FREQ_DOMAIN_FEATURES,
            "hilbert_envelope": HILBERT_ENVELOPE_FEATURES,
        },
        "group_counts": {
            "diagnostic": len(DIAGNOSTIC_FEATURES),
            "time_domain": len(TIME_DOMAIN_FEATURES),
            "frequency_domain": len(FREQ_DOMAIN_FEATURES),
            "hilbert_envelope": len(HILBERT_ENVELOPE_FEATURES),
        },
        "notes": {
            "skewness_kurtosis": "scipy.stats skew(..., bias=False) and excess kurtosis(..., fisher=True, bias=False)",
            "spectrum": "DC-removed, Hann-windowed single-sided FFT/PSD at Fs=12000 Hz, W=1024 (df=11.71875 Hz)",
            "band_ratios": "Non-overlapping PSD bin sums tiling [0, 6000] Hz (sum == 1.0)",
            "hilbert_envelope": "abs(scipy.signal.hilbert(x - mean)); envelope spectrum computed on AC envelope; dominant freq excludes DC bin",
        },
    }
    fn_path = out_dir / "feature_names.json"
    fn_path.write_text(json.dumps(feature_names_doc, indent=2) + "\n", encoding="utf-8")
    output_checksums[fn_path.name] = sha256_file(fn_path)

    config_doc: dict[str, Any] = {
        "step": "Step 4 - Feature Extraction (Time + Frequency + Hilbert Envelope)",
        "source_dir": str(seg_dir.relative_to(project_root)),
        "sampling_rate_hz": int(FS_HZ),
        "window_size": WINDOW_SIZE,
        "dtype": "float64",
        "scaling_applied": False,
        "normalization_applied": False,
        "pca_applied": False,
        "feature_selection_applied": False,
        "oversampling_applied": False,
        "total_computed_features": len(ALL_COMPUTED_FEATURES),
        "model_feature_count": len(MODEL_FEATURES),
        "diagnostic_feature_count": len(DIAGNOSTIC_FEATURES),
        "class_map": step3_config["class_map"],
        "splits": split_summary,
        "input_files_sha256_16": input_checksums,
        "output_files_sha256_16": output_checksums,
    }
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(config_doc, indent=2) + "\n", encoding="utf-8")

    print(f"\nOutputs saved to: {out_dir}")
    print("STEP 4 FEATURE EXTRACTION COMPLETED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

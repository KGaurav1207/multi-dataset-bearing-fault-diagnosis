"""Step 2 Verification: Healthy Signal Resampling (48 kHz -> 12 kHz).

This standalone, read-only verification script validates the Step 2 resampling
workflow from `iitg_intern_project.ipynb` without modifying any raw `.mat`
files, `processed/12k/` outputs, or notebook files.

It checks:
1. Deterministic extraction of `X{id:03d}_DE_time` for healthy recordings
   [97, 98, 99, 100] (resolving the `99.mat` multi-DE-variable failure).
2. In-memory `scipy.signal.resample_poly(signal, up=1, down=4)` properties:
   sample count (`ceil(N/4)`), duration accuracy, dtype, finiteness,
   non-constancy, unique SHA-256 hashes, and basic time/frequency fidelity.
3. On-disk `processed/12k/` completeness and bit-for-bit reproducibility
   against the freshly computed resampled signals (flagging missing files such
   as `99_DE_12k.npy`).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly, welch

HEALTHY_IDS = [97, 98, 99, 100]
ORIGINAL_FS = 48000
TARGET_FS = 12000
UP = 1
DOWN = 4
PASSBAND_HZ = 5000.0  # safely below 6 kHz Nyquist frequency of 12 kHz
NYQUIST_12K_HZ = TARGET_FS / 2.0


def sha256_12(arr: np.ndarray) -> str:
    """Return a 12-char SHA-256 hex digest of contiguous float64 bytes."""
    return hashlib.sha256(
        np.ascontiguousarray(arr, dtype=np.float64).tobytes()
    ).hexdigest()[:12]


def band_energy_ratio(
    signal: np.ndarray, fs: float, f_low: float, f_high: float
) -> float:
    """Estimate fraction of total PSD power inside [f_low, f_high] Hz."""
    nperseg = min(4096, signal.size)
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg)
    total = float(np.trapezoid(psd, freqs))
    if total <= 0.0:
        return 0.0
    mask = (freqs >= f_low) & (freqs <= f_high)
    in_band = float(np.trapezoid(psd[mask], freqs[mask]))
    return in_band / total


def passband_log_psd_corr(
    orig: np.ndarray, resamp: np.ndarray, f_max: float = PASSBAND_HZ
) -> float:
    """Compare original (48 kHz) and resampled (12 kHz) log-PSD in [0, f_max].

    Both Welch PSDs share the same frequency resolution because nperseg is
    scaled by 4:1 (4096 at 48 kHz vs 1024 at 12 kHz -> ~11.72 Hz bins).
    """
    f_orig, p_orig = welch(orig, fs=ORIGINAL_FS, nperseg=4096)
    f_res, p_res = welch(resamp, fs=TARGET_FS, nperseg=1024)
    mask_o = f_orig <= f_max
    mask_r = f_res <= f_max
    lo = np.log10(np.maximum(p_orig[mask_o], 1e-30))
    lr = np.log10(np.maximum(p_res[mask_r], 1e-30))
    if lo.size != lr.size or lo.size < 2:
        return float("nan")
    return float(np.corrcoef(lo, lr)[0, 1])


def verify_healthy_recording(
    recording_id: int,
    healthy_dir: Path,
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray | None]:
    """Run in-memory resampling verification and on-disk check for one ID."""
    mat_path = healthy_dir / f"{recording_id}.mat"
    expected_npy = output_dir / f"{recording_id}_DE_12k.npy"
    expected_de_key = f"X{recording_id:03d}_DE_time"

    resamp_row: dict[str, Any] = {
        "Recording_ID": recording_id,
        "Selected_DE_Key": expected_de_key,
        "Orig_Samples": 0,
        "Expected_Samples": 0,
        "Resamp_Samples": 0,
        "Orig_Duration_s": None,
        "Resamp_Duration_s": None,
        "Duration_Diff_s": None,
        "Mean_Orig": None,
        "Mean_Resamp": None,
        "RMS_Orig": None,
        "RMS_Resamp": None,
        "Orig_gt6kHz_Pct": None,
        "Passband_PSD_Corr": None,
        "Resamp_SHA256_12": None,
        "Resamp_Status": "FAIL",
        "Note": "",
    }

    disk_row: dict[str, Any] = {
        "Recording_ID": recording_id,
        "Expected_File": expected_npy.name,
        "Exists": expected_npy.exists(),
        "Disk_Shape": None,
        "Disk_Dtype": None,
        "Disk_Finite": None,
        "Exact_Match": False,
        "Max_Abs_Diff": None,
        "Disk_SHA256_12": None,
        "Disk_Status": "MISSING" if not expected_npy.exists() else "FAIL",
    }

    if not mat_path.exists():
        resamp_row["Note"] = f"Missing source file: {mat_path}"
        return resamp_row, disk_row, None

    mat_data = loadmat(mat_path)
    if expected_de_key not in mat_data:
        resamp_row["Note"] = f"Missing key '{expected_de_key}'"
        return resamp_row, disk_row, None

    extra_de = sorted(
        k for k in mat_data if k.endswith("_DE_time") and k != expected_de_key
    )
    signal = np.asarray(mat_data[expected_de_key]).squeeze()
    if signal.ndim != 1 or signal.size == 0 or not np.isfinite(signal).all():
        resamp_row["Note"] = "Invalid or non-finite source signal"
        return resamp_row, disk_row, None

    # Exact same call used in iitg_intern_project.ipynb Cell 3
    resampled = resample_poly(signal, up=UP, down=DOWN)

    orig_n = int(signal.size)
    exp_n = math.ceil(orig_n / DOWN)
    res_n = int(resampled.size)
    orig_dur = orig_n / ORIGINAL_FS
    res_dur = res_n / TARGET_FS
    dur_diff = abs(orig_dur - res_dur)

    is_finite = bool(np.isfinite(resampled).all())
    std_val = float(np.std(resampled))
    rms_orig = float(np.sqrt(np.mean(signal ** 2)))
    rms_res = float(np.sqrt(np.mean(resampled ** 2)))
    gt6k_ratio = band_energy_ratio(signal, ORIGINAL_FS, NYQUIST_12K_HZ, ORIGINAL_FS / 2.0)
    psd_corr = passband_log_psd_corr(signal, resampled, f_max=PASSBAND_HZ)
    res_hash = sha256_12(resampled)

    resamp_row.update({
        "Orig_Samples": orig_n,
        "Expected_Samples": exp_n,
        "Resamp_Samples": res_n,
        "Orig_Duration_s": orig_dur,
        "Resamp_Duration_s": res_dur,
        "Duration_Diff_s": dur_diff,
        "Mean_Orig": float(np.mean(signal)),
        "Mean_Resamp": float(np.mean(resampled)),
        "RMS_Orig": rms_orig,
        "RMS_Resamp": rms_res,
        "Orig_gt6kHz_Pct": gt6k_ratio * 100.0,
        "Passband_PSD_Corr": psd_corr,
        "Resamp_SHA256_12": res_hash,
    })

    notes: list[str] = []
    if extra_de:
        notes.append(f"Bypassed extra DE keys: {extra_de}")
    if orig_n < 400000:
        notes.append("Short recording (~5.08 s vs ~10.1 s)")

    resamp_ok = (
        resampled.ndim == 1
        and res_n == exp_n
        and dur_diff <= (1.0 / TARGET_FS)
        and is_finite
        and std_val > 0.0
        and np.isfinite(psd_corr)
        and psd_corr >= 0.98
    )
    resamp_row["Resamp_Status"] = "PASS" if resamp_ok else "FAIL"
    resamp_row["Note"] = "; ".join(notes) if notes else "Clean"

    # Compare against on-disk processed/12k/*.npy if present
    if expected_npy.exists():
        disk_arr = np.load(expected_npy)
        disk_finite = bool(np.isfinite(disk_arr).all())
        exact_match = bool(
            disk_arr.shape == resampled.shape
            and disk_arr.dtype == resampled.dtype
            and np.array_equal(disk_arr, resampled)
        )
        max_diff = (
            float(np.max(np.abs(disk_arr - resampled)))
            if disk_arr.shape == resampled.shape
            else float("nan")
        )
        disk_row.update({
            "Disk_Shape": str(disk_arr.shape),
            "Disk_Dtype": str(disk_arr.dtype),
            "Disk_Finite": disk_finite,
            "Exact_Match": exact_match,
            "Max_Abs_Diff": max_diff,
            "Disk_SHA256_12": sha256_12(disk_arr) if disk_arr.ndim == 1 else None,
            "Disk_Status": "PASS" if (exact_match and disk_finite) else "FAIL",
        })

    return resamp_row, disk_row, resampled


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    healthy_dir = project_root / "healthy"
    output_dir = project_root / "processed" / "12k"

    print("=" * 84)
    print("STEP 2 VERIFICATION: HEALTHY SIGNAL RESAMPLING (48 kHz -> 12 kHz)")
    print("=" * 84)
    print(f"Source folder: {healthy_dir}")
    print(f"Output folder: {output_dir}")
    print(f"Parameters: resample_poly(up={UP}, down={DOWN}), {ORIGINAL_FS} Hz -> {TARGET_FS} Hz")

    resamp_rows: list[dict[str, Any]] = []
    disk_rows: list[dict[str, Any]] = []
    resampled_map: dict[int, np.ndarray] = {}

    for rid in HEALTHY_IDS:
        r_row, d_row, resampled = verify_healthy_recording(rid, healthy_dir, output_dir)
        resamp_rows.append(r_row)
        disk_rows.append(d_row)
        if resampled is not None:
            resampled_map[rid] = resampled

    df_res = pd.DataFrame(resamp_rows)
    df_disk = pd.DataFrame(disk_rows)

    print("\n--- 1. IN-MEMORY RESAMPLING & SIGNAL FIDELITY CHECK ---")
    res_cols = [
        "Recording_ID",
        "Selected_DE_Key",
        "Orig_Samples",
        "Resamp_Samples",
        "Orig_Duration_s",
        "Resamp_Duration_s",
        "Duration_Diff_s",
        "Mean_Orig",
        "Mean_Resamp",
        "RMS_Orig",
        "RMS_Resamp",
        "Orig_gt6kHz_Pct",
        "Passband_PSD_Corr",
        "Resamp_SHA256_12",
        "Resamp_Status",
        "Note",
    ]
    with pd.option_context("display.max_columns", None, "display.width", 240):
        print(df_res[res_cols].to_string(index=False))

    print("\n--- 2. ON-DISK processed/12k/ COMPLETENESS & REPRODUCIBILITY CHECK ---")
    expected_names = {f"{rid}_DE_12k.npy" for rid in HEALTHY_IDS}
    actual_files = sorted(p.name for p in output_dir.glob("*")) if output_dir.exists() else []
    unexpected_files = sorted(set(actual_files) - expected_names)
    missing_files = sorted(expected_names - set(actual_files))

    with pd.option_context("display.max_columns", None, "display.width", 220):
        print(df_disk.to_string(index=False))
    print(f"\nOn-disk files found: {actual_files}")
    print(f"Missing expected files: {missing_files}")
    print(f"Unexpected files: {unexpected_files}")

    unique_hashes = df_res["Resamp_SHA256_12"].nunique(dropna=True)
    distinct_98_99 = (
        98 in resampled_map
        and 99 in resampled_map
        and not np.array_equal(resampled_map[98], resampled_map[99])
    )
    in_memory_pass = bool(
        (df_res["Resamp_Status"] == "PASS").all()
        and unique_hashes == len(HEALTHY_IDS)
        and distinct_98_99
    )
    on_disk_pass = bool(
        (df_disk["Disk_Status"] == "PASS").all()
        and len(missing_files) == 0
        and len(unexpected_files) == 0
    )

    print("\n--- 3. SUMMARY VERDICT ---")
    print(f"Distinct resampled SHA-256 hashes: {unique_hashes}/{len(HEALTHY_IDS)}")
    print(f"Resampled 99 != Resampled 98: {distinct_98_99}")
    print(f"In-memory resampling verification: {'PASS' if in_memory_pass else 'FAIL'}")
    print(f"On-disk processed/12k/ completeness & exact match: {'PASS' if on_disk_pass else 'FAIL'}")
    overall_pass = in_memory_pass and on_disk_pass
    print(f"OVERALL STEP 2 VERIFICATION RESULT: {'PASS' if overall_pass else 'FAIL'}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Step 1 Verification: Raw MATLAB Data Loading and Drive-End (DE) Signal Extraction.

This standalone verification script inspects all 16 CWRU Bearing Dataset `.mat`
files without modifying any existing data or notebook files. It resolves the
`99.mat` multi-DE-variable ambiguity deterministically by matching the expected
recording ID (`X{recording_id:03d}_DE_time`) and independently cross-checks the
extracted signals, metadata, and anomalies across all recordings.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat

# Expected dataset manifest: folder_name -> (recording_ids, nominal_fs_hz)
EXPECTED_DATASET: dict[str, tuple[list[int], int]] = {
    "healthy": ([97, 98, 99, 100], 48000),
    "Inner-Race Fault": ([105, 106, 107, 108], 12000),
    "Ball Fault": ([118, 119, 120, 121], 12000),
    "Outer-Race Fault at": ([130, 131, 132, 133], 12000),
}


def build_expected_lookup() -> dict[int, tuple[str, int]]:
    """Map each expected recording ID to its (folder_name, nominal_fs_hz)."""
    lookup: dict[int, tuple[str, int]] = {}
    for folder, (ids, nominal_fs) in EXPECTED_DATASET.items():
        for rid in ids:
            lookup[rid] = (folder, nominal_fs)
    return lookup


def extract_scalar_rpm(mat_data: dict[str, Any], recording_id: int) -> tuple[float | None, str | None]:
    """Extract scalar RPM value matching the recording ID if present."""
    expected_rpm_key = f"X{recording_id:03d}RPM"
    if expected_rpm_key in mat_data:
        arr = np.asarray(mat_data[expected_rpm_key]).squeeze()
        if arr.size == 1:
            return float(arr.item()), expected_rpm_key
    fallback_keys = [k for k in mat_data if not k.startswith("__") and "RPM" in k.upper()]
    if len(fallback_keys) == 1:
        arr = np.asarray(mat_data[fallback_keys[0]]).squeeze()
        if arr.size == 1:
            return float(arr.item()), fallback_keys[0]
    return None, None


def verify_single_mat_file(
    file_path: Path,
    expected_lookup: dict[int, tuple[str, int]],
) -> tuple[dict[str, Any], np.ndarray | None, dict[str, Any] | None]:
    """Inspect and validate one `.mat` file without silently skipping errors."""
    record: dict[str, Any] = {
        "Recording_ID": None,
        "Filename": file_path.name,
        "Actual_Folder": file_path.parent.name,
        "Expected_Folder": None,
        "Folder_OK": False,
        "All_Keys": "",
        "DE_Candidates": "",
        "Selected_DE_Key": None,
        "Extra_DE_Keys": "",
        "Raw_Shape": None,
        "Squeezed_Ndim": None,
        "Samples": 0,
        "Dtype": None,
        "NaN_Count": None,
        "Inf_Count": None,
        "Mean": None,
        "Std": None,
        "Min": None,
        "Max": None,
        "Nominal_Fs_Hz": None,
        "Est_Duration_s": None,
        "RPM_Key": None,
        "RPM": None,
        "SHA256_12": None,
        "Anomaly_Note": "",
        "Status": "FAIL",
    }

    try:
        recording_id = int(file_path.stem)
    except ValueError:
        record["Anomaly_Note"] = "Filename stem is not an integer recording ID"
        return record, None, None

    record["Recording_ID"] = recording_id
    expected_info = expected_lookup.get(recording_id)
    if expected_info is None:
        record["Anomaly_Note"] = f"Unexpected recording ID {recording_id}"
        return record, None, None

    expected_folder, nominal_fs = expected_info
    record["Expected_Folder"] = expected_folder
    record["Nominal_Fs_Hz"] = nominal_fs
    folder_ok = file_path.parent.name == expected_folder
    record["Folder_OK"] = folder_ok

    try:
        mat_data = loadmat(file_path)
    except Exception as exc:
        record["Anomaly_Note"] = f"loadmat failed: {exc}"
        return record, None, None

    user_keys = sorted(k for k in mat_data if not k.startswith("__"))
    de_candidates = [k for k in user_keys if k.endswith("_DE_time")]
    record["All_Keys"] = ", ".join(user_keys)
    record["DE_Candidates"] = ", ".join(de_candidates)

    expected_de_key = f"X{recording_id:03d}_DE_time"
    if expected_de_key not in mat_data:
        record["Anomaly_Note"] = f"Missing expected DE variable '{expected_de_key}'"
        return record, None, mat_data

    extra_de_keys = [k for k in de_candidates if k != expected_de_key]
    record["Selected_DE_Key"] = expected_de_key
    record["Extra_DE_Keys"] = ", ".join(extra_de_keys) if extra_de_keys else "None"

    raw_arr = np.asarray(mat_data[expected_de_key])
    record["Raw_Shape"] = str(raw_arr.shape)
    record["Dtype"] = str(raw_arr.dtype)

    signal = raw_arr.squeeze()
    record["Squeezed_Ndim"] = int(signal.ndim)
    record["Samples"] = int(signal.size)

    is_real_numeric = (
        np.issubdtype(signal.dtype, np.number)
        and not np.issubdtype(signal.dtype, np.complexfloating)
    )
    if not (is_real_numeric and signal.ndim == 1 and signal.size > 0):
        record["Anomaly_Note"] = (
            f"Invalid DE signal structure: dtype={signal.dtype}, "
            f"ndim={signal.ndim}, size={signal.size}"
        )
        return record, None, mat_data

    nan_count = int(np.isnan(signal).sum())
    inf_count = int(np.isinf(signal).sum())
    is_finite = bool(np.isfinite(signal).all())
    signal_std = float(np.std(signal))

    record["NaN_Count"] = nan_count
    record["Inf_Count"] = inf_count
    record["Mean"] = float(np.mean(signal))
    record["Std"] = signal_std
    record["Min"] = float(np.min(signal))
    record["Max"] = float(np.max(signal))
    record["Est_Duration_s"] = float(signal.size / nominal_fs)

    digest = hashlib.sha256(
        np.ascontiguousarray(signal, dtype=np.float64).tobytes()
    ).hexdigest()[:12]
    record["SHA256_12"] = digest

    rpm_val, rpm_key = extract_scalar_rpm(mat_data, recording_id)
    record["RPM_Key"] = rpm_key if rpm_key is not None else "Missing"
    record["RPM"] = rpm_val

    notes: list[str] = []
    if extra_de_keys:
        notes.append(f"Extra DE keys present: {extra_de_keys}")
    if rpm_val is None:
        notes.append("RPM variable missing in .mat")
    if "ans" in user_keys:
        notes.append(f"Contains MATLAB 'ans' var ({np.asarray(mat_data['ans']).shape})")
    if not folder_ok:
        notes.append(f"Folder mismatch (expected '{expected_folder}')")
    if signal_std == 0.0:
        notes.append("Signal is constant (std == 0)")

    record["Anomaly_Note"] = "; ".join(notes) if notes else "Clean"

    passed = (
        folder_ok
        and is_real_numeric
        and signal.ndim == 1
        and signal.size > 0
        and is_finite
        and nan_count == 0
        and inf_count == 0
        and signal_std > 0.0
    )
    record["Status"] = "PASS" if passed else "FAIL"
    return record, signal, mat_data


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    expected_lookup = build_expected_lookup()
    expected_ids = set(expected_lookup.keys())

    # Scope this original CWRU validator to its four source directories. Other
    # datasets now live under data/external/ and have their own validators.
    mat_files = sorted(
        p for p in project_root.rglob("*.mat")
        if p.parent.parent == project_root and p.parent.name in EXPECTED_DATASET
    )

    print("=" * 80)
    print("STEP 1 VERIFICATION: RAW MATLAB LOADING & DRIVE-END SIGNAL EXTRACTION")
    print("=" * 80)
    print(f"Project root: {project_root}")
    print(f"Total .mat files discovered: {len(mat_files)}")

    rows: list[dict[str, Any]] = []
    loaded_mats: dict[int, dict[str, Any]] = {}
    extracted_signals: dict[int, np.ndarray] = {}

    for file_path in mat_files:
        row, signal, mat_data = verify_single_mat_file(file_path, expected_lookup)
        rows.append(row)
        rid = row["Recording_ID"]
        if rid is not None and mat_data is not None:
            loaded_mats[rid] = mat_data
        if rid is not None and signal is not None:
            extracted_signals[rid] = signal

    df = pd.DataFrame(rows).sort_values(
        by=["Expected_Folder", "Recording_ID"], na_position="last"
    ).reset_index(drop=True)

    # 1. Per-file MATLAB keys inspection
    print("\n--- 1. MATLAB FILE KEYS & DE VARIABLE RESOLUTION ---")
    for _, r in df.iterrows():
        print(
            f"[{r['Status']}] {r['Expected_Folder']}/{r['Filename']} | "
            f"Keys=[{r['All_Keys']}] | Selected='{r['Selected_DE_Key']}' | "
            f"Extra_DE={r['Extra_DE_Keys']}"
        )

    # 2. Signal quality & metadata summary table
    print("\n--- 2. SIGNAL INTEGRITY & METADATA SUMMARY ---")
    summary_cols = [
        "Recording_ID",
        "Expected_Folder",
        "Selected_DE_Key",
        "Raw_Shape",
        "Dtype",
        "Samples",
        "NaN_Count",
        "Inf_Count",
        "RPM",
        "Est_Duration_s",
        "SHA256_12",
        "Status",
        "Anomaly_Note",
    ]
    with pd.option_context("display.max_columns", None, "display.width", 220):
        print(df[summary_cols].to_string(index=False))

    # 3. Independent forensic check of 99.mat vs 98.mat
    print("\n--- 3. INDEPENDENT FORENSIC INVESTIGATION OF 99.mat ---")
    if 98 in loaded_mats and 99 in loaded_mats:
        m98 = loaded_mats[98]
        m99 = loaded_mats[99]
        de98_in_98 = np.asarray(m98["X098_DE_time"]).squeeze()
        de98_in_99 = np.asarray(m99["X098_DE_time"]).squeeze()
        fe98_in_98 = np.asarray(m98["X098_FE_time"]).squeeze()
        fe98_in_99 = np.asarray(m99["X098_FE_time"]).squeeze()
        de99_in_99 = np.asarray(m99["X099_DE_time"]).squeeze()

        same_98_de = bool(np.array_equal(de98_in_98, de98_in_99))
        same_98_fe = bool(np.array_equal(fe98_in_98, fe98_in_99))
        diff_99_vs_98 = not bool(np.array_equal(de99_in_99, de98_in_98))
        ans_val = np.asarray(m99["ans"]).tolist() if "ans" in m99 else None

        print(f"99.mat['ans'] value: {ans_val}")
        print(f"99.mat['X098_DE_time'] == 98.mat['X098_DE_time']: {same_98_de}")
        print(f"99.mat['X098_FE_time'] == 98.mat['X098_FE_time']: {same_98_fe}")
        print(f"99.mat['X099_DE_time'] != 98.mat['X098_DE_time']: {diff_99_vs_98}")
        print(
            f"99.mat['X099_DE_time'] samples: {de99_in_99.size} "
            f"(vs 98.mat['X098_DE_time']: {de98_in_98.size})"
        )
        forensic_ok = same_98_de and same_98_fe and diff_99_vs_98
    else:
        print("ERROR: Could not load both 98.mat and 99.mat for cross-comparison.")
        forensic_ok = False

    # 4. Dataset completeness & signal uniqueness checks
    found_ids = {int(r) for r in df["Recording_ID"].dropna().tolist()}
    missing_ids = sorted(expected_ids - found_ids)
    unexpected_ids = sorted(found_ids - expected_ids)
    duplicate_ids = len(df["Recording_ID"].dropna()) != len(found_ids)
    unique_hashes = df["SHA256_12"].nunique(dropna=True)
    all_signals_distinct = unique_hashes == len(expected_ids)
    all_passed = bool((df["Status"] == "PASS").all())

    print("\n--- 4. DATASET COMPLETENESS & UNIQUENESS CHECKS ---")
    print(f"Expected recordings: {len(expected_ids)} | Discovered files: {len(mat_files)}")
    print(f"Missing IDs: {missing_ids}")
    print(f"Unexpected IDs: {unexpected_ids}")
    print(f"Duplicate IDs: {duplicate_ids}")
    print(f"Distinct DE signal SHA-256 hashes: {unique_hashes}/{len(expected_ids)}")
    print(f"99.mat forensic cross-check passed: {forensic_ok}")

    overall_pass = (
        len(mat_files) == len(expected_ids)
        and found_ids == expected_ids
        and not duplicate_ids
        and len(df) == len(expected_ids)
        and all_signals_distinct
        and forensic_ok
        and all_passed
    )
    print(f"\nOVERALL STEP 1 VERIFICATION RESULT: {'PASS' if overall_pass else 'FAIL'}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

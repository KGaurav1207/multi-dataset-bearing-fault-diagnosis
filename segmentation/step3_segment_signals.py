"""Step 3: Signal Segmentation (Windowing) for CWRU Bearing Fault Detection.

Reads the 16 validated 12 kHz Drive-End (DE) signals without modifying any raw
`.mat` files, `processed/12k/` resampled arrays, or the existing notebook:
- Healthy (97, 98, 99, 100): loaded from `processed/12k/{id}_DE_12k.npy`.
- Faults (Inner-Race, Ball, Outer-Race): loaded directly from `.mat` using
  deterministic `X{id:03d}_DE_time` key selection.

Pipeline guarantees:
1. Verifies the actual motor load condition of every recording using its `.mat`
   RPM metadata (where present) AND spectral 1x shaft-frequency estimation
   from the vibration signal before assigning any split.
2. Splits strictly at the original recording level BEFORE segmentation:
   - Training:   Load 0 and Load 1 (8 recordings) -> W=1024, 50% overlap (S=512)
   - Validation: Load 2 (4 recordings)            -> W=1024,  0% overlap (S=1024)
   - Testing:    Load 3 (4 recordings)            -> W=1024,  0% overlap (S=1024)
3. Uses complete, unpadded windows only (drops incomplete trailing samples).
4. Retains `float64` precision throughout.
5. Writes all outputs under `processed/segments/step3_w1024/` with full
   traceability metadata, recording summary, and SHA-256 checksums.

Leave-One-Load-Out cross-validation is intentionally excluded from this stage
and deferred to a separate future experiment.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat

# Signal & segmentation configuration
FS_HZ = 12000
RAW_HEALTHY_FS_HZ = 48000
WINDOW_SIZE = 1024
SPLIT_STRIDES: dict[str, int] = {
    "train": 512,  # 50% overlap
    "val": 1024,   # 0% overlap
    "test": 1024,  # 0% overlap
}
SPLIT_OVERLAP_PCT: dict[str, int] = {
    "train": 50,
    "val": 0,
    "test": 0,
}

# Load-level split assignment (applied at recording level before windowing)
LOAD_TO_SPLIT: dict[int, str] = {
    0: "train",
    1: "train",
    2: "val",
    3: "test",
}

# Physical RPM verification bands for the four CWRU motor load conditions
LOAD_RPM_BANDS: dict[int, tuple[float, float]] = {
    0: (1790.0, 1805.0),  # 0 HP (~1796-1797 RPM)
    1: (1765.0, 1780.0),  # 1 HP (~1772-1773 RPM)
    2: (1742.0, 1758.0),  # 2 HP (~1748-1750 RPM)
    3: (1715.0, 1735.0),  # 3 HP (~1721-1725 RPM)
}

# Canonical class definitions
CLASS_SPECS: list[dict[str, Any]] = [
    {"label": 0, "name": "healthy", "folder": "healthy", "ids": [97, 98, 99, 100], "source": "resampled_12k"},
    {"label": 1, "name": "inner_race", "folder": "Inner-Race Fault", "ids": [105, 106, 107, 108], "source": "raw_mat"},
    {"label": 2, "name": "ball", "folder": "Ball Fault", "ids": [118, 119, 120, 121], "source": "raw_mat"},
    {"label": 3, "name": "outer_race", "folder": "Outer-Race Fault at", "ids": [130, 131, 132, 133], "source": "raw_mat"},
]


@dataclass(frozen=True)
class RecordingRecord:
    """Loaded 12 kHz signal and verified load metadata for one recording."""

    recording_id: int
    class_label: int
    class_name: str
    folder_name: str
    source_type: str
    source_path: Path
    mat_path: Path
    de_key: str
    raw_fs_hz: int
    signal_12k: np.ndarray
    mat_rpm: float | None
    est_rpm_1x: float
    est_rpm_snr: float
    rpm_used: float
    rpm_source: str
    verified_load: int
    assigned_split: str
    signal_sha256: str


def sha256_array(arr: np.ndarray, length: int = 16) -> str:
    """Compute SHA-256 hex digest of a contiguous array's raw bytes."""
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:length]


def sha256_file(path: Path, length: int = 16) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def estimate_shaft_rpm_1x(
    signal: np.ndarray, fs_hz: int, fmin: float = 27.0, fmax: float = 31.0
) -> tuple[float, float]:
    """Estimate shaft rotational speed (RPM) from the 1x FFT peak and local SNR."""
    x = np.asarray(signal, dtype=np.float64)
    x = x - np.mean(x)
    win = np.hanning(x.size)
    nfft = 1 << 20
    spec = np.abs(np.fft.rfft(x * win, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs_hz)

    band_mask = (freqs >= fmin) & (freqs <= fmax)
    peak_idx = int(np.argmax(spec[band_mask]))
    peak_freq = float(freqs[band_mask][peak_idx])
    peak_amp = float(spec[band_mask][peak_idx])

    bg_mask = (freqs >= 25.0) & (freqs <= 35.0)
    snr = float(peak_amp / np.maximum(np.median(spec[bg_mask]), 1e-30))
    return peak_freq * 60.0, snr


def infer_load_from_rpm(rpm: float) -> int:
    """Map a measured/estimated RPM to its unique CWRU load band (0..3 HP)."""
    matches = [
        load for load, (lo, hi) in LOAD_RPM_BANDS.items() if lo <= rpm <= hi
    ]
    if len(matches) != 1:
        raise ValueError(
            f"RPM {rpm:.2f} did not match exactly one load band: {matches}"
        )
    return matches[0]


def load_and_verify_recordings(project_root: Path) -> list[RecordingRecord]:
    """Load all 16 12 kHz DE signals and verify each recording's motor load."""
    records: list[RecordingRecord] = []
    resampled_dir = project_root / "processed" / "12k"

    for spec in CLASS_SPECS:
        label = int(spec["label"])
        class_name = str(spec["name"])
        folder = str(spec["folder"])
        source_type = str(spec["source"])

        for rid in spec["ids"]:
            mat_path = project_root / folder / f"{rid}.mat"
            if not mat_path.exists():
                raise FileNotFoundError(f"Missing raw .mat file: {mat_path}")

            de_key = f"X{rid:03d}_DE_time"
            mat_data = loadmat(mat_path)
            if de_key not in mat_data:
                raise KeyError(f"Missing expected DE key '{de_key}' in {mat_path}")

            raw_signal = np.asarray(mat_data[de_key]).squeeze()
            if raw_signal.ndim != 1 or raw_signal.size == 0 or not np.isfinite(raw_signal).all():
                raise ValueError(f"Invalid raw DE signal in {mat_path}")

            # Extract scalar RPM from .mat if present
            rpm_key = f"X{rid:03d}RPM"
            mat_rpm: float | None = None
            if rpm_key in mat_data:
                rpm_arr = np.asarray(mat_data[rpm_key]).squeeze()
                if rpm_arr.size != 1:
                    raise ValueError(f"Unexpected RPM shape in {mat_path}: {rpm_arr.shape}")
                mat_rpm = float(rpm_arr.item())

            # Select the unified 12 kHz signal source
            if source_type == "resampled_12k":
                raw_fs_hz = RAW_HEALTHY_FS_HZ
                source_path = resampled_dir / f"{rid}_DE_12k.npy"
                if not source_path.exists():
                    raise FileNotFoundError(f"Missing resampled 12 kHz file: {source_path}")
                signal_12k = np.load(source_path)
            else:
                raw_fs_hz = FS_HZ
                source_path = mat_path
                signal_12k = raw_signal

            if signal_12k.dtype != np.float64:
                raise ValueError(
                    f"Expected float64 for recording {rid}, got {signal_12k.dtype}"
                )
            if signal_12k.ndim != 1 or signal_12k.size < WINDOW_SIZE:
                raise ValueError(
                    f"Invalid 12 kHz signal shape for recording {rid}: {signal_12k.shape}"
                )
            if not np.isfinite(signal_12k).all():
                raise ValueError(f"Non-finite values in 12 kHz signal for recording {rid}")

            # Independent spectral shaft-speed verification directly from raw signal
            est_rpm_1x, est_rpm_snr = estimate_shaft_rpm_1x(raw_signal, fs_hz=raw_fs_hz)
            load_from_spec = infer_load_from_rpm(est_rpm_1x)

            if mat_rpm is not None:
                load_from_mat = infer_load_from_rpm(mat_rpm)
                if load_from_mat != load_from_spec:
                    raise ValueError(
                        f"Load mismatch for recording {rid}: .mat RPM {mat_rpm:.2f} "
                        f"(Load {load_from_mat}) vs spectral RPM {est_rpm_1x:.2f} "
                        f"(Load {load_from_spec})"
                    )
                if abs(est_rpm_1x - mat_rpm) > 2.0:
                    raise ValueError(
                        f"Spectral RPM discrepancy for recording {rid}: "
                        f".mat={mat_rpm:.2f} vs spectral={est_rpm_1x:.2f}"
                    )
                verified_load = load_from_mat
                rpm_used = mat_rpm
                rpm_source = "mat_rpm_and_spectral_verified"
            else:
                if est_rpm_snr < 5.0:
                    raise ValueError(
                        f"Spectral RPM SNR too low for missing-RPM recording {rid}: "
                        f"SNR={est_rpm_snr:.2f}"
                    )
                verified_load = load_from_spec
                rpm_used = est_rpm_1x
                rpm_source = "spectral_1x_verified_mat_rpm_missing"

            assigned_split = LOAD_TO_SPLIT[verified_load]

            records.append(
                RecordingRecord(
                    recording_id=rid,
                    class_label=label,
                    class_name=class_name,
                    folder_name=folder,
                    source_type=source_type,
                    source_path=source_path,
                    mat_path=mat_path,
                    de_key=de_key,
                    raw_fs_hz=raw_fs_hz,
                    signal_12k=signal_12k,
                    mat_rpm=mat_rpm,
                    est_rpm_1x=est_rpm_1x,
                    est_rpm_snr=est_rpm_snr,
                    rpm_used=rpm_used,
                    rpm_source=rpm_source,
                    verified_load=verified_load,
                    assigned_split=assigned_split,
                    signal_sha256=sha256_array(signal_12k),
                )
            )

    # Confirm every (class, load) pair exists exactly once
    seen_pairs: set[tuple[int, int]] = set()
    for rec in records:
        pair = (rec.class_label, rec.verified_load)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (class, load) pair detected: {pair}")
        seen_pairs.add(pair)
    if len(seen_pairs) != 16:
        raise ValueError(f"Expected 16 unique (class, load) pairs, got {len(seen_pairs)}")

    return records


def segment_signal(
    signal: np.ndarray, window_size: int, stride: int
) -> tuple[np.ndarray, list[tuple[int, int]], int]:
    """Slice a 1D signal into complete, unpadded windows.

    Returns (windows_2d, sample_bounds, discarded_tail_samples).
    """
    n = int(signal.size)
    if n < window_size:
        raise ValueError(f"Signal length {n} < window_size {window_size}")
    num_windows = (n - window_size) // stride + 1
    bounds = [(i * stride, i * stride + window_size) for i in range(num_windows)]
    windows = np.stack([signal[start:end] for start, end in bounds], axis=0).astype(
        np.float64, copy=False
    )
    tail_samples = n - bounds[-1][1]
    return windows, bounds, tail_samples


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "processed" / "segments" / "step3_w1024"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 84)
    print("STEP 3: SIGNAL SEGMENTATION (WINDOWING)")
    print("=" * 84)
    print(f"Project root: {project_root}")
    print(f"Output dir:   {output_dir}")
    print(f"Window size:  {WINDOW_SIZE} samples ({WINDOW_SIZE / FS_HZ * 1000:.2f} ms @ {FS_HZ} Hz)")
    print(
        "Split strides: "
        + ", ".join(
            f"{s}={SPLIT_STRIDES[s]} ({SPLIT_OVERLAP_PCT[s]}% overlap)"
            for s in ("train", "val", "test")
        )
    )

    # 1. Load signals and verify load conditions BEFORE splitting
    records = load_and_verify_recordings(project_root)

    # 2. Split strictly at the original recording level
    split_records: dict[str, list[RecordingRecord]] = {"train": [], "val": [], "test": []}
    for rec in records:
        split_records[rec.assigned_split].append(rec)

    train_ids = {r.recording_id for r in split_records["train"]}
    val_ids = {r.recording_id for r in split_records["val"]}
    test_ids = {r.recording_id for r in split_records["test"]}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # 3. Segment each split independently using its approved stride
    metadata_rows: list[dict[str, Any]] = []
    recording_summary_rows: list[dict[str, Any]] = []
    output_checksums: dict[str, str] = {}
    split_stats: dict[str, dict[str, Any]] = {}

    for split_name in ("train", "val", "test"):
        stride = SPLIT_STRIDES[split_name]
        overlap_pct = SPLIT_OVERLAP_PCT[split_name]
        segs_list: list[np.ndarray] = []
        labels_list: list[np.ndarray] = []
        rec_ids_list: list[np.ndarray] = []

        split_recs = sorted(
            split_records[split_name], key=lambda r: (r.class_label, r.recording_id)
        )
        local_idx = 0
        for rec in split_recs:
            windows, bounds, tail_samples = segment_signal(
                rec.signal_12k, window_size=WINDOW_SIZE, stride=stride
            )
            n_win = windows.shape[0]
            if not np.isfinite(windows).all():
                raise ValueError(f"Non-finite values generated for recording {rec.recording_id}")

            segs_list.append(windows)
            labels_list.append(np.full(n_win, rec.class_label, dtype=np.int64))
            rec_ids_list.append(np.full(n_win, rec.recording_id, dtype=np.int64))

            for win_idx, (start, end) in enumerate(bounds):
                metadata_rows.append(
                    {
                        "split": split_name,
                        "split_segment_idx": local_idx + win_idx,
                        "recording_segment_idx": win_idx,
                        "recording_id": rec.recording_id,
                        "class_label": rec.class_label,
                        "class_name": rec.class_name,
                        "source_folder": rec.folder_name,
                        "verified_load_hp": rec.verified_load,
                        "mat_rpm": rec.mat_rpm,
                        "est_rpm_1x": round(rec.est_rpm_1x, 2),
                        "rpm_source": rec.rpm_source,
                        "source_file": str(rec.source_path.relative_to(project_root)),
                        "de_key": rec.de_key,
                        "window_size": WINDOW_SIZE,
                        "stride": stride,
                        "overlap_pct": overlap_pct,
                        "start_sample": start,
                        "end_sample": end,
                    }
                )
            local_idx += n_win

            recording_summary_rows.append(
                {
                    "recording_id": rec.recording_id,
                    "class_label": rec.class_label,
                    "class_name": rec.class_name,
                    "source_folder": rec.folder_name,
                    "raw_fs_hz": rec.raw_fs_hz,
                    "source_file": str(rec.source_path.relative_to(project_root)),
                    "de_key": rec.de_key,
                    "mat_rpm": rec.mat_rpm,
                    "est_rpm_1x": round(rec.est_rpm_1x, 2),
                    "est_rpm_snr": round(rec.est_rpm_snr, 2),
                    "rpm_source": rec.rpm_source,
                    "verified_load_hp": rec.verified_load,
                    "assigned_split": split_name,
                    "samples_12k": int(rec.signal_12k.size),
                    "duration_12k_s": round(rec.signal_12k.size / FS_HZ, 6),
                    "window_size": WINDOW_SIZE,
                    "stride": stride,
                    "overlap_pct": overlap_pct,
                    "num_windows": n_win,
                    "discarded_tail_samples": tail_samples,
                    "discarded_tail_pct": round(tail_samples / rec.signal_12k.size * 100.0, 4),
                    "signal_dtype": str(rec.signal_12k.dtype),
                    "signal_sha256_16": rec.signal_sha256,
                }
            )

        split_segments = np.concatenate(segs_list, axis=0)
        split_labels = np.concatenate(labels_list, axis=0)
        split_rec_ids = np.concatenate(rec_ids_list, axis=0)

        seg_path = output_dir / f"{split_name}_segments.npy"
        lbl_path = output_dir / f"{split_name}_labels.npy"
        rid_path = output_dir / f"{split_name}_recording_ids.npy"

        np.save(seg_path, split_segments)
        np.save(lbl_path, split_labels)
        np.save(rid_path, split_rec_ids)

        output_checksums[seg_path.name] = sha256_file(seg_path)
        output_checksums[lbl_path.name] = sha256_file(lbl_path)
        output_checksums[rid_path.name] = sha256_file(rid_path)

        class_counts = {
            spec["name"]: int(np.sum(split_labels == spec["label"])) for spec in CLASS_SPECS
        }
        split_stats[split_name] = {
            "loads_hp": sorted({r.verified_load for r in split_recs}),
            "recording_ids": sorted(r.recording_id for r in split_recs),
            "stride": stride,
            "overlap_pct": overlap_pct,
            "num_windows": int(split_segments.shape[0]),
            "shape": list(split_segments.shape),
            "dtype": str(split_segments.dtype),
            "class_counts": class_counts,
        }

    # 4. Save metadata CSVs and configuration JSON
    df_meta = pd.DataFrame(metadata_rows)
    df_rec = pd.DataFrame(recording_summary_rows).sort_values(
        by=["class_label", "verified_load_hp", "recording_id"]
    ).reset_index(drop=True)

    meta_path = output_dir / "metadata.csv"
    rec_path = output_dir / "recording_summary.csv"
    df_meta.to_csv(meta_path, index=False)
    df_rec.to_csv(rec_path, index=False)
    output_checksums[meta_path.name] = sha256_file(meta_path)
    output_checksums[rec_path.name] = sha256_file(rec_path)

    config: dict[str, Any] = {
        "step": "Step 3 - Signal Segmentation (Windowing)",
        "sampling_rate_hz": FS_HZ,
        "window_size": WINDOW_SIZE,
        "window_duration_ms": round(WINDOW_SIZE / FS_HZ * 1000.0, 4),
        "dtype": "float64",
        "padding": "none (complete windows only; trailing samples discarded)",
        "leave_one_load_out_included": False,
        "load_to_split": {str(k): v for k, v in LOAD_TO_SPLIT.items()},
        "load_rpm_bands": {str(k): list(v) for k, v in LOAD_RPM_BANDS.items()},
        "class_map": {
            str(spec["label"]): {"name": spec["name"], "folder": spec["folder"]}
            for spec in CLASS_SPECS
        },
        "splits": split_stats,
        "total_windows": int(len(df_meta)),
        "input_signals_sha256_16": {
            str(r.recording_id): r.signal_sha256 for r in sorted(records, key=lambda x: x.recording_id)
        },
        "output_files_sha256_16": output_checksums,
    }
    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    # 5. Print concise summary
    print("\n--- RECORDING LOAD VERIFICATION & SEGMENT COUNTS ---")
    display_cols = [
        "recording_id",
        "class_name",
        "mat_rpm",
        "est_rpm_1x",
        "verified_load_hp",
        "assigned_split",
        "samples_12k",
        "stride",
        "num_windows",
        "discarded_tail_samples",
    ]
    with pd.option_context("display.max_columns", None, "display.width", 180):
        print(df_rec[display_cols].to_string(index=False))

    print("\n--- SPLIT SUMMARY ---")
    for split_name in ("train", "val", "test"):
        st = split_stats[split_name]
        print(
            f"{split_name.upper():<5} | loads={st['loads_hp']} | ids={st['recording_ids']} | "
            f"stride={st['stride']} ({st['overlap_pct']}%) | shape={tuple(st['shape'])} "
            f"{st['dtype']} | classes={st['class_counts']}"
        )
    print(f"TOTAL WINDOWS SAVED: {len(df_meta)}")
    print(f"Outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Step 3 Verification: Independent Audit of Signal Segmentation Outputs.

Read-only verification of `processed/segments/step3_w1024/` against the
original `.mat` files and `processed/12k/` resampled arrays.

Checks performed:
1. Completeness & SHA-256 checksum verification against `config.json`.
2. Array shapes, dtypes (`float64` segments, `int64` labels/IDs), finiteness,
   and non-zero variance for every window in train/val/test.
3. Zero recording-level data leakage across splits and strict adherence to
   Load 0,1 -> train, Load 2 -> val, Load 3 -> test.
4. Bit-for-bit window reconstruction from original 12 kHz source signals.
5. Exact stride/overlap checks: train=512 (512-sample overlap), val/test=1024
   (zero overlap), and discarded tail strictly in [0, 1023].
6. Alignment between `.npy` arrays, `metadata.csv`, and `recording_summary.csv`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat

WINDOW_SIZE = 1024
EXPECTED_STRIDES = {"train": 512, "val": 1024, "test": 1024}
EXPECTED_LOADS = {"train": {0, 1}, "val": {2}, "test": {3}}


def sha256_file(path: Path, length: int = 16) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def load_source_signal(project_root: Path, rel_source: str, de_key: str) -> np.ndarray:
    """Load the original 12 kHz source signal referenced by metadata."""
    path = project_root / rel_source
    if path.suffix == ".npy":
        return np.load(path)
    mat = loadmat(path)
    return np.asarray(mat[de_key]).squeeze()


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    seg_dir = project_root / "processed" / "segments" / "step3_w1024"

    print("=" * 84)
    print("STEP 3 VERIFICATION: SIGNAL SEGMENTATION AUDIT")
    print("=" * 84)
    print(f"Checking directory: {seg_dir}")

    config_path = seg_dir / "config.json"
    if not config_path.exists():
        print("FAIL: config.json missing")
        return 1
    config = json.loads(config_path.read_text(encoding="utf-8"))

    # 1. File completeness & SHA-256 checksums
    expected_checksums: dict[str, str] = config["output_files_sha256_16"]
    checksum_ok = True
    for fname, exp_hash in sorted(expected_checksums.items()):
        fpath = seg_dir / fname
        if not fpath.exists():
            print(f"FAIL: Missing file {fname}")
            checksum_ok = False
            continue
        actual_hash = sha256_file(fpath)
        if actual_hash != exp_hash:
            print(f"FAIL: SHA-256 mismatch for {fname}: {actual_hash} != {exp_hash}")
            checksum_ok = False
    print(f"[{'PASS' if checksum_ok else 'FAIL'}] File completeness & SHA-256 checksums ({len(expected_checksums)} files)")

    # 2. Load metadata and summary
    df_meta = pd.read_csv(seg_dir / "metadata.csv")
    df_rec = pd.read_csv(seg_dir / "recording_summary.csv")

    # Cache original 12 kHz source signals
    source_cache: dict[int, np.ndarray] = {}
    for _, row in df_rec.iterrows():
        rid = int(row["recording_id"])
        source_cache[rid] = load_source_signal(project_root, str(row["source_file"]), str(row["de_key"]))

    # 3. Verify each split array and metadata alignment
    split_rec_ids_sets: dict[str, set[int]] = {}
    splits_ok = True
    reconstruct_ok = True
    stride_ok = True
    tail_ok = True
    total_windows = 0

    for split_name in ("train", "val", "test"):
        segs = np.load(seg_dir / f"{split_name}_segments.npy")
        lbls = np.load(seg_dir / f"{split_name}_labels.npy")
        rids = np.load(seg_dir / f"{split_name}_recording_ids.npy")
        df_s = df_meta[df_meta["split"] == split_name].sort_values("split_segment_idx").reset_index(drop=True)

        exp_stride = EXPECTED_STRIDES[split_name]
        n = segs.shape[0]
        total_windows += n

        ok_types = (
            segs.ndim == 2
            and segs.shape[1] == WINDOW_SIZE
            and segs.dtype == np.float64
            and lbls.shape == (n,)
            and lbls.dtype == np.int64
            and rids.shape == (n,)
            and rids.dtype == np.int64
            and len(df_s) == n
        )
        ok_values = (
            bool(np.isfinite(segs).all())
            and bool((np.std(segs, axis=1) > 0.0).all())
            and bool(np.array_equal(lbls, df_s["class_label"].to_numpy(dtype=np.int64)))
            and bool(np.array_equal(rids, df_s["recording_id"].to_numpy(dtype=np.int64)))
        )
        split_loads = set(int(x) for x in df_s["verified_load_hp"].unique())
        ok_loads = split_loads == EXPECTED_LOADS[split_name]
        split_rec_ids_sets[split_name] = set(int(x) for x in np.unique(rids))

        if not (ok_types and ok_values and ok_loads):
            splits_ok = False
            print(
                f"FAIL [{split_name}]: ok_types={ok_types}, ok_values={ok_values}, "
                f"ok_loads={ok_loads} (loads={split_loads})"
            )

        # Verify bit-for-bit reconstruction and exact stride/overlap per recording
        for rid, grp in df_s.groupby("recording_id", sort=True):
            rid_int = int(rid)
            src = source_cache[rid_int]
            grp = grp.sort_values("recording_segment_idx")
            starts = grp["start_sample"].to_numpy(dtype=np.int64)
            ends = grp["end_sample"].to_numpy(dtype=np.int64)
            idxs = grp["split_segment_idx"].to_numpy(dtype=np.int64)

            if starts[0] != 0:
                stride_ok = False
                print(f"FAIL [{split_name} id={rid_int}]: first start_sample={starts[0]} != 0")
            if not np.all((ends - starts) == WINDOW_SIZE):
                stride_ok = False
                print(f"FAIL [{split_name} id={rid_int}]: window length != {WINDOW_SIZE}")
            if len(starts) > 1 and not np.all(np.diff(starts) == exp_stride):
                stride_ok = False
                print(f"FAIL [{split_name} id={rid_int}]: stride != {exp_stride}")

            # Check tail dropped is strictly incomplete (< WINDOW_SIZE)
            tail = int(src.size - ends[-1])
            if not (0 <= tail < WINDOW_SIZE):
                tail_ok = False
                print(f"FAIL [{split_name} id={rid_int}]: invalid tail={tail}")

            # Check bit-for-bit match with source signal & overlap equality
            for pos, (row_idx, s, e) in enumerate(zip(idxs, starts, ends)):
                if not np.array_equal(segs[row_idx], src[s:e]):
                    reconstruct_ok = False
                    print(f"FAIL [{split_name} id={rid_int} row={row_idx}]: bit mismatch vs src[{s}:{e}]")
                    break
                if pos > 0:
                    prev_idx = idxs[pos - 1]
                    if split_name == "train":
                        if not np.array_equal(segs[prev_idx, 512:], segs[row_idx, :512]):
                            stride_ok = False
                            print(f"FAIL [train id={rid_int}]: 50% overlap mismatch")
                            break
                    else:
                        if starts[pos] < ends[pos - 1]:
                            stride_ok = False
                            print(f"FAIL [{split_name} id={rid_int}]: unexpected overlap")
                            break

        print(
            f"[{'PASS' if (ok_types and ok_values and ok_loads) else 'FAIL'}] "
            f"{split_name.upper():<5}: shape={segs.shape}, dtype={segs.dtype}, "
            f"loads={sorted(split_loads)}, ids={sorted(split_rec_ids_sets[split_name])}"
        )

    # 4. Recording-level leakage check
    no_leakage = (
        split_rec_ids_sets["train"].isdisjoint(split_rec_ids_sets["val"])
        and split_rec_ids_sets["train"].isdisjoint(split_rec_ids_sets["test"])
        and split_rec_ids_sets["val"].isdisjoint(split_rec_ids_sets["test"])
        and len(
            split_rec_ids_sets["train"]
            | split_rec_ids_sets["val"]
            | split_rec_ids_sets["test"]
        )
        == 16
    )
    print(f"[{'PASS' if no_leakage else 'FAIL'}] Zero recording-level leakage across splits (16 unique recordings)")
    print(f"[{'PASS' if reconstruct_ok else 'FAIL'}] Bit-for-bit reconstruction of all {total_windows} windows")
    print(f"[{'PASS' if stride_ok else 'FAIL'}] Exact stride & overlap (train=512/50%, val=1024/0%, test=1024/0%)")
    print(f"[{'PASS' if tail_ok else 'FAIL'}] Incomplete trailing samples discarded (0 <= tail < {WINDOW_SIZE})")

    # 5. Summary & scope checks
    summary_sum = int(df_rec["num_windows"].sum())
    lolo_excluded = config.get("leave_one_load_out_included") is False
    scope_ok = (
        summary_sum == total_windows == len(df_meta) == int(config["total_windows"])
        and len(df_rec) == 16
        and lolo_excluded
    )
    print(
        f"[{'PASS' if scope_ok else 'FAIL'}] Metadata/config consistency "
        f"(total={total_windows}, recordings={len(df_rec)}, LOLO_excluded={lolo_excluded})"
    )

    # Print per-class distribution table
    print("\n--- VERIFIED PER-SPLIT CLASS DISTRIBUTION ---")
    ct = pd.crosstab(df_meta["split"], df_meta["class_name"]).reindex(
        index=["train", "val", "test"],
        columns=["healthy", "inner_race", "ball", "outer_race"],
    )
    ct["total"] = ct.sum(axis=1)
    print(ct.to_string())

    overall_pass = all([checksum_ok, splits_ok, no_leakage, reconstruct_ok, stride_ok, tail_ok, scope_ok])
    print(f"\nOVERALL STEP 3 VERIFICATION RESULT: {'PASS' if overall_pass else 'FAIL'}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

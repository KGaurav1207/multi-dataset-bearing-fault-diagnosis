# Environment and reproducibility notes

Use `/home/kumar-gaurav-patel/venv/bin/python`. Paderborn MAT inspection used SciPy and NumPy; the scan did not require h5py because files were MATLAB v5. Existing CWRU/HUST workflows additionally use scikit-learn, pandas and Matplotlib as specified by the repository environment/requirements.

The Paderborn baseline is executed with:

```bash
/home/kumar-gaurav-patel/venv/bin/python experiments/paderborn_v1/run_grouped_baseline.py
```

The script streams each MAT member from its archive, resamples vibration from 64 kHz to 12 kHz with polyphase anti-alias filtering, segments non-overlapping one-second windows, and evaluates Leave-One-Group-Out by bearing ID. Output directory is versioned as `experiments_out/paderborn_grouped_v1/`; do not overwrite it for materially changed preprocessing or tuning. A saved-feature rerun that emits predictions/per-bearing metrics is `experiments/paderborn_v1/verify_saved_grouped_results.py`.

Current environment limitation: `/media/shared` is read-only in the Codex session. Avoid full extraction until the mount is writable and storage has been rechecked. Original RARs and `.rar.part` leftovers must remain preserved.

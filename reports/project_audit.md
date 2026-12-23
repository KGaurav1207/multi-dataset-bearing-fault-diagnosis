# Project Audit

**Audit date:** 2026-12-20
**Scope:** Existing repository and saved CWRU artifacts, before new experiments or dataset downloads. Existing artifacts were inspected in place; nothing was overwritten.

## Repository and environment

- Existing structure contains raw MATLAB CWRU recordings, `processed/12k/`, `processed/segments/step3_w1024/`, `processed/features/step4_v1/`, Step 5 models and predictions, Step 6 experiment outputs, verification scripts, README, Markdown research report, and PDF.
- The project directory is about 100 MB. Filesystem available space was about 14 GB at audit time, below the preferred 15 GB reserve. Available RAM was about 10 GB; 16 CPUs are visible.
- The project is under a Git worktree rooted at `/home/kumar-gaurav-patel`, outside the project directory. A complete Git status could not be established in the time-bounded check because Git attempted to inspect an inaccessible `.cache/dconf` path. No publishing or Git mutation was performed.
- The working environment is Python 3.12.3 at `/home/kumar-gaurav-patel/venv/bin/python`; the default `python` lacks `joblib`. Use the existing environment for project commands. `requirements.txt` is present and must be compared with that environment before dependency changes.
- Hygiene issues visible in the project include bytecode caches, a notebook checkpoint, and a temporary lock file. They are preserved; no cleanup was attempted.

## CWRU data and preprocessing

- Sixteen raw `.mat` files exist for IDs 97–100, 105–108, 118–121, and 130–133. The Step 1 verifier checked the expected class directories and exact ID-specific `*_DE_time` keys. It explicitly confirmed that `99.mat` contains an extra copy of recording 98 and selects `X099_DE_time`.
- Step 1 verifier: **PASS**; all 16 signals were finite, nonconstant, and distinct. RPM fields are absent for healthy recordings 98 and 99, but this does not affect the vibration pipeline.
- Step 2 verifier: **PASS**; healthy recordings are reproduced exactly by `resample_poly(up=1, down=4)` from 48 kHz to 12 kHz.
- Step 3 verifier: **PASS**; 1024-sample windows, stride 512 for training and 1024 for validation/test, tail discard, and recording-disjoint original split were independently confirmed. Counts are 1774 train, 473 validation, and 475 test windows.
- Step 4 verifier: **PASS**; all three feature matrices are finite with 29 model columns. A 30th `time_mean` diagnostic is excluded. Feature extraction was independently recomputed on sampled windows and matched.
- The verified load mapping is: load 0 = 97/105/118/130; load 1 = 98/106/119/131; load 2 = 99/107/120/132; load 3 = 100/108/121/133.

## Existing models and evaluation

- Step 5 implements Logistic Regression, RBF SVM, Random Forest, Extra Trees, and Gradient Boosting. There is no Linear Regression model and no Decision Tree model in the source or saved model inventory. Logistic Regression is not Linear Regression.
- The Step 5 model selection uses Load 2 validation Macro-F1. Logistic Regression and SVM use `StandardScaler` inside their pipelines; independent verification confirms scaler statistics match the 1774 training rows only.
- Step 5 verifier: **PASS**; checksums, no recording overlap, pipeline reloads, exact saved prediction agreement, metrics, confusion matrices, per-class/per-recording summaries, and artifacts all matched. On the Load 3 test set, Logistic Regression, SVM-RBF, Random Forest, and Extra Trees each scored 1.000 accuracy and Macro-F1; Gradient Boosting scored 0.9516 accuracy and 0.9519 Macro-F1.
- Step 6 canonical outputs exist under `experiments_out/step6_v1/`; `experiments/step6_validate_results.py` was run and passed its fold, row, confusion-count, seed, SNR, and checksum checks. It covers four-fold LOLO, proportional and fixed-floor AWGN, feature ablations, shape-only features, fault/load diagnostics, and a cross-class load probe.
- Step 6 saves aggregate metrics and confusion matrices but not every window prediction; some reported quantities (notably ROC AUC) cannot be independently reconstructed from the saved artifacts. The separate `step6_v1_partial_attempt1/` is an interrupted attempt, not canonical evidence, and remains preserved.
- Existing CWRU results do not establish unseen-bearing generalization: windows are correlated and the recordings represent a small set of bearing configurations. LOLO only holds out loads.

## Scientific and implementation risks

- Very high CWRU scores are valid for the frozen split according to independent artifact checks, but the small number of independent physical bearing configurations makes broader generalization claims unsupported.
- The saved Step 5 comparison lacks all of the requested weighted metrics and complete train/inference timing protocol; the new versioned evaluation will calculate them directly from saved predictions.
- Paderborn uses different bearing hardware, channels, damage taxonomy, sampling/acquisition, and operating-condition design. Labels and features must be audited before any pooled or cross-dataset task.
- MFPT's legacy URL currently redirects to the MFPT Society/ASNT information page rather than providing the original data download. Public descriptions differ in detail; current official access, terms, and specimen IDs are not verified. It will not be downloaded from a third-party mirror without adequate official permission and provenance.
- Current free space (~14 GB) is below the preferred 15 GB reserve. The official Paderborn directory lists roughly 4.9 GB compressed across its archives and does not publish extracted size. A full download plus extraction is not safe under the requested reserve; a scientifically sufficient official subset must be chosen and its storage checked first. No dataset download has started.

## Documentation and repository readiness

- README and research report document existing CWRU/Step 6 work and its limitations. They do not yet cover Decision Tree, Paderborn, MFPT, specimen-independent evaluation, final resume/interview preparation, or a complete final metric suite.
- A PDF exists, but it predates new work and will need regeneration and integrity checks after documentation is finalized.
- No `.gitignore` was found in the project. The worktree-level status check was inconclusive; secret scanning and GitHub readiness remain to be completed.
- No source-code bug was identified in the verified CWRU pipeline or saved Step 5/6 outputs during this audit. Missing functionality is primarily Decision Tree and specimen-aware multi-dataset evaluation.

## Planned execution

1. Preserve the Step 1–6 baseline; add versioned CWRU Logistic Regression and Decision Tree evaluation with validation-only selection and independently recalculated metrics.
2. Inspect official Paderborn documentation and choose a subset that retains multiple independent bearing specimens per class while respecting available disk. Build a separate manifest and loader; do not proceed with a scientifically inadequate subset.
3. Exclude MFPT unless current official acquisition, terms, specimen identity, and class usefulness can be established.
4. Evaluate model families under distinct CWRU recording/LOLO and Paderborn specimen-grouped protocols. Add cross-dataset tests only after label/channel/feature compatibility is substantiated.
5. Add robustness and explainability where supported by the data, then finalize documentation and run independent checks.

## Audit status

The audit is complete. Further work will use new versioned output paths. Existing `models/step5_v1/`, `experiments_out/step6_v1/`, and original processed data remain the baseline.

## Follow-up execution after the audit

- Acquired the public HUST Bearing v3 archive from its official Mendeley record. The 696,985,660-byte archive checksum matched official metadata; `verification/validate_hust_v3_dataset.py` subsequently checked all 99 extracted `.mat` recordings and generated `data/external/hust_bearing/manifest_v3.json`.
- HUST files contain variable steady-signal lengths (121,082–562,001 samples) and a MATLAB `fs` value representing shaft frequency. The pipeline records actual lengths and segments only complete 4096-sample windows. It keeps all recordings of a bearing type together in a conservative five-fold outer holdout.
- Evaluated all six requested classifiers with group-aware inner selection and outer bearing-type tests. Saved predictions were independently recalculated and aligned to test group/recording IDs by `verification/verify_hust_v3_grouped.py`.
- Ran the four-class broad-label CWRU↔HUST transfer in both directions with a shared feature schema; all six models in both directions were independently verified by `verification/verify_cross_dataset_v1.py`. Results are low and do not demonstrate successful transfer.
- Paderborn remains unacquired: after HUST, about 12 GB remained on the project filesystem. Its proposed 17-archive subset alone is approximately 2.72 GB compressed, with extracted size unknown. MFPT official access and specimen IDs remain unverified.
- No CWRU baseline file or prior validated Step 1–7 result was overwritten. New outputs are under `experiments_out/hust_v3_grouped_v4/`, `hust_v3_grouped_v7/`, and `cwru_hust_cross_dataset_v1/`. Earlier incomplete HUST attempts remain preserved and are not counted as results.
- Overall research status remains partial: five HUST bearing-type groups provide limited evidence, and the published specimen count is ambiguous. No stable final unseen-bearing model winner is claimed.

# Project Progress Log

## Completed

- Inspected the actual project layout and existing Step 1–5 artifacts.
- Verified the Step 6 recording sort uses `recording_id` and the output guard
  refuses an existing directory and atomically claims a new one.
- Confirmed actual load/recording mapping and LOLO fold counts from recorded
  sample lengths.
- Found the system Python lacked SciPy/scikit-learn; used the existing
  `/home/kumar-gaurav-patel/venv` containing the required scientific packages.
- Executed Step 6. The first attempt was interrupted; its partial outputs were
  preserved in `experiments_out/step6_v1_partial_attempt1/`.
- Completed a canonical Step 6 run in `experiments_out/step6_v1/` without
  overwriting the preserved attempt.
- The interactive run session was interrupted before its final shell status
  was captured. The canonical summary and all 48 checksum-listed outputs were
  present afterward; artifact validation passed independently.
- Independently validated fold assignments/counts, confusion totals, pooled
  Accuracy/Macro-F1, noise condition/seed coverage and empirical SNR, diagnostic
  coverage, and all 48 output checksums.
- Created the current Step 1–5 SHA-256 snapshot and compared recorded Step 3–5
  input/output metadata hashes.
- Created the README, requirements file, validation script/report, final
  research report, report-figure generator, and seven report figures.

## Current status

| Work | Status |
|---|---|
| Steps 1–5 artifacts | Preserved; referenced current hashes match metadata |
| Step 6 experiments | Complete |
| Step 6 independent artifact validation | Passed, with stated limits |
| README and requirements | Complete |
| Research report (Markdown/PDF) | Complete |
| Report figures | Complete |

## Errors and limitations recorded

- `/usr/bin/python` does not have SciPy, scikit-learn, joblib, or matplotlib;
  the project run used the existing dependency-complete virtual environment.
- One first attempt was interrupted. Its outputs were retained. The canonical
  complete run was performed separately; no partial result was silently
  treated as complete.
- There is no historical full Step 1–5 hash manifest.
- The dataset has one recording per fault-class/load cell; windows are
  correlated and do not provide independent recording-level replication.
- Fixed-floor SNR is referenced to train healthy RMS and is not equal to mean
  per-window SNR.

## Files created for completion

- `requirements.txt`
- `experiments/step6_validate_results.py`
- `README.md` (repository root)
- `reports/final_research_report.md`
- `reports/final_research_report.pdf`
- `reports/step6_validation_report.md`
- `reports/step1_5_integrity_snapshot.json`
- `reports/progress_log.md`
- `reports/project_inventory.md`
- `reports/generate_step6_figures.py`
- `reports/render_research_report_pdf.py`
- `reports/figures/*.png`
- `experiments_out/step6_v1/` and preserved `experiments_out/step6_v1_partial_attempt1/`
# Autonomous completion log

## 2026-12-20 — repository audit

- **Status:** completed; read-only inspection plus creation of `reports/project_audit.md`.
- **Dataset:** existing CWRU subset; no new dataset acquisition.
- **Checks:** existing Step 1–4 verification scripts passed; Step 5 independent model/artifact validation passed; Step 6 saved-output validator passed.
- **Findings:** Logistic Regression is present; Decision Tree and Linear Regression are absent. Canonical Step 6 is complete and checksum-valid; `step6_v1_partial_attempt1` remains a preserved interrupted run. Existing scores are small-subset/load results and do not demonstrate unseen-specimen generalization.
- **Resource state:** about 14 GB disk available, about 10 GB RAM available, 16 CPUs. Full Paderborn download/extraction is not yet cleared against the preferred 15 GB free-space reserve.
- **Output:** `reports/project_audit.md`.
- **Next:** create a separate CWRU evaluation version with Logistic Regression and Decision Tree and independent metric verification. Inspect official Paderborn subset metadata before acquisition; no MFPT mirror will be used absent official access/terms.

## 2026-12-20 — versioned CWRU Logistic Regression and Decision Tree evaluation

- **Status:** completed.
- **Script:** `experiments/cwru_step7_train_lr_dt.py`; validation-only hyperparameter selection on Load 2, frozen Load 3 test evaluated after selection.
- **Dataset:** frozen CWRU Step 4 matrices (1774 train, 473 validation, 475 test; 29 features).
- **Outputs:** `experiments_out/cwru_step7_v1/` including tuning table, fitted pipelines, validation/test predictions, test confusion matrices, and readable Decision Tree plot/text.
- **Selection:** Logistic Regression `C=0.001` (validation Macro-F1 tie handled by deterministic grid order); Decision Tree Gini, depth 3, split minimum 2, leaf minimum 1, no class weighting.
- **Test results:** Logistic Regression accuracy/Macro-F1 = 1.000/1.000; Decision Tree = 0.989474/0.989402.
- **Independent validation:** `verification/verify_cwru_step7_lr_dt.py` passed label/recording alignment, unique indices, all requested metric recomputations, per-class metrics, and confusion-matrix totals. Report: `reports/accuracy_verification_report.md`.
- **Limit:** these are the original held-out Load 3 results, not evidence of specimen-level generalization. Existing CWRU Step 5 and Step 6 outputs remain unchanged.

## 2026-12-20 — dataset review, explainability, and documentation

- **Dataset review:** official CWRU/Paderborn/MFPT pages and the Paderborn 2016 dataset paper inspected. `reports/dataset_documentation.md` records scope, labels, signals, conditions, permissions, and selection.
- **Paderborn:** candidate real-damage task uses 17 official bearing archives (K001–K006, KI04/KI14/KI16/KI17/KI18/KI21, KA04/KA15/KA16/KA22/KA30), about 2.72 GB compressed by official directory sizes; extraction requirement is unknown. Acquisition deferred because current free space is ~14 GB and would fall below the requested 15 GB reserve before extraction. No downloaded file was created.
- **MFPT:** official legacy URL currently redirects to the society page; no unofficial source used. Excluded pending official access/terms/specimen metadata.
- **Explainability:** shallow tree plot plus native split importance and 20-repeat post-hoc permutation importance saved. Key tree features are `time_shape_factor`, `freq_band_ratio_2500_4000`, and `time_peak`; interpretation is explicitly limited to this fitted tree.
- **Documentation:** README, research report, comparison table, independent accuracy report, dataset documentation, interview preparation, resume description, `.gitignore`, and final acceptance checklist updated. Previous report Markdown/PDF copied into `reports/archive/` before report refresh.
- **PDF:** rendered `reports/final_research_report.pdf`; `pdfinfo` confirms 18 unencrypted pages, and extracted text includes Section 15, dataset caveats, and figures.
- **Final existing validations rerun:** Step 5 and Step 6 verifiers passed; Step 7 independent verifier passed.
- **Remaining:** specimen-independent Paderborn evaluation and cross-dataset experiments are not completed due storage constraints and unavailable MFPT official access. Git worktree status is inconclusive because the parent worktree inspection returned an inaccessible `.cache/dconf` warning.

## 2026-12-20 — HUST v3 acquisition, grouped evaluation, and transfer

- **Dataset:** acquired official Mendeley Data v3 archive (696,985,660 bytes), preserved raw ZIP, verified expected SHA-256 `e39f0cdb0d85fbf0e96aa3a3d88c9a9a7ffd1ea7a3e8b09ac3e9b3ef3d97beeb`, and extracted all 99 MATLAB files. Exact manifest/checks: `data/external/hust_bearing/manifest_v3.json`; `verification/validate_hust_v3_dataset.py` PASS.
- **Inspection:** actual steady signal lengths vary 121,082–562,001; all finite; MATLAB `fs` is shaft frequency. HUST-only segmentation: 4096-sample nonoverlapping windows; 23 features. Five bearing types used as outer groups to avoid any type/load/label record crossing.
- **Grouped model evaluation:** six models completed with inner group validation, fixed seed 20261220, and saved OOF labels/predictions, times, confusion matrices, fold assignment, hyperparameters. Primary outputs are in `experiments_out/hust_v3_grouped_v4/`; Gradient Boosting's isolated fold runs are in `experiments_out/hust_v3_grouped_v7/GradientBoosting/`.
- **Selected-family result:** LR had highest mean inner validation Macro-F1 (0.3981). Best observed pooled OOF score was Gradient Boosting, accuracy 0.4602, Macro-F1 0.4328; fold Macro-F1 0.3819 ± 0.1083. These are distinct selection/reporting facts; no final reliable winner is claimed from only five groups.
- **Independent validation:** `verification/verify_hust_v3_grouped.py` PASS for all six models, checking saved prediction identity/alignment, all fixed-class metrics and confusion totals, outer group/recording separation, selected candidate/validation score, and pooled predictions. Report: `reports/hust_v3_accuracy_verification.md`.
- **Cross-dataset transfer:** all six models in both CWRU→HUST and HUST→CWRU were evaluated with a shared 29-feature protocol and target-label-independent parameter selection. Best observed Macro-F1: 0.3038 CWRU→HUST; 0.3675 HUST→CWRU. `verification/verify_cross_dataset_v1.py` PASS; report/table: `reports/cross_dataset_validation.md` and `reports/cross_dataset_model_comparison.md`. No successful transfer claim.
- **Incomplete attempts preserved:** initial HUST evaluation runs `hust_v3_grouped_v1` through `v3`, and broad Gradient Boosting trial folders under `hust_v3_grouped_v4` through `v6` did not complete all folds. None are used as results. Isolated v7 Gradient Boosting folds completed and were independently combined/checked.
- **Paderborn/MFPT:** Paderborn remains unacquired because current free space is about 12 GB and archive+extraction would not preserve the available safety margin. MFPT official current download and physical specimen metadata remain unverified.
- **Docs:** dataset review, README, final report and regenerated PDF, HUST comparison, cross transfer report, interview answers, resume description, and acceptance status are updated. Final status is PARTIALLY COMPLETE.
- **Final audit:** reran Step 1–7 CWRU validation plus HUST dataset integrity, HUST grouped prediction verification, and cross-transfer verification. The first Step 1 pass exposed its original whole-repository `.mat` glob (it counted HUST records); the validator was scoped to the four original CWRU source folders only, then rerun and passed on exactly 16 CWRU files. HUST retains its independent validator.
- **PDF/Git readiness:** regenerated `reports/final_research_report.pdf` (23 pages) and verified it with `pdfinfo` and `pdftotext`; old PDF archived. HUST ZIP is ignored by Git and manifest explicitly unignored. Full Git status remains inconclusive because the repository parent traversal hits permission denied at `.cache/dconf`; no Git mutation or publishing occurred.
- **System settings:** no Ubuntu/Codex security, mount, permission, or power settings were changed. `MPLCONFIGDIR` was set only for individual plotting/render commands and did not persist.

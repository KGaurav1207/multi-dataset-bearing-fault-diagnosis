# Multi-Dataset Bearing Fault Diagnosis Using Machine Learning and Vibration Signal Analysis

This repository contains a research internship project on classifying healthy,
inner-race, ball, and outer-race bearing conditions from Drive-End vibration
signals. The work uses the Case Western Reserve University (CWRU) Bearing Data
Center recordings. The project evaluates load-separated classification,
synthetic additive Gaussian noise, feature groups, and load-related diagnostics.

**Research extension:** HUST Bearing v3 has now been acquired from its official
Mendeley Data record, checked against the official archive size and SHA-256,
and evaluated with all records of a bearing type grouped together. A separate
four-class CWRU↔HUST transfer experiment is also complete. Neither result is
combined with the original CWRU score. Paderborn has been evaluated, while MFPT remains unevaluated;
the final research status is **partially complete**. See
[`reports/dataset_documentation.md`](reports/dataset_documentation.md) and
[`reports/final_research_report.md`](reports/final_research_report.md#16-hust-bearing-v3-and-grouped-generalization-evaluation).

## Dataset used

The local subset has 16 recordings, one per fault class at each of four motor
loads. Fault recordings are at 12 kHz. The healthy recordings are at 48 kHz in
the supplied MATLAB files and are resampled to 12 kHz for this project.

| Class | Load 0 | Load 1 | Load 2 | Load 3 |
|---|---:|---:|---:|---:|
| Healthy | 97 | 98 | 99 | 100 |
| Inner race | 105 | 106 | 107 | 108 |
| Ball | 118 | 119 | 120 | 121 |
| Outer race, 6 o'clock | 130 | 131 | 132 | 133 |

The code resolves Drive-End keys using the recording ID (`X{id:03d}_DE_time`).
This matters for the healthy `99.mat` file, which has multiple similarly named
Drive-End variables. The raw data files remain in their original class folders.
Consult the [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/)
for dataset documentation and terms.
The official CWRU pages reviewed here do not state an explicit dataset
license; cite the Bearing Data Center and do not redistribute additional raw
files without checking current terms.

## Project flow

```text
MATLAB recordings
  ├─ healthy: polyphase resampling, 48 kHz → 12 kHz
  └─ faults: Drive-End signals read at 12 kHz
       ↓
recording-level load assignment and 1024-sample windows
       ↓
29 model features + diagnostic mean feature
       ↓
five sklearn baseline classifiers (Step 5)
       ↓
LOLO, noise robustness, and load/fault diagnostics (Step 6)
```

### Existing stages

| Stage | Main implementation/artifacts |
|---|---|
| 1. MATLAB inspection | `verification/step1_verify_mat_loading.py`; original notebook |
| 2. Healthy resampling | Original notebook; `verification/step2_verify_resampling.py`; `processed/12k/` |
| 3. Recording-level split and segmentation | `segmentation/step3_segment_signals.py`; `processed/segments/step3_w1024/` |
| 4. Feature extraction | `features/step4_extract_features.py`; `processed/features/step4_v1/` |
| 5. Baseline models | `modeling/step5_train_baselines.py`; `models/step5_v1/` |
| 6. Supplemental experiments | `experiments/step6_run_experiments.py`; `experiments_out/step6_v1/` |

Steps 1 and 2 are documented in the notebook and have verification scripts;
there is no separate production extraction/resampling module for those stages.
The current metadata references for Step 3, Step 4, and Step 5 were checked
against the actual file hashes and matched. A current 110-file SHA-256 snapshot
is at `reports/step1_5_integrity_snapshot.json`. This is a present-day snapshot,
not proof of historical integrity.

## Signal processing and features

- Healthy data: `scipy.signal.resample_poly(up=1, down=4)`.
- Fault data: loaded from matching Drive-End MATLAB variables.
- Sampling rate after resampling: 12,000 Hz.
- Window length: 1024 samples (about 85.33 ms).
- Step 5 split is recording-level: loads 0–1 train, load 2 validation, load 3
  test. Train stride is 512; validation and test stride are 1024. Incomplete
  tails are discarded.
- Step 4 computes 30 features: 11 time-domain, 12 frequency-domain, 6
  Hilbert-envelope features, and diagnostic `time_mean`. The 29 model features
  exclude `time_mean`.
- Logistic Regression and RBF SVM use `StandardScaler` inside sklearn
  pipelines. Fitted scaling is learned from training data only.

## Models and original Step 5 results

The five models are Logistic Regression, RBF SVM, Random Forest, Extra Trees,
and Gradient Boosting. The saved Step 5 results select Logistic Regression by
Load 2 validation Macro-F1, with `clf__C=0.1`. The selected model scored 1.000
Macro-F1 on the original Load 3 test set. Gradient Boosting scored 0.9519 test
Macro-F1; the other four models scored 1.000. These are results on four test
recordings, not evidence of performance on unseen machines.

## Step 6 experiments and results

Step 6 uses the fixed Step 5 best parameters for primary LOLO and preserves the
Step 5 pipelines for inference-only noise tests. Current results are under
`experiments_out/step6_v1/`.

- **LOLO:** four folds, one held-out load per fold; train on the other 12
  recordings. Window counts are (train/test): load 0 2839/415, load 1
  2721/474, load 2 2723/473, load 3 2718/475.
- **Noise:** proportional per-window SNR and fixed noise floor relative to
  train healthy AC RMS. Each noisy condition uses seeds 42–46; clean is one
  deterministic reference evaluation. No model is retrained on noisy data.
- **Diagnostics:** four feature-group LOLO ablations, the specified 21-feature
  shape-only LOLO, feature fault-versus-load variance ratios, and the existing
  cross-class load-prediction probe.

In the saved LOLO results, SVM-RBF, Random Forest, and Extra Trees each have
pooled OOF Macro-F1 1.000; Logistic Regression has 0.9989; Gradient Boosting
has 0.9651. The weakest average held-out load is load 3, driven mainly by
Gradient Boosting (fold Macro-F1 0.8630). This small, balanced recording grid
does not support claims about unseen bearing instances or machines.

The proportional-noise test shows a marked decline at low SNR. At target 0 dB,
mean test Macro-F1 across models is 0.6106; at -5 dB it is 0.3897. For the
fixed-floor mode, the target is defined relative to train healthy RMS. Its mean
window SNR is substantially higher: at a -5 dB healthy-reference SNR, mean
window SNR is about +4.94 dB. Therefore the two modes' scores must not be read
as a matched per-window SNR comparison. Synthetic AWGN does not represent all
industrial noise.

The 21-feature shape-only subset retains near-perfect LOLO performance for
four models and 0.9651 for Gradient Boosting. The cross-class load probe's
mean accuracy is close to its 0.25 chance reference (about 0.223 for Logistic
Regression and 0.251 for Random Forest); this is an exploratory result, not
proof that load information is absent.

See `reports/final_research_report.md` for full tables, discussion, limitations,
and references; the rendered PDF is `reports/final_research_report_v6.pdf`.
`reports/step6_validation_report.md` records independent artifact checks, and
`reports/project_inventory.md` lists generated files. Figures are in
`reports/figures/` and original confusion matrices are in
`experiments_out/step6_v1/lolo/confusion_matrices/`.

## Environment and reproduction

The verified environment used Python 3.12.3 with the versions pinned in
`requirements.txt`.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python experiments/step6_validate_results.py
```

To run Step 6 in a fresh project copy after Step 1–5 inputs are in place and
`experiments_out/step6_v1/` does not exist:

```bash
python experiments/step6_run_experiments.py
```

The runner refuses to use an existing Step 6 output directory. In this working
copy the results already exist, so rerunning the command intentionally stops.
The runner does not resume a partial directory; preserve partial outputs and
choose a reviewed recovery procedure rather than bypassing the guard.

Reproduce the new CWRU Logistic Regression and Decision Tree evaluation in a
fresh copy where `experiments_out/cwru_step7_v1/` does not exist:

```bash
python experiments/cwru_step7_train_lr_dt.py
python verification/verify_cwru_step7_lr_dt.py
python experiments/cwru_step7_tree_explainability.py
python reports/build_cwru_model_comparison.py
```

The training script refuses to overwrite an existing output directory. It
selects parameters on Load 2 validation and opens Load 3 test arrays only after
selection. The explainer is post-hoc and does not alter or select the model.

Regenerate the seven report plots from saved CSVs with:

```bash
MPLCONFIGDIR=/tmp/mplconfig-step6 python reports/generate_step6_figures.py
```

The plotting script also refuses to overwrite an existing report figure.
To render the Markdown report and figures into PDF on a fresh output path, run
`python reports/render_research_report_pdf.py` after generating the figures.

## Limitations

- The CWRU baseline has 16 recordings, one per class/load cell, from a small
  single-rig subset and limited fault sizes. HUST adds 99 recordings but only
  five outer bearing-type groups and has ambiguous exact specimen metadata.
- Windows within one recording are correlated observations, not independent
  bearing or recording replicates.
- Load-holdout tests generalization to these recorded load conditions, not
  unseen machines, bearings, sensors, or industrial settings.
- Synthetic white Gaussian noise does not model colored, impulsive, or
  structure-borne industrial noise.
- The load-probe sample size is four held-out recordings per fold; its scores
  are descriptive and have limited statistical power.
- The current runner stores aggregate and confusion-matrix outputs, not every
  per-window Step 6 prediction. Some metric calculations therefore cannot be
  reconstructed fully from saved artifacts alone.

## Versioned Logistic Regression and Decision Tree evaluation

`experiments_out/cwru_step7_v1/` contains a separate evaluation of Logistic
Regression and Decision Tree using the unchanged Step 5 split and 29 features.
Hyperparameters were selected by Load 2 validation Macro-F1. The test arrays
were loaded only after selection. On Load 3, Logistic Regression (`C=0.001`)
achieved 1.000 accuracy and Macro-F1. The selected Gini Decision Tree (depth 3,
7 nodes, 4 leaves) achieved 0.9895 accuracy and 0.9894 Macro-F1. Its saved test
predictions and metrics were independently checked by
`verification/verify_cwru_step7_lr_dt.py`; the report is
`reports/accuracy_verification_report.md`.

These scores describe the original Load 3 window test only. They are not
specimen-independent generalization results. The full original-split model
table is `reports/model_comparison.md`. Decision Tree visualization and
post-hoc importance are in `experiments_out/cwru_step7_v1/`. Permutation
importance uses the locked test set only after model selection and was not
used to select the model.

## Dataset selection status

The selected Paderborn 17-archive subset (six healthy, six real inner-race, five
real outer-race bearings) is stored under `/media/shared/iitg_project_data/Paderborn/`.
All archives and 1,360 MAT containers passed integrity/metadata checks, and a
first vibration-only physical-bearing LOGO baseline is in
`experiments_out/paderborn_grouped_v1/` (untuned Gradient Boosting pooled
window Macro-F1 0.5950). The subsequent nested grouped evaluation achieved pooled window Macro-F1 0.6403 with Gradient Boosting. A frequency-only feature ablation achieved 0.6815 under the baseline protocol. Full extraction remains unperformed: `/media/shared`
was read-only in Codex and project free space was insufficient for extraction
with a safe reserve. Some signal durations vary substantially and need review.
MFPT's former official download URL currently redirects
to the society information page; no official current data download, license
details, or specimen metadata could be verified. Evidence and selection
rationale are in `reports/dataset_documentation.md`. Paderborn has a first physical-bearing grouped baseline, while the evaluation is limited to 17 bearings and correlated window metrics. MFPT was not evaluated.

Existing CWRU LOLO scores are supplemental fixed-parameter results. The
parameters were selected on Load 2 in the original validation step, so the
Load 2 LOLO fold is not independent of that earlier selection. These results
are not nested, unbiased model-selection estimates.

## HUST Bearing v3 grouped evaluation

The official HUST Bearing v3 archive is preserved at
`data/external/hust_bearing/raw/hust_bearing_v3.zip` (696,985,660 bytes;
official SHA-256 is recorded in `data/external/hust_bearing/manifest_v3.json`).
The dataset is available under CC BY 4.0 from the [official Mendeley record](https://data.mendeley.com/datasets/cbv7jyx4p9/3).
The manifest records labels, bearing type, load, shaft frequency, actual
signal length, and per-file SHA-256. The underlying records have variable
lengths from 121,082 to 562,001 samples; no minimum-window data were removed.

HUST uses its own 23-feature pipeline: 4096-sample non-overlapping windows
from its 51.2 kHz steady-state vibration channel. The official paper describes
seven labels (healthy, inner, outer, ball, and three combined faults), bearing
types 6204–6208, and loads 0/200/400 W. All data of each bearing type are held
together in five outer leave-one-type-out folds; inner grouped validation is
used for tuning. This conservative split prevents any bearing-type records,
including repeated load measurements, from crossing train/validation/test.

| Model | Mean inner validation Macro-F1 | Pooled outer-fold accuracy | Pooled outer-fold Macro-F1 | Outer-fold Macro-F1 mean ± SD | Recording-majority accuracy / Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.3981 | 0.3996 | 0.3961 | 0.3301 ± 0.0907 | 0.4141 / 0.4089 |
| Decision Tree | 0.3807 | 0.3706 | 0.3260 | 0.2758 ± 0.0419 | 0.3636 / 0.3147 |
| Random Forest | 0.3421 | 0.4352 | 0.4138 | 0.3585 ± 0.0548 | 0.4343 / 0.4074 |
| SVM-RBF | 0.3539 | 0.4282 | 0.4224 | 0.3371 ± 0.0701 | 0.4343 / 0.4150 |
| Extra Trees | 0.3567 | 0.4344 | 0.3940 | 0.3684 ± 0.1024 | 0.4646 / 0.4046 |
| Gradient Boosting | 0.3815 | 0.4602 | 0.4328 | 0.3819 ± 0.1083 | 0.4545 / 0.4265 |

The validation-selected family is Logistic Regression among the listed
versions. This comparison is mixed-version: five models use v4 and Gradient
Boosting uses v7, whose candidate grid differs from v4. The archived v4 GB
summary is 0.4580 Macro-F1 but is not independently verified by the current
verifier. Do not rank these rows as a single like-for-like experiment. With
five bearing-type groups and fold SDs of 0.04–0.11, a reliable winner cannot
be established. Full per-class metrics, confusion
matrices, timing, and fold-selected parameters are in
[`reports/hust_model_comparison.md`](reports/hust_model_comparison.md). Saved
predictions and independent checks are in
[`reports/hust_v3_accuracy_verification.md`](reports/hust_v3_accuracy_verification.md).

## Cross-dataset transfer

The four broad shared labels (healthy/inner/ball/outer) were tested in both
directions with the exact CWRU 29-feature extractor. HUST was resampled from
51.2 to 12 kHz. CWRU→HUST uses CWRU validation only; HUST→CWRU uses grouped
HUST validation only. HUST combined-fault labels were excluded because CWRU
has no corresponding classes. Best observed Macro-F1 was 0.3038 for
CWRU→HUST and 0.3675 for HUST→CWRU Load 3, both Logistic Regression. The low
scores show limited transfer under a broad mapping, not successful
cross-dataset generalization. Full results and independent validation are in
[`reports/cross_dataset_model_comparison.md`](reports/cross_dataset_model_comparison.md)
and [`reports/cross_dataset_validation.md`](reports/cross_dataset_validation.md).

### Dataset selection and remaining limits

Among data acquired, HUST is the most useful extension for grouped
generalization. Its paper’s specimen count is not fully consistent with its
99-file structure; the conservative bearing-type holdout is documented, and
only five outer groups are available. Paderborn is an evaluated extension
dataset for physical specimen evaluation, but its 17-archive representative
subset alone is about 2.72 GB compressed with extraction size unknown. After
HUST acquisition, about 12 GB remained free, so Paderborn was subsequently evaluated using a selected 17-bearing subset. Earlier, it could not be
downloaded safely while preserving disk headroom. MFPT’s official page did not
provide a verifiable current data download and specimen metadata. No data were
deleted to make space.

The project remains **partially complete**: CWRU results are preserved and
verified; HUST grouped results and CWRU↔HUST transfer are complete and
independently checked; Paderborn grouped evaluations are complete; MFPT is not evaluated; no stable final
unseen-bearing winner is supported. Dataset details are in
[`reports/dataset_documentation.md`](reports/dataset_documentation.md).

## Reproducing the HUST extension

Download HUST Bearing v3 only from the [official Mendeley record](https://data.mendeley.com/datasets/cbv7jyx4p9/3)
under CC BY 4.0, preserve the original ZIP at
`data/external/hust_bearing/raw/hust_bearing_v3.zip`, and extract it under
`data/external/hust_bearing/extracted/`. The dataset validator checks the
archive's expected size and SHA-256, all MATLAB files, and signal metadata:

```bash
python verification/validate_hust_v3_dataset.py
```

In a fresh output tree, run each model family separately. Each command refuses
to overwrite an existing versioned output directory:

```bash
python experiments/hust_v3_grouped_evaluation.py --model LogisticRegression
python experiments/hust_v3_grouped_evaluation.py --model DecisionTree
python experiments/hust_v3_grouped_evaluation.py --model RandomForest
python experiments/hust_v3_grouped_evaluation.py --model SVM_RBF
python experiments/hust_v3_grouped_evaluation.py --model ExtraTrees
```

Gradient Boosting's completed run was split by outer group so it can be
resumed/checkpointed without repeating completed groups:

```bash
python experiments/hust_v3_grouped_evaluation.py --model GradientBoosting --outer 6204
python experiments/hust_v3_grouped_evaluation.py --model GradientBoosting --outer 6205
python experiments/hust_v3_grouped_evaluation.py --model GradientBoosting --outer 6206
python experiments/hust_v3_grouped_evaluation.py --model GradientBoosting --outer 6207
python experiments/hust_v3_grouped_evaluation.py --model GradientBoosting --outer 6208
python verification/verify_hust_v3_grouped.py
```

The shared-feature CWRU↔HUST transfer runs use the six-model command-line
script `experiments/cwru_hust_cross_dataset_v1.py`. For each model, run it
once with `--direction CWRU_to_HUST` and once with `--direction HUST_to_CWRU`,
then run `python verification/verify_cross_dataset_v1.py`. The target dataset
labels are not used for hyperparameter selection. Full commands/configs are
recorded in `experiments_out/cwru_hust_cross_dataset_v1/`.

External data files and generated experiment outputs are excluded from Git
unless explicitly retained as lightweight manifests and reports. Do not add
raw data to a public repository without checking the current dataset terms.

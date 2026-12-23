# Multi-Dataset Bearing Fault Diagnosis Using Machine Learning and Vibration Signal Analysis

> **Completion addenda (2026-12-20):** The original sections describe the frozen CWRU Step 1–6 baseline. Section 15 adds CWRU Logistic Regression/Decision Tree verification; Section 16 records HUST v3 acquisition, grouped model evaluation, and exploratory CWRU↔HUST transfer. Paderborn evaluation is now complete (baseline + nested grouped on 17-bearing subset); MFPT remains not evaluated. No successful cross-dataset generalization or stable unseen-bearing winner is claimed.

## Abstract

This project evaluates four-class bearing condition classification using 16
Drive-End vibration recordings from the Case Western Reserve University
(CWRU) Bearing Data Center. The classes are healthy, inner-race fault, ball
fault, and outer-race fault at 6 o'clock. Existing Steps 1–5 inspect and
resample signals, split at recording/load level, extract 29 model features,
and train five classical classifiers. Step 6 adds four-fold leave-one-load-out
(LOLO) evaluation, two synthetic additive white Gaussian noise (AWGN) tests,
feature ablations, feature/load variance diagnostics, and a cross-class load
prediction probe.

The selected Step 5 Logistic Regression (`C=0.1`) achieved 1.000 Macro-F1 on
the original Load 3 test set. In LOLO, pooled out-of-fold Macro-F1 was 1.000
for SVM-RBF, Random Forest, and Extra Trees, 0.9989 for Logistic Regression,
and 0.9651 for Gradient Boosting. Performance remained high across the four
loads in this small dataset, but this does not establish generalization to new
bearing instances, machines, or industrial environments. Under proportional
AWGN, mean test Macro-F1 averaged over models fell to 0.6106 at 0 dB and 0.3897
at -5 dB. Fixed-floor SNR uses a different reference: at -5 dB relative to
train healthy RMS, the mean per-window SNR was approximately +4.94 dB, so the
two noise modes are not a matched-SNR comparison.

Three extension studies broaden this result. HUST Bearing v3 adds a
seven-label, bearing-type-grouped evaluation across five bearing types (best
pooled outer-fold Macro-F1 0.4328, Gradient Boosting) and exploratory
CWRU↔HUST transfer (best Macro-F1 0.3038 CWRU→HUST and 0.3675 HUST→CWRU).
Paderborn adds a 17-physical-bearing, vibration-only holdout study: an untuned
leave-one-bearing-out baseline (Gradient Boosting pooled window Macro-F1
0.5950), a limited-candidate nested grouped evaluation (0.6403), feature-
family and channel ablations, recording-level noise robustness, and a
bearing-level bootstrap (Gradient Boosting mean 0.5957, interval 0.4169–0.7728).
The Paderborn results are exploratory: only 17 bearings are available and pooled
window metrics aggregate correlated windows. MFPT was not evaluated. No
successful cross-dataset generalization or stable unseen-bearing winner is
claimed.

## 1. Introduction

Rolling-bearing faults can alter vibration amplitude, impulsiveness, spectral
content, and envelope behavior. This project studies whether a compact set of
time-, frequency-, and Hilbert-envelope features can distinguish bearing
condition across four motor loads. The analysis emphasizes recording-level
separation and cross-load evaluation because adjacent windows from one signal
are correlated.

The CWRU Bearing Data Center documents MATLAB recordings with drive-end (DE),
fan-end (FE), base vibration, and RPM fields; the selected local recordings
use the DE channel. The official data description lists 12 kHz and 48 kHz
Drive-End acquisitions. [CWRU data-file documentation](https://engineering.case.edu/bearingdatacenter/download-data-file)

## 2. Research objectives

1. Classify healthy, inner-race, ball, and outer-race conditions.
2. Estimate model behavior when an entire recorded load is held out.
3. Measure sensitivity to two reproducible AWGN definitions.
4. Compare full, feature-group, and 21-feature shape-only representations.
5. Examine class variance relative to within-class load drift and probe load
   predictability across held-out fault classes.
6. State what the small recording set can and cannot support.

## 3. Dataset

There are 16 recordings, one recording for each fault-class/load pair. Loads
are 0, 1, 2, and 3 horsepower. The four healthy source files are sampled at
48 kHz and converted to 12 kHz; the fault files are used at 12 kHz. The project
uses the Drive-End channel selected by exact recording identity.

| Class | Load 0 | Load 1 | Load 2 | Load 3 |
|---|---:|---:|---:|---:|
| Healthy | 97 | 98 | 99 | 100 |
| Inner race | 105 | 106 | 107 | 108 |
| Ball | 118 | 119 | 120 | 121 |
| Outer race, 6 o'clock | 130 | 131 | 132 | 133 |

The Step 1 verifier handles ambiguous keys in `99.mat` by matching the
expected key `X099_DE_time`; it does not select the first DE-looking key.
Signal metadata and source hashes are stored in the Step 3 recording summary.

## 4. Signal processing and segmentation

Healthy signals were resampled using polyphase resampling (`up=1`, `down=4`).
The signals were segmented into unpadded 1024-sample windows (about 85.33 ms),
discarding incomplete tails. The original Step 5 split is made before
segmentation and uses disjoint recordings:

| Partition | Loads | Recordings | Stride | Windows |
|---|---|---|---:|---:|
| Train | 0, 1 | 8 | 512 | 1774 |
| Validation | 2 | 4 | 1024 | 473 |
| Test | 3 | 4 | 1024 | 475 |

The Step 6 LOLO experiment independently segments training recordings at
stride 512 and held-out recordings at stride 1024. Verified fold sizes:

| Held-out load | Held-out IDs | Train IDs | Train windows | Test windows |
|---:|---|---:|---:|---:|
| 0 | 97, 105, 118, 130 | 12 recordings from loads 1–3 | 2839 | 415 |
| 1 | 98, 106, 119, 131 | 12 recordings from loads 0, 2, 3 | 2721 | 474 |
| 2 | 99, 107, 120, 132 | 12 recordings from loads 0, 1, 3 | 2723 | 473 |
| 3 | 100, 108, 121, 133 | 12 recordings from loads 0–2 | 2718 | 475 |

The load 0 test fold is smaller because healthy recording 97 is approximately
5.08 seconds, yielding 59 non-overlapping windows. Across all 16 recordings,
the clean non-overlapping diagnostic matrix contains 1837 windows.

## 5. Feature extraction

Step 4 computes 30 features per window: 11 time-domain, 12 frequency-domain,
6 Hilbert-envelope, and diagnostic `time_mean`. The model matrix contains 29
features; `time_mean` is excluded to avoid DC-offset leakage. No PCA,
normalization, feature selection, or oversampling is applied in Step 4.

The 21-feature shape-only subset is generated by excluding these eight
amplitude-related features from the 29 model inputs:

`time_rms`, `time_std`, `time_var`, `time_peak`, `time_peak_to_peak`,
`freq_peak_magnitude`, `freq_spectral_energy`, and `env_rms`.

## 6. Machine-learning methodology

The evaluated models are Logistic Regression, RBF SVM, Random Forest, Extra
Trees, and Gradient Boosting. StandardScaler is inside the Logistic Regression
and SVM pipelines and is fitted on the relevant training fold only. Tree
models use class balancing; Gradient Boosting receives balanced sample weights.
Metrics include accuracy, balanced accuracy, macro precision/recall/F1, and
macro one-vs-rest ROC AUC.

Step 5 selects the model by Load 2 validation Macro-F1. The saved selection is
Logistic Regression with `clf__C=0.1`. Step 6 primary LOLO uses each model's
fixed winning Step 5 parameters; it does not tune on held-out folds.

| Model | Step 5 selected parameters |
|---|---|
| Logistic Regression | `C=0.1` |
| RBF SVM | `C=0.5`, `gamma=scale` |
| Random Forest | 200 trees, unlimited depth, leaf size 1 |
| Extra Trees | 200 trees, unlimited depth, leaf size 1 |
| Gradient Boosting | 100 estimators, learning rate 0.05, depth 2 |

## 7. Step 5 baseline results

All five models scored 1.000 validation Macro-F1 on Load 2. Four scored 1.000
Macro-F1 on the original Load 3 test; Gradient Boosting scored 0.9519.
Logistic Regression was selected because it achieved the validation maximum
and is the selected model recorded in `results_summary.json`.

| Model | Load 3 test accuracy | Load 3 test Macro-F1 |
|---|---:|---:|
| Logistic Regression | 1.0000 | 1.0000 |
| RBF SVM | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 |
| Extra Trees | 1.0000 | 1.0000 |
| Gradient Boosting | 0.9516 | 0.9519 |

## 8. Step 6A: Leave-One-Load-Out evaluation

Primary LOLO results use the fixed Step 5 parameters. Every held-out fold
contains all four fault classes, and no recording is shared between training
and test. Pooled OOF values aggregate the 1837 held-out windows from the four
loads.

| Model | Fold Macro-F1 mean ± SD | Pooled OOF accuracy | Pooled OOF Macro-F1 | Correct recording majority votes |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9989 ± 0.0018 | 0.9989 | 0.9989 | 16/16 |
| RBF SVM | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 16/16 |
| Random Forest | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 16/16 |
| Extra Trees | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 16/16 |
| Gradient Boosting | 0.9658 ± 0.0593 | 0.9668 | 0.9651 | 15/16 |

Fold Macro-F1 by held-out load:

| Model | Load 0 | Load 1 | Load 2 | Load 3 |
|---|---:|---:|---:|---:|
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 0.9958 |
| RBF SVM | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Extra Trees | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Gradient Boosting | 1.0000 | 1.0000 | 1.0000 | 0.8630 |

The average across models is lowest for held-out load 3 (Macro-F1 0.9718),
mainly because of Gradient Boosting. Pooled class F1 averaged across models is
0.9843 for healthy, 0.9875 for inner-race, 0.9994 for ball, and 1.0000 for
outer-race. The healthy class has the lowest mean class F1, due chiefly to
Gradient Boosting's healthy-class recall of 0.8547 (healthy-class F1 0.9217).

![LOLO Macro-F1 by held-out load](figures/lolo_macro_f1_by_load.png)

Confusion matrices, per-fold and pooled, are stored in
`experiments_out/step6_v1/lolo/confusion_matrices/`. Detailed fold, class, and
recording tables are stored alongside them in `lolo/`.

## 9. Step 6B: Noise robustness

Step 5 pipelines were loaded and used for prediction only. Noise was added to
validation and test windows; no noisy data was used to fit or tune a model.
For each noisy SNR, five fixed seeds (42–46) are represented. Clean is a single
deterministic reference row per model/split/mode.

### 9.1 Per-window proportional SNR

Noise variance is scaled separately for each window using its AC power. The
measured empirical SNR agrees with the target within 0.021 dB in this run.
Test Macro-F1 mean across models:

| Model | Clean | 20 dB | 15 dB | 10 dB | 5 dB | 0 dB | -5 dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 1.000 | 0.998 | 0.996 | 0.996 | 0.944 | 0.613 | 0.561 |
| RBF SVM | 1.000 | 1.000 | 1.000 | 1.000 | 0.994 | 0.435 | 0.100 |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.835 | 0.628 |
| Extra Trees | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.826 | 0.445 |
| Gradient Boosting | 0.952 | 0.964 | 0.982 | 0.985 | 0.870 | 0.344 | 0.214 |

### 9.2 Fixed healthy-RMS noise floor

Noise standard deviation is scaled relative to the mean AC RMS of Step 3 train
healthy windows (`0.0636935`). `empirical_ref_snr_db` verifies the configured
healthy-reference target. `empirical_mean_window_snr_db` measures signal/noise
power within evaluation windows. The latter is about 9.94 dB higher than the
reference target in this data. Therefore a “-5 dB” fixed-floor result is not
equivalent to -5 dB per-window proportional noise.

| Model | Clean | 20 dB ref | 15 dB ref | 10 dB ref | 5 dB ref | 0 dB ref | -5 dB ref |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 1.000 | 1.000 | 0.999 | 0.997 | 0.994 | 0.941 | 0.704 |
| RBF SVM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 0.957 |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 |
| Extra Trees | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 |
| Gradient Boosting | 0.952 | 0.966 | 0.986 | 0.992 | 0.989 | 0.965 | 0.699 |

![Noise Macro-F1](figures/noise_macro_f1_test.png)

The proportional experiment shows the strongest degradation as noise becomes
comparable to or larger than each window's vibration power. AWGN is synthetic
and cannot establish robustness to colored, impulsive, or structural noise.

## 10. Step 6C: Diagnostics

### 10.1 Feature group ablation

Mean Macro-F1 across the four load folds:

| Model | Time only (11) | Frequency only (12) | Envelope only (6) | All 29 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9905 | 0.9979 | 0.9958 | 0.9989 |
| RBF SVM | 1.0000 | 0.9984 | 0.9995 | 1.0000 |
| Random Forest | 1.0000 | 0.9979 | 0.9989 | 1.0000 |
| Extra Trees | 1.0000 | 0.9984 | 1.0000 | 1.0000 |
| Gradient Boosting | 1.0000 | 0.9658 | 1.0000 | 0.9658 |

No single group uniformly wins: the feature-group rankings vary by estimator.
All figures remain conditioned on this small dataset and should not be read as
evidence that a group is universally sufficient.

### 10.2 Shape-only representation

The exact 21-feature subset preserves near-perfect LOLO performance:

| Model | Full 29 pooled OOF Macro-F1 | Shape-only 21 pooled OOF Macro-F1 |
|---|---:|---:|
| Logistic Regression | 0.9989 | 0.9989 |
| RBF SVM | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 0.9984 |
| Extra Trees | 1.0000 | 1.0000 |
| Gradient Boosting | 0.9651 | 0.9651 |

This suggests that the removed raw-amplitude features were not required for
high LOLO classification in these recordings. It does not prove that the
remaining features are physically amplitude-invariant in every sensor or
operating condition.

### 10.3 Feature fault-versus-load variance diagnostic

The diagnostic compares between-class variance to within-class differences in
load-conditioned feature means. Twenty-eight features have a ratio above one;
`time_skewness` is below one (0.77). Highest ratios include `time_shape_factor`
(434.2), `freq_band_ratio_2500_4000` (382.0), and `time_kurtosis` (332.9).
Lower ratios include `time_skewness` (0.77), `freq_entropy` (1.51),
`freq_dominant` (2.00), and `env_spec_dominant_freq` (2.54). These are
descriptive variance ratios, not inferential tests; they aggregate correlated
windows and do not capture every possible load interaction.

### 10.4 Cross-class load prediction

This unchanged probe trains load classifiers on three fault classes and tests
on the fourth. All four loads are present in both training and test labels,
because the data has a complete class-by-load grid. Mean load accuracy across
held-out fault classes is 0.223 for Logistic Regression and 0.251 for Random
Forest with all 29 features; shape-only values are 0.215 and 0.236. Chance
accuracy is 0.25. Macro-F1 is low (approximately 0.09–0.15). This probe did not
show strong cross-class load prediction, but its test unit is only four
recordings per held-out class and it cannot establish that load has no effect.

## 11. Results and discussion

### Does classification generalize across the four recorded loads?

For these 16 recordings, yes in the narrow load-holdout sense: SVM-RBF, Random
Forest, and Extra Trees classified every saved LOLO window correctly; Logistic
Regression was nearly perfect. Gradient Boosting was weaker on held-out load 3.
Because each class/load cell contains only one recording, these results are
not independent replication across bearings or machines.

### Which load and class were hardest?

Load 3 had the lowest average fold performance across models (0.9718 Macro-F1)
because Gradient Boosting dropped to 0.8630 there. Across pooled predictions,
healthy had the lowest class-average F1 across the five models (0.9843), while
outer race was highest (1.0000). Most individual models were still near or at
perfect class scores.

### How does noise affect performance?

Proportional noise at 20–10 dB leaves mean scores near clean performance; at
5 dB degradation begins; at 0 and -5 dB several models drop sharply. The
fixed-floor experiment uses a healthy-reference calibration and therefore
produces higher per-window SNR on average. Its better scores at the same named
reference level are expected from the differing SNR definition and should not
be interpreted as a fair head-to-head comparison at equal per-window SNR.

### Are Step 5 results optimistic?

The Step 5 test set is a held-out load. Step 6 also holds out each load in
turn, but it inherits parameters selected on Load 2 validation in Step 5.
Therefore the Load 2 LOLO fold is not independent of earlier hyperparameter
selection, and the pooled LOLO numbers should be treated as descriptive
supplemental results rather than nested, unbiased model-selection estimates.
All folds still draw from the same CWRU test setup, each class/load cell has
one recording, and windows from a recording are correlated. Generalization to
other bearings, test rigs, or plants remains untested.

### Do the diagnostics show load confounding?

Most measured feature variance ratios favor between-class differences over
within-class load-mean drift, and the exploratory load probe is near chance.
This is evidence against strong load prediction under these particular
diagnostics, not proof of no load information or no confounding. The design
has limited independent recordings and the feature ratio uses a simple
decomposition.

## 12. Validation and reproducibility

Independent validation checked:

- Four expected held-out ID sets, exact fold train/test window counts, and
  train-load assignments.
- Twenty model-fold rows, 80 per-recording rows, 100 per-class rows, and
  confusion-matrix totals for each fold.
- Pooled OOF accuracy and Macro-F1 recomputed from pooled confusion matrices.
- Both noise modes: 310 raw rows per mode, all seven levels, validation/test,
  five seeds per noisy condition, and finite classification metrics.
- Proportional target SNR error no greater than 0.0204 dB; fixed healthy-
  reference SNR error no greater than 0.0231 dB.
- The 80-row feature-group ablation, 21-feature LOLO outputs, 29-feature
  variance table, and 16 load-probe rows.
- All 48 output file SHA-256 prefixes against `experiment_summary.json`.
- Step 3, Step 4, and Step 5 metadata manifests: 11, 17, and 50 output
  hashes respectively; Step 4 and Step 5 input manifests: 9 each. All matched.

Run validation with:

```bash
python experiments/step6_validate_results.py
```

The run used Python 3.12.3, NumPy 2.4.3, pandas 3.0.1, SciPy 1.17.1,
scikit-learn 1.8.0, Matplotlib 3.10.8, and joblib 1.5.3. Noise seeds are
42–46; model random state is 42. The Step 6 runner records SHA-256 prefixes of
all outputs in `experiment_summary.json`.

## 13. Limitations

1. Only 16 recordings and one recording per fault/load cell are available.
2. The dataset subset has one fault size and one test rig; it does not represent
   unseen bearing units or industrial installations.
3. Windows are correlated within recordings. Window-level scores and standard
   deviations across noise seeds are not recording-level confidence intervals.
4. AWGN does not model all industrial interference.
5. The fixed-floor SNR is referenced to train healthy RMS, not each test
   window's signal power.
6. The cross-class load probe has a small effective test set and is exploratory.
7. Step 6 saves aggregate metrics and confusion matrices, but not every
   per-window prediction. Full independent recomputation of all AUC values is
   therefore unavailable from the saved Step 6 files.
8. Step 1–2 transformation code is in the notebook rather than isolated
   production modules. Their artifacts and current metadata were checked, but
   this project completion did not rerun those stages.

## 14. Conclusion and future work

The tested classical models distinguish the four fault classes extremely well
across the four CWRU loads in this 16-recording subset. The low-SNR proportional
noise results show that high clean accuracy does not imply tolerance to strong
noise. The shape-only results suggest the full raw-amplitude subset is not
necessary for these LOLO scores, while the feature/load diagnostics and
cross-class probe do not reveal strong load prediction under their limited
designs.

The next scientifically useful work is evaluation on additional physical
bearings and independent test rigs, with repeated recordings per fault/load
cell; noise tests using measured industrial noise; and recording-level
uncertainty estimates. A larger dataset is needed before making operational
reliability claims.

## References

1. Case Western Reserve University, Bearing Data Center. “Download a Data
   File.” Official dataset documentation, including sampling rates, MATLAB
   fields, and DE/FE channel labels. Available at:
   <https://engineering.case.edu/bearingdatacenter/download-data-file>.
2. Case Western Reserve University, Bearing Data Center. “Welcome / Overview.”
   Available at: <https://engineering.case.edu/bearingdatacenter/welcome>.

## Artifact map

- Main report figures: `reports/figures/`.
- Step 6 tables, plots, and summary: `experiments_out/step6_v1/`.
- Preserved interrupted first attempt: `experiments_out/step6_v1_partial_attempt1/`.
- Validation code/report: `experiments/step6_validate_results.py` and
  `reports/step6_validation_report.md`.
- Current Step 1–5 integrity snapshot:
  `reports/step1_5_integrity_snapshot.json`.

## 15. New CWRU Logistic Regression and Decision Tree evaluation; dataset review

The Step 5 baseline was preserved. A separate versioned experiment was run
using the same 29 Step 4 features and the same recording-level split: 1774
training windows from loads 0–1, 473 validation windows from load 2, and 475
test windows from load 3. Logistic Regression and Decision Tree hyperparameters
were selected by validation Macro-F1. The test arrays were loaded only after
both validation searches completed. The Logistic Regression pipeline includes
training-fitted StandardScaler; Decision Tree uses a fixed seed and a search
over criterion, depth, split/leaf minima, and class weighting.

| Model | Selected parameters | Test accuracy | Macro-F1 | Weighted-F1 | Balanced accuracy | Fit seconds | Inference ms/window |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | C=0.001 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0094 | 0.0010 |
| Decision Tree | Gini, depth=3, split=2, leaf=1, no class weights | 0.9895 | 0.9894 | 0.9895 | 0.9894 | 0.0121 | 0.0004 |

The selected Decision Tree has 7 nodes and 4 leaves. Its training accuracy and
Macro-F1 are both 1.000, compared with test values 0.9895 and 0.9894; this is
a small train/test gap in this split, not evidence that the tree cannot
overfit in other specimens or conditions. Logistic Regression achieved 1.000
on this test; this does not make it the most reliable model for unseen
bearings. Existing five-model comparison and Step 6 load-holdout results use
separate records and are not merged with this table as though they were the
same evaluation protocol.

`verification/verify_cwru_step7_lr_dt.py` independently reloads saved labels
and predictions and recomputes accuracy, Macro-F1, weighted-F1, balanced
accuracy, per-class precision/recall/F1, and confusion matrices. It verifies
475 unique row indices, alignment with the frozen test labels and recording
IDs, class coverage, confusion-matrix totals, and validation-only selection
metadata. The verifier passed. Full results are in
`reports/accuracy_verification_report.md`; predictions and tuning trials are
in `experiments_out/cwru_step7_v1/`.

The Decision Tree visualization is
`experiments_out/cwru_step7_v1/decision_tree_depth4_visualization.png` (the
selected tree’s actual depth is 3). Its built-in split importance assigns
weight to `time_shape_factor`, `freq_band_ratio_2500_4000`, and `time_peak`.
Post-hoc permutation importance on the locked test set shows the same three
features for this fitted tree. These attributions describe this one tree and
test sample; they are not stable physical laws and were not used for model
selection.

### Dataset review and acquisition decision

The official Paderborn documentation lists 32 type-6203 bearing states (6
healthy, 12 artificially damaged, and 14 real-damage states), four operating
settings, and 20 four-second measurements per setting. It provides vibration
and current channels plus speed, torque, radial-force, temperature, and damage
factsheets. Its official data license is CC BY-NC 4.0 with attribution; its
download directory is about 4.9 GB compressed and extracted size is not
published. The filesystem had about 14 GB free, below the requested 15 GB
reserve. A scientifically adequate specimen-balanced subset needs several
archives per class plus working space for extraction. The selected 17-bearing
subset (K001–K006 healthy, KI04/KI14/KI16/KI17/KI18/KI21 inner-race
artificially damaged, KA04/KA15/KA16/KA22/KA30 outer-race artificially damaged)
totals 6 healthy + 6 inner + 5 outer = 17 bearings, matching the class-group
counts 6/6/5. Their listed archive sizes sum to about 2.72 GB compressed;
extracted storage is unknown.

Paderborn evaluation is now complete: a baseline 17-fold physical-bearing
leave-one-out run (5440 windows from 1360 recordings, 6/6/5 class groups) with
untuned Gradient Boosting pooled window Macro-F1 0.5950, a nested grouped
evaluation (three-fold inner grouped CV selecting two candidates per model)
reaching pooled window Macro-F1 0.6403 for Gradient Boosting, feature-family
ablation (frequency-only Gradient Boosting Macro-F1 0.6815 versus all-family
0.5950), channel ablation (vibration Gradient Boosting Macro-F1 0.6781 versus
current phase 1 0.2223), recording-level noise robustness, and a bearing-level
bootstrap (Gradient Boosting mean 0.5957, percentile interval 0.4169–0.7728).
MFPT was not evaluated. The complete comparison is documented in
`reports/dataset_documentation.md`.

The CWRU↔HUST transfer experiment is documented in the later Section 16. The
Paderborn transfer remains untested; its channel, rig, fault categories, and
operating conditions were not empirically inspected in this project.

### Overall interpretation

The highest verified score on the original CWRU test is Logistic Regression
accuracy/Macro-F1 1.000/1.000, but it is not an unseen-bearing result. The
later HUST grouped experiment provides type-held-out evidence, with only five
outer bearing-type groups and ambiguous exact specimen counts. HUST is the
best available acquired extension, but does not support a stable model winner.
Paderborn provides a physical-bearing-held-out evaluation across 17 groups
(6/6/5 classes) with Gradient Boosting nested Macro-F1 0.6403, but its
untuned baseline (0.5950), limited candidates, and correlated windows keep it
exploratory rather than definitive.

### Additional references

3. Lessmeier, C. et al. (2016). “Condition Monitoring of Bearing Damage in
   Electromechanical Drive Systems Using Motor Current Signals: A Benchmark
   Data Set for Data-Driven Classification.” PHM Society European Conference.
   [Official paper](https://mb.uni-paderborn.de/fileadmin-mb/kat/PDF/Veroeffentlichungen/20160703_PHME16_CM_bearing.pdf).
4. Paderborn University KAt Bearing DataCenter. [Dataset and download details](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download).
5. Paderborn University KAt Bearing DataCenter. [Operating conditions](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/operating-conditions).
6. Hong, H. S., and Thuan, N. (2023). “HUST bearing: a practical dataset for ball bearing fault diagnosis.” *BMC Research Notes*, 16, 138. [Article](https://doi.org/10.1186/s13104-023-06400-4).
7. Hong, H. S., and Thuan, N. (2023). “HUST bearing: a practical dataset for ball bearing fault diagnosis,” Mendeley Data, version 3. [Dataset and CC BY 4.0 license](https://data.mendeley.com/datasets/cbv7jyx4p9/3).

## 16. HUST Bearing v3 and grouped generalization evaluation

### Dataset acquisition and inspection

The HUST Bearing v3 archive was obtained from the official [Mendeley Data record](https://data.mendeley.com/datasets/cbv7jyx4p9/3) (CC BY 4.0; DOI 10.17632/cbv7jyx4p9.3). The preserved archive is 696,985,660 bytes and matches SHA-256 `e39f0cdb0d85fbf0e96aa3a3d88c9a9a7ffd1ea7a3e8b09ac3e9b3ef3d97beeb`. The related dataset paper describes 51.2 kHz vibration, 6204–6208 bearing types, 0/200/400 W loads, artificially wire-cut faults, and a vertical PCB 325C33 accelerometer ([Hong and Thuan, 2023](https://doi.org/10.1186/s13104-023-06400-4)). The MATLAB files contain 99 records with seven labels N/I/O/B/IO/IB/OB. The actual `data` arrays vary in length from 121,082 to 562,001 samples. The `fs` field is shaft frequency, not the vibration sample rate. The verified file-level manifest is `data/external/hust_bearing/manifest_v3.json`.

The dataset article’s physical-bearing count description is not fully consistent with the 99-file factorial naming structure. To avoid a possible specimen collision, the conservative outer grouping holds out all records of each bearing type (6204, 6205, 6206, 6207, or 6208), including every class and load for that type. Nested inner validation uses the same group rule. Five groups are too few for a precise estimate, and leave-one-type-out also tests hardware geometry shift. This is reported as bearing-type-held-out evidence; it is not a large-sample estimate over independent machines.

The HUST-only pipeline uses the steady-state `data` signal, 4096-sample non-overlapping windows, and 23 dataset-specific time, spectral, and envelope features. It does not reuse the CWRU frequency-band feature schema. Run-up fields are outside this experiment. All windows of a type stay in the same fold. Incomplete tails shorter than 4096 samples are not windows.

### Nested bearing-type held-out model results

Hyperparameters were selected from inner grouped validation only. Every outer type is evaluated once with its labels held from model selection. The complete table, per-class metrics, parameters, and times are in `reports/hust_model_comparison.md`.

| Model | Mean inner validation Macro-F1 | Pooled outer OOF accuracy | Pooled outer OOF Macro-F1 | Fold Macro-F1 mean ± SD | Recording-majority accuracy / Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.3981 | 0.3996 | 0.3961 | 0.3301 ± 0.0907 | 0.4141 / 0.4089 |
| Decision Tree | 0.3807 | 0.3706 | 0.3260 | 0.2758 ± 0.0419 | 0.3636 / 0.3147 |
| Random Forest | 0.3421 | 0.4352 | 0.4138 | 0.3585 ± 0.0548 | 0.4343 / 0.4074 |
| SVM-RBF | 0.3539 | 0.4282 | 0.4224 | 0.3371 ± 0.0701 | 0.4343 / 0.4150 |
| Extra Trees | 0.3567 | 0.4344 | 0.3940 | 0.3684 ± 0.1024 | 0.4646 / 0.4046 |
| Gradient Boosting | 0.3815 | 0.4602 | 0.4328 | 0.3819 ± 0.1083 | 0.4545 / 0.4265 |

Logistic Regression had the highest mean inner-validation Macro-F1 and is the validation-selected family. Gradient Boosting has the best observed pooled outer-fold score, but the held-out scores were not used to select the model. With five groups, their difference does not establish that Gradient Boosting will generalize more reliably to future bearings. The descriptive outer-fold leader is Gradient Boosting (window accuracy 0.4602, Macro-F1 0.4328); the validation-selected model is Logistic Regression (window accuracy 0.3996, Macro-F1 0.3961). The HUST-only window count is 11,933 across 99 recordings. Recording-majority metrics are separately reported because correlated windows are not independent physical samples. HUST 6204 lacks B and IB recordings, and these class-support differences are retained in the fixed seven-class metrics.

The independent verifier recalculates all window/recording metrics and confusion matrices from saved predictions, checks each held-out group and recording, and validates prediction alignment. It passed: `verification/verify_hust_v3_grouped.py` and `reports/hust_v3_accuracy_verification.md`. Experiment configurations, predictions, selected parameters, timing, and fold assignments are under `experiments_out/hust_v3_grouped_v4/` and `experiments_out/hust_v3_grouped_v7/`.

### Cross-dataset transfer

An exploratory common task was defined using only healthy, inner-race, ball, and outer-race labels. Combination faults IO/IB/OB have no CWRU class match and were not mapped. For this experiment HUST was resampled from 51.2 kHz to 12 kHz by polyphase ratio 15/64, then processed with the exact existing CWRU 29-feature extractor and 1024-sample windows. CWRU→HUST uses only CWRU train loads 0–1 and validation load 2 for selection; all eligible HUST records are target test. HUST→CWRU uses bearing-type grouped HUST validation to select parameters, fits all HUST common-class records, and evaluates the untouched CWRU Load 3 test. No target labels are used for selection.

| Direction | Highest observed model | Target window accuracy / Macro-F1 | Target recording accuracy / Macro-F1 |
|---|---|---:|---:|
| CWRU→HUST | Logistic Regression | 0.3660 / 0.3038 | 0.3684 / 0.3115 |
| HUST→CWRU Load 3 | Logistic Regression | 0.4989 / 0.3675 | 0.5000 / 0.3750 |

Across all six model families these transfer scores remain low; full results and independently recalculated metrics are in `reports/cross_dataset_model_comparison.md` and `reports/cross_dataset_validation.md`. The two datasets differ in bearing geometry, rig, sensor placement/orientation, operating conditions, and fault generation (CWRU EDM faults vs HUST wire-cut microcracks). This is evidence of limited transfer under a broad four-label mapping, not successful cross-dataset generalization or a controlled like-for-like benchmark.

### Dataset selection and project status

Among data actually acquired, HUST is the most useful extension for generalization because complete bearing-type groups can be held out and it adds several bearing geometries and loads. Paderborn has been evaluated: a baseline 17-fold physical-bearing leave-one-out run (5440 windows from 1360 recordings, 6/6/5 class groups) with untuned Gradient Boosting pooled window Macro-F1 0.5950, and a nested grouped evaluation (three-fold inner grouped CV selecting two candidates per model) reaching pooled window Macro-F1 0.6403 for Gradient Boosting. HUST provides the current conservative generalization evidence, while Paderborn demonstrates viable results on a physically held-out specimen set with limited class groups. MFPT was not evaluated. The work is therefore **partially complete**: there is a verified CWRU baseline, a grouped HUST extension, exploratory CWRU↔HUST transfer test, and a completed Paderborn physical-bearing evaluation, but no stable final unseen-bearing model winner.

New visualizations: `reports/figures/hust_grouped_model_comparison.png`, `reports/figures/hust_validation_selected_logistic_regression_confusion.png`, and `reports/figures/hust_highest_observed_gradient_boosting_confusion.png`.

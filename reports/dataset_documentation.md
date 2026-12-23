# Dataset Review, Acquisition, and Selection

**Status:** CWRU and HUST Bearing v3 evaluated; Paderborn and MFPT acquisition/evaluation remain incomplete for documented reasons. The previous CWRU-only baseline remains preserved.

## CWRU Bearing Data Center

The local subset has 16 verified Drive-End recordings: healthy IDs 97–100, inner-race IDs 105–108, ball IDs 118–121, and outer-race-at-6-o'clock IDs 130–133. Exact MATLAB keys and class folders passed the local verification. Healthy sources were sampled at 48 kHz and reproducibly resampled to 12 kHz; fault sources use the 12 kHz subset. Loads 0–3 align by row across the four classes. Source: [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter).

The frozen split is loads 0–1 train, load 2 validation, and load 3 test. Each load entry is an acquisition for each class, and the split does not isolate physical bearings. Therefore the original 100% Logistic Regression result is a valid score for this frozen Load 3 split, not an unseen-bearing score. The existing LOLO experiment holds out loads, but each class's bearing identity can occur in other loads in training. Step 6 Load 2 also overlaps the earlier validation condition used to select model parameters; its pooled result is supplemental and is not a nested unbiased estimate.

The official CWRU pages reviewed do not state an explicit dataset license. Cite the source and do not redistribute additional raw files absent clear permission.

## Paderborn University Bearing Data Center

The official documentation lists 32 type-6203 bearing states: six undamaged, 12 artificially damaged, and 14 damaged in accelerated lifetime tests. It reports four operating settings, 20 measurements of four seconds per setting, vibration/current channels, and supplementary speed, torque, radial-force, temperature, and damage factsheets. Vibration acquisition is 64 kHz. Sources: [official dataset description](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download), [operating-condition table](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/operating-conditions), [Lessmeier et al. (2016)](https://mb.uni-paderborn.de/fileadmin-mb/kat/PDF/Veroeffentlichungen/20160703_PHME16_CM_bearing.pdf).

The official data are CC BY-NC 4.0. The selected 17 archive subset (K001–K006, KI04/KI14/KI16/KI17/KI18/KI21, KA04/KA15/KA16/KA22/KA30) is stored under `/media/shared/iitg_project_data/Paderborn/`; six `.rar.part` leftovers remain separately preserved. All 17 archives passed `unrar t`. Archive listings contain 1,360 MAT files and 34 PDFs with 11,873,539,113 total listed uncompressed bytes. SciPy validated all MAT v5 files and mapped 9,520 channel records. A first vibration-only 17-fold physical-bearing leave-one-out baseline is in `experiments_out/paderborn_grouped_v1/`; it is not a final tuned result. Signal lengths vary, long outliers need review, and N/M/F token physical meanings are not fully established. Full extraction was not done because `/media/shared` was read-only in Codex and project free space lacked a safe reserve.

## HUST Bearing v3

The public Mendeley record provides the official [HUST Bearing v3 archive](https://data.mendeley.com/datasets/cbv7jyx4p9/3), DOI 10.17632/cbv7jyx4p9.3, under CC BY 4.0. The related open-access dataset paper is [Hong and Thuan, “HUST bearing: a practical dataset for ball bearing fault diagnosis”](https://doi.org/10.1186/s13104-023-06400-4).

The archive was downloaded through the official record, preserved as `data/external/hust_bearing/raw/hust_bearing_v3.zip`, and matched the official size of 696,985,660 bytes and SHA-256 `e39f0cdb0d85fbf0e96aa3a3d88c9a9a7ffd1ea7a3e8b09ac3e9b3ef3d97beeb`. It contains 99 MATLAB recordings: labels N/I/O/B/IO/IB/OB; five bearing types 6204–6208; and three load codes 0/200/400 W. The dataset paper describes one vertical PCB 325C33 accelerometer, 51.2 kHz sampling, 10 s nominal duration, and 0.2 mm wire-cut faults. The `fs` MATLAB field is shaft frequency, not the vibration sample rate. The `data` signal lengths in the supplied files vary from 121,082 to 562,001 samples; the manifest and preprocessing use actual lengths and do not assume every record is 512,000 samples.

Physical identity in the paper is not perfectly consistent with the 99-file design and bearing/type table. Therefore the evaluation groups every recording with the same bearing type (6204–6208) together in each outer fold. That conservative grouping keeps all fault labels and repeated load measurements for a bearing type within one partition. It tests generalization to a held-out bearing-type domain and prevents same-type recordings crossing the split. It is stricter than holding out only a class/type prototype, but there are only five independent outer groups; uncertainty is consequently large. The grouping interpretation is explicitly in the manifest, fold assignments, and verifier outputs.

Steady-state `data` arrays were segmented into 4096-sample non-overlapping windows; incomplete tails shorter than a window were not used. Run-up arrays (`ru`, `ru_raw`, `rpm`) were excluded. A separate 23-feature HUST pipeline was used for the HUST-only evaluation. For the cross-dataset experiment only, HUST signals were polyphase-resampled by 15/64 to 12 kHz and processed with the exact existing CWRU 29-feature extractor on 1024-sample windows.

## MFPT

The official legacy URL [mfpt.org/fault-data-sets](https://www.mfpt.org/fault-data-sets/) currently redirects to an MFPT Society/ASNT information page rather than a dataset download. Current official reuse terms, acquisition, and physical specimen identities could not be established. No unofficial mirror was used. MFPT is excluded pending official access and sufficient metadata.

## Evaluation and dataset comparison

| Dataset/protocol | Independent group basis | Main observed result | Suitability and limitation |
|---|---|---|---|
| CWRU original split | Recording/load acquisition; not physical specimen | Logistic Regression Load 3 accuracy/Macro-F1 1.000/1.000 | Strong frozen baseline, but repeated physical bearing identities across loads are not excluded. |
| HUST v3 grouped | Leave one bearing type (6204–6208) out; all labels and loads for a type stay together | Best observed pooled outer-fold Macro-F1 0.4328 for Gradient Boosting; highest mean inner validation Macro-F1 0.3981 for Logistic Regression | Best acquired option here for a conservative unseen-type assessment; only five groups, a small limited benchmark, and paper identity count ambiguity. |
| Paderborn | Nested 17-fold physical-bearing LOGO | Gradient Boosting pooled window Macro-F1 0.6403 after three-fold grouped inner tuning | 17 bearings; correlated windows; only two candidates/model; duration variation documented; noise test is one realization/SNR. |
| MFPT | Not run | — | Official current data/terms/specimen metadata were not verified. |

HUST's highest outer-fold score was not used to select the final model. Candidate families were compared using mean inner grouped-validation Macro-F1. Logistic Regression had the highest mean selected inner-validation Macro-F1 (0.3981); Gradient Boosting had the highest observed pooled outer-fold Macro-F1 (0.4328) and window accuracy (0.4602). With only five bearing-type folds and variable fold scores, neither can be declared a robust winner; see `reports/hust_model_comparison.md` and `reports/hust_v3_accuracy_verification.md`.

## Cross-dataset compatibility and results

A limited four-class transfer experiment was run only for healthy, inner race, ball, and outer race. HUST combination labels IO/IB/OB have no CWRU equivalent and were excluded from this task, not relabeled. Both datasets provide vibration acceleration, and the same 29-feature CWRU implementation was applied at 12 kHz. Still, the datasets differ in bearing geometry, rigs, sensor mounting, operating conditions, and damage generation/severity (CWRU EDM faults vs HUST wire-cut microcracks). Therefore this is an explicitly exploratory domain-transfer baseline, not a like-for-like or pooled training benchmark.

Direct transfer was tested both ways without target labels used for selection. CWRU→HUST's best observed window Macro-F1 was 0.3038 (LR); HUST→CWRU Load 3's best was 0.3675 (LR). These scores are far below within-dataset scores and do not demonstrate successful cross-dataset generalization. Full six-model results and independent checks are in `reports/cross_dataset_validation.md`.

## Selection conclusion

For the available local storage and documented metadata, HUST v3 is the most scientifically useful acquired extension to CWRU because it enables a stricter bearing-type grouped test and includes multiple bearing geometries and operating loads. It does not replace Paderborn as a better-documented specimen-independent dataset. No single “best dataset” performance number is valid across protocols. CWRU remains the established load-separated baseline; HUST provides the current conservative generalization evidence; Paderborn evaluation remains a material limitation.

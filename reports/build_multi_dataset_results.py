from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
VERIFY=json.loads((ROOT/'experiments_out/hust_v3_verification_v1.json').read_text())
MODELS=['LogisticRegression','DecisionTree','RandomForest','SVM_RBF','ExtraTrees','GradientBoosting']
OUTS={m:(ROOT/'experiments_out/hust_v3_grouped_v7/GradientBoosting' if m=='GradientBoosting' else ROOT/f'experiments_out/hust_v3_grouped_v4/{m}') for m in MODELS}
NAMES={'LogisticRegression':'Logistic Regression','DecisionTree':'Decision Tree','RandomForest':'Random Forest','SVM_RBF':'SVM RBF','ExtraTrees':'Extra Trees','GradientBoosting':'Gradient Boosting'}

def metric_cell(x): return f'{x:.4f}'

def main():
    rows=[]
    for model in MODELS:
        data=VERIFY[model]
        foldfiles=(sorted(OUTS[model].glob('outer_*/fold_metrics.json')) if model=='GradientBoosting' else [OUTS[model]/'fold_metrics.json'])
        folds=[]
        for p in foldfiles: folds+=json.loads(p.read_text())
        mean_train=float(np.mean([x['training_time_s'] for x in folds]))
        mean_inf=float(np.mean([x['inference_time_s']*1000/max(1,x['n_test_windows']) for x in folds]))
        pooled=data['pooled_window_metrics']; rec=data['recording_majority_metrics']
        rows.append({'model':NAMES[model],'validation_macro_f1':data['inner_validation_macro_f1_mean'],
          'pooled_oof_accuracy':pooled['accuracy'],'pooled_oof_macro_f1':pooled['macro_f1'],
          'pooled_oof_weighted_f1':pooled['weighted_f1'],'pooled_oof_balanced_accuracy':pooled['balanced_accuracy'],
          'fold_macro_f1_mean':data['outer_fold_macro_f1_mean'],'fold_macro_f1_sd':data['outer_fold_macro_f1_sd'],
          'recording_accuracy':rec['accuracy'],'recording_macro_f1':rec['macro_f1'],
          'training_time_s_mean':mean_train,'inference_us_per_window_mean':mean_inf,
          'n_features':23,'params':[x['selected_params'] for x in folds]})
    pd.DataFrame(rows).drop(columns=['params']).to_csv(ROOT/'reports/hust_model_comparison.csv',index=False)
    lines=['# HUST Bearing v3 model comparison','',
      'Protocol: five outer leave-one-bearing-type-out folds; all records, classes, and load repeats for a bearing type remain in the same fold. Hyperparameters are selected by grouped inner validation within the other four types. The table reports pooled out-of-fold windows and a separate recording-majority result. The 23 HUST-only features are not comparable to the 29-feature CWRU/cross-transfer pipeline.','',
      '| Model | Mean inner val Macro-F1 | Pooled OOF accuracy | Pooled OOF Macro-F1 | Weighted-F1 | Balanced accuracy | Fold Macro-F1 mean ± SD | Recording vote accuracy | Recording vote Macro-F1 | Fit s (mean) | Inference µs/window |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["model"]} | {r["validation_macro_f1"]:.4f} | {r["pooled_oof_accuracy"]:.4f} | {r["pooled_oof_macro_f1"]:.4f} | {r["pooled_oof_weighted_f1"]:.4f} | {r["pooled_oof_balanced_accuracy"]:.4f} | {r["fold_macro_f1_mean"]:.4f} ± {r["fold_macro_f1_sd"]:.4f} | {r["recording_accuracy"]:.4f} | {r["recording_macro_f1"]:.4f} | {r["training_time_s_mean"]:.3f} | {r["inference_us_per_window_mean"]:.3f} |')
    lines += ['', 'The family comparison selected by validation favors Logistic Regression (highest mean selected inner-validation Macro-F1, 0.3981). Gradient Boosting has the highest observed pooled outer-fold metrics (accuracy 0.4602, Macro-F1 0.4328) and recording-majority Macro-F1 0.4265. The outer folds are final evaluation groups; the top observed test score is descriptive and is not used to retune a final model. Five bearing-type groups are insufficient to establish stable superiority.','', '## Pooled out-of-fold per-class F1','', '| Model | N | I | O | B | IO | IB | OB |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for model in MODELS:
        pc=VERIFY[model]['pooled_window_metrics']['per_class']
        lines.append('| '+NAMES[model]+' | '+' | '.join(f'{pc[k]["f1"]:.3f}' for k in ['N','I','O','B','IO','IB','OB'])+' |')
    lines += ['', 'Class support is unbalanced because bearing type 6204 lacks B and IB. Window results are not independent physical bearings; fold variation is summarized across only five bearing-type groups. The recording-vote table counts each original recording once, not each window.','', '## Selected parameters by outer fold','', '| Model | 6204 | 6205 | 6206 | 6207 | 6208 |','|---|---|---|---|---|---|']
    for model in MODELS:
        params={}
        for p in (sorted(OUTS[model].glob('outer_*/fold_metrics.json')) if model=='GradientBoosting' else [OUTS[model]/'fold_metrics.json']):
            for x in json.loads(p.read_text()): params[x['outer_test_group']]=x['selected_params']
        cells=[]
        for group in ['6204','6205','6206','6207','6208']:
            q=params[group]
            cells.append(', '.join(f'{k}={v}' for k,v in q.items() if k in {'C','class_weight','max_depth','criterion','min_samples_leaf','n_estimators','learning_rate'}))
        lines.append('| '+NAMES[model]+' | '+' | '.join(cells)+' |')
    (ROOT/'reports/hust_model_comparison.md').write_text('\n'.join(lines)+'\n')
    # Model comparison figure, fold spread and pooled score, plotted separately.
    fig,ax=plt.subplots(figsize=(10,5.5)); xx=np.arange(len(rows));
    ax.bar(xx-.18,[r['fold_macro_f1_mean'] for r in rows],.36,yerr=[r['fold_macro_f1_sd'] for r in rows],capsize=3,label='Outer fold mean ± SD')
    ax.bar(xx+.18,[r['pooled_oof_macro_f1'] for r in rows],.36,label='Pooled out-of-fold Macro-F1')
    ax.set_xticks(xx,[r['model'] for r in rows],rotation=24,ha='right'); ax.set_ylim(0,1); ax.set_ylabel('Macro-F1'); ax.set_title('HUST Bearing v3: held-out bearing-type performance'); ax.legend(); ax.grid(axis='y',alpha=.25); fig.tight_layout()
    fig.savefig(ROOT/'reports/figures/hust_grouped_model_comparison.png',dpi=180); plt.close(fig)
    # Validation-selected LR and top observed outer model confusion matrices.
    for model,tag in [('LogisticRegression','validation_selected_logistic_regression'),('GradientBoosting','highest_observed_gradient_boosting')]:
        cm=np.array(VERIFY[model]['pooled_window_metrics']['confusion_matrix']); fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(cm,cmap='Blues')
        ax.set_xticks(range(7),['N','I','O','B','IO','IB','OB']); ax.set_yticks(range(7),['N','I','O','B','IO','IB','OB']); ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(f'HUST grouped OOF confusion: {NAMES[model]}')
        for i in range(7):
          for j in range(7): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()*.55 else 'black',fontsize=8)
        fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(ROOT/f'reports/figures/hust_{tag}_confusion.png',dpi=180); plt.close(fig)
    # Cross-dataset table from independently validated outputs.
    cross=[]
    for direction in ['CWRU_to_HUST','HUST_to_CWRU']:
      for p in sorted((ROOT/'experiments_out/cwru_hust_cross_dataset_v1'/direction).glob('*/results.json')):
        x=json.loads(p.read_text())[0]; cross.append(x)
    cl=['# Cross-dataset transfer results','',
      'Exploratory transfer for four broad shared labels (healthy/inner/ball/outer). Combination-fault HUST classes are excluded. CWRU→HUST uses CWRU validation only for tuning; HUST→CWRU uses HUST bearing-type grouped validation. Target labels are not used to select hyperparameters. These are domain-transfer results, not pooled-dataset scores.','',
      '| Direction | Model | Validation Macro-F1 | Target window Accuracy | Target window Macro-F1 | Target recording Accuracy | Target recording Macro-F1 |','|---|---|---:|---:|---:|---:|---:|']
    for x in cross:
        cl.append(f'| {x["direction"]} | {NAMES[x["model"]]} | {x["source_validation_macro_f1_mean"]:.4f} | {x["window_metrics"]["accuracy"]:.4f} | {x["window_metrics"]["macro_f1"]:.4f} | {x["recording_majority_metrics"]["accuracy"]:.4f} | {x["recording_majority_metrics"]["macro_f1"]:.4f} |')
    cl += ['', 'No model shows convincing transfer. The poor scores are consistent with substantial domain shift from bearing geometry, test rig, sensor position/orientation, operating-condition coverage, and damage-generation differences. Since the shared labels are broad anatomical categories rather than identical defect mechanisms/severity, this table is not a controlled benchmark of identical labels.','', 'Independent verification: `verification/verify_cross_dataset_v1.py` and `reports/cross_dataset_validation.md`.']
    (ROOT/'reports/cross_dataset_model_comparison.md').write_text('\n'.join(cl)+'\n')
    print('wrote HUST and cross-dataset comparison reports/figures')

if __name__=='__main__': main()

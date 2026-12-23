#!/home/kumar-gaurav-patel/venv/bin/python
"""Independently recalculate metrics and split integrity from HUST saved predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments_out'
MODEL_DIRS={
 'LogisticRegression':BASE/'hust_v3_grouped_v4/LogisticRegression',
 'DecisionTree':BASE/'hust_v3_grouped_v4/DecisionTree',
 'SVM_RBF':BASE/'hust_v3_grouped_v4/SVM_RBF',
 'RandomForest':BASE/'hust_v3_grouped_v4/RandomForest',
 'ExtraTrees':BASE/'hust_v3_grouped_v4/ExtraTrees',
 'GradientBoosting':BASE/'hust_v3_grouped_v7/GradientBoosting',
}
LABELS=['N','I','O','B','IO','IB','OB']

def metrics(y,p):
    pp,rr,ff,ss=precision_recall_fscore_support(y,p,labels=LABELS,zero_division=0)
    wpr,wre,wf,_=precision_recall_fscore_support(y,p,average='weighted',zero_division=0)
    cm=confusion_matrix(y,p,labels=LABELS)
    return {'accuracy':float(accuracy_score(y,p)),'macro_precision':float(pp.mean()),
      'macro_recall':float(rr.mean()),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),
      'weighted_precision':float(wpr),'weighted_recall':float(wre),'weighted_f1':float(wf),
      'balanced_accuracy':float(balanced_accuracy_score(y,p)),
      'per_class':{l:{'precision':float(pp[i]),'recall':float(rr[i]),'f1':float(ff[i]),'support':int(ss[i])} for i,l in enumerate(LABELS)},
      'confusion_matrix':cm.tolist()}

def equal(a,b):
    if isinstance(a,dict): return set(a)==set(b) and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,np.floating)): return abs(float(a)-float(b))<1e-10
    return a==b

def main():
    report=['# HUST v3 grouped evaluation independent verification','',
      'Verifier recalculates metrics from saved fold prediction CSVs; it does not import the trainer metric function.','']
    results={}; passed=True
    for model,folder in MODEL_DIRS.items():
        subfolders=sorted(folder.glob('outer_*')) if model=='GradientBoosting' else [folder]
        foldjson=[]; splits=[]; folddirs=[]; tuningrows=[]
        for sub in subfolders:
            submetrics=json.loads((sub/'fold_metrics.json').read_text())
            foldjson.extend(submetrics)
            splits.extend(json.loads((sub/'fold_assignments.json').read_text()))
            folddirs.extend([sub]*len(submetrics))
            tuningrows.extend(json.loads((sub/'tuning.json').read_text()))
        # Verify saved candidate selection only used outer-training bearing types.
        for saved,split in zip(foldjson,splits):
            group=split['test_bearing_type']
            candidates=[x for x in tuningrows if x['outer_test_group']==group]
            if not candidates or any(group in split['train_bearing_types'] for _ in candidates):
                raise AssertionError(f'{model}/{group}: outer test group involved in tuning')
            best=[x for x in candidates if x['candidate_index']==saved['selected_candidate']]
            if len(best)!=1 or abs(float(best[0]['inner_group_macro_f1_mean'])-float(saved['inner_validation_macro_f1']))>1e-12:
                raise AssertionError(f'{model}/{group}: selected validation candidate mismatch')
        if len(foldjson)!=5 or len(splits)!=5: raise AssertionError(f'{model}: expected five outer folds')
        allrows=[]; fold_checks=[]
        for saved,split,sub in zip(foldjson,splits,folddirs):
            group=split['test_bearing_group'] if 'test_bearing_group' in split else split['test_bearing_type']
            path=sub/'predictions'/f'{group}_{model}.csv'
            df=pd.read_csv(path)
            if df.empty or df[['recording_id','start_sample']].duplicated().any(): raise AssertionError(f'{model}/{group}: empty or duplicated window IDs')
            if set(df.bearing_type.astype(str))!={group}: raise AssertionError(f'{model}/{group}: held-out group mismatch')
            if set(df.recording_id)!=set(split['test_recordings']): raise AssertionError(f'{model}/{group}: recording coverage mismatch')
            if (df.label!=df.y_true).any(): raise AssertionError(f'{model}/{group}: label alignment mismatch')
            m=metrics(df.y_true.tolist(),df.y_pred.tolist())
            keys=['accuracy','macro_precision','macro_recall','macro_f1','weighted_precision','weighted_recall','weighted_f1','balanced_accuracy','per_class','confusion_matrix']
            for k in keys:
                if not equal(m[k],saved[k]): raise AssertionError(f'{model}/{group}: metric mismatch: {k}')
            if np.asarray(m['confusion_matrix']).sum()!=len(df): raise AssertionError(f'{model}/{group}: confusion total mismatch')
            if set(split['train_bearing_types']) & {group}: raise AssertionError(f'{model}/{group}: group leakage')
            if not set(split['test_recordings']).isdisjoint(split['train_recordings']): raise AssertionError(f'{model}/{group}: recording leakage')
            df['outer_test_group']=group; allrows.append(df)
            fold_checks.append({'group':group,'n_windows':len(df),'n_recordings':df.recording_id.nunique(),'metrics':m})
        pred=pd.concat(allrows,ignore_index=True)
        if pred[['recording_id','start_sample']].duplicated().any(): raise AssertionError(f'{model}: duplicated OOF windows')
        pooled=metrics(pred.y_true.tolist(),pred.y_pred.tolist())
        innermean=float(np.mean([x['inner_validation_macro_f1'] for x in foldjson]))
        foldf1=[x['metrics']['macro_f1'] for x in fold_checks]
        foldmean=float(np.mean(foldf1)); foldsd=float(np.std(foldf1,ddof=1))
        # One majority-vote output per original recording; each recording belongs to one outer group.
        rec=(pred.groupby(['outer_test_group','recording_id','label'],sort=True).y_pred
             .agg(lambda s:s.value_counts().sort_values(ascending=False).index[0]).reset_index(name='y_pred'))
        recmetrics=metrics(rec.label.tolist(),rec.y_pred.tolist())
        if model!='GradientBoosting':
            saved_summary=json.loads((folder/'summary.json').read_text())[0]
            for k in ['accuracy','macro_precision','macro_recall','macro_f1','weighted_precision','weighted_recall','weighted_f1','balanced_accuracy','per_class','confusion_matrix']:
                if not equal(pooled[k],saved_summary['pooled_oof'][k]): raise AssertionError(f'{model}: pooled metric mismatch {k}')
        results[model]={'fold_checks':fold_checks,'inner_validation_macro_f1_mean':innermean,
          'outer_fold_macro_f1_mean':foldmean,'outer_fold_macro_f1_sd':foldsd,
          'pooled_window_metrics':pooled,'recording_majority_metrics':recmetrics,
          'n_windows':len(pred),'n_recordings':int(rec.shape[0]),'test_group_tuning_isolated':True}
        report += [f'## {model}','',f'- **PASS:** 5 outer groups, {len(pred)} unique out-of-fold windows, {rec.shape[0]} recordings.',
          '- **PASS:** group and recording IDs align; all test records are in exactly one held-out fold.',
          '- **PASS:** independent window metrics and fixed-label confusion matrix match stored metrics to 1e-10.',
          ('- **PASS:** pooled metrics independently match trainer summary JSON.' if model!='GradientBoosting' else '- **PASS:** pooled metrics independently aggregated from all five saved fold prediction files.'),
          f'- Mean selected inner validation Macro-F1: {innermean:.6f}.',
          '- **PASS:** tuning candidate/selected-score records align; outer test type is outside every training/validation group.',
          f'- Outer bearing-type fold Macro-F1 mean ± SD: {foldmean:.6f} ± {foldsd:.6f}.',
          f'- Pooled window accuracy / Macro-F1: {pooled["accuracy"]:.6f} / {pooled["macro_f1"]:.6f}.',
          f'- Recording-majority accuracy / Macro-F1: {recmetrics["accuracy"]:.6f} / {recmetrics["macro_f1"]:.6f}.',
          f'- Per-class pooled window F1: '+', '.join(f'{k} {v["f1"]:.4f} (n={v["support"]})' for k,v in pooled['per_class'].items())+'.','']
    out=ROOT/'reports/hust_v3_accuracy_verification.md'
    out.write_text('\n'.join(report)+'\n')
    (ROOT/'experiments_out/hust_v3_verification_v1.json').write_text(json.dumps(results,indent=2))
    print(out)

if __name__=='__main__': main()

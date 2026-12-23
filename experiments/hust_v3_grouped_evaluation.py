#!/home/kumar-gaurav-patel/venv/bin/python
"""Nested bearing-type holdout for the public HUST Bearing v3 data.

All steady-state windows from a bearing type are kept together in each outer
fold. This is intentionally conservative and is not a random-window split.
"""
from __future__ import annotations
import argparse, hashlib, json, re, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import hilbert
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_recall_fscore_support)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/external/hust_bearing/extracted'
OUT=ROOT/'experiments_out/hust_v3_grouped_v7'
SEED=20261220
FS=51200
WIN=4096
STRIDE=4096
LABELS=['N','I','O','B','IO','IB','OB']
FEATURES=['mean','std','rms','abs_mean','skew','kurtosis','crest','shape','impulse','clearance',
          'spec_centroid_hz','spec_spread_hz','spec_entropy','spec_flatness',
          'band_0_1k','band_1_3k','band_3_6k','band_6_12k','band_12_25k',
          'env_rms','env_crest','env_centroid_hz','env_entropy']

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def features(x):
    x=np.asarray(x,dtype=np.float64); x=x-np.mean(x)
    eps=np.finfo(float).eps
    rms=np.sqrt(np.mean(x*x)); ax=np.abs(x); am=ax.mean()
    z=x/(np.std(x)+eps); skew=np.mean(z**3); kurt=np.mean(z**4)
    pk=ax.max(); root=np.mean(np.sqrt(ax))**2
    mag=np.abs(np.fft.rfft(x)); freq=np.fft.rfftfreq(len(x),1/FS); p=mag**2
    ps=p/(p.sum()+eps)
    centroid=float(np.sum(freq*ps)); spread=float(np.sqrt(np.sum((freq-centroid)**2*ps)))
    entropy=float(-np.sum(ps*np.log(ps+eps))/np.log(max(2,len(ps))))
    flat=float(np.exp(np.mean(np.log(p+eps)))/(np.mean(p)+eps))
    bands=[]
    for lo,hi in [(0,1000),(1000,3000),(3000,6000),(6000,12000),(12000,25000)]:
        sel=(freq>=lo)&(freq<hi); bands.append(float(p[sel].sum()/(p.sum()+eps)))
    env=np.abs(hilbert(x)); er=np.sqrt(np.mean(env**2)); ep=np.abs(np.fft.rfft(env-env.mean())); epow=ep**2; eprob=epow/(epow.sum()+eps)
    envcent=float(np.sum(freq*eprob)); envent=float(-np.sum(eprob*np.log(eprob+eps))/np.log(max(2,len(eprob))))
    vals=[float(x.mean()),float(np.std(x)),float(rms),float(am),float(skew),float(kurt),
          float(pk/(rms+eps)),float(rms/(am+eps)),float(pk/(am+eps)),float(pk/(root+eps)),
          centroid,spread,entropy,flat,*bands,float(er),float(env.max()/(er+eps)),envcent,envent]
    return vals

def parse(path):
    m=re.fullmatch(r'(IO|IB|OB|N|I|O|B)([4-8])(00|02|04)\.mat',path.name)
    if not m: raise ValueError(f'unrecognized HUST filename: {path.name}')
    return m.group(1),f'620{m.group(2)}',{'00':'0W','02':'200W','04':'400W'}[m.group(3)]

def load_dataset():
    files=sorted(DATA.rglob('*.mat'))
    if len(files)!=99: raise RuntimeError(f'expected 99 MATLAB recordings, got {len(files)}')
    rows=[]; manifest=[]
    for fp in files:
        label,bearing,load=parse(fp)
        d=loadmat(fp,variable_names=['data','fs'])
        sig=np.asarray(d['data']).reshape(-1)
        if len(sig)<WIN or not np.isfinite(sig).all(): raise RuntimeError(f'invalid or too-short signal {fp}: {len(sig)}')
        shaft=float(np.asarray(d['fs']).squeeze())
        manifest.append({'file':fp.name,'relative_path':str(fp.relative_to(ROOT)),'sha256':sha256(fp),
          'class':label,'bearing_type':bearing,'outer_group':bearing,'load':load,
          'sampling_rate_hz':FS,'shaft_frequency_hz':shaft,'samples':len(sig),
          'duration_s':len(sig)/FS,'channel':'data (single vibration channel)',
          'grouping_note':'All recordings for bearing type held together; conservative type-level grouping.'})
        for start in range(0,len(sig)-WIN+1,STRIDE):
            rows.append((fp.name,label,bearing,load,start,features(sig[start:start+WIN])))
    X=np.asarray([r[-1] for r in rows],dtype=np.float64)
    meta=pd.DataFrame([r[:-1] for r in rows],columns=['recording_id','label','bearing_type','load','start_sample'])
    return X,meta,pd.DataFrame(manifest)

def models():
    out={}
    for c in [0.01,1.0,100.0]:
      for cw in [None,'balanced']:
        out.setdefault('LogisticRegression',[]).append(Pipeline([('imputer',SimpleImputer()),('scale',StandardScaler()),('model',LogisticRegression(C=c,class_weight=cw,max_iter=3000,random_state=SEED))]))
    for crit in ['gini','entropy']:
      for depth in [3,8,None]:
       for leaf in [1,5]:
        for cw in [None,'balanced']:
         out.setdefault('DecisionTree',[]).append(DecisionTreeClassifier(criterion=crit,max_depth=depth,min_samples_leaf=leaf,class_weight=cw,random_state=SEED))
    for c in [0.1,1,10,100]:
      out.setdefault('SVM_RBF',[]).append(Pipeline([('imputer',SimpleImputer()),('scale',StandardScaler()),('model',SVC(C=c,kernel='rbf',class_weight='balanced'))]))
    for depth in [None,12]:
      for leaf in [1,5]:
       out.setdefault('RandomForest',[]).append(RandomForestClassifier(n_estimators=200,max_depth=depth,min_samples_leaf=leaf,class_weight='balanced_subsample',random_state=SEED,n_jobs=1))
       out.setdefault('ExtraTrees',[]).append(ExtraTreesClassifier(n_estimators=200,max_depth=depth,min_samples_leaf=leaf,class_weight='balanced',random_state=SEED,n_jobs=1))
    for depth in [1,2]:
      out.setdefault('GradientBoosting',[]).append(GradientBoostingClassifier(n_estimators=20,max_depth=depth,learning_rate=0.1,random_state=SEED))
    return out

def calc(y,p):
    pr,re,fc,s=precision_recall_fscore_support(y,p,labels=LABELS,zero_division=0)
    cm=confusion_matrix(y,p,labels=LABELS)
    return {'accuracy':accuracy_score(y,p),'macro_precision':float(pr.mean()),'macro_recall':float(re.mean()),
      'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),
      'weighted_precision':precision_recall_fscore_support(y,p,average='weighted',zero_division=0)[0],
      'weighted_recall':precision_recall_fscore_support(y,p,average='weighted',zero_division=0)[1],
      'weighted_f1':f1_score(y,p,average='weighted',zero_division=0),
      'balanced_accuracy':balanced_accuracy_score(y,p),'per_class':{l:{'precision':float(pr[i]),'recall':float(re[i]),'f1':float(fc[i]),'support':int(s[i])} for i,l in enumerate(LABELS)},
      'confusion_matrix':cm.tolist(),'confusion_labels':LABELS}

def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['LogisticRegression','DecisionTree','SVM_RBF','RandomForest','ExtraTrees','GradientBoosting'],required=True)
    parser.add_argument('--outer',choices=['6204','6205','6206','6207','6208'])
    args=parser.parse_args()
    OUT=OUT/args.model
    if args.outer: OUT=OUT/f'outer_{args.outer}'
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'predictions').mkdir()
    X,meta,manifest=load_dataset()
    manifest.to_csv(OUT/'dataset_manifest.csv',index=False)
    np.savez_compressed(OUT/'features.npz',X=X,feature_names=np.array(FEATURES))
    meta.to_csv(OUT/'window_index.csv',index=False)
    groups=sorted(meta.bearing_type.unique())
    if groups!=['6204','6205','6206','6207','6208']: raise RuntimeError(f'unexpected groups {groups}')
    grid={args.model:models()[args.model]}; records=[]; tuning=[]; all_oof={name:[] for name in grid}; fold_splits=[]
    for outer in groups:
      if args.outer and outer!=args.outer: continue
      test=meta.bearing_type.eq(outer).to_numpy(); train=~test
      train_groups=sorted(meta.loc[train,'bearing_type'].unique())
      fold_splits.append({'test_bearing_type':outer,'train_bearing_types':train_groups,
        'train_recordings':sorted(meta.loc[train,'recording_id'].unique().tolist()),
        'test_recordings':sorted(meta.loc[test,'recording_id'].unique().tolist())})
      for name,candidates in grid.items():
        scores=[]
        for ci,est in enumerate(candidates):
          vals=[]
          for vg in train_groups:
            va=train & meta.bearing_type.eq(vg).to_numpy(); tr=train & ~meta.bearing_type.eq(vg).to_numpy()
            fit=clone(est); fit.fit(X[tr],meta.label.to_numpy()[tr]); pred=fit.predict(X[va])
            vals.append(f1_score(meta.label.to_numpy()[va],pred,labels=LABELS,average='macro',zero_division=0))
          scores.append(float(np.mean(vals)))
          tuning.append({'outer_test_group':outer,'model':name,'candidate_index':ci,'inner_group_macro_f1_mean':scores[-1],
                         'params':est.get_params(deep=True)})
        best_i=int(np.argmax(scores)); best=clone(candidates[best_i]); y=meta.label.to_numpy()
        t0=time.perf_counter(); best.fit(X[train],y[train]); train_s=time.perf_counter()-t0
        t0=time.perf_counter(); pred=best.predict(X[test]); infer_s=time.perf_counter()-t0
        met=calc(y[test],pred)
        foldkey=f'{outer}_{name}'
        pm=meta.loc[test].copy(); pm['y_true']=y[test]; pm['y_pred']=pred
        pm.to_csv(OUT/'predictions'/f'{foldkey}.csv',index=False)
        records.append({'outer_test_group':outer,'model':name,'selected_candidate':best_i,
          'selected_params':best.get_params(deep=True),'inner_validation_macro_f1':scores[best_i],
          'n_features':int(X.shape[1]),'n_train_windows':int(train.sum()),'n_test_windows':int(test.sum()),
          'training_time_s':train_s,'inference_time_s':infer_s,**met})
        all_oof[name].append((meta.loc[test].copy(),y[test],pred))
        (OUT/'fold_metrics.json').write_text(json.dumps(records,indent=2,default=str))
        (OUT/'tuning.json').write_text(json.dumps(tuning,indent=2,default=str))
        print(f'{outer} {name}: macroF1={met["macro_f1"]:.4f} acc={met["accuracy"]:.4f}',flush=True)
    (OUT/'fold_assignments.json').write_text(json.dumps(fold_splits,indent=2))
    (OUT/'tuning.json').write_text(json.dumps(tuning,indent=2,default=str))
    (OUT/'fold_metrics.json').write_text(json.dumps(records,indent=2,default=str))
    summaries=[]
    for name,parts in all_oof.items():
      y=np.concatenate([x[1] for x in parts]); p=np.concatenate([x[2] for x in parts]); agg=calc(y,p)
      f=[r for r in records if r['model']==name]
      summary={'model':name,'pooled_oof':agg,'fold_macro_f1_mean':float(np.mean([r['macro_f1'] for r in f])),
        'fold_macro_f1_sd':float(np.std([r['macro_f1'] for r in f],ddof=1)),
        'fold_accuracy_mean':float(np.mean([r['accuracy'] for r in f])),
        'fold_accuracy_sd':float(np.std([r['accuracy'] for r in f],ddof=1)),
        'training_time_s_mean':float(np.mean([r['training_time_s'] for r in f])),
        'inference_time_s_mean':float(np.mean([r['inference_time_s'] for r in f]))}
      summaries.append(summary)
    (OUT/'summary.json').write_text(json.dumps(summaries,indent=2))
    (OUT/'run_config.json').write_text(json.dumps({'seed':SEED,'fs_hz':FS,'window':WIN,'stride':STRIDE,
      'grouping':'bearing_type (6204..6208), all fault/load recordings held together',
      'outer':'leave-one-bearing-type-out (5 folds)','tuning':'candidate mean inner group-held-out macro-F1 within outer training groups; no outer test data used',
      'model':args.model,'labels':LABELS,'features':FEATURES},indent=2))
    print('DONE',OUT,flush=True)

if __name__=='__main__': main()

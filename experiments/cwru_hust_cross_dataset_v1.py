#!/home/kumar-gaurav-patel/venv/bin/python
"""Exploratory 4-class direct transfer using the exact CWRU Step 4 features."""
from __future__ import annotations
import argparse, json, re, time
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from features.step4_extract_features import extract_window_features, MODEL_FEATURES, WINDOW_SIZE

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments_out/cwru_hust_cross_dataset_v1'
HUST=ROOT/'data/external/hust_bearing/extracted'
LABELS=[0,1,2,3]
LABEL_NAMES=['healthy','inner_race','ball','outer_race']
SEED=20261220

def load_hust():
    rows=[]; X=[]
    files=sorted(HUST.rglob('*.mat'))
    for fp in files:
        m=re.fullmatch(r'(N|I|O|B|IO|IB|OB)([4-8])(00|02|04)\.mat',fp.name)
        if not m: raise ValueError(fp.name)
        code,size,load=m.groups()
        if code not in ['N','I','B','O']: continue
        y={'N':0,'I':1,'B':2,'O':3}[code]; group=f'620{size}'
        signal=np.asarray(loadmat(fp,variable_names=['data'])['data'],dtype=np.float64).reshape(-1)
        # Exact rational conversion from 51.2 kHz to the CWRU feature pipeline's 12 kHz.
        signal=resample_poly(signal,up=15,down=64)
        for start in range(0,len(signal)-WINDOW_SIZE+1,WINDOW_SIZE):
            _,feat=extract_window_features(np.asarray(signal[start:start+WINDOW_SIZE],dtype=np.float64),f'{fp.name}:{start}')
            X.append(feat); rows.append({'recording_id':fp.name,'bearing_type':group,'load':{'00':'0W','02':'200W','04':'400W'}[load],
                                          'start_sample_12k':start,'label':y,'class_name':LABEL_NAMES[y]})
    return np.asarray(X),pd.DataFrame(rows)

def metrics(y,p):
    pr,re,ff,s=precision_recall_fscore_support(y,p,labels=LABELS,zero_division=0)
    cm=confusion_matrix(y,p,labels=LABELS)
    return {'accuracy':float(accuracy_score(y,p)),'macro_precision':float(pr.mean()),'macro_recall':float(re.mean()),
      'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),
      'weighted_precision':float(precision_recall_fscore_support(y,p,average='weighted',zero_division=0)[0]),
      'weighted_recall':float(precision_recall_fscore_support(y,p,average='weighted',zero_division=0)[1]),
      'weighted_f1':float(f1_score(y,p,average='weighted',zero_division=0)),
      'balanced_accuracy':float(balanced_accuracy_score(y,p)),
      'per_class':{LABEL_NAMES[i]:{'precision':float(pr[i]),'recall':float(re[i]),'f1':float(ff[i]),'support':int(s[i])} for i in range(4)},
      'confusion_matrix':cm.tolist(),'confusion_labels':LABEL_NAMES}

def grids():
    g={}
    for c in [.01,.1,1,10,100]:
      for cw in [None,'balanced']:
        g.setdefault('LogisticRegression',[]).append(Pipeline([('scale',StandardScaler()),('clf',LogisticRegression(C=c,class_weight=cw,max_iter=3000,random_state=SEED))]))
    for criterion in ['gini','entropy']:
      for depth in [3,8,None]:
       for leaf in [1,5]:
        for cw in [None,'balanced']:
         g.setdefault('DecisionTree',[]).append(DecisionTreeClassifier(criterion=criterion,max_depth=depth,min_samples_leaf=leaf,class_weight=cw,random_state=SEED))
    for c in [.1,1,10]:
      for cw in [None,'balanced']:
       g.setdefault('SVM_RBF',[]).append(Pipeline([('scale',StandardScaler()),('clf',SVC(C=c,kernel='rbf',class_weight=cw))]))
    for depth in [None,12]:
      for leaf in [1,5]:
       g.setdefault('RandomForest',[]).append(RandomForestClassifier(n_estimators=200,max_depth=depth,min_samples_leaf=leaf,class_weight='balanced_subsample',n_jobs=1,random_state=SEED))
       g.setdefault('ExtraTrees',[]).append(ExtraTreesClassifier(n_estimators=200,max_depth=depth,min_samples_leaf=leaf,class_weight='balanced',n_jobs=1,random_state=SEED))
    for depth in [1,2]:
      g.setdefault('GradientBoosting',[]).append(GradientBoostingClassifier(n_estimators=20,max_depth=depth,learning_rate=.1,random_state=SEED))
    return g

def get_cwru():
    p=ROOT/'processed/features/step4_v1'
    return (np.load(p/'train_features.npy'),np.load(p/'train_labels.npy'),
      np.load(p/'val_features.npy'),np.load(p/'val_labels.npy'),np.load(p/'test_features.npy'),np.load(p/'test_labels.npy'))

def recording_metrics(meta,truth,pred):
    d=meta.copy(); d['truth']=truth; d['pred']=pred
    if 'class_name' not in d: d['class_name']=d.truth.map(dict(enumerate(LABEL_NAMES)))
    grouped=d.groupby(['recording_id','class_name'],sort=True).pred.agg(lambda s:s.value_counts().sort_values(ascending=False).index[0]).reset_index()
    return metrics(grouped.class_name.map({v:k for k,v in enumerate(LABEL_NAMES)}).to_numpy(),grouped.pred.to_numpy()),grouped

def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--direction',choices=['CWRU_to_HUST','HUST_to_CWRU'],required=True)
    parser.add_argument('--model',choices=['LogisticRegression','DecisionTree','SVM_RBF','RandomForest','ExtraTrees','GradientBoosting'],required=True)
    args=parser.parse_args()
    OUT=OUT/args.direction/args.model
    OUT.mkdir(parents=True,exist_ok=False); (OUT/'predictions').mkdir()
    xtr,ytr,xva,yva,xt,yt=get_cwru(); Xh,mh=load_hust(); yh=mh.label.to_numpy(); groups=mh.bearing_type.to_numpy()
    np.savez_compressed(OUT/'hust_common_features.npz',X=Xh,feature_names=np.array(MODEL_FEATURES))
    mh.to_csv(OUT/'hust_common_feature_index.csv',index=False)
    results=[]
    for direction in [args.direction]:
      for name,candidates in grids().items():
        if name!=args.model: continue
        scores=[]
        if direction=='CWRU_to_HUST':
            for est in candidates:
                fit=clone(est).fit(xtr,ytr); scores.append(f1_score(yva,fit.predict(xva),labels=LABELS,average='macro',zero_division=0))
            ix=int(np.argmax(scores)); model=clone(candidates[ix]); tfit=time.perf_counter(); model.fit(xtr,ytr); train_s=time.perf_counter()-tfit
            xx,yy,meta=Xh,yh,mh
        else:
            logo=LeaveOneGroupOut()
            for est in candidates:
                fold=[]
                for a,b in logo.split(Xh,yh,groups):
                    fit=clone(est).fit(Xh[a],yh[a]); fold.append(f1_score(yh[b],fit.predict(Xh[b]),labels=LABELS,average='macro',zero_division=0))
                scores.append(float(np.mean(fold)))
            ix=int(np.argmax(scores)); model=clone(candidates[ix]); tfit=time.perf_counter(); model.fit(Xh,yh); train_s=time.perf_counter()-tfit
            xx,yy=xt,yt
            meta=pd.read_csv(ROOT/'processed/segments/step3_w1024/metadata.csv')
            meta=meta[(meta.split=='test')].reset_index(drop=True)
            if len(meta)!=len(yt): raise AssertionError('CWRU held-out metadata length mismatch')
            meta['class_name']=meta.class_label.map(dict(enumerate(LABEL_NAMES)))
            meta['recording_id']=meta.recording_id.astype(str)
        t=time.perf_counter(); pred=model.predict(xx); infer=time.perf_counter()-t
        if direction=='CWRU_to_HUST': test_meta=meta.copy()
        else: test_meta=meta.copy()
        outpred=test_meta.copy(); outpred['y_true']=yy; outpred['y_pred']=pred
        outpred.to_csv(OUT/'predictions'/f'{direction}_{name}.csv',index=False)
        rec,record_table=recording_metrics(test_meta,yy,pred)
        record_table.to_csv(OUT/'predictions'/f'{direction}_{name}_recording_votes.csv',index=False)
        item={'direction':direction,'model':name,'selected_candidate':ix,'selected_params':candidates[ix].get_params(deep=True),
              'source_validation_macro_f1_mean':float(scores[ix]),'feature_count':int(xx.shape[1]),
              'n_test_windows':int(len(yy)),'n_test_recordings':int(test_meta.recording_id.nunique()),
              'training_time_s':train_s,'inference_time_s':infer,'window_metrics':metrics(yy,pred),'recording_majority_metrics':rec,
              'target_labels_used_for_selection':False}
        results.append(item); print(direction,name,item['window_metrics']['accuracy'],item['window_metrics']['macro_f1'],flush=True)
        (OUT/'results.json').write_text(json.dumps(results,indent=2,default=str))
    (OUT/'config.json').write_text(json.dumps({'source_features':'exact 29 Step4 features at 12 kHz, 1024 samples; CWRU preprocessing code reused for HUST after polyphase 15/64 resampling',
      'common_classes':LABEL_NAMES,'CWRU_to_HUST':'CWRU train loads 0-1; validation load2 selects parameters; all HUST windows are untouched target test',
      'HUST_to_CWRU':'HUST grouped leave-one-bearing-type-out validation selects parameters; fit all HUST common-class windows; untouched CWRU load3 target test',
      'grouping':'HUST outer/inner validation group is bearing type 6204..6208; combined labels IO/IB/OB excluded because no equivalent CWRU classes',
      'seed':SEED,'features':MODEL_FEATURES,'direction':args.direction,'model':args.model},indent=2))

if __name__=='__main__': main()

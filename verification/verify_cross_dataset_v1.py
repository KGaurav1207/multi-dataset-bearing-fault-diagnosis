#!/home/kumar-gaurav-patel/venv/bin/python
"""Recompute transfer metrics from saved target-domain predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments_out/cwru_hust_cross_dataset_v1'
NAMES=['healthy','inner_race','ball','outer_race']; LABELS=[0,1,2,3]

def calc(y,p):
    pr,re,f,s=precision_recall_fscore_support(y,p,labels=LABELS,zero_division=0)
    wpr,wre,wf,_=precision_recall_fscore_support(y,p,average='weighted',zero_division=0)
    return {'accuracy':float(accuracy_score(y,p)),'macro_precision':float(pr.mean()),'macro_recall':float(re.mean()),
      'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),
      'weighted_precision':float(wpr),'weighted_recall':float(wre),'weighted_f1':float(wf),
      'balanced_accuracy':float(balanced_accuracy_score(y,p)),
      'per_class':{NAMES[i]:{'precision':float(pr[i]),'recall':float(re[i]),'f1':float(f[i]),'support':int(s[i])} for i in range(4)},
      'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist(),'confusion_labels':NAMES}

def close(a,b):
    if isinstance(a,dict): return set(a)==set(b) and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,np.floating)): return abs(float(a)-float(b))<1e-10
    return a==b

def main():
    lines=['# CWRU–HUST transfer independent validation','',
      'Metrics were recalculated directly from target prediction CSVs. No target labels are used in model selection in either direction.','']
    allout=[]
    for direction in ['CWRU_to_HUST','HUST_to_CWRU']:
      lines += [f'## {direction}','']
      for model_dir in sorted((BASE/direction).iterdir()):
        model=model_dir.name; saved=json.loads((model_dir/'results.json').read_text())[0]
        cfg=json.loads((model_dir/'config.json').read_text())
        p=model_dir/'predictions'/f'{direction}_{model}.csv'; df=pd.read_csv(p)
        idcols=['recording_id','start_sample_12k' if 'start_sample_12k' in df else 'start_sample']
        if df.empty or df[idcols].duplicated().any(): raise AssertionError(f'{direction}/{model}: empty or duplicate windows')
        if df.shape[1]<3 or len(df)!=saved['n_test_windows']: raise AssertionError(f'{direction}/{model}: row count mismatch')
        label_col='label' if 'label' in df else 'class_label'
        if not (df.y_true==df[label_col]).all(): raise AssertionError(f'{direction}/{model}: label alignment failure')
        m=calc(df.y_true.to_numpy(),df.y_pred.to_numpy())
        for k in m:
            if not close(m[k],saved['window_metrics'][k]): raise AssertionError(f'{direction}/{model}: {k} mismatch')
        if m['confusion_matrix'] and np.array(m['confusion_matrix']).sum()!=len(df): raise AssertionError('confusion total mismatch')
        if cfg['features'] and len(cfg['features'])!=29: raise AssertionError('cross feature mismatch')
        if saved['target_labels_used_for_selection'] is not False: raise AssertionError('target labels used for model selection')
        vote_path=model_dir/'predictions'/f'{direction}_{model}_recording_votes.csv'
        votes=pd.read_csv(vote_path)
        if 'pred' in votes and 'y_pred' not in votes: votes=votes.rename(columns={'pred':'y_pred'})
        recomputed=(df.assign(class_name=df.class_name).groupby(['recording_id','class_name'],sort=True).y_pred
                    .agg(lambda z:z.value_counts().sort_values(ascending=False).index[0]).reset_index(name='y_pred'))
        if not votes[['recording_id','class_name','y_pred']].equals(recomputed[['recording_id','class_name','y_pred']]): raise AssertionError(f'{direction}/{model}: recording votes differ')
        rm=calc(votes.class_name.map({v:k for k,v in enumerate(NAMES)}).to_numpy(),votes.y_pred.to_numpy())
        if not close(rm,saved['recording_majority_metrics']): raise AssertionError(f'{direction}/{model}: recording metrics mismatch')
        result={'direction':direction,'model':model,'window_metrics':m,'recording_metrics':rm,'n_windows':len(df),'n_recordings':df.recording_id.nunique()}
        allout.append(result)
        lines += [f'- **PASS {model}:** {len(df)} unique windows / {df.recording_id.nunique()} recordings; recalculated window accuracy {m["accuracy"]:.4f}, Macro-F1 {m["macro_f1"]:.4f}; recording-majority accuracy {rm["accuracy"]:.4f}, Macro-F1 {rm["macro_f1"]:.4f}.','']
    out=ROOT/'reports/cross_dataset_validation.md'; out.write_text('\n'.join(lines)+'\n')
    (ROOT/'experiments_out/cwru_hust_cross_dataset_verification.json').write_text(json.dumps(allout,indent=2))
    print(out)
if __name__=='__main__': main()

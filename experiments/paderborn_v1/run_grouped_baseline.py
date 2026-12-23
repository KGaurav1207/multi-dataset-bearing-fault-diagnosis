"""Stream Paderborn vibration from archives, anti-alias resample, 1 s features, LOBO baseline."""
from pathlib import Path
import csv, io, subprocess, json
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly, hilbert
from scipy.stats import skew, kurtosis
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier

BASE=Path('/media/shared/iitg_project_data/Paderborn'); OUT=Path('experiments_out/paderborn_grouped_v1'); OUT.mkdir(parents=True,exist_ok=True)
IDS=['K001','K002','K003','K004','K005','K006','KI04','KI14','KI16','KI17','KI18','KI21','KA04','KA15','KA16','KA22','KA30']
LABEL={b:('healthy' if b.startswith('K0') else 'inner' if b.startswith('KI') else 'outer') for b in IDS}

def features(x):
 x=np.asarray(x,dtype=np.float64); x=x-np.mean(x); rms=np.sqrt(np.mean(x*x)); spec=np.abs(np.fft.rfft(x*np.hanning(len(x))))**2; f=np.fft.rfftfreq(len(x),1/12000); total=spec.sum()+1e-30; prob=spec/total
 env=np.abs(hilbert(x)); bands=[]
 for lo,hi in [(0,500),(500,1000),(1000,2000),(2000,4000),(4000,6000)]:
  z=(f>=lo)&(f<hi if hi<6000 else f<=hi); bands.append(spec[z].sum()/total)
 return [rms,np.std(x),np.sqrt(np.mean(x**4)),np.max(np.abs(x)),np.ptp(x),skew(x),kurtosis(x),np.max(np.abs(x))/(rms+1e-30),float((f*spec).sum()/total),float(f[np.argmax(spec)]),float(-np.sum(prob*np.log(prob+1e-30))),*bands,np.sqrt(np.mean(env**2)),kurtosis(env),float(np.max(env)/(np.sqrt(np.mean(env**2))+1e-30))]
X=[]; y=[]; groups=[]; recs=[]
for bi,bid in enumerate(IDS,1):
 arc=BASE/(bid+'.rar'); listing=subprocess.run(['unrar','lb',str(arc)],capture_output=True,text=True,check=True).stdout.splitlines()
 mats=[m.strip() for m in listing if m.strip().lower().endswith('.mat')]
 for member in mats:
  p=subprocess.run(['unrar','p','-inul',str(arc),member],stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
  obj=loadmat(io.BytesIO(p.stdout),squeeze_me=True,struct_as_record=False)
  root=obj[next(k for k in obj if not k.startswith('__'))]
  vib=[z for z in root.Y if str(getattr(z,'Name',''))=='vibration_1']
  if len(vib)!=1: raise ValueError(f'{member}: vibration channel count {len(vib)}')
  raw=np.asarray(vib[0].Data,dtype=np.float64)
  down=resample_poly(raw,3,16)
  # Fixed 1-second, non-overlapping windows. Preserve every complete window; drop only tail <1 sec.
  n=len(down)//12000
  if n<1: raise ValueError(f'{member}: no full 1 s segment')
  for j in range(n):
   X.append(features(down[j*12000:(j+1)*12000])); y.append(LABEL[bid]); groups.append(bid)
  recs.append([bid,member,len(raw),len(down),n,len(down)/12000])
 if bi%3==0: print('processed bearings',bi,flush=True)
X=np.asarray(X);y=np.asarray(y);groups=np.asarray(groups); labels=['healthy','inner','outer']
with (OUT/'recording_manifest.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['bearing_id','member_path','raw_vibration_samples','resampled_12k_samples','full_1s_windows','resampled_duration_s']);w.writerows(recs)
models={'LogisticRegression':LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42),'SVM_RBF':SVC(class_weight='balanced'),'DecisionTree':DecisionTreeClassifier(class_weight='balanced',random_state=42),'RandomForest':RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=42,n_jobs=1),'ExtraTrees':ExtraTreesClassifier(n_estimators=200,class_weight='balanced',random_state=42,n_jobs=1),'GradientBoosting':GradientBoostingClassifier(random_state=42)}
logo=LeaveOneGroupOut();preds={};foldrows=[];prows=[]
for name,est in models.items():
 yp=np.empty(len(y),dtype=object)
 for fold,(tr,te) in enumerate(logo.split(X,y,groups),1):
  assert set(groups[tr]).isdisjoint(set(groups[te]))
  model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),est) if name in ['LogisticRegression','SVM_RBF'] else make_pipeline(SimpleImputer(strategy='median'),est)
  model.fit(X[tr],y[tr]); yp[te]=model.predict(X[te]); b=groups[te][0]
  foldrows.append([name,fold,b,LABEL[b],len(set(groups[tr])),len(te),accuracy_score(y[te],yp[te])])
 pr,rc,f1,_=precision_recall_fscore_support(y,yp,labels=labels,average='macro',zero_division=0)
 acc=accuracy_score(y,yp); cm=confusion_matrix(y,yp,labels=labels)
 prows.append([name,acc,pr,rc,f1,cm.tolist()]);preds[name]=yp
with (OUT/'fold_metrics.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','fold','heldout_bearing','heldout_class','train_bearing_count','test_window_count','window_accuracy']);w.writerows(foldrows)
with (OUT/'model_summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','pooled_window_accuracy','macro_precision','macro_recall','macro_f1','confusion_matrix_labels_healthy_inner_outer']);w.writerows(prows)
with (OUT/'window_features.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['bearing_id','label']+[f'f{i}' for i in range(X.shape[1])]);w.writerows([[g,a,*v] for g,a,v in zip(groups,y,X)])
(OUT/'run_config.json').write_text(json.dumps({'seed':42,'resampling':'scipy.signal.resample_poly(raw,3,16), 64 kHz to 12 kHz anti-aliased','window_samples':12000,'window_seconds':1,'overlap':0,'split':'LeaveOneGroupOut by physical bearing ID','models':list(models)},indent=2)+'\n')
print('SUMMARY',prows, 'windows',len(y),'records',len(recs),flush=True)

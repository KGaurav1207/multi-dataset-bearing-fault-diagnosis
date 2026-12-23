"""Stream, resample and compare sensor-channel feature sets under physical-bearing LOGO."""
import csv,io,subprocess
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly,hilbert
from scipy.stats import skew,kurtosis
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
BASE=Path('/media/shared/iitg_project_data/Paderborn');OUT=Path('experiments_out/paderborn_robustness_v1');OUT.mkdir(parents=True,exist_ok=True)
ids=['K001','K002','K003','K004','K005','K006','KI04','KI14','KI16','KI17','KI18','KI21','KA04','KA15','KA16','KA22','KA30']; labels={b:'healthy' if b.startswith('K0') else 'inner' if b.startswith('KI') else 'outer' for b in ids}
def feat(x):
 x=np.asarray(x,float);x=x-x.mean();r=np.sqrt(np.mean(x*x));s=np.abs(np.fft.rfft(x*np.hanning(len(x))))**2;f=np.fft.rfftfreq(len(x),1/12000);tot=s.sum()+1e-30;p=s/tot;e=np.abs(hilbert(x));bands=[s[(f>=a)&(f<(b if b<6000 else b+1e-9))].sum()/tot for a,b in [(0,500),(500,1000),(1000,2000),(2000,4000),(4000,6000)]]
 return [r,np.std(x),np.sqrt(np.mean(x**4)),np.max(np.abs(x)),np.ptp(x),skew(x),kurtosis(x),np.max(np.abs(x))/(r+1e-30),(f*s).sum()/tot,f[np.argmax(s)],-np.sum(p*np.log(p+1e-30)),*bands,np.sqrt(np.mean(e**2)),kurtosis(e),np.max(e)/(np.sqrt(np.mean(e**2))+1e-30)]
F={c:[] for c in ['vibration_1','phase_current_1','phase_current_2']};y=[];g=[]
for k,b in enumerate(ids,1):
 arc=BASE/(b+'.rar');ms=[z.strip() for z in subprocess.run(['unrar','lb',str(arc)],capture_output=True,text=True,check=True).stdout.splitlines() if z.strip().lower().endswith('.mat')]
 for member in ms:
  z=subprocess.run(['unrar','p','-inul',str(arc),member],stdout=subprocess.PIPE,check=True);o=loadmat(io.BytesIO(z.stdout),squeeze_me=True,struct_as_record=False);root=o[next(a for a in o if not a.startswith('__'))]
  sig={str(q.Name):resample_poly(np.asarray(q.Data,float),3,16) for q in root.Y if str(q.Name) in F}
  n=min(len(a)//12000 for a in sig.values())
  for j in range(n):
   for c in F:F[c].append(feat(sig[c][j*12000:(j+1)*12000]))
   y.append(labels[b]);g.append(b)
 if k%4==0:print('bearings',k,flush=True)
for c in F:F[c]=np.asarray(F[c])
y=np.array(y);g=np.array(g);sets={'vibration':['vibration_1'],'current_phase_1':['phase_current_1'],'current_phase_2':['phase_current_2'],'both_current_phases':['phase_current_1','phase_current_2'],'vibration_plus_current':['vibration_1','phase_current_1','phase_current_2']};models={'SVM_RBF':SVC(class_weight='balanced'),'GradientBoosting':GradientBoostingClassifier(random_state=42)};out=[];labels3=['healthy','inner','outer']
for sn,chs in sets.items():
 xx=np.concatenate([F[c] for c in chs],axis=1)
 for mn,e in models.items():
  pred=np.empty(len(y),object)
  for tr,te in LeaveOneGroupOut().split(xx,y,g):
   assert set(g[tr]).isdisjoint(g[te]);model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),e) if mn=='SVM_RBF' else make_pipeline(SimpleImputer(strategy='median'),e);model.fit(xx[tr],y[tr]);pred[te]=model.predict(xx[te])
  pr,rc,f1,_=precision_recall_fscore_support(y,pred,labels=labels3,average='macro',zero_division=0);out.append([sn,mn,accuracy_score(y,pred),pr,rc,f1,len(y)])
with (OUT/'channel_ablation_summary.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['channel_set','model','accuracy','macro_precision','macro_recall','macro_f1','windows']);w.writerows(out)
print('channel ablations done',len(out),len(y),flush=True)

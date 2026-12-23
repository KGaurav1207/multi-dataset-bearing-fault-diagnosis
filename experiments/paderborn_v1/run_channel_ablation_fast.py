"""Matched vibration/current feature channel ablation using scalar and spectral features."""
import csv,io,subprocess
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from scipy.stats import skew,kurtosis
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
base=Path('/media/shared/iitg_project_data/Paderborn'); out=Path('experiments_out/paderborn_robustness_v1');out.mkdir(exist_ok=True)
ids=['K001','K002','K003','K004','K005','K006','KI04','KI14','KI16','KI17','KI18','KI21','KA04','KA15','KA16','KA22','KA30'];cl=lambda b:'healthy' if b.startswith('K0') else ('inner' if b.startswith('KI') else 'outer')
def feature(x):
 x=np.asarray(x,float);x=x-x.mean();r=np.sqrt(np.mean(x*x));a=np.abs(x);S=np.abs(np.fft.rfft(x*np.hanning(len(x))))**2;f=np.fft.rfftfreq(len(x),1/12000);P=S/(S.sum()+1e-30);return [r,np.std(x),skew(x),kurtosis(x),np.max(a)/(r+1e-30),np.ptp(x),np.sum(f*S)/(S.sum()+1e-30),f[np.argmax(S)],-np.sum(P*np.log(P+1e-30))]+[S[(f>=lo)&(f<hi)].sum()/(S.sum()+1e-30) for lo,hi in [(0,500),(500,1000),(1000,2000),(2000,4000),(4000,6001)]]
channels=['vibration_1','phase_current_1'];D={c:[] for c in channels};y=[];g=[]
for ix,b in enumerate(ids,1):
 arc=base/(b+'.rar');members=[s.strip() for s in subprocess.run(['unrar','lb',str(arc)],capture_output=True,text=True,check=True).stdout.splitlines() if s.strip().lower().endswith('.mat')]
 for m in members:
  z=subprocess.run(['unrar','p','-inul',str(arc),m],stdout=subprocess.PIPE,check=True);q=loadmat(io.BytesIO(z.stdout),squeeze_me=True,struct_as_record=False);root=q[next(k for k in q if not k.startswith('__'))]
  data={str(v.Name):resample_poly(np.asarray(v.Data,float),3,16) for v in root.Y if str(v.Name) in channels};n=min(len(x)//12000 for x in data.values())
  for j in range(n):
   for c in channels:D[c].append(feature(data[c][j*12000:(j+1)*12000]))
   y.append(cl(b));g.append(b)
 if ix%5==0:print('bearing',ix,flush=True)
y=np.array(y);g=np.array(g);sets={'vibration_only':channels[:1],'current_phase_1_only':channels[1:],'vibration_plus_current_phase_1':channels};res=[]
for sn,chs in sets.items():
 X=np.concatenate([np.asarray(D[c]) for c in chs],axis=1)
 for name,model0 in [('GradientBoosting',GradientBoostingClassifier(random_state=42))]:
  pred=np.empty(len(y),object)
  for tr,te in LeaveOneGroupOut().split(X,y,g):
   assert set(g[tr]).isdisjoint(g[te]);model=make_pipeline(StandardScaler(),model0) if name=='SVM_RBF' else model0;model.fit(X[tr],y[tr]);pred[te]=model.predict(X[te])
  pr,rc,f1,_=precision_recall_fscore_support(y,pred,labels=['healthy','inner','outer'],average='macro',zero_division=0);res.append([sn,name,accuracy_score(y,pred),pr,rc,f1])
with (out/'channel_ablation_summary.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['channel_set','model','accuracy','macro_precision','macro_recall','macro_f1']);w.writerows(res)
print('COMPLETE',res,flush=True)

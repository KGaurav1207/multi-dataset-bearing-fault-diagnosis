"""Recording-level channel ablation; each MAT recording is a sample, group split by physical bearing."""
import csv,io,subprocess
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from scipy.stats import skew,kurtosis
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier,RandomForestClassifier
base=Path('/media/shared/iitg_project_data/Paderborn');out=Path('experiments_out/paderborn_robustness_v1');ids=['K001','K002','K003','K004','K005','K006','KI04','KI14','KI16','KI17','KI18','KI21','KA04','KA15','KA16','KA22','KA30']; label=lambda b:'healthy' if b.startswith('K0') else ('inner' if b.startswith('KI') else 'outer')
def f(x):
 x=resample_poly(np.asarray(x,float),3,16);x=x-x.mean();s=np.abs(np.fft.rfft(x*np.hanning(len(x))))**2;freq=np.fft.rfftfreq(len(x),1/12000);ps=s/(s.sum()+1e-30);r=np.sqrt(np.mean(x*x));return [r,np.std(x),skew(x),kurtosis(x),np.max(np.abs(x))/(r+1e-30),np.ptp(x),freq[np.argmax(s)],(freq*s).sum()/(s.sum()+1e-30),-np.sum(ps*np.log(ps+1e-30))]+[s[(freq>=a)&(freq<b)].sum()/(s.sum()+1e-30) for a,b in [(0,500),(500,1000),(1000,2000),(2000,4000),(4000,6001)]]
D={'vibration_1':[],'phase_current_1':[]};y=[];g=[]
for j,b in enumerate(ids,1):
 arc=base/(b+'.rar');ms=[x.strip() for x in subprocess.run(['unrar','lb',str(arc)],capture_output=True,text=True,check=True).stdout.splitlines() if x.strip().endswith('.mat')]
 for m in ms:
  z=subprocess.run(['unrar','p','-inul',str(arc),m],stdout=subprocess.PIPE,check=True);o=loadmat(io.BytesIO(z.stdout),squeeze_me=True,struct_as_record=False);root=o[next(k for k in o if not k.startswith('__'))];d={str(v.Name):v.Data for v in root.Y if str(v.Name) in D}
  for c in D:D[c].append(f(d[c]))
  y.append(label(b));g.append(b)
 if j%5==0:print('processed bearings',j,flush=True)
y=np.array(y);g=np.array(g);models={'GradientBoosting':GradientBoostingClassifier(n_estimators=30,max_depth=2,random_state=42)};res=[]
for channel,X0 in D.items():
 X=np.asarray(X0)
 for name,base_model in models.items():
  pred=np.empty(len(y),object)
  for tr,te in LeaveOneGroupOut().split(X,y,g):
   assert set(g[tr]).isdisjoint(g[te]);m=make_pipeline(StandardScaler(),base_model) if name=='SVM_RBF' else base_model;m.fit(X[tr],y[tr]);pred[te]=m.predict(X[te])
  pr,rc,f1,_=precision_recall_fscore_support(y,pred,labels=['healthy','inner','outer'],average='macro',zero_division=0);res.append([channel,name,accuracy_score(y,pred),pr,rc,f1,len(y),confusion_matrix(y,pred,labels=['healthy','inner','outer']).tolist()])
with (out/'recording_channel_ablation.csv').open('w',newline='') as f0:w=csv.writer(f0);w.writerow(['channel','model','accuracy','macro_precision','macro_recall','macro_f1','recordings','confusion_matrix']);w.writerows(res)
print('DONE',res,flush=True)

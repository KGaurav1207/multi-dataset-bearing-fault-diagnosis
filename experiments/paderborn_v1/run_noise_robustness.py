"""Recording-level AWGN test: clean training; noisy held-out physical-bearing recordings."""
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
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
base=Path('/media/shared/iitg_project_data/Paderborn');out=Path('experiments_out/paderborn_robustness_v1');ids=['K001','K002','K003','K004','K005','K006','KI04','KI14','KI16','KI17','KI18','KI21','KA04','KA15','KA16','KA22','KA30']; label=lambda b:'healthy' if b.startswith('K0') else ('inner' if b.startswith('KI') else 'outer')
def feat(raw):
 x=resample_poly(np.asarray(raw,float),3,16);x=x-x.mean();s=np.abs(np.fft.rfft(x*np.hanning(len(x))))**2;f=np.fft.rfftfreq(len(x),1/12000);p=s/(s.sum()+1e-30);r=np.sqrt(np.mean(x*x));return [r,np.std(x),skew(x),kurtosis(x),np.max(np.abs(x))/(r+1e-30),np.ptp(x),f[np.argmax(s)],(f*s).sum()/(s.sum()+1e-30),-np.sum(p*np.log(p+1e-30))]+[s[(f>=a)&(f<b)].sum()/(s.sum()+1e-30) for a,b in [(0,500),(500,1000),(1000,2000),(2000,4000),(4000,6001)]]
clean=[];noisy={sn:[] for sn in [20,10,0]};y=[];g=[];k=0
for b in ids:
 arc=base/(b+'.rar');ms=[x.strip() for x in subprocess.run(['unrar','lb',str(arc)],capture_output=True,text=True,check=True).stdout.splitlines() if x.strip().endswith('.mat')]
 for m in ms:
  z=subprocess.run(['unrar','p','-inul',str(arc),m],stdout=subprocess.PIPE,check=True);o=loadmat(io.BytesIO(z.stdout),squeeze_me=True,struct_as_record=False);root=o[next(j for j in o if not j.startswith('__'))];raw=np.asarray(next(v.Data for v in root.Y if str(v.Name)=='vibration_1'),float);clean.append(feat(raw));x=raw-raw.mean();power=np.mean(x*x)
  for sn in noisy:
   rng=np.random.default_rng(101+k*11+sn);noise=rng.normal(0,np.sqrt(power/(10**(sn/10))),size=x.size);noisy[sn].append(feat(x+noise))
  y.append(label(b));g.append(b);k+=1
 if len(y)%400==0:print('recordings',len(y),flush=True)
clean=np.asarray(clean);noisy={a:np.asarray(b) for a,b in noisy.items()};y=np.array(y);g=np.array(g);mods={'LogisticRegression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42)),'SVM_RBF':make_pipeline(StandardScaler(),SVC(class_weight='balanced')),'GradientBoosting':GradientBoostingClassifier(n_estimators=40,max_depth=2,random_state=42),'RandomForest':RandomForestClassifier(n_estimators=80,max_depth=12,class_weight='balanced',random_state=42,n_jobs=1)};res=[]
for name,model in mods.items():
 for sn,Xtest in [('clean',clean),*noisy.items()]:
  pred=np.empty(len(y),object)
  for tr,te in LeaveOneGroupOut().split(clean,y,g):
   assert set(g[tr]).isdisjoint(g[te]);model.fit(clean[tr],y[tr]);pred[te]=model.predict(Xtest[te])
  pr,rc,f1,_=precision_recall_fscore_support(y,pred,labels=['healthy','inner','outer'],average='macro',zero_division=0);res.append([name,sn,accuracy_score(y,pred),pr,rc,f1,1360,confusion_matrix(y,pred,labels=['healthy','inner','outer']).tolist()])
with (out/'noise_robustness_recording_level.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['model','snr_db','accuracy','macro_precision','macro_recall','macro_f1','heldout_recordings','confusion_matrix']);w.writerows(res)
print('NOISE DONE',res,flush=True)

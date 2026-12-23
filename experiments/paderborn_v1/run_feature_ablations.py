"""Fixed-default physical-bearing LOGO feature-family ablations."""
import csv
from pathlib import Path
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,GradientBoostingClassifier
p=Path('experiments_out/paderborn_grouped_v1');o=Path('experiments_out/paderborn_robustness_v1');o.mkdir(parents=True,exist_ok=True)
r=list(csv.DictReader((p/'window_features.csv').open()));X=np.array([[float(x[f'f{i}']) for i in range(19)] for x in r]);y=np.array([x['label'] for x in r]);g=np.array([x['bearing_id'] for x in r]); labels=['healthy','inner','outer']
fams={'time_domain':list(range(8)),'frequency_domain':list(range(8,16)),'envelope':list(range(16,19)),'all_features':list(range(19))}
models={'LogisticRegression':LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42),'SVM_RBF':SVC(class_weight='balanced'),'DecisionTree':DecisionTreeClassifier(class_weight='balanced',random_state=42),'RandomForest':RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=42,n_jobs=1),'ExtraTrees':ExtraTreesClassifier(n_estimators=200,class_weight='balanced',random_state=42,n_jobs=1),'GradientBoosting':GradientBoostingClassifier(random_state=42)}
out=[]; per=[]
for fam,ix in fams.items():
 for name,e in models.items():
  pred=np.empty(len(y),dtype=object)
  for tr,te in LeaveOneGroupOut().split(X,y,g):
   assert set(g[tr]).isdisjoint(set(g[te]))
   pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),e) if name in ['LogisticRegression','SVM_RBF'] else make_pipeline(SimpleImputer(strategy='median'),e)
   pipe.fit(X[tr][:,ix],y[tr]);pred[te]=pipe.predict(X[te][:,ix])
  pr,rc,f1,_=precision_recall_fscore_support(y,pred,labels=labels,average='macro',zero_division=0);cm=confusion_matrix(y,pred,labels=labels)
  out.append([fam,name,accuracy_score(y,pred),pr,rc,f1,cm.tolist()])
  for b in sorted(set(g)):
   z=g==b;per.append([fam,name,b,y[z][0],accuracy_score(y[z],pred[z]),int(z.sum())])
with (o/'feature_ablation_summary.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['feature_family','model','accuracy','macro_precision','macro_recall','macro_f1','confusion_matrix']);w.writerows(out)
with (o/'feature_ablation_by_bearing.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['feature_family','model','bearing_id','class','accuracy','windows']);w.writerows(per)
print('ablations',len(out),'per-bearing',len(per),flush=True)

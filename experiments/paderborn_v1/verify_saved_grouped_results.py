"""Re-fit deterministic LOGO models from saved features and emit predictions/bearing metrics."""
import csv
from pathlib import Path
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,GradientBoostingClassifier
p=Path('experiments_out/paderborn_grouped_v1'); rows=list(csv.DictReader((p/'window_features.csv').open()))
g=np.array([r['bearing_id'] for r in rows]); y=np.array([r['label'] for r in rows]); X=np.array([[float(r[f'f{i}']) for i in range(19)] for r in rows]); labels=['healthy','inner','outer']
models={'LogisticRegression':LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42),'SVM_RBF':SVC(class_weight='balanced'),'DecisionTree':DecisionTreeClassifier(class_weight='balanced',random_state=42),'RandomForest':RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=42,n_jobs=1),'ExtraTrees':ExtraTreesClassifier(n_estimators=200,class_weight='balanced',random_state=42,n_jobs=1),'GradientBoosting':GradientBoostingClassifier(random_state=42)}
pr=[]; br=[]
for name,e in models.items():
 yp=np.empty(len(y),dtype=object)
 for tr,te in LeaveOneGroupOut().split(X,y,g):
  assert set(g[tr]).isdisjoint(set(g[te]))
  pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),e) if name in ['LogisticRegression','SVM_RBF'] else make_pipeline(SimpleImputer(strategy='median'),e)
  pipe.fit(X[tr],y[tr]);yp[te]=pipe.predict(X[te])
 for i in range(len(y)):pr.append([name,g[i],y[i],yp[i]])
 for bid in sorted(set(g)):
  ix=g==bid; prec,rec,f1,_=precision_recall_fscore_support(y[ix],yp[ix],labels=labels,average='macro',zero_division=0)
  br.append([name,bid,y[ix][0],len(y[ix]),accuracy_score(y[ix],yp[ix]),prec,rec,f1])
with (p/'window_predictions.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','bearing_id','true_label','predicted_label']);w.writerows(pr)
with (p/'bearing_metrics.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','bearing_id','class','window_count','accuracy','macro_precision','macro_recall','macro_f1']);w.writerows(br)
print('saved',len(pr),'predictions',len(br),'bearing metrics')

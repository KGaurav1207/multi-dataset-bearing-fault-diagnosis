"""Nested StratifiedGroupKFold model selection inside leave-one-bearing-out outer folds."""
import csv
from pathlib import Path
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import LeaveOneGroupOut,StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score,accuracy_score,precision_recall_fscore_support,confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,GradientBoostingClassifier
p=Path('experiments_out/paderborn_grouped_v1'); out=Path('experiments_out/paderborn_grouped_nested_v2');out.mkdir(parents=True,exist_ok=True)
r=list(csv.DictReader((p/'window_features.csv').open()));groups=np.array([x['bearing_id'] for x in r]);y=np.array([x['label'] for x in r]);X=np.array([[float(x[f'f{i}']) for i in range(19)] for x in r]); labels=['healthy','inner','outer']
def candidates():
 return {'LogisticRegression':[LogisticRegression(C=c,max_iter=2000,class_weight='balanced',random_state=42) for c in [.1,1]],'SVM_RBF':[SVC(C=c,class_weight='balanced') for c in [1,10]],'DecisionTree':[DecisionTreeClassifier(max_depth=d,class_weight='balanced',random_state=42) for d in [None,20]],'RandomForest':[RandomForestClassifier(n_estimators=100,max_depth=d,class_weight='balanced',random_state=42,n_jobs=1) for d in [None,20]],'ExtraTrees':[ExtraTreesClassifier(n_estimators=100,max_depth=d,class_weight='balanced',random_state=42,n_jobs=1) for d in [None,20]],'GradientBoosting':[GradientBoostingClassifier(n_estimators=n,max_depth=2,random_state=42) for n in [50,100]]}
outer=LeaveOneGroupOut(); allpred=[]; innerlogs=[];summ=[]
for name,cs in candidates().items():
 yp=np.empty(len(y),dtype=object)
 for fold,(tr,te) in enumerate(outer.split(X,y,groups),1):
  assert set(groups[tr]).isdisjoint(set(groups[te]))
  sg=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=100+fold)
  scores=[]
  for ci,cand in enumerate(cs):
   vals=[]
   for it,iv in sg.split(X[tr],y[tr],groups[tr]):
    assert set(groups[tr][it]).isdisjoint(set(groups[tr][iv]))
    pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),clone(cand)) if name in ['LogisticRegression','SVM_RBF'] else make_pipeline(SimpleImputer(strategy='median'),clone(cand))
    pipe.fit(X[tr][it],y[tr][it]); pred=pipe.predict(X[tr][iv]); vals.append(f1_score(y[tr][iv],pred,labels=labels,average='macro',zero_division=0))
   scores.append(float(np.mean(vals)));innerlogs.append([name,fold,ci,repr(cand.get_params()),*vals,float(np.mean(vals))])
  best=int(np.argmax(scores));pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),clone(cs[best])) if name in ['LogisticRegression','SVM_RBF'] else make_pipeline(SimpleImputer(strategy='median'),clone(cs[best]))
  pipe.fit(X[tr],y[tr]);yp[te]=pipe.predict(X[te]);summ.append([name,fold,groups[te][0],len(set(groups[tr])),len(te),best,scores[best],accuracy_score(y[te],yp[te])])
  if fold%5==0:print(name,'outer',fold,flush=True)
 for i in range(len(y)):allpred.append([name,groups[i],y[i],yp[i]])
 pr,rc,f1,_=precision_recall_fscore_support(y,yp,labels=labels,average='macro',zero_division=0);cm=confusion_matrix(y,yp,labels=labels)
 with (out/'summary.csv').open('a',newline='') as f:
  w=csv.writer(f)
  if f.tell()==0:w.writerow(['model','accuracy','macro_precision','macro_recall','macro_f1','confusion_matrix'])
  w.writerow([name,accuracy_score(y,yp),pr,rc,f1,cm.tolist()])
with (out/'folds.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','outer_fold','heldout_bearing','train_bearing_count','test_windows','selected_candidate_index','inner_mean_macro_f1','outer_accuracy']);w.writerows(summ)
with (out/'inner_scores.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','outer_fold','candidate_index','params','inner_fold1_macro_f1','inner_fold2_macro_f1','inner_fold3_macro_f1','mean']);w.writerows(innerlogs)
with (out/'predictions.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','bearing_id','true_label','predicted_label']);w.writerows(allpred)
print('NESTED DONE',flush=True)

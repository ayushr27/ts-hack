import warnings, glob, os
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.impute import KNNImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier

train=pd.read_csv('train.csv'); test=pd.read_csv('test.csv')
X=train.drop(['CoilID','Y'],axis=1); y=train['Y'].astype(int).to_numpy()
Xt=test.drop(['CoilID'],axis=1); coil=test['CoilID'].to_numpy()
cid2i={int(c):i for i,c in enumerate(coil)}
ratio=(y==0).sum()/(y==1).sum()
feats=list(X.columns)

imp=KNNImputer(n_neighbors=5)
Xi=pd.DataFrame(imp.fit_transform(X),columns=feats)
Xti=pd.DataFrame(imp.transform(Xt),columns=feats)

TOP_POS=['X13','X10','X32','X30','X31','X29','X33','X4','X7','X8','X9','X5','X6','X24']
TOP_NEG=['X36','X35','X34','X37','X15','X41','X42','X49','X38','X22']
def fe(df,fit):
    o=df.copy()
    for p,n in [('X13','X36'),('X10','X35'),('X32','X34'),('X30','X37'),('X31','X15'),('X29','X41'),('X33','X38'),('X7','X42')]:
        o[f'{p}_{n}']=df[p]/(df[n].abs()+1e-6)
    o['ps']=df[TOP_POS].sum(1); o['ns']=df[TOP_NEG].sum(1); o['sig']=o['ps']-o['ns']
    m=fit.mean(); s=fit.std().replace(0,1); d=pd.Series(0.,index=feats); d[TOP_POS]=1; d[TOP_NEG]=-1
    z=(df[feats]-m[feats])/s[feats]; o['zd']=(z*d).sum(1)
    return o
Xe=fe(Xi,Xi); Xte=fe(Xti,Xi)

def models(r,sd):
    M={}
    for i,(dp,lr,l2) in enumerate([(4,0.05,3),(5,0.04,5),(6,0.03,7)]):
        M[f'cat{i}']=CatBoostClassifier(iterations=500,depth=dp,learning_rate=lr,l2_leaf_reg=l2,class_weights=[1,r],random_seed=sd+i,verbose=False,allow_writing_files=False)
    for i,(dp,lv,lr,mul) in enumerate([(4,15,0.03,1),(5,31,0.025,2),(6,63,0.02,4)]):
        M[f'lgb{i}']=LGBMClassifier(n_estimators=600,max_depth=dp,num_leaves=lv,learning_rate=lr,scale_pos_weight=r*mul,subsample=0.8,colsample_bytree=0.7,random_state=sd+i,verbose=-1)
    for i,(dp,lr,mul) in enumerate([(3,0.03,1),(4,0.025,2),(4,0.02,4)]):
        M[f'xgb{i}']=XGBClassifier(n_estimators=500,max_depth=dp,learning_rate=lr,scale_pos_weight=r*mul,reg_alpha=0.5,reg_lambda=2,subsample=0.8,colsample_bytree=0.7,random_state=sd+i,verbosity=0)
    M['hgb']=HistGradientBoostingClassifier(class_weight='balanced',max_iter=500,max_depth=4,learning_rate=0.03,random_state=sd)
    M['brf']=BalancedRandomForestClassifier(n_estimators=600,max_depth=8,sampling_strategy='auto',replacement=True,bootstrap=False,random_state=sd,n_jobs=-1)
    M['et']=ExtraTreesClassifier(class_weight='balanced_subsample',n_estimators=600,max_depth=10,random_state=sd,n_jobs=-1)
    return M

kf=StratifiedKFold(5,shuffle=True,random_state=42)
oof=np.zeros(len(y)); tp=np.zeros(len(coil))
for tr,va in kf.split(Xe,y):
    rl=(y[tr]==0).sum()/(y[tr]==1).sum()
    M=models(rl,0); fo=np.zeros(len(va)); ft=np.zeros(len(coil))
    for nm,m in M.items():
        m.fit(Xe.iloc[tr].values,y[tr])
        fo+=m.predict_proba(Xe.iloc[va].values)[:,1]; ft+=m.predict_proba(Xte.values)[:,1]
    oof[va]=fo/len(M); tp+=ft/len(M)
tp/=5
print(f'Ensemble OOF AUC={roc_auc_score(y,oof):.4f} AP={average_precision_score(y,oof):.4f}')

# External rankings
def recon(pfx):
    fs=glob.glob('winner_'+pfx+'_k*.csv')+glob.glob('submissions/sub_'+pfx+'_k*.csv')
    fs=sorted(set(fs),key=lambda p:int(p.rsplit('_k',1)[-1].split('.')[0]))
    if not fs: return None
    mk=np.full(len(coil),1e9)
    for f in fs:
        k=int(f.rsplit('_k',1)[-1].split('.')[0]); d=pd.read_csv(f)
        for c in d.loc[d['Y']==1,'CoilID']:
            i=cid2i.get(int(c))
            if i is not None and k<mk[i]: mk[i]=k
    return -mk
exts={p:recon(p) for p in ['ss10','ss15','ss20']}
exts={k:v for k,v in exts.items() if v is not None}

# Rank-average my ensemble + externals (focus: top precision)
def R(v): return rankdata(v)/len(v)
sigs=[R(tp)]+[R(v) for v in exts.values()]
fuse=np.mean(sigs,axis=0)
order=np.argsort(fuse)[::-1]

os.makedirs('BEST_submissions',exist_ok=True)
for k in [13,14,15,16,17,18,19,20,21,22,24,26,30]:
    pred=np.zeros(len(coil),int); pred[order[:k]]=1
    pd.DataFrame({'CoilID':coil,'Y':pred}).to_csv(f'BEST_submissions/sub_PRECISE_k{k:03d}.csv',index=False)
# default
pred=np.zeros(len(coil),int); pred[order[:18]]=1
pd.DataFrame({'CoilID':coil,'Y':pred}).to_csv('expected_submission.csv',index=False)

print('\nTop-22 most-confident defect picks (CoilID : fused score):')
for i in range(22):
    j=order[i]
    print(f'  {i+1:2d}. CoilID={coil[j]:5d}  score={fuse[j]:.4f}')
print('\nWrote sub_PRECISE_k013..030 + expected_submission.csv (top-18)')

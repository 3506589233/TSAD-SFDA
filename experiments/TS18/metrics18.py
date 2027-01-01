from pathlib import Path
import sys,numpy as np,pandas as pd
from sklearn.metrics import precision_recall_curve,average_precision_score,roc_auc_score,f1_score
from scipy.stats import rankdata
metrics=['best_f1','macro_f1','ap','auroc']
def labels(m):
 y=np.loadtxt(Path('D:/Datasets/DACAD/SMD_label')/(m+'.txt'))
 c=np.r_[0,y.cumsum()]
 return (c[100:-1]>c[:-101]).astype(int)
def measure(y,x,frozen):
 assert len(x)==len(y)==len(frozen) and np.isfinite(x).all()
 n=len(y);i=np.arange(n)
 def top(p):return np.lexsort((i,-p)).argsort()<n//10
 a=top(frozen);b=top(x);h=np.quantile(frozen,.9)
 r=(rankdata(x)-.5)/n
 row=dict(cutoff=h,mean=float(x.mean()),shift=float((x-frozen).mean()),rank_movement=float(np.abs(r-(rankdata(frozen)-.5)/n).mean()))
 for k,t in enumerate(['normal','anomaly']):
  j=y==k
  row[t+'_n']=int(j.sum())
  if j.any():row.update({t+'_score':x[j].mean(),t+'_rank':r[j].mean(),t+'_delta':(x-frozen)[j].mean(),t+'_above_cutoff':(x[j]>h).mean(),t+'_top':b[j].mean()})
 e=a&(y==1)
 row.update(anomaly_high_n=e.sum(),exits=(e&~b).sum(),exit_rate=(~b[e]).mean() if e.any() else np.nan)
 if len(np.unique(y))==2:
  p,q,v=precision_recall_curve(y,x);f=2*p*q/np.maximum(p+q,1e-30)
  j=f[:-1].argmax();h=v[j]
  row.update(threshold=float(h),best_f1=f[j],macro_f1=f1_score(y,x>h,average='macro'),ap=average_precision_score(y,x),auroc=roc_auc_score(y,x))
 return row
def factorial(x):
 import itertools
 vals=[]
 for src,z in x.groupby('source'):
  for (m,s,t),d in z.groupby(['target','seed','step']):
   assert len(d)==8 and len(d.drop_duplicates(['rec','share','filter']))==8
   for n in (1,2,3):
    for factors in itertools.combinations(['rec','share','filter'],n):
     w=np.prod(2*d[list(factors)].values-1,axis=1)/2**(3-n)
     vals.append(dict(source=src,target=m,seed=s,step=t,effect='*'.join(factors),**{k:w@d[k] for k in metrics}))
 return pd.DataFrame(vals)


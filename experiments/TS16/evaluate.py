from remote import verify
from base9 import *
from post.tables import summarize,METRICS
from diag.signals import Diagnostics
import pandas as pd
from scipy.stats import rankdata
sys.path[:0]=['../TS7/eval','../TS5_v2/post']
import post7,metrics5
out=Path('analysis')
def evaluate():
 verify()
 p=read('plan.json')
 for k,files in p['selectors'].items():
  for f,h in files.items():assert sha(Path('local')/k/f)==h
 write('gate.json',dict(seal=sha('seal.json'),time=time.time()))
 out.mkdir(exist_ok=True)
 rows=[];D=Diagnostics()
 for k in keys:
  m,s=k.split('/seed');s=int(s)
  y=np.load(Path('../TS1/local_private/target_labels')/(m+'.npy')).ravel()
  c=np.r_[0,y.cumsum()];w=(c[100:-1]>c[:-101]).astype(int)
  z=np.load(Path('results')/k/'scores.npz')
  for g,x in z.items():
   a=post7._compute_score_metrics(w,x);b=metrics5._independent_metrics(w,x)
   error=max(abs(a[t]-b[t]) for t in METRICS)
   assert error<1e-10
   name,rep=g.rsplit('_',1) if 'Match' in g else (g,1)
   rows.append(dict(machine=m,seed=s,group=name,rep=int(rep),**{t:a[t] for t in METRICS},threshold=a['best_threshold'],error=error))
  d=Path('local')/k;signals=dict(np.load(d/'signals.npz'));pools=dict(np.load(d/'pools.npz'))
  prob=signals.pop('p');rank=signals.pop('rank')
  for t in ['DP','Cos']:
   signals[t]=sum(rankdata(signals[h+t]) for h in ['Mask','Noise'])/(2*len(w))
  D.add(m,s,w,prob,rank,signals,pools)
  print(k,flush=True)
 df=pd.DataFrame(rows);df.to_csv(out/'runs.csv',index=False)
 summarize(df,out);D.save(out)
 print(len(df),df.error.max())
if __name__=='__main__':evaluate()

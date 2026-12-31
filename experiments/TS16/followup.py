"""Post-seal diagnostics only."""
from base9 import *
import pandas as pd
a=Path('analysis')
assert read('gate.json')['seal']==sha('seal.json')
l=pd.read_csv(a/'signals_layers.csv')
l=l[l.machine!='machine-1-7'].copy()
l['normal_share']=l.n_neg/l.n
l.loc[l.n_valid==0,'normal_share']=np.nan
u=l.groupby(['signal','machine','seed'])[['auroc','average_precision','normal_share']].mean()
v=u.groupby(['signal','machine']).mean().groupby('signal').mean()
v['valid_layers']=l.groupby('signal').n_valid.sum()
v.to_csv(a/'layers_six.csv')
rows=[]
for k in keys:
 m,s=k.split('/seed');y=np.load(Path('../TS1/local_private/target_labels')/(m+'.npy')).ravel()
 w=np.lib.stride_tricks.sliding_window_view(y,100)[:-1].max(axis=1)
 d=Path('local')/k;pool=np.load(d/'pools.npz');z=np.load(Path('results')/k/'scores.npz')
 for g,b in [('TPr','TP'),('TP','TPr')]:
  ids=np.setdiff1d(pool[g],pool[b])
  for label in (0,1):
   i=ids[w[ids]==label]
   p=z['NH_'+g][i];q=z['NH_'+b][i]
   rows.append(dict(machine=m,seed=s,only=g,anomaly=label,n=len(i),score_change=(p-q).mean() if len(i) else None,lower=(p<q).mean() if len(i) else None))
df=pd.DataFrame(rows);df.to_csv(a/'exclusive.csv',index=False)
print(df.query("machine!='machine-1-7'").groupby(['only','anomaly'])[['n','score_change','lower']].mean())
print(df.query("machine=='machine-1-4' and only=='TPr'"))
print(v.loc['Pr'])

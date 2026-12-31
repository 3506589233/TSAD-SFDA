from base9 import *
import pandas as pd
from post.tables import METRICS,PAIRS,SCOPES
from sklearn.metrics import precision_recall_curve, f1_score
a=Path('analysis')
def t(f):return pd.read_csv(a/(f+'.csv'))
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-12,rtol=0)
assert read('gate.json')['seal']==sha('seal.json')
df=t('runs');assert len(df)==819
cols=list(METRICS)
x=df.groupby(['machine','seed','group'])[cols].mean()
ma=x.groupby(['machine','group']).mean()
eq(ma,t('machine').set_index(['machine','group']).loc[ma.index,cols])
pairs=t('paired').set_index(['scope','group','base','metric'])
summary=t('summary').set_index(['scope','group'])
units=[]
for g,b in PAIRS:
 v=x.xs(g,level='group')-x.xs(b,level='group')
 units.append(v.reset_index().assign(group=g,base=b,ap_outcome=np.where(abs(v.ap)<=1e-12,'tie',np.where(v.ap>0,'win','loss'))))
 for scope,ms in SCOPES.items():
  u=v.loc[list(ms)]
  for c in cols:
   r=pairs.loc[scope,g,b,c]
   eq([u[c].mean(),u[c].min(),(u[c]>1e-12).sum()],[r.delta,r.worst_unit_delta,r.unit_wins])
for scope,ms in SCOPES.items():
 avg=ma.loc[list(ms)].groupby('group').mean()
 eq(avg,summary.loc[scope].loc[avg.index,cols])
pd.concat(units).to_csv(a/'paired_units.csv',index=False)
layers=t('signals_layers')
assert len(layers)==21*20*layers.signal.nunique()
for k in keys:
 m,s=k.split('/seed');s=int(s)
 d=Path('local')/k;rank=np.load(d/'signals.npz')['rank'];Q=np.load(d/'pools.npz')['Q']
 values=layers.query("machine==@m and seed==@s and signal=='Pr'").sort_values('stratum')
 eq(values.n,np.bincount(rank[Q]*50//len(rank),minlength=50)[30:])
 y=np.load(Path('../TS1/local_private/target_labels')/(m+'.npy')).ravel()
 w=np.lib.stride_tricks.sliding_window_view(y,100)[:-1].max(axis=1)
 z=np.load(Path('results')/k/'scores.npz')
 for g in ['NH_TP','NH_TPr']:
  p,r,h=precision_recall_curve(w,z[g]);f=2*p*r/np.maximum(p+r,1e-20)
  b=h[np.argmax(f)];row=df.query('machine==@m and seed==@s and group==@g').iloc[0]
  eq([b,f.max(),f1_score(w,z[g]>b,average='macro')],[row.threshold,row.best_f1,row.macro_f1])
print('verified',len(df),df.error.max(),len(pairs))

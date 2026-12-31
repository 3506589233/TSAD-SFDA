from design import *
import pandas as pd
def tab(s):return pd.read_csv('analysis/'+s+'.csv')
r=tab('runs');s=tab('summary').query("scope=='six'").set_index('group')
m=r[r.machine!='machine-1-7'].pivot(index=['machine','seed'],columns='group',values='ap')
def diff(g,b='HH',side='_D'):return m[g+side]-m[b+side]
from itertools import product
p=check();q=read('original_plan.json')
assert q['groups']==p['groups'] and q['code']['choose.py']==p['code']['choose.py']
assert read('analysis/gate.json')['time']>read('seal.json')['time']
for f,h in read('seal.json')['files'].items():assert sha(f)==h
t=tab('summary');y=tab('paired')
maxerr=0
for met in ['ap','auroc','best_f1','macro_f1']:
 z=r.pivot(index=['machine','seed'],columns='group',values=met)
 assert not z.isna().any().any()
 for scope,frame in [('six',z.drop('machine-1-7')),('seven',z),('m7',z.loc[['machine-1-7']])]:
  v=frame.groupby(level=0).mean().mean()
  u=t[t.scope==scope].set_index('group')
  assert v.index.difference(u.index).empty
  maxerr=max(maxerr,(v-u[met]).abs().max())
  w=y[(y.scope==scope)&(y.metric==met)]
  d=frame[w.group].values-frame[w.base].values
  maxerr=max(maxerr,abs(d.mean(0)-w.delta.values).max(),abs(d.min(0)-w.worst_unit_delta.values).max())
  assert np.array_equal((d>1e-12).sum(0),w.unit_wins.values)
assert maxerr<1e-12
rows=[]
for side in ['','_D']:
 for t0 in ['','_cold']:
  for b in ['shared','perchan','rate','chan']:
   effect=diff(b+'Full'+t0,b+'Fill'+t0,side)-diff('tenFull'+t0,'tenFill'+t0,side)
   rows.append(dict(side=side or 'UU',temperature=.01 if t0 else .1,mask=b,interaction=effect.mean(),**{str(i):v for i,v in effect.groupby(level=1).mean().items()}))
pd.DataFrame(rows).to_csv('analysis/interactions.csv',index=False)
a=tab('audit')
re=[read(f)['reload_error'] for f in Path('results').rglob('*.json') if 'reload_error' in read(f)]
assert len(re)==sum(a.replay_max_mean>=.005)
write('analysis/verified.json',dict(aggregate_error=maxerr,metric_error=r.error.max(),runs=len(r),reload_error=re))
print(maxerr,rows[0],rows[8])
print(s.loc[['tenFull_D','tenFill_D','sharedFill_D','sharedFull_D','chanFull_D','chanFill_D','tenFull_cold_D','tenFill_cold_D','sharedFull_cold_D','sharedFill_cold_D','chanFull_cold_D','chanFill_cold_D'],'ap'])
print(tab('summary').query("group in ['chanFill_NH_D','D60','HH_D']").round(5))

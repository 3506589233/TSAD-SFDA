"""Public metrics, including companion tables for regenerated controls."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from post import eval21 as e

out=Path('analysis')
keys=['dataset','source','target','seed']
metrics=e.METRICS
def write(df,name):df.to_csv(out/(name+'.csv'),index=False,na_rep='NA')
def read(name):return pd.read_csv(out/(name+'.csv'),float_precision='round_trip')
def branch(x):
 k=x[x.group=='AR'][keys]
 y=x.merge(k,on=keys,validate='many_to_one')
 y=y[~y.group.isin(['Frozen','F0'])].copy()
 y['actual']=y.group
 y['group']=y.group.replace({'00r':'00','A0r':'A0','S0r':'S0'})
 y=y.sort_values('actual').drop_duplicates(keys+['group'],keep='last')
 assert len(y)==57*11
 for row in y.itertuples():
  assert (row.source,row.target) in e.BRANCH_ROUTES
 return y
def summarize(x,cols):
 rows=[]
 for ds,frame in x.groupby('dataset'):
  for src,sub in frame.groupby('source'):
   for label,z in ([('all',sub)] if ds=='Boiler' else [('seven',sub[sub.target.str.startswith('machine-1')]),('common3',sub[sub.target.str.startswith('machine-2')])]):
    if len(z):rows.append(z.groupby('group')[cols].mean().reset_index().assign(dataset=ds,source=src,scope=label,tasks=z.target.nunique()))
  if ds=='Boiler':rows.append(frame.groupby('group')[cols].mean().reset_index().assign(dataset=ds,source='all',scope='six',tasks=6))
 return pd.concat(rows)
def supplement():
 x=read('runs');b=read('branch_runs');d=read('branch_diagnostics')
 assert len(x)==1440 and x[metrics].notna().all().all()
 write(summarize(b,metrics),'branch_summary')
 write(summarize(d,e.DIAG_PAIR_FIELDS),'branch_diag_summary')
 hist=pd.read_csv('../TS20/runs.csv',float_precision='round_trip')
 plan=json.loads(Path('plan.json').read_text())
 rev={v:k for k,v in plan['aliases'].items()}
 # Historical G60 and UU endpoints must come from the same TS20 NH cache.
 g60=hist[hist.group.isin(['F_G60_0','J_G60_0','F_UU_0','J_UU_0'])].copy()
 g60=g60.merge(read('scopes')[['dataset']].drop_duplicates(),on='dataset')
 write(g60[keys+['group']+metrics],'ts20_pool')
 hist=hist[hist.group.isin(rev)].copy();hist.group=hist.group.map(rev)
 k=keys+['group'];cols=metrics+['threshold']
 diff=(hist.set_index(k)[cols]-x.set_index(k)[cols].loc[hist.set_index(k).index]).abs()
 assert len(diff)==675 and diff.max().max()<1e-12
 print('TS20 check',diff.max().to_dict())
 ref=pd.read_csv('../TS20/dacadr.csv').query('available==True')
 tasks=x[keys[:3]].drop_duplicates()
 ref=tasks.merge(ref[keys[:3]+['protocol']+metrics],on=keys[:3],how='left',validate='1:1')
 assert ref.ap.count()==7
 write(ref,'dacadr')
 rows=[]
 for ds,a,c in [('SMD','machine-1-1','machine-2-1'),('MSL','F-5','C-1')]:
  z=x[x.dataset==ds].pivot(index=['source','target','seed'],columns='group',values=metrics)
  for t in sorted(set(z.loc[a].index.get_level_values(0))&set(z.loc[c].index.get_level_values(0))):
   for left,right in [('00','Frozen'),('A0','00'),('A0','Frozen')]:
    for m in metrics:
     v=z[m][left]-z[m][right]
     for seed in plan['seeds']:
      aa=v.loc[(a,t,seed)];cc=v.loc[(c,t,seed)]
      rows.append([ds,t,seed,left+'-'+right,m,a,c,aa,cc,cc-aa])
 y=pd.DataFrame(rows,columns=['dataset','target','seed','effect','metric','src1','src2','gain1','gain2','change'])
 write(y,'source_pairs')
 z=y.groupby(['dataset','target','effect','metric','src1','src2'],as_index=False)[['gain1','gain2','change']].mean()
 z['reversal']=z.gain1*z.gain2<0
 write(z,'source_change')
if __name__=='__main__':
 import sys
 if '--supplement' not in sys.argv:
  ctx=e.run(Path('.'))
  for field in ['runs','diagnostics']:
   x=ctx[field+'_full']
   write(branch(x),'branch_'+field)
   write(x[x.group.isin(e.R_GROUPS)],'replayed_'+field)
 supplement()

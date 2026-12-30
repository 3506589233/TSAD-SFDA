import pandas as pd,numpy as np
from protocol import *
def load(n):return pd.read_csv('analysis/'+n+'.csv')
s=load('summary').query("scope=='six'").set_index('group')
p=load('paired').query("scope=='six' and metric=='ap'").set_index(['left','right'])
r=load('runs');d=load('diagnostics').query("machine!='machine-1-7'").copy()
d['ratio']=d.trace/d.raw_trace
a=d.groupby('group').mean(numeric_only=True)
from job import jobs
metrics=['best_f1','macro_f1','ap','auroc']
full=load('diagnostics')
gate=read('analysis/gate.json')
assert read('screen.json')['time']<read('combine.json')['time']<read('confirm.json')['time']<read('seal.json')['time']<gate['time']
for f,k in [('seal.json','seal'),('confirm.json','decision'),('plan.json','plan'),('evaluate.py','evaluation'),('post/summarize.py','tables')]:
 assert sha(f)==gate[k]
assert len(r)==1064 and len(full)==728
cov=pd.DataFrame(read('coverage.json'))
e=full.query("group=='HH'").merge(cov,on=['machine','seed'])
for name in ['coverage','repeat']:assert np.allclose(e[name+'_x'],e[name+'_y'])
for row in full.itertuples():
 assert row.recovery_steps>0 and row.align_steps==200
 if row.group in ['Official','Corrected']:assert row.recovery_steps==15498 and row.visits==40*row.slots
 if row.group=='Valid':assert row.skipped_steps==1
 if row.group in ['warmGrad','jointGrad']:assert row.feedback_grad>0
 if row.group in ['warm','joint']:assert row.feedback_grad==0
for g in r.group.unique():
 t=r[r.group==g]
 assert len(t)==(7 if g in V and g not in core else 21)
err=0
for row in load('summary').itertuples():
 ms={'six':[m for m in machines if not m.endswith('7')],'seven':machines,'m7':machines[5:6]}[row.scope]
 b=r[(r.group==row.group)&r.machine.isin(ms)]
 assert len(ms)==row.n_machines and len(b)==row.n_cells
 for met in metrics:
  val=np.mean([b[b.machine==m][met].mean() for m in ms])
  err=max(err,abs(val-getattr(row,met)))
wt=r.pivot(index=['machine','seed'],columns='group',values=metrics)
for row in load('paired').itertuples():
 v=wt[row.metric][row.left]-wt[row.metric][row.right]
 m=v.index.get_level_values('machine')=='machine-1-7'
 if row.scope!='seven':v=v[m if row.scope=='m7' else ~m]
 v=v.dropna()
 y=v.groupby(level=0).mean()
 err=max(err,abs(row.delta-y.mean()),abs(row.worst_cell_delta-v.min()),abs(row.worst_machine_delta-y.min()))
 assert len(v)==row.n_cells
assert err<1e-12
u=full[~full.group.isin(['Epoch1','Epoch3'])]
result=dict(runs=len(r),rescored=len(r.dropna(subset=['max_error'])),metric_error=r.max_error.max(),summary_error=err,
 published_pairs=len(p),physical_recovery_steps=int(u.recovery_steps.sum()),alignment_steps=200*(len(full)+21*len(finalists)),
 raw_score_files=728,seal_items=len(read('seal.json')['files']),mean_abs_macro_convention=float((r.macro_ge-r.macro_f1).abs().mean()))
print(result)
write('analysis/verified.json',result)
print(r.query("group=='NN' or group=='HH'").query("machine!='machine-1-7'").groupby(['group','seed']).ap.mean())
print(a.loc['jointGrad warmGrad'.split(),'feedback_grad'])
print(a.loc['Epoch1 Epoch3 Epoch6'.split(),'recovery_steps'])

from gate import *
from post.contrasts import summarize,METRICS,SCOPES
import pandas as pd
sys.path[:0]=['../TS7/eval','../TS5_v2/post']
import post7,metrics5
out=Path('analysis')
def evaluate():
 verify('blind');verify('diag')
 assert read('blind_seal.json')['time']<read('gate.json')['time']<read('diag_seal.json')['time']
 for f,h in read('gate.json')['files'].items():assert sha(f)==h
 rows=[];stats=[]
 for k in keys:
  m,s=k.split('/seed');w=np.load('pools/'+m+'.npy')
  pools=dict(np.load('pools/'+k+'.npz'));pools['U']=np.arange(len(w))
  assert np.array_equal(pools['N'],np.flatnonzero(w==0)) and len(pools['R'])==len(pools['N'])
  def metric(g,x):
   a=post7._compute_score_metrics(w,x);b=metrics5._independent_metrics(w,x)
   error=max(abs(a[t]-b[t]) for t in METRICS)
   assert error<1e-10
   rows.append(dict(machine=m,seed=int(s),group=g,**{t:a[t] for t in METRICS},threshold=a['best_threshold'],error=error))
  f=Path('../TS9/results/main')/k/'scores.npz'
  assert sha(f)==read('../TS13/history_hashes.json')[f.as_posix()]
  with np.load(f) as a:
   for g in ['Frozen','D60']:metric(g,a[g+'_200'])
  for g in read('plan.json')['groups']:
   f=Path('blind' if g.startswith('U') else 'diag')/k/g
   r=read(f.with_suffix('.json'));ids=pools[dict(E='N',F='R').get(g[0],g[0])]
   assert r['starts']==hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
   if r['steps']:
    anchors=r['first_anchor']
    assert len(set(anchors))==r['k']==dict(P10=len(ids)//10,B10=12,B30=38)[g[-3:]]
    assert np.isin(anchors,ids).all() and r['steps']==500
   stats.append(dict(machine=m,seed=int(s),group=g,size=len(ids),k=r['k'],updates=r['steps'],origin_anomaly=w[ids].mean(),drift_U=r.get('drift',[None,None])[0],drift_D=r.get('drift',[None,None])[1]))
   with np.load(f.with_suffix('.npz')) as a:
    for side in ['D','U']:metric(g+'_'+side,a[side])
  print(k,flush=True)
 out.mkdir(exist_ok=True)
 pd.DataFrame(rows).to_csv(out/'runs.csv',index=False);pd.DataFrame(stats).to_csv(out/'audit.csv',index=False)
def report():
 df=pd.read_csv(out/'runs.csv');t=summarize(df,out)
 raw=pd.read_csv('../../DACAD-R/analysis/summary.csv')
 ref=raw.query("variant_id=='code-margin2' and checkpoint=='best' and scope=='machine_3seed'").set_index('target')
 ref=ref[['best_f1_mean','macro_f1_mean','aupr_mean','auroc_mean']]
 ref.columns=list(METRICS)
 ref.to_csv(out/'dacadr.csv')
 err=0
 for met in METRICS:
  v=df.pivot(index=['machine','seed'],columns='group',values=met)
  for scope,ms in SCOPES.items():
   z=v[v.index.get_level_values(0).isin(ms)]
   u=t['summary'].query('scope==@scope').set_index('group')
   err=max(err,(z.groupby(level=0).mean().mean()-u[met]).abs().max())
   q=t['paired'].query('scope==@scope and metric==@met')
   d=z[q.group].values-z[q.base].values
   err=max(err,abs(d.mean(0)-q.delta.values).max(),abs(d.min(0)-q.worst_unit_delta.values).max())
   assert np.array_equal((d>1e-12).sum(0),q.unit_wins.values)
   for side in ['D','U']:
    f=t['interactions'].query('scope==@scope and pool==@side').set_index('effect')
    for rule in ['P10','B10']:
     x=lambda g:z[g+'_'+rule+'_'+side]
     err=max(err,abs((x('N_Full')-x('R_Full')-x('N_Fill')+x('R_Fill')).mean()-f.loc['did_'+rule,met]))
 assert err<1e-12 and len(df)==798
 write(out/'verified.json',dict(aggregate_error=err,metric_error=df.error.max(),n=len(df)))
if __name__=='__main__':
 if 'tables' not in sys.argv:evaluate()
 report()

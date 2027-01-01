from metrics18 import *
import json
out=Path('analysis/B');out.mkdir(exist_ok=True,parents=True)
def evaluate(mode):
 root=Path('B')/mode;rows=[];re=[]
 assert Path('formal_gate.json').exists()
 for f in sorted((root/'units').glob('*/*/*/scores.npz')):
  a,m,s=f.parts[-4:-1];s=int(s[4:])
  y=labels(m);z=np.load(f);base=z['Frozen']
  prev=Path('../TS17/result')/a/m/f'seed{s}'/'scores.npz'
  old=np.load(prev)
  assert np.array_equal(old['Frozen'],base)
  for k in z.files:
   if '__step' not in k or k.endswith('rerun'):continue
   g,t=k.split('__step');t=int(t);x=z[k]
   r,h,p=g.rsplit('_',2)
   if t==0:assert np.array_equal(x,base)
   if mode=='formal' and t==200:
    hist=old['NH_'+p] if g.startswith('NH_P10_fixed') else None
    err=float(np.abs(hist-z[k+'_rerun']).mean()) if hist is not None else np.nan
    assert np.array_equal(x,hist if err<=.0005 else z[k+'_rerun'])
    re.append(dict(source=a,target=m,seed=s,group=g,historical_mae=err,reused=err<=.0005,mae=np.abs(x-z[k+'_rerun']).mean(),maximum=np.abs(x-z[k+'_rerun']).max()))
   rows.append(dict(source=a,target=m,seed=s,combo=g,step=t,rec=int(r!='raw'),share=int(h=='shared'),filter=int(p=='G60'),group=g[:-1] if p.startswith('random') else g,**measure(y,x,base)))
 df=pd.DataFrame(rows);assert len(df)==576
 def save(x,n):x.to_csv(out/(mode+'_'+n+'.csv'),index=False)
 save(df,'runs')
 if re:save(pd.DataFrame(re),'reuse')
 cols=list(df.columns)[9:]
 keys=['source','target','seed','group','step']
 q=df.groupby(keys)[cols].mean().reset_index()
 if mode=='formal':
  e=factorial(df);save(e,'effects');save(e.groupby(['source','effect','step'])[metrics].mean().reset_index(),'effects_mean')
 q=q.merge(q[q.step==0][keys[:-1]+metrics],on=keys[:-1],suffixes=('','_frozen'))
 for v in metrics:q[v+'_gain']=q[v]-q[v+'_frozen']
 save(q,'cells')
 machines=q.groupby(['source','target','group','step']).mean(numeric_only=True).drop(columns='seed').reset_index()
 save(machines,'machines')
 save(machines.groupby(['source','group','step']).mean(numeric_only=True).reset_index(),'summary')
 end=q[q.step==200];pairs=[];loo=[];stats=[]
 for a,d in end.groupby('source'):
  for k in metrics:
   wide=d.pivot(index=['target','seed'],columns='group',values=k)
   wide['Frozen']=d.groupby(['target','seed'])[k+'_frozen'].first()
   for g in wide.columns.drop('Frozen'):
    for b in wide:
     if b==g:continue
     delta=wide[g]-wide[b];u=delta.dropna();v=u.groupby(level=0).mean()
     ids=dict(source=a,metric=k,group=g,base=b)
     for (m,s),x in delta.items():pairs.append(ids|dict(target=m,seed=s,delta=x))
     for m in v.index:loo.append(ids|dict(exclude=m,delta=v.drop(m).mean()))
     stats.append(ids|dict(n=len(u),mean=v.mean(),median=u.median(),wins=sum(u>1e-12),ties=sum(abs(u)<=1e-12),losses=sum(u< -1e-12),worst=u.min(),worst_unit=str(u.idxmin()) if len(u) else None))
 for n,l in [('pairs',pairs),('leaveout',loo),('stats',stats)]:save(pd.DataFrame(l),n)
 snap=pd.read_json(root/'snapshots.jsonl',lines=True)
 tr=pd.read_json(root/'trajectory.jsonl',lines=True)
 assert len(snap)==576 and len(tr)==28800 and tr.grad_finite.all()
 assert (tr.reference_requires_grad==tr.combo.str.contains('shared')).all()
 save(snap,'snapshots')
 save(tr.groupby(['source','target','seed','combo']).agg(min_grad=('grad_norm','min'),mean_grad=('grad_norm','mean'),zero=('grad_zero','sum'),tiny=('grad_tiny','sum'),mean_mmd=('mmd','mean')).reset_index(),'gradient')
if __name__=='__main__':evaluate(sys.argv[1])

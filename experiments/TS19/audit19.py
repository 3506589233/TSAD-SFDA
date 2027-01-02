from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
root=Path("analysis")
checks=[];tr=[]
for f in sorted(Path("result").glob("*/*/*/done.json")):
 d=f.parent;unit=d.relative_to('result')
 z=np.load(d/'index.npz');s=np.load(d/'scores.npz');o=np.load((Path('train/old')/unit).with_suffix('.npz'))
 a=json.loads((d/'audit.json').read_text())
 for k,t in [('Frozen','frozen'),('NH_UU','nh_uu'),('M1P0T0','nh_g60')]:assert np.array_equal(s[k],o[t])
 assert np.array_equal(z['M_ref'],o['ref']) and np.array_equal(z['M_flow'],o['f_g60'])
 p=z['p'];n=len(p);i=np.arange(n);q=np.lexsort((i,-p))[:n*4//10]
 assert np.array_equal(np.sort(q[np.lexsort((q,-z['stability'][q]))[:max(1,len(q)//10)]]),z['H'])
 for k in ['H','top','stable','match1','match2','match3']:
  assert np.array_equal(z['P_'+k],z[k][(z['P_u']*len(z[k])).astype(int)])
 for k in a['trip']:
  u=i if k=='U' else z['G60' if k=='G' else k]
  assert np.array_equal(z['anchor_'+k],u[(z['T_u']*len(u)).astype(int)])
  dist=np.abs(z['positive_'+k]-z['anchor_'+k])
  assert dist.min()>0 and dist.max()<=10 and a['trip'][k]['invalid_count']==0
 b=pd.read_json(d/'trajectory.jsonl',lines=True)
 assert b.groupby('group').size().eq(200).all() and len(b)==(len(s.files)-3)*200
 assert b.t_valid_fraction.dropna().eq(1).all()
 cols=[k for k in b if k.startswith(('loss_','grad_norm','cos_','conflict_','t_','effective_'))]
 tr.append(b.groupby(['unit','group'])[cols].mean().reset_index())
 drift=abs(s['M0PST0']-p) if 'M0PST0' in s.files else np.array([np.nan])
 checks.append(dict(unit=unit.as_posix(),n=n,frozen_mae=a['frozen_mae_vs_old'],old_exact=3,steps=len(b),zero_verified=bool(a['zero_drift_verified_groups']),s_only_mae=drift.mean(),s_only_max=drift.max(),old_sha=hashlib.sha256(Path(o.fid.name).read_bytes()).hexdigest()))
 z.close();s.close();o.close()
df=pd.DataFrame(checks);assert len(df)==93
print(df.steps.sum(),df.zero_verified.sum(),df[['frozen_mae','s_only_mae','s_only_max']].max())
df.drop(columns='old_sha').to_csv(root/'reuse19.csv',index=False)
g=pd.concat(tr);g.to_csv(root/'grad19.csv',index=False)
g.groupby('group').mean(numeric_only=True).to_csv(root/'grad_mean19.csv')


"""Independent protocol checks before labels are unlocked. Uses TS19 as reference."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
plan=read('plan.json')
def sha(p):
 with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def init():
 sys.path.insert(0,str(Path('../TS19/train').resolve()))
 import protocol19 as old,torch
 torch.set_num_threads(2)
 for p,h in plan['inputs'].items():assert sha(p)==h,p
 out=[]
 for a in ['machine-1-1','machine-2-1']:
  target='machine-2-2'
  for s in plan['seeds']:
   model=old.build_model_from_cfg(dict(plan['model'],num_inputs=38),old.load_pure_state_dict(f'weights/SMD/{a}/seed{s}.pt')).eval()
   x=old.target_windows_from_raw(np.load(f'inputs/SMD/{target}.npy'))
   z=np.load(f'inputs/SMD/{a}/{target}/seed{s}.npz')
   # Small CPU replay. Scores stored only in the original sealed files.
   ix=np.r_[z['f_g60'][0,:8],z['f_uu'][0,:16],np.argsort(z['frozen'])[-8:]]
   t=torch.tensor(x[ix])
   with torch.no_grad():
    f=model.encode(t)
    prob=model.classifier(f).softmax(1)[:,1].numpy()
    rng=np.random.default_rng(np.random.SeedSequence([s,0x4E4F4953]))
    noise=rng.standard_normal(t.shape,dtype=np.float32)*.02
    noise*=np.ptp(t.numpy(),axis=1)[:,None,:]>0
    pert=model.encode(t+torch.from_numpy(noise))
    cos=torch.nn.functional.cosine_similarity(f.double(),pert.double()).numpy()
    assert np.allclose(1-cos,torch.square(f-pert).sum(1).numpy()/2,atol=1e-6)
    assert np.ptp(cos)>0 and np.all(np.argsort(-(cos-1))==np.argsort(-cos))
   error=abs(prob-z['frozen'][ix]).mean()
   assert error<.002,error
   out.append(dict(source=a,target=target,seed=s,probability_mae=float(error),mean_cos=float(cos.mean()),min_cos=float(cos.min()),n=len(ix)))
 print(out)
 Path('cpu_replay.json').write_text(json.dumps(out,indent=1))
def verify():
 rows=[]
 for t in plan['tasks']:
  ds,a,m=[t[k] for k in ['dataset','source','target']]
  n=plan['mapping'][ds+'/'+m]['windows'];i=np.arange(n)
  for seed in plan['seeds']:
   d=Path('result')/ds/a/m/f'seed{seed}'
   for fn,h in read(d/'done.json')['files'].items():assert sha(d/fn)==h,(d,fn)
   with np.load(d/'scores.npz') as y,np.load(d/'index.npz') as z:
    assert set(y.files)==set(t['groups'])
    for k in y.files:
     x=y[k];assert x.shape==(n,) and np.isfinite(x).all() and x.min()>=0 and x.max()<=1
    p=z['p'];u=z['stability'];h=z['H'];g=z['G60']
    assert np.isfinite(u).all()
    order=np.lexsort((i,-p));q=order[:n*4//10];k=max(1,len(q)//10)
    assert np.array_equal(np.sort(q[np.lexsort((q,-u[q]))[:k]]),np.sort(h))
    assert np.array_equal(np.sort(order[:k]),np.sort(z['top']))
    assert np.array_equal(np.sort(np.lexsort((i,-u))[:k]),np.sort(z['stable']))
    bins=np.lexsort((i,p)).argsort()*50//n
    for r in [1,2,3]:
     match=z[f'match{r}']
     assert np.array_equal(np.sort(bins[h]),np.sort(bins[match]))
     assert len(np.unique(match))==k
    assert len(g)==len(np.unique(g))==n*6//10
    err=None
    if ds=='SMD':
     with np.load(f'inputs/SMD/{a}/{m}/seed{seed}.npz') as hist:
      err=abs(y['Frozen']-hist['frozen']).mean()
      assert np.array_equal(np.sort(g),np.sort(hist['p_g60']))
    rows.append(dict(dataset=ds,source=a,target=m,seed=seed,n=n,groups=len(y.files),h=len(h),g=len(g),old_frozen_mae=err))
 assert sum(x['groups'] for x in rows)==2067
 pd.DataFrame(rows).to_csv('checks.csv',index=False)
if __name__=='__main__':(init if '--cpu' in sys.argv else verify)()

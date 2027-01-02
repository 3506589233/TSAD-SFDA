"""Independent post-transfer checks on steps, source identity and sampling."""
from prepare21 import *
from collections import Counter,defaultdict
import math,pandas as pd,sys
sys.path.insert(0,str(old/'engine'))
import selector20 as sel
def verify():
 rows=[];units=[];manifest=[]
 for u in read('plan.json')['units']:
  s=u['seed'];key=uid(u,s);d=Path('result')/key
  m=read(d/'meta.json');a=m['source_weights']
  assert m['unit']==key and m['plan_file_sha256']==sha('plan.json')
  assert a['sha256']==sha(a['path']) and m['target_input']['sha256']==sha(m['target_input']['path'])
  assert m['steps']==200 and m['batch']==128
  check=m['nh_check']
  if check['applicable']:
   assert bool(m['matched_control_groups'])== (not check['match'])
  with np.load(d/'flows.npz') as f,np.load(d/'index.npz') as z:
   nu=sel.branch_u(u['target'],s,200,128,'N')
   assert np.array_equal(f['N_u'],nu) and np.array_equal(f['P_N'],sel.map_u(z['N'],nu))
   assert np.array_equal(f['P_H'],sel.map_u(z['H'],sel.branch_u(u['target'],s,200,128,'P')))
   if check['applicable']:
    with np.load(Path('history')/key/'flows.npz') as hist:
     for k in ['ref','f_uu','P_H']:assert np.array_equal(f[k],hist[k])
   units.append(dict(unit=key,windows=len(z['p']),H=len(z['H']),N=len(z['N']),overlap=len(np.intersect1d(z['H'],z['N'])),match=check.get('match'),replayed=len(m['matched_control_groups']),weights=a['sha256'],nh=m['nh']['y_sha256']))
  counts=Counter();measures=defaultdict(lambda:defaultdict(list))
  with (d/'trajectory.jsonl').open() as log:
   for line in log:
    r=json.loads(line);k=r['group'];counts[k]+=1
    assert counts[k]==r['step'] and r['classifier_grad_none'] and not r['model_training']
    assert r['target_requires_grad'] and r['reference_requires_grad']==(k!='F0')
    assert all(math.isfinite(x) for x in r.values() if type(x) is float)
    v=measures[k]
    assert all(w==(.5 if k in ['Ah','Sh'] and name!='M' else 1.) for name,w in r['loss_weights'].items())
    assert math.isclose(sum(r['loss_weights'][name]*x for name,x in r['losses'].items()),r['loss_total'],rel_tol=1e-5,abs_tol=1e-6)
    for name in ('loss_total','loss_M','grad_norm_total','R_active_ratio','loss_normal'):
     if r.get(name)!=None:v[name].append(r[name])
    if r.get('loss_anomaly',r.get('loss_P'))!=None:v['loss_anomaly'].append(r.get('loss_anomaly',r.get('loss_P')))
    if k.endswith('R'):assert 0<=r['R_active_ratio']<=1
  assert counts==Counter({k:200 for k in m['trained_groups']}),(key,counts)
  for k,v in measures.items():rows.append(dict(**unit(u,s),group=k,steps=counts[k],**{n:np.mean(x) for n,x in v.items()}))
 for root in ['result','inputs','history','weights','sealed','source/data']:
  for f in Path(root).rglob('*'):
   if f.is_file():manifest.append([f.as_posix(),f.stat().st_size,sha(f)])
 for f in sorted(Path().glob('*.zip')):manifest.append([f.name,f.stat().st_size,sha(f)])
 pd.DataFrame(manifest,columns=['local_path','bytes','sha256']).to_csv('artifacts.csv',index=False)
 pd.DataFrame(units).to_csv('unit_checks.csv',index=False)
 y=pd.DataFrame(rows);y.to_csv('steps.csv',index=False)
 print(len(units),len(rows),y.steps.sum(),y.grad_norm_total.min())
if __name__=='__main__':verify()

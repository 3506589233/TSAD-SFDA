from prepare import *
import subprocess,sys,time,os,torch
import engine as e,run5,recovery
plan=read('plan.json')
configs=plan['configs']
e.proto['targets']=read('targets.json')
def model_path(a,s):
 return Path('bundle/cloud_data/s1')/f'seed{s}_state_dict.pt' if a=='machine-1-1' else Path('weights')/a/f'{s}.pt'
class Unit(e.Context):
 def __init__(self,a,m,s):
  self.s=s;self.key=f'{a}/{m}/seed{s}'
  f=model_path(a,s)
  sd=run5.load_s1_state('bundle',e.proto,s) if a=='machine-1-1' else torch.load(f,map_location='cpu',weights_only=True)
  self.src=run5.make_s1_model(e.proto,sd,e.device)
  self.x=torch.from_numpy(run5.load_target_windows('bundle',e.proto,m)).to(e.device)
  self.n=len(self.x);self.a={}
  self.st=dict(batch=recovery.make_batch_index_stream(s,500,128,self.n))
  t=run5.P.build_sampling(self.n,m,s,e.proto)
  self.ref=t['alignment_ref_idx'].astype(np.int64);self.u=t['alignment_orig_idx'].astype(np.int64)
  self.a['ref']=e.tensor(self.ref)
  self.identity=dict(route=self.key,source=sha(f),target=e.proto['targets'][m]['sha256'],plan=sha('plan.json'))
 def finish(self,g,net,c,out,bank,flat,values,updates,t,first,diag,enc):
  assert updates==500 and torch.isfinite(torch.stack(values)).all()
  assert bank._last_k==max(1,int((self.n if g=='NH' else 128)*.1))
  self.z=self.features(self.full(net,c))
 def rec(self,g,d):
  if g=='A0':return recovery.recover(self.src,self.x,np.arange(self.n,dtype=np.int64),self.s,d/'a0')
  self.run(g,configs[g],d);return self.z
 def fit(self,z,idx):
  self.a['target']=e.tensor(idx)
  return self.fixed(z,dict(align='MMD',entropy=0))
def get_pool(c,m,s):
 sys.path.insert(0,'selectors')
 import pool17
 logits,z=run5.infer_full_windows(c.src,c.x,e.device,512)
 p=run5.probability_from_logits(logits)
 pools,flows=pool17.build(m,s,c.src,c.x,p,z)
 return pools,flows,p
def process(i):
 start=time.time()
 u=units[i];a,m,seed=u.split('/');s=int(seed[4:])
 d=Path('result')/u;d.mkdir(parents=True,exist_ok=True)
 c=Unit(a,m,s)
 def event(g):print(i,u,g,round(time.time()-start),flush=True)
 if (d/'state.json').exists():assert read(d/'state.json')==c.identity
 else:write(d/'state.json',c.identity)
 if (d/'done.json').exists():
  for f,h in read(d/'done.json')['files'].items():assert sha(d/f)==h
  return
 work=Path('work')/u;work.mkdir(parents=True,exist_ok=True)
 idx=d/'index.npz';scores={}
 if i<21:
  old=Path('old')/str(i);h=read('reuse.json')[u]
  for f in ['ref','pools','streams']:assert sha(old/(f+('.npy' if f=='ref' else '.npz')))==h[f]
  pools=dict(np.load(old/'pools.npz'));flows=dict(np.load(old/'streams.npz'))
  assert np.array_equal(c.ref,flows.pop('ref'))
 elif idx.exists():
  v=np.load(idx);pools={k[2:]:v[k] for k in v if k.startswith('p_')};flows={k[2:]:v[k] for k in v if k.startswith('f_')};scores['Frozen']=v['Frozen']
 else:
  pools,flows,scores['Frozen']=get_pool(c,m,s)
 assert np.array_equal(c.u,flows['UU'])
 K=len(pools['TP'])-len(pools['L']);assert K>=0
 for g in main+matches:
  j=pools[g];assert len(j)>0 and np.all(np.diff(j)>0) and j.min()>=0 and j.max()<c.n
  assert flows[g].shape==(200,128) and np.isin(flows[g],j).all()
  if g in main[3:]+matches:
   inc=np.setdiff1d(j,pools['L']);assert len(inc)==K and np.isin(inc,pools['Q']).all() and len(j)==len(pools['TP'])
 if not idx.exists():
  np.savez_compressed(d/'temp.npz',ref=c.ref,**{'p_'+g:pools[g] for g in main+matches+['L','Q']},**{'f_'+g:flows[g] for g in main+matches},**scores)
  os.replace(d/'temp.npz',idx)
 event('pools')
 digests={}
 for r,gs in matrix.items():
  if i<21 and r!='B10':continue
  ref=old/'ref.npy' if i<21 else work/(r+'.npy')
  if ref.exists():z=torch.from_numpy(np.load(ref)).to(e.device)
  else:
   z=c.rec(r,work)
   np.save(work/'temp.npy',z.cpu().numpy());os.replace(work/'temp.npy',ref)
  assert z.shape==(c.n,c.src.classifier.in_features) and torch.isfinite(z).all()
  digests[r]=sha(ref);event(r)
  if i==0:
   test=np.load('check.npz')
   err={g:float(np.abs(x-test[g]).mean()) for g,x in [('Frozen',c.scores(c.src)),('B10_D60',c.fit(z,flows['D60']))]}
   print(err,flush=True);assert max(err.values())<.0005
   write(d/'probe.json',err)
  for g in gs:
   if i<21 and g!='G60':continue
   name=r+'_'+g;f=work/(name+'.npy')
   if not f.exists():
    np.save(work/'tmp.npy',c.fit(z,flows[g]));os.replace(work/'tmp.npy',f)
   scores[name]=np.load(f)
  event('aligned '+r)
 assert set(scores)==({'B10_G60'} if i<21 else set(groups))
 assert all(x.shape==(c.n,) and np.isfinite(x).all() for x in scores.values())
 np.savez_compressed(d/'scores.npz',**scores)
 files={f.name:sha(f) for f in d.iterdir() if f.name!='done.json'}
 write(d/'tmp.json',dict(files=files,k=K,refs=digests,time=time.time()-start));os.replace(d/'tmp.json',d/'done.json')
 event('done')
if __name__=='__main__':
 for i in sys.argv[1:]:process(int(i))

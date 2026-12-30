from base9 import *
import io
v9=Path('../TS9')
inv=read(v9/'inputs.json')
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def verify(p,h):
 assert sha(p)==h,p
 records[str(p.as_posix())]=h
records={};files={};coverage=[]
seal9=read(v9/'main_seal.json')['files']
assert sha(v9/'main_seal.json')==read(v9/'main_verified.json')['seal']
with zipfile.ZipFile('../TemSR-R/TemSR-R_analysis.zip') as ar:
 assert ar.testzip() is None
 for f,h in json.loads(ar.read('manifest.json')).items():assert hashlib.sha256(ar.read(f)).hexdigest()==h
 tem=json.loads(ar.read('plan.json'))
 assert tem['input_zip'] and json.loads(ar.read('inputs.json'))=={n[7:]:h for n,h in inv.items() if n.startswith('../TS6/bundle/') or n=='../TS6/run5.py'}
with zipfile.ZipFile('input.zip','w',8,compresslevel=1) as z:
 for f,h in inv.items():
  if f.startswith('../TS6/bundle/') or f=='../TS6/run5.py':
   verify(Path(f),h);z.write(f,f[7:]);files[f[7:]]=h
 for k in keys:
  m,s=k.split('/seed');s=int(s)
  d=v5/k
  for n in ['sampling.npz','recovery/reference_state.npz','recovery/trace.npz','A_starts.npy','A_probability.npy','recovery/recoverer_final.pt']:
   p=d/n;verify(p,inv[p.as_posix()])
  for n in ['scores.npz','audit.json']:
   f='results/main/'+k+'/'+n;verify(v9/f,seal9[f])
  a=read(v9/'results/main'/k/'audit.json')
  verify(d/'recovery/ref.npy',a['cache']['reference']['TS7_json']['hash_actual'])
  f='main/'+k+'/seal.json';verify(v7/f,read(v7/'main_complete.json')[f])
  h7=read(v7/f)
  for g in ['A0','EC','NC','AS','NL','M','N','MN']:
   for n in (['result.json'] if g=='A0' else ['200.npy','result.json']):
    f=g+'/'+n;verify(v7/'main'/k/f,h7[f])
  f='runs/'+k+'/seal.json';verify(v6/f,read(v6/'complete.json')[f])
  for name,h in read(v6/f).items():
   if name.endswith(('recoverer_final.pt','trace.npz','reference_state.npz')):verify(v6/'runs'/k/name,h)
  orig=np.load(d/'sampling.npz')
  target=orig['u_orig_idx'].astype('int64');ref=orig['u_ref_idx'].astype('int64')
  n=len(np.load(d/'A_starts.npy'));assert np.array_equal(np.load(d/'A_starts.npy'),np.arange(n))
  fp='pools/main/'+k+'.npz';verify(v9/fp,read(v9/'selection_cache'/k/'seal.json')[fp])
  pool=np.load(v9/fp)['D60'];u=(target+np.random.default_rng(s+int(m[-1])*100000).random(target.shape))/n
  D=pool[(u*len(pool)).astype(int)].astype('int64')
  with np.load(v9/'results/main'/k/'scores.npz') as old:
   for g,idx in [('UU',target),('D60',D)]:
    j=a['groups'][g]
    assert j['reference_indices_sha256']==digest(ref) and j['target_indices_sha256']==digest(idx)
    assert digest(old[g+'_200'])==j['score_200_sha256']
   assert np.array_equal(old['Frozen_200'],np.load(d/'A_probability.npy'))
  st=np.load(d/'recovery/reference_state.npz');t=np.load(d/'recovery/trace.npz');idx=t['batch_start']
  assert np.array_equal(st['start'],np.arange(n)) and idx.shape==(500,128)
  coverage.append(dict(machine=m,seed=s,N=n,visits=idx.size/n,distinct=len(np.unique(idx)),coverage=len(np.unique(idx))/n,repeat=1-len(np.unique(idx))/idx.size))
  buf=io.BytesIO()
  np.savez(buf,batch=idx,blocks=t['train_blocks'],init=st['init_blocks'],final=st['ref_blocks'],target=target,ref=ref,D=D,lca=t['lca'][:2],ardm=t['ardm'][:2],anchors=t['anchor_start'][:2])
  name='streams/'+k+'.npz';z.writestr(name,buf.getvalue());files[name]=hashlib.sha256(buf.getvalue()).hexdigest()
write('history_hashes.json',records);write('inputs.json',files);write('coverage.json',coverage)
k=keys[0]
a=read(v9/'results/main'/k/'audit.json')
with zipfile.ZipFile('replay.zip','w',8,compresslevel=1) as z:
 z.write(v5/k/'recovery/ref.npy','ref.npy')
 buf=io.BytesIO()
 with np.load(v9/'results/main'/k/'scores.npz') as old:
  np.savez(buf,**{g:old[g+'_200'] for g in ('UU','D60','Frozen')},
       first=[a['groups'][g]['fit']['first_loss_M'] for g in ('UU','D60')])
 z.writestr('expected.npz',buf.getvalue())
print(len(records),sha('input.zip'))

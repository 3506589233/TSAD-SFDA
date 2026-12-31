from base9 import *
import subprocess as sp
plan=read('plan.json')
def unit(k,probe=False):
 from engine import Context,device,tensor,torch
 for f,h in plan['units'][k].items():assert sha(f)==h
 ctx=Context(k)
 flows=dict(np.load('local/'+k+'/streams.npz'))
 assert np.array_equal(ctx.st['ref'],flows['ref'])
 old=dict(np.load('local/'+k+'/reuse.npz'))
 p=plan['runs'][k];out=Path('results')/k
 out.mkdir(exist_ok=True,parents=True)
 cache={};a={};errors={}
 for ref in ['A0','NH','B10']:
  z=torch.from_numpy(np.load(f'refs/{k}/{ref}.npy')).to(device)
  assert z.shape==ctx.raw.shape and torch.isfinite(z).all()
  for g,item in p.items():
   if not g.startswith(ref+'_'):continue
   h=g[len(ref)+1:];key=(ref,item['flow'])
   if probe and g not in old:continue
   if key in cache:x=cache[key]
   elif not probe and item['source'] in old:x=old[item['source']]
   else:
    ctx.a['target']=tensor(flows[h])
    x=ctx.fixed(z,dict(align='MMD',entropy=0))
   if probe:errors[g]=float(np.abs(x-old[g]).mean())
   cache[key]=x;a[g]=x
 if probe:
  print(errors,flush=True);write('probe.json',errors)
  assert max(errors.values())<.0005
  return
 a['Frozen']=old['Frozen']
 assert set(a)==set(p)|{'Frozen'}
 for v in a.values():assert len(v)==ctx.n and np.isfinite(v).all()
 np.savez_compressed(out/'scores.npz',**a)
 write(out/'done.json',dict(digest=sha(out/'scores.npz'),time=time.time()))
 print(k,len(a),flush=True)
def lane(i):
 for j in range(i,len(keys),2):
  k=keys[j]
  if (Path('results')/k/'done.json').exists():continue
  while not Path(f'{j}.ready').exists():time.sleep(2)
  unit(k)
def main():
 for f,h in plan['code'].items():assert sha(f)==h,f
 for f,h in plan['inputs'].items():assert sha(f)==h,f
 if not Path('probe.ok').exists():
  sp.run([sys.executable,'job.py','probe'],check=True)
  Path('probe.ok').touch()
 ps=[sp.Popen([sys.executable,'-u','job.py',str(i)],stdout=open(f'run{i}.log','a'),stderr=sp.STDOUT) for i in range(2)]
 try:
  while any(a.poll() is None for a in ps):
   assert all(a.poll() in (None,0) for a in ps)
   time.sleep(4)
  assert all(a.wait()==0 for a in ps)
 finally:
  for a in ps:
   if a.poll() is None:a.terminate()
 files={f.as_posix():sha(f) for f in [Path('plan.json'),Path('probe.json'),*Path('results').rglob('*')] if f.is_file()}
 write('seal.json',dict(time=time.time(),files=files))
 with zipfile.ZipFile('scores.zip','w') as z:
  for f in [*files,'seal.json']:z.write(f)
 print('sealed',sha('scores.zip'),flush=True)
if __name__=='__main__':
 if len(sys.argv)==1:main()
 elif sys.argv[1]=='probe':unit(keys[0],True)
 else:lane(int(sys.argv[1]))

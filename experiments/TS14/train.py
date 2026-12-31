from design import *
import subprocess as sp,shutil
root=Path('results')
def lane(i,n):
 from engine import Context,torch
 ctx=None
 for k in keys:
  for g,v in list(p['groups'].items())[i::n]:
   out=root/k;out.mkdir(parents=True,exist_ok=True)
   done=(out/(g+'.json')).exists()
   if ctx is None or ctx.key!=k:
    del ctx
    torch.cuda.empty_cache();ctx=Context(k)
   cfg=v['cfg']|dict(snapshot=v['snapshot'])
   f=Path('cache')/k/g
   if done:pass
   elif f.with_suffix('.pt').exists():
    t=time.time();net=ctx.start(cfg)
    net.load_state_dict(torch.load(f.with_suffix('.pt'),map_location='cpu',weights_only=True))
    ref=ctx.features(ctx.full(net,cfg))
    score=ctx.fixed(ref,cfg,'D')
    np.savez_compressed(out/(g+'.npz'),**{g:np.load(f.with_suffix('.npz'))[g],g+'_D':score})
    shutil.copyfile(f.with_suffix('.pt'),out/(g+'.pt'))
    write(out/(g+'.json'),read(f.with_suffix('.json'))|dict(reused=True,extra_seconds=time.time()-t))
   else:ctx.run(g,cfg,out)
   h=Path('control')/k/(g+'.npz')
   if h.exists():
    a=np.load(h);b=np.load(out/h.name)
    err={q:float(abs(a[q]-b[q]).mean()) for q in a}
    print(k,g,err,flush=True)
    rr=read(out/(g+'.json'))
    assert np.max(abs(np.asarray(rr['first'])-p['first'][k+'/'+g]))<.0005
    if max(err.values())>=.005:
     net=ctx.start(cfg)
     net.load_state_dict(torch.load(out/(g+'.pt'),map_location='cpu',weights_only=True))
     z=ctx.features(ctx.full(net,cfg))
     diff=float(abs(ctx.fixed(z,cfg)-b[g]).mean())
     assert diff<.0005,diff
     write(out/(g+'.json'),rr|dict(reload_error=diff))
    write(out/(g+'.json'),read(out/(g+'.json'))|dict(replay=err))
def verify():
 for k in keys:
  for g in names(p):
   f=root/k/g
   r=read(f.with_suffix('.json'))
   assert r['recovery_steps']==(250 if g.endswith('_250') else 500) and r['align_steps']==200
   assert f.with_suffix('.pt').stat().st_size>0
   with np.load(f.with_suffix('.npz')) as a:
    assert set(a.files)=={g,g+'_D'}
    for x in a.values():assert x.shape==(r['bank']['slots'],) and np.isfinite(x).all() and x.min()>=0 and x.max()<=1
def start(n):
 assert Path('probe.ok').read_text().strip()==sha('probe.json')
 for f,h in p['cache'].items():assert sha(f)==h
 ps=[sp.Popen([sys.executable,'-u','train.py','lane',str(i),str(n)],stdout=open(f'lane{i}.log','a'),stderr=sp.STDOUT) for i in range(n)]
 try:
  while any(a.poll() is None for a in ps):
   assert all(a.poll() in (None,0) for a in ps)
   time.sleep(4)
  assert all(a.wait()==0 for a in ps)
 finally:
  for a in ps:
   if a.poll() is None:a.terminate()
 verify()
 files={f.as_posix():sha(f) for f in [Path('plan.json'),Path('probe.json'),*root.rglob('*')] if f.is_file()}
 write('seal.json',dict(time=time.time(),files=files))
 with zipfile.ZipFile('results.zip','w',8,compresslevel=1) as z:
  for f in [*files,'seal.json']:z.write(f)
 print('sealed',len(files),sha('results.zip'),flush=True)
if __name__=='__main__':
 p=check()
 if sys.argv[1]=='lane':lane(*map(int,sys.argv[2:]))
 elif sys.argv[1]=='start':start(int(sys.argv[2]))
 elif sys.argv[1]=='verify':
  for f,h in read('seal.json')['files'].items():assert sha(f)==h,f
  verify();print('verified',sha('seal.json'))

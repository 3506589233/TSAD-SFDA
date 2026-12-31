from base9 import *
import math,subprocess as sp
p=read('plan.json')
def groups(stage):return [g for g in p['groups'] if (g[0]=='U')==(stage=='blind')]
def lane(stage,i,n):
 import engine as e,torch
 from align.bank import Bank
 class Audit(Bank):
  def step(self,idx,y,z,logits):
   v=super().step(idx,y,z,logits)
   h=self._entropy.cpu().numpy()
   m=max(1,int((len(h) if rule=='P10' else len(idx))*(.3 if rule=='B30' else .1)))
   a=self._last_sel.cpu().numpy()
   assert len(a)==m and np.isfinite(h).all() and np.array_equal(a,np.lexsort((starts,h))[:m])
   counts.append(m)
   if len(counts)==1:first.extend(starts[a].tolist())
   return v
 e.Bank=Audit
 class Pool(e.Context):
  def orders(self,c,tag,count):
   if tag in ('init','final'):return super().orders(c,tag,len(full))[ids]
   return super().orders(c,tag,count)
  def finish(self,g,net,c,out,bank,flat,values,updates,t,losses,diag,enc):
   assert updates==len(counts)==500 and min(counts)==max(counts)
   self.z=self.features(self.full(net,c))
   self.info=dict(k=counts[0],steps=updates,first=losses,unique=len(np.unique(flat)),first_anchor=first,seconds=time.time()-t)
   torch.save(net.state_dict(),out/(g+'.pt'))
 for k in keys:
  ctx=Pool(k);full=ctx.x;L=len(full);st=ctx.st.copy()
  out=Path(stage)/k;out.mkdir(exist_ok=True,parents=True)
  for g in groups(stage)[i::n]:
   if (out/(g+'.json')).exists():continue
   c=p['groups'][g];pool,mode,rule=g.split('_')
   starts=np.arange(L) if pool=='U' else np.load('pools/'+k+'.npz')[dict(E='N',F='R').get(pool,pool)]
   assert starts[0]>=0 and starts[-1]<L and np.all(np.diff(starts)>0)
   ids=e.tensor(starts);M=len(starts);counts=[];first=[]
   ctx.n=M;ctx.x=full if M==L else full[ids]
   ctx.st['batch']=st['batch'].astype('int64')*M//L
   ctx.a['ref']=e.tensor(st['ref'].astype('int64')*M//L)
   assert ctx.st['batch'].min()>=0 and ctx.st['batch'].max()<M and int(ctx.a['ref'].max())<M
   t=time.time()
   if pool in 'EF':
    ctx.z=torch.from_numpy(np.load(Path('blind')/k/('U_Fill_'+rule+'.npy'))).to(e.device)[ids]
    ctx.info=dict(k=None,steps=0)
   else:
    ctx.run(g,c,out)
    if pool=='U' and mode=='Fill' and rule!='B30':np.save(out/(g+'.npy'),ctx.z.cpu().numpy())
   ctx.x=full;ctx.n=L
   scores={s:ctx.fixed(ctx.z,c,side) for s,side in [('U','target'),('D','D')]}
   if g=='U_Fill_P10':
    f=Path('baseline')/k/'chanFill_NH'
    assert np.max(abs(np.array(ctx.info['first'])-read(f.with_suffix('.json'))['first']))<.0005
    old=np.load(f.with_suffix('.npz'))
    ctx.info['drift']=[float(abs(scores[s]-old[q]).mean()) for s,q in [('U','chanFill_NH'),('D','chanFill_NH_D')]]
   np.savez_compressed(out/(g+'.npz'),**scores)
   write(out/(g+'.json'),ctx.info|dict(size=M,elapsed=time.time()-t,starts=hashlib.sha256(starts.astype('<i8').tobytes()).hexdigest()))
   print(k,g,round(time.time()-t,1),flush=True)
  del ctx,full
def probe():
 import engine as e,torch
 k=keys[0];ctx=e.Context(k);g='chanFill_NH';f=Path('baseline')/k/g
 c=p['groups']['U_Fill_P10'];net=ctx.start(c)
 net.load_state_dict(torch.load(f.with_suffix('.pt'),weights_only=True,map_location='cpu'))
 z=ctx.features(ctx.full(net,c));old=np.load(f.with_suffix('.npz'))
 d=[float(abs(ctx.fixed(z,c,s)-old[g+suffix]).mean()) for s,suffix in [('target',''),('D','_D')]]
 print(d);assert max(d)<.0005
 write('probe.json',dict(mae=d,torch=torch.__version__,device=torch.cuda.get_device_name()))
def verify(stage):
 for k in keys:
  out=Path(stage)/k
  for g in groups(stage):
   r=read(out/(g+'.json'))
   if g[0] not in 'EF':
    assert r['steps']==500 and r['k']==dict(P10=r['size']//10,B10=12,B30=38)[g[-3:]]
    assert (out/(g+'.pt')).is_file()
   with np.load(out/(g+'.npz')) as a:
    assert set(a.files)=={'U','D'}
    for x in a.values():assert len(x)==read(Path('baseline')/k/'chanFill_NH.json')['bank']['slots'] and np.isfinite(x).all()
def main(stage,n):
 for f,h in p['inputs'].items():assert sha(f)==h
 if stage=='blind':probe()
 else:
  assert sha('blind_seal.json')==read('gate.json')['blind']
  for f,h in read('gate.json')['files'].items():assert sha(f)==h
 ps=[sp.Popen([sys.executable,'-u','job.py',stage,'lane',str(i),str(n)],stdout=open(stage+str(i)+'.log','w'),stderr=sp.STDOUT) for i in range(n)]
 try:
  while any(a.poll() is None for a in ps):
   assert all(a.poll() in (None,0) for a in ps)
   time.sleep(5)
  assert all(a.wait()==0 for a in ps)
 finally:
  for a in ps:
   if a.poll() is None:a.terminate()
 verify(stage)
 files={f.as_posix():sha(f) for f in [Path('plan.json'),Path('probe.json' if stage=='blind' else 'gate.json'),*Path(stage).rglob('*')] if f.is_file()}
 seal=stage+'_seal.json';write(seal,dict(time=time.time(),files=files))
 with zipfile.ZipFile(stage+'.zip','w',8,compresslevel=1) as z:
  for f in [*files,seal]:z.write(f)
 print('sealed',sha(stage+'.zip'),flush=True)
if __name__=='__main__':
 for f,h in p['code'].items():assert sha(f)==h
 stage=sys.argv[1]
 if sys.argv[2]=='lane':lane(stage,int(sys.argv[3]),int(sys.argv[4]))
 else:main(stage,int(sys.argv[2]))

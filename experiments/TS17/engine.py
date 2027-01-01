"""TS13 recovery, paired MMD and diagnostics. No labels."""
from protocol import *
import torch,copy,math
import run5
from recover.ops import make,mask,recover,lca,lca_from_logits
from functools import lru_cache
@lru_cache(None)
def grid(d):
 return tensor(np.repeat(np.arange(d),[100//d+int(i<100%d) for i in range(d)]))
def fastmask(ids,r):
 # ids are permutations produced by argsort. Avoid per-step host sync.
 bits=torch.zeros_like(ids,dtype=torch.bool).scatter_(-1,ids[...,:r],True)
 m=bits.index_select(-1,grid(ids.size(-1)))
 return m.unsqueeze(-1).expand(-1,-1,38) if m.ndim==2 else m.transpose(1,2)
def objective(src,y,m,order,c,ab,neutral=None):
 view=c['view'];B=len(y)
 if view in ('crop25','zero25','maskzero'):
  return lca(src,y,m,order,view,ab,c['marginal'],c['mixed'])
 z=src.encode(y);f=src.classifier(z)
 if view=='crop':
  pos=order[:,:3].sort(-1).values[:,:,None]*10+torch.arange(10,device=device)
  pts=y.gather(1,pos.reshape(B,30,1).expand(-1,-1,38))
  local=[src(v) for v in (y[:,:75],y[:,25:],pts)]
 else:
  if view=='pad':
   t=grid(100)[None,:,None]
   windows=[y.masked_fill(t>=75,0),y.masked_fill(t<25,0),y.masked_fill(~m,0)]
  else:
   ids=neutral if view=='neutral' else order
   d=ids.shape[-1];r=3 if view=='neutral' else c['removed']
   rand=m if view=='same' else fastmask(ids.flip(-1),r)
   t=grid(d)[None,:,None]
   windows=[y.masked_fill(rand,0),y.masked_fill(t<r,0),y.masked_fill(t>=d-r,0)]
  local=src(torch.cat(windows)).split(B)
 four=[f,*local]
 logits=torch.cat(four).reshape(B,4,2) if c['mixed'] else torch.stack(four,1)
 # The full-view batch marginal is independent of any erroneous grouping.
 loss=lca_from_logits(logits,ab,False)
 if c['marginal']:
  a=f.softmax(1).mean(0);loss=loss+(a*(a+1e-5).log()).sum()
 return loss,z,f
from align.bank import Bank,DEFAULT_CFG
torch.set_num_threads(2)
run5.bootstrap('bundle')
proto=read('bundle/protocol.json')
device='cuda' if torch.cuda.is_available() else 'cpu'
def tensor(a):return torch.as_tensor(a,dtype=torch.long,device=device)
def diffnorm(loss,net):
 return torch.cat([x.reshape(-1) for x in torch.autograd.grad(loss,list(net.parameters()),retain_graph=True)])
def mmd(ref,z,c):
 if c['align']=='MMD':return run5.mmd2_torch(ref,z)
 def cov(x):
  y=x-x.mean(0)
  return y.T@y/(len(y)-1)
 return (cov(ref)-cov(z)).square().mean()/4
def entropy(logits):
 p=logits.softmax(1);a=p.mean(0)
 return -(p*(p+1e-5).log()).sum(1).mean()+(a*(a+1e-5).log()).sum()
class Context:
 def __init__(self,k):
  self.key=k;m,s=k.split('/seed');self.s=int(s)
  self.src=run5.make_s1_model(proto,run5.load_s1_state('bundle',proto,self.s),device)
  self.x=torch.from_numpy(run5.load_target_windows('bundle',proto,m)).to(device)
  self.n=len(self.x)
  self.st=dict(np.load('streams/'+k+'.npz'))
  self.a={g:tensor(self.st[g]) for g in ['target','ref','D']}
  self.raw=self.features(self.x)
 @torch.no_grad()
 def features(self,x):
  return torch.cat([self.src.encode(t) for t in x.split(256)])
 def start(self,c):
  torch.manual_seed(initseed(self.s) if c['kind']=='conv' else self.s)
  return make(c['kind']).to(device)
 def orders(self,c,tag,count):
  D=c['segments'];B=c['batch'];share=c['sharing'];s=self.s
  r=rng('ts5-v2-recovery-mask-stream-v1' if tag=='train' else tag,s)
  if share in ('window','matched','batch'):
   if tag=='train':
    ids=r.random((count,B,D),dtype=np.float32).argsort(-1,kind='stable')
    if D==10 and B==128:
     assert np.array_equal(np.sort(ids[:500,:,:3],axis=-1),self.st['blocks'][:count])
    if share=='batch':ids=np.broadcast_to(ids[:,:1],ids.shape).copy()
   elif D==10 and tag in ('init','final'):
    blocks=self.st[tag].astype('int64')
    weights=np.broadcast_to(np.arange(D),(count,D)).copy()
    np.put_along_axis(weights,blocks,np.full_like(blocks,-1),1)
    ids=weights.argsort(-1,kind='stable')
   else:ids=r.random((count,D),dtype=np.float32).argsort(-1,kind='stable')
  elif share=='channel':
   chunks=count if tag=='train' else math.ceil(count/B)
   ids=r.random((chunks,38,D),dtype=np.float32).argsort(-1,kind='stable')
   if tag!='train':ids=ids.repeat(B,axis=0)[:count]
  else:
   shape=(count,B,38,D) if tag=='train' else (count,38,D)
   ids=r.random(shape,dtype=np.float32).argsort(-1,kind='stable')
  if tag!='train' and share=='batch':ids=ids[::B].repeat(B,axis=0)[:count]
  return tensor(ids)
 def predict(self,net,x,ids,c):
  m=fastmask(ids,c['removed'])
  if c['sharing']=='matched':
   # Same 8-segment length and same random segment ID; translate by 5 steps.
   m=m.roll(5,1)
  pred=recover(net,x.masked_fill(m,0),torch.zeros_like(m)) if c.get('no_mask') else recover(net,x,m)
  return (pred if c['rewrite'] else torch.where(m,pred,x)),m
 @torch.no_grad()
 def full(self,net,c,tag='final'):
  ids=self.orders(c,tag,self.n)
  return torch.cat([self.predict(net,x,j,c)[0] for x,j in zip(self.x.split(256),ids.split(256))])
 def encoder(self):
  model=copy.deepcopy(self.src);model.encoder.requires_grad_(True)
  return model,torch.optim.Adam(model.encoder.parameters(),lr=1e-5)
 def aloss(self,enc,i,z,c,side='target'):
  f=enc.encode(self.x[self.a[side][i]])
  loss=mmd(z,f,c)
  if c['entropy']:loss=loss+c['entropy']*entropy(enc.classifier(f))
  return loss
 @torch.no_grad()
 def scores(self,enc):
  logits,_=run5.infer_full_windows(enc,self.x,device,512)
  p=run5.probability_from_logits(logits)
  assert np.isfinite(p).all() and all(torch.equal(a,b) for a,b in zip(enc.classifier.parameters(),self.src.classifier.parameters()))
  return p
 def fixed(self,ref,c,side='target'):
  enc,opt=self.encoder()
  for i in range(200):
   opt.zero_grad(set_to_none=True)
   self.aloss(enc,i,ref[self.a['ref'][i]],c,side).backward()
   opt.step()
  return self.scores(enc)
 def run(self,g,c,out,probe=False):
  self.overlap=[];net=self.start(c);B=c['batch'];s=self.s;n=self.n
  t=time.time();extract=c.get('extract',False)
  opt=torch.optim.Adam(net.parameters(),lr=c['lr'],weight_decay=c['wd'])
  bank=Bank(self.x,self.src,{k:c[k] for k in DEFAULT_CFG})
  if c['init']=='prefill':bank.fill(self.full(net,c,'init'))
  epochs=c.get('epochs',40 if extract else 0)
  steps=math.ceil(n/B)*epochs if epochs else c['steps']
  if c['shuffle']:
   r=rng('epochs',s);per=math.ceil(n/B)
   if epochs:
    batches=[p[i:i+B] for _ in range(epochs) for p in [r.permutation(n)] for i in range(0,n,B)]
   else:batches=np.concatenate([r.permutation(n) for _ in range(math.ceil(steps*B/n))])[:steps*B].reshape(-1,B)
  else:batches=self.st['batch'].reshape(-1)[:steps*B].reshape(-1,B)
  # Same masks and selected windows for paired alternatives.
  flat=np.concatenate(batches);allidx=tensor(flat);batches=allidx.split([len(j) for j in batches])
  ids=self.orders(c,'train',steps)
  local=tensor(rng('neutral',s).random((steps,B,10),dtype=np.float32).argsort(-1)) if c['view']=='neutral' else None
  mode=c['timing'];paired=mode in ['warm','joint'];ai=0
  final_ids=self.orders(c,'final',n)
  if mode!='fixed':enc,ao=self.encoder()
  diag={};values=[];updates=0;first=[];sample_rate=[]
  def align(i,back):
   ix=self.a['ref'][i]
   with torch.set_grad_enabled(back):
    y,_=self.predict(net,self.x[ix],final_ids[ix],c)
    z=self.src.encode(y)
   return self.aloss(enc,i,z,c)
  for j,ix in enumerate(batches):
   order=ids[j]
   if c['sharing']=='channel':order=order.unsqueeze(0).expand(B,-1,-1)
   order=order[:len(ix)]
   epoch=j//per if epochs else 0
   active=not extract or epoch%6<3
   with torch.set_grad_enabled(active):
    y,m=self.predict(net,self.x[ix],order,c)
    if j<100:sample_rate.append(m.float().mean())
    if active:
     ab='HH' if c['late'] and j<steps//2 else c['ab']
     lc,z,logits=objective(self.src,y,m,order,c,ab,None if local is None else local[j])
    else:
     z=self.src.encode(y);logits=self.src.classifier(z)
    ar=bank.step(ix,y,z,logits)
    if ar is None:ar=lc.new_zeros(())
    if probe and j<2:
     ref=self.st['anchors'][j];got=bank._last_sel.cpu().numpy()
     print('anchor overlap',len(np.intersect1d(ref,got))/len(ref),flush=True)
     self.overlap.append(len(np.intersect1d(ref,got))/len(ref))
   if not active:continue
   weight=3.64*(epoch/40 if extract else j/steps) if c['schedule'] else 1.
   loss=c['scale']*lc+weight*ar
   if j==0:diag['mask_rate_first']=float(m.float().mean())
   if j==min(99,steps-1):diag['mask_rate']=float(torch.stack(sample_rate).mean())
   if j==0 or (j==steps//2 and c['late']):
    u=diffnorm(lc,net);v=diffnorm(ar,net) if ar.requires_grad else u*0
    a=logits.softmax(1).mean(0);w=diffnorm((a*(a+1e-5).log()).sum(),net)
    diag['grad'+str(j)]=[float(u.norm()),float(v.norm()),float(torch.cosine_similarity(u,v,dim=0)),float(w.norm()),float(torch.cosine_similarity(u,w,dim=0))]
   if j<2:first.append([float(lc.detach()),float(ar.detach())])
   opt.zero_grad(set_to_none=True)
   hit=paired and (j>=steps-200 if mode=='warm' else (j+1)*200//steps>j*200//steps)
   if hit:
    ao.zero_grad(set_to_none=True)
    al=align(ai,c['feedback'])
    if ai==0:diag['feedback_grad']=float(diffnorm(al,net).norm()) if c['feedback'] else 0.
    loss=loss+al;ai+=1
   loss.backward();opt.step();updates+=1
   if hit:ao.step()
   values.append(torch.stack([lc.detach(),ar.detach(),loss.detach()]))
   if probe and j==1:return first 
   if j==249 and c.get('snapshot'):
    self.finish(g+'_250',net,c,out,bank,flat[:32000],values,updates,t,first,diag,None)
   if g=='Epoch6' and (j+1) in [per,3*per]:
    self.finish('Epoch'+str((j+1)//per),net,c,out,bank,flat[:n*((j+1)//per)],values,updates,t,first,diag,None)
  if mode in ['online','refresh']:
   if mode=='refresh':fresh=self.orders(c,'fresh',200*128).view(200,128,-1)
   for i in range(200):
    ao.zero_grad(set_to_none=True)
    if mode=='refresh':
     ix=self.a['ref'][i]
     with torch.no_grad():z=self.src.encode(self.predict(net,self.x[ix],fresh[i],c)[0])
     al=self.aloss(enc,i,z,c)
    else:al=align(i,False)
    al.backward();ao.step();ai+=1
  if mode!='fixed':assert ai==200
  self.finish(g,net,c,out,bank,flat,values,updates,t,first,diag,None if mode=='fixed' else enc)
 def finish(self,g,net,c,out,bank,flat,values,updates,t,first,diag,enc):
  y=self.full(net,c);z=self.features(y);p=self.src.classifier(z).softmax(1)[:,0]
  assert torch.isfinite(y).all() and torch.isfinite(z).all()
  scores={g:self.fixed(z,c) if enc is None else self.scores(enc)}
  if c['d60']:scores[g+'_D']=self.fixed(z,c,'D')
  np.savez_compressed(out/(g+'.npz'),**scores)
  torch.save(net.state_dict(),out/(g+'.pt'))
  v=torch.stack(values)
  assert torch.isfinite(v).all()
  row=dict(group=g,visits=len(flat),coverage=len(np.unique(flat))/self.n,repeat=1-len(np.unique(flat))/len(flat),
           recovery_steps=updates,align_steps=200,seconds=time.time()-t,first=first,**diag,
           means=v.mean(0).tolist(),pn=p.mean().item(),p05=p.quantile(.05).item(),p50=p.median().item(),p95=p.quantile(.95).item(),
           confidence=(p>=.95).float().mean().item(),mae=(y-self.x).abs().mean().item(),peak=y.abs().max().item(),
           trace=z.var(0).sum().item(),raw_trace=self.raw.var(0).sum().item(),bank={k:v for k,v in bank.stats().items() if type(v)!=list})
  write(out/(g+'.json'),row)
  print(self.key,g,round(row['seconds'],2),flush=True)

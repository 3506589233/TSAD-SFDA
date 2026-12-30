"""Independent TS13 integration tests. Real 7-window batch, synthetic indices."""
from engine import *
from recover.ops import _build_views
from align.bank import Bank
torch.manual_seed(42)
src=run5.make_s1_model(proto,run5.load_s1_state('bundle',proto,42),device)
x=torch.from_numpy(run5.load_target_windows('bundle',proto,machines[0])[[1,2,2,1500,11111,1130,-1]]).to(device)
ctx=Context.__new__(Context);ctx.s=42;ctx.src=src
ctx.st=dict(np.load('streams/'+keys[0]+'.npz'))
def term(a,q):
 p=a.softmax(-1)
 if q=='H':return -(p*(p+1e-5).log()).sum()
 n=-a.log_softmax(-1)[0]
 return n if q=='N' else (n+math.log(.95)).relu()
records={}
for g in ['HH','HN','NH','NN','CH','NNPad','Official','Corrected','Crop25','Zero25','HHGent','NNGent','Mixed']:
 c=V[g];ids=ctx.orders(c,'train',1)[0]
 ids=ids.unsqueeze(0).expand(len(x),-1,-1) if c['sharing']=='channel' else ids[:len(x)]
 net=ctx.start(c)
 y,m=ctx.predict(net,x,ids,c)
 assert torch.equal(m,mask(ids,c['removed']))
 loss,z,f=objective(src,y,m,ids,c,c['ab'])
 views=_build_views(y,m,ids,c['view'],removed=c['removed'])
 preds=[[src(v[i][None])[0] for i in range(len(x))] for v in views]
 rows=torch.stack([a for v in preds for a in v]).reshape(4,len(x),2)
 rows=rows.reshape(len(x),4,2) if c['mixed'] else rows.transpose(0,1)
 loop=0
 for row in rows:
  a,b=c['ab'];bs=[term(v,b) for v in row]
  loop+=sum(term(v,a) for v in row)/4+.1*sum(abs(i-j) for i in bs for j in bs)/16
 loop/=len(x)
 if c['marginal']:
  mean=torch.stack(preds[0]).softmax(-1).mean(0)
  loop+=(mean*(mean+1e-5).log()).sum()
 u=diffnorm(loop,net);v=diffnorm(loss,net)
 err=float((loop-loss).abs().detach());rel=float((u-v).norm()/u.norm().clamp_min(1e-6))
 print(g,err,rel,flush=True)
 records[g]=dict(abs=err,grad_rel=rel)
 assert err<2e-4 and rel<.01
for g,c in V.items():
 ids=ctx.orders(c,'train',1)[0]
 ids=ids.unsqueeze(0).expand(len(x),-1,-1) if c['sharing']=='channel' else ids[:len(x)]
 net=ctx.start(c)
 y,m=ctx.predict(net,x,ids,c)
 a=mask(ids,c['removed'])
 assert torch.equal(m,a.roll(5,1) if c['sharing']=='matched' else a)
 lc,z,f=objective(src,y,m,ids,c,c['ab'],ctx.orders(base,'train',1)[0,:len(x)])
 bank=Bank(x,src,{k:c[k] for k in DEFAULT_CFG})
 if c['init']=='prefill':bank.fill(y)
 ar=bank.step(torch.arange(len(x),device=device),y,z,f)
 assert (ar is None)==(g=='Valid')
 loss=lc if ar is None else lc+ar
 assert torch.isfinite(diffnorm(loss,net)).all()
assert all(p.grad is None for p in src.parameters())
# Same masks, explicitly verify matched support when cropping vs zeroing.
ids=ctx.orders(V['Zero25'],'train',1)[0,:len(x)]
marker=torch.arange(1,101,device=device).float()[None,:,None].expand_as(x)
zero=_build_views(marker,None,ids,'zero25')
crop=_build_views(marker,None,ids,'crop25')
for a,b in zip(zero,crop):assert torch.equal(a[a!=0].reshape_as(b),b)
write('real_checks.json',records)
print(len(V),'OK')

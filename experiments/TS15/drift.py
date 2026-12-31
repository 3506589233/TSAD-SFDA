from engine import *
rows={}
for k in keys:
 f=Path('blind')/k/'U_Fill_P10'
 err=read(f.with_suffix('.json'))['drift']
 if max(err)<.005 and k!=keys[0]:continue
 ctx=Context(k);c=read('plan.json')['groups']['U_Fill_P10']
 r={}
 for name,f1,s1,s2 in [('old',Path('baseline')/k/'chanFill_NH','chanFill_NH','chanFill_NH_D'),('new',f,'U','D')]:
  net=ctx.start(c);net.load_state_dict(torch.load(f1.with_suffix('.pt'),map_location='cpu',weights_only=True))
  z=ctx.features(ctx.full(net,c));old=np.load(f1.with_suffix('.npz'))
  r[name]=[float(abs(ctx.fixed(z,c,s)-old[g]).mean()) for s,g in [('target',s1),('D',s2)]]
  if name=='old':first=z
 r['reference_mae']=float(abs(first-z).mean());r['drift']=err;rows[k]=r;print(k,r,flush=True)
write('drift.json',rows)

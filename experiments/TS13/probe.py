"""Real-input checks, prior scores only. No labels."""
from engine import *
for f,h in read('inputs.json').items():assert sha(f)==h,f
k=keys[0]
ctx=Context(k)
expected=np.load('expected.npz')
zs=torch.from_numpy(np.load('ref.npy')).to(device)
r=dict(torch=torch.__version__,numpy=np.__version__,device=torch.cuda.get_device_name() if device=='cuda' else device)
def compare(g,x):
 d=np.abs(x-expected[g]);r[g]=dict(max=float(d.max()),mean=float(d.mean()),p99=float(np.quantile(d,.99)))
 print(g,r[g],flush=True)
compare('Frozen',ctx.scores(ctx.src))
first=ctx.run('HH',base,None,True)
a=np.stack([ctx.st['lca'],ctx.st['ardm']],1)
r.update(historical=a.tolist(),replay=first,overlap=ctx.overlap)
print(a,first,flush=True)
for j,(g,side) in enumerate([('UU','target'),('D60','D')]):
 loss=float(ctx.aloss(ctx.src,0,zs[ctx.a['ref'][0]],base,side))
 r[g+'_first']=[float(expected['first'][j]),loss]
 compare(g,ctx.fixed(zs,base,side))
write('probe.json',r)
assert r['Frozen']['max']<.002 and min(r['overlap'])>.95 and np.max(abs(a-first))<.005
for g in ['UU','D60']:
 assert r[g]['mean']<.002 and abs(np.diff(r[g+'_first'])[0])<.0001
print('replay OK')

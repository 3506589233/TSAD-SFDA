"""Audit completed runs without consulting detection scores or labels."""
from gate import *
from post.contrasts import BASE_GROUPS
p=read('plan.json')
assert set(BASE_GROUPS)==set(p['groups'])
for f,h in p['code'].items():assert sha(f)==h
for stage in ['blind','diag']:verify(stage)
assert read('gate.json')['blind']==sha('blind_seal.json')
base=read('../TS14/default.json')['config']
for g,c in p['groups'].items():
 pool,mode,k=g.split('_')
 assert c==base|dict(rewrite=mode=='Full',basis='pool' if k=='P10' else 'batch',fraction=.3 if k=='B30' else .1)
for k in keys:
 st=np.load(Path('../TS13/streams')/(k+'.npz'))
 d=np.load(Path('../TS9/pools/main')/(k+'.npz'))['D60']
 assert np.isin(st['D'],d).all()
 pools=dict(np.load(Path('pools')/(k+'.npz')))
 L=read(Path('blind')/k/'U_Fill_P10.json')['size'];M=len(pools['N'])
 m,s=k.split('/seed')
 assert np.array_equal(pools['R'],np.sort(np.random.default_rng([15,int(m[-1]),int(s)]).choice(L,M,replace=False)))
 for i in ['ref','batch']:
  idx=st[i].astype('int64')*M//L
  assert idx.min()>=0 and idx.max()<M
 for g in BASE_GROUPS:
  stage='blind' if g[0]=='U' else 'diag'
  a=read(Path(stage)/k/(g+'.json'))
  if g[0] in 'EF':
   assert a['steps']==0
   b=read(Path(stage)/k/({'E':'N','F':'R'}[g[0]]+g[1:]+'.json'))
   assert a['starts']==b['starts']
  else:
   assert a['steps']==500
   assert len(set(a['first_anchor']))==a['k']==dict(P10=a['size']//10,B10=12,B30=38)[g[-3:]]
print('21 units, 18 settings each verified')

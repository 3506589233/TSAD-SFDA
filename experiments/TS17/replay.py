from prepare import *
import sys,engine as e,recovery,torch
sys.path.insert(0,'selectors')
import pool17
k='machine-1-2/seed42';m=k.split('/')[0];s=42
f=Path('../TS5_v2/blind')/k
p=np.load(f/'A_probability.npy');z=np.load(f/'A_features.npy')
a=np.load('../TS9/selection_cache/'+k+'/aux.npz')
d=Path('../TS16/local')/k
pools=np.load(d/'pools.npz');flows=np.load(d/'streams.npz')
signals=np.load('../TS11/results/blind/'+k+'/signals.npz')
r,b=pool17._build(m,s,None,None,p,z,signals,dict(D60=pools['D60'],G60=pools['G60'],g_density=a['g_density']))
for g in r:assert np.array_equal(r[g],pools[g]),g
for g in b:assert np.array_equal(b[g],flows[g]),g
for m,v in read('targets.json').items():
 n=v['shape'][0]-100
 for t in seeds:
  assert np.array_equal(pool17._ts3_alignment_orig(m,t,n),e.run5.P.build_sampling(n,m,t,e.proto)['alignment_orig_idx'])
for u in units[:21]:
 a,m,t=u.split('/');t=int(t[4:]);n=read('targets.json')[m]['shape'][0]-100
 h=np.load('../TS13/streams/'+m+'/seed'+str(t)+'.npz')
 samples=e.run5.P.build_sampling(n,m,t,e.proto)
 assert np.array_equal(samples['alignment_ref_idx'],h['ref']) and np.array_equal(samples['alignment_orig_idx'],h['target'])
 assert np.array_equal(recovery.make_batch_index_stream(t,500,128,n),h['batch'])
print('pools',len(r),'flows',len(b),'streams 75+21 OK')

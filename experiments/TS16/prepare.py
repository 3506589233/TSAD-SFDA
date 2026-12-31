from base9 import *
import pandas as pd
from scipy.stats import rankdata
sys.path[:0]=['../TS12/design']
import design
v11=Path('../TS11');v12=Path('../TS12');v13=Path('../TS13');v15=Path('../TS15')
hist=read(v13/'history_hashes.json');s11=read(v11/'blind_seal.json');s12=read(v12/'A_seal.json');s15=read(v15/'blind_seal.json')['files']
inv={}
def check(f,h):
 assert sha(f)==h,f
 inv[f.as_posix()]=h;return f
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def pct(x):
 a=np.isfinite(x);y=np.full(len(x),np.nan);y[a]=(rankdata(x[a])-.5)/sum(a);return y
def build(k):
 m,s=k.split('/seed');s=int(s)
 def old(f):return check(f,hist[f.as_posix()])
 def f11(n):
  f='results/blind/'+k+'/'+n;return check(v11/f,s11[f])
 def f12(f):return check(v12/f,s12[f])
 def f15(n):
  f='blind/'+k+'/U_Fill_'+n;return check(v15/f,s15[f])
 p=np.load(old(v5/k/'A_probability.npy')).ravel();n=len(p);ids=np.arange(n)
 a=np.load('../TS9/selection_cache/'+k+'/aux.npz')
 key=a['tie_key'];assert np.array_equal(key,np.random.default_rng(s).random(n))
 o=np.lexsort((ids,key,p));rank=o.argsort();L=np.sort(o[:n*2//5]);Q=np.sort(o[n-n*2//5:])
 sig=dict(np.load(f11('signals.npz')));pools=dict(np.load(f11('all.npz')))
 for f in ['MaskDP','MaskCos','NoiseDP','NoiseCos']:
  assert np.allclose(pct(sig[f]),sig[f+'Rank'],atol=1e-14,rtol=0),f
 assert np.array_equal(sig['P'],((sig['MaskDPRank']+sig['MaskCosRank'])+(sig['NoiseDPRank']+sig['NoiseCosRank']))/4)
 T=pct(sig['T']);P=pct(sig['P']);TP=(T+P)/2;Pr=1-P;TPr=(T+Pr)/2
 def top(x,idx,num):
  i=idx[np.isfinite(x[idx])];assert len(i)>=num
  return i[np.lexsort((i,key[i],x[i]))[:num]]
 def dyn(x):return np.union1d(L,np.intersect1d(Q,top(x,ids,n*3//5)))
 assert np.array_equal(L,pools['L'])
 for g,x in [('P',P),('TP',TP),('T',T)]:assert np.array_equal(dyn(x),pools[g]),g
 count=len(pools['TP'])-len(L)
 scores=dict(T=T,P=P,Pr=Pr,TP=TP,TPr=TPr,G_TP=a['g_density'],Score=p)
 target={g:np.union1d(L,top(x,Q,count)) for g,x in scores.items()}
 for g in ('TP','G_TP'):assert np.array_equal(target[g],pools[g])
 nine=np.load('../TS9/pools/main/'+k+'.npz')
 target.update(UU=ids,D60=nine['D60'],G60=nine['G60'],DynTPr=dyn(TPr))
 st=np.load(check(v13/'streams'/(k+'.npz'),read(v13/'inputs.json')['streams/'+k+'.npz']))
 u=(st['target']+np.random.default_rng(s+int(m[-1])*100000).random(st['target'].shape))/n
 stream={g:b[(u*len(b)).astype(int)] for g,b in target.items()}
 assert np.array_equal(stream['D60'],st['D']) and np.array_equal(stream['UU'],st['target'])
 audit=read(f11('audit.json'))
 for g in ('TP','G_TP','P'):
  assert digest(pools[g][(u*len(pools[g])).astype(int)])==audit['groups'][g]['target_indices_sha256']
  assert digest(st['ref'])==audit['groups'][g]['reference_indices_sha256']
 previous=np.load(f12('full/A/'+k+'.npz'))
 rows=[]
 for g in ('TP','TPr'):
  streams,extra,_=design.build(m,s,p,key,pools|{'TP':target[g]},u)
  assert np.array_equal(streams['TP_S'],stream[g])
  for r in [1,2,3]:
   h='Match'+g+'_'+str(r);v='TP_Qmatch_'+str(r)
   stream[h]=streams[v].astype('int64')
   if g=='TP':assert np.array_equal(stream[h],previous[v])
   before,after,binid=extra['map__TP__Qmatch__r'+str(r)].T
   assert np.array_equal(np.sort(before),np.setdiff1d(target[g],L))
   assert len(np.unique(after))==count and np.isin(after,Q).all()
   assert np.array_equal(rank[before]*50//n,rank[after]*50//n)
   mapping=ids.copy();mapping[before]=after
   assert np.array_equal(mapping[stream[g]],stream[h])
   target[h]=np.union1d(L,after)
   rows.append(dict(key=k,group=h,changed=np.mean(before!=after),new_members=1-len(np.intersect1d(before,after))/count,draws_changed=np.mean(stream[g]!=stream[h])))
 folder=Path('local')/k;folder.mkdir(parents=True,exist_ok=True)
 np.savez(folder/'pools.npz',Q=Q,L=L,**target)
 np.savez(folder/'signals.npz',p=p,rank=rank,**{g:-x for g,x in scores.items()},**{f:sig[f] for f in ['MaskDP','MaskCos','NoiseDP','NoiseCos']})
 old9=np.load(old(Path('../TS9/results/main')/k/'scores.npz'));old11=np.load(f11('scores.npz'));old12=np.load(f12('results/A/'+k+'/scores.npz'))
 reuse={'Frozen':old9['Frozen_200']}
 for g in ['UU','D60','G60']:
  reuse['A0_'+g]=old9[g+'_200']
 for g in ['TP','G_TP']:reuse['A0_'+g]=old11[g+'_200']
 for r in range(1,4):reuse['A0_MatchTP_'+str(r)]=old12[f'TP_Qmatch_{r}_200']
 refs={'A0':old(v5/k/'recovery/ref.npy')}
 for h,t in [('NH','P10'),('B10','B10')]:
  refs[h]=f15(t+'.npy');z=np.load(f15(t+'.npz'))
  reuse[h+'_D60']=z['D']
  if h=='NH':reuse['NH_UU']=z['U']
 np.savez(folder/'reuse.npz',**reuse)
 streams={'ref':st['ref'],**stream}
 np.savez(folder/'streams.npz',**streams)
 return rows,refs,[dict(key=k,group=g,n=len(b),k=len(np.setdiff1d(b,L)),pool=digest(b),flow=digest(stream[g]),reference=digest(st['ref']),tiesP=n-len(np.unique(P)),missingT=sum(~np.isfinite(T))) for g,b in target.items()]
if __name__=='__main__':
 rows=[];idx=[];refs={}
 for k in keys:
  r,refs[k],t=build(k);rows+=r;idx+=t;print(k,flush=True)
 pd.DataFrame(rows).to_csv('matches.csv',index=False);pd.DataFrame(idx).to_csv('indices.csv',index=False)
 write('inputs.json',inv);write('refs.json',{k:{g:f.as_posix() for g,f in v.items()} for k,v in refs.items()})

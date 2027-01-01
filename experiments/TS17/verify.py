from prepare import *
import pandas as pd
def sources():
 rows=[];spec=read('eligibility.json')
 for m,x in spec.items():
  for s in seeds:
   d=Path('../TS1/outputs/s1')/f'seed{s}' if m==name(1,1) else Path('weights')/m
   meta=dict(source=m,seed=s,bounds=str(x['bounds']),train_neg=x['train'][0],train_pos=x['train'][1],val_neg=x['val'][0],val_pos=x['val'][1],eligible=x['eligible'])
   if x['eligible']:
    old=m==name(1,1)
    f=Path(f'bundle/cloud_data/s1/seed{s}_state_dict.pt') if old else d/f'{s}.pt'
    r=read(d/('run.json' if old else f'{s}.json'))
    epochs=read(d/('epochs.json' if old else f'{s}.epochs.json'))
    best=min(epochs,key=lambda t:(-t['val_average_precision'],-t['val_auroc'],t['epoch']))
    assert len(epochs)==20 and r['selected_epoch']==best['epoch']
    assert sha(f)==(read('bundle/protocol.json')['s1'][str(s)]['state_dict_sha256'] if old else r['checkpoint_sha256'])
    meta.update(path=f.as_posix(),sha=sha(f),epoch=best['epoch'],ap=best['val_average_precision'],auroc=best['val_auroc'])
   rows.append(meta)
 return pd.DataFrame(rows)
def verify():
 a=read('seal.json')['files'];plan=read('plan.json')
 for f,h in {**a,**plan['code'],**plan['inputs']}.items():assert sha(f)==h,f
 assert len(list(Path('result').rglob('done.json')))==63
 src=sources();reuse=read('reuse.json')
 cov=[];idx=[]
 for i,u in enumerate(units):
  m,t,s=u.split('/');s=int(s[4:]);d=Path('result')/u
  entry=dict(source=m,target=t,seed=s)
  if m==name(3,1):
   assert not d.exists()
   cov.append(entry|dict(status='no validation positives',new=0,reused=0));continue
  done=read(d/'done.json');state=read(d/'state.json')
  assert state['plan']==sha('plan.json') and state['route']==u and state['source']==src.query('source==@m and seed==@s').iloc[0].sha
  assert state['target']==read('targets.json')[t]['sha256']
  for f,h in done['files'].items():assert a[(d/f).as_posix()]==h
  scores=dict(np.load(d/'scores.npz'));new=len(scores)
  prior=''
  if i<21:
   prior='../TS16/results/'+u.split('/',1)[1]+'/scores.npz'
   assert sha(prior)==reuse[u]['scores'] and done['refs']['B10']==reuse[u]['ref']
   z=np.load(prior)
   for g in groups:
    if g!='B10_G60':scores[g]=z[g]
  assert set(scores)==set(groups)
  n=read('targets.json')[t]['shape'][0]-100
  for x in scores.values():assert x.shape==(n,) and np.isfinite(x).all() and x.min()>=0 and x.max()<=1
  h=np.load(d/'index.npz');L=h['p_L'];Q=h['p_Q'];K=done['k']
  assert len(Q)==len(L)==n*2//5
  rank=np.lexsort((np.arange(n),np.random.default_rng(s).random(n),scores['Frozen'])).argsort()
  assert np.all(rank[L]<len(L)) and np.all(rank[Q]>=n-len(Q))
  for g in main+matches:
   ids=h['p_'+g];flow=h['f_'+g]
   assert len(np.unique(ids))==len(ids) and np.isin(flow,ids).all() and flow.shape==(200,128)
   added=np.setdiff1d(ids,L);common=np.intersect1d(added,np.setdiff1d(h['p_TP'],L))
   if g in main[3:]+matches:
    assert len(added)==K and np.isin(added,Q).all()
   if g in ['D60','G60']:assert len(ids)==n*3//5
   if g in matches:
    b=g[5:].split('_')[0]
    assert np.array_equal(np.sort(rank[ids]*50//n),np.sort(rank[h['p_'+b]]*50//n))
    assert np.array_equal(rank[flow]*50//n,rank[h['f_'+b]]*50//n)
   idx.append(entry|dict(pool=g,n=n,size=len(ids),k=K,added=len(added),overlap_added_TP=len(common),distinct_draws=len(np.unique(flow)),hash=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()))
  cov.append(entry|dict(status='sealed',new=new,reused=21-new,path=(d/'scores.npz').as_posix(),sha=done['files']['scores.npz'],index_sha=done['files']['index.npz'],prior=prior,prior_sha=reuse[u]['scores'] if i<21 else None))
 out=Path('analysis');out.mkdir(exist_ok=True)
 for n,x in [('sources',src),('coverage',pd.DataFrame(cov)),('indices',pd.DataFrame(idx))]:x.to_csv(out/(n+'.csv'),index=False)
 print('verified',len(cov),len(idx),sha('seal.json'))
if __name__=='__main__':verify()

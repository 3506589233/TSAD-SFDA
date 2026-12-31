from design import *
from choose import choose
from post.tables import tables,METRICS
import pandas as pd
sys.path[:0]=['../TS7/eval','../TS5_v2/post']
import post7,metrics5
out=Path('analysis')
def pairs(p):
 for g in names(p):
  for side in ('','_D'):
   refs=['HH','Cold','UU' if not side else 'D60']
   if '_250' in g:refs.append(g[:-4])
   elif 'Crop' in g:
    refs.append(g.replace('Crop','').replace('_HH',''))
   elif g not in ('HH','Cold'):
    t='_cold' if '_cold' in g else ''
    b=g.split('_')[0]
    refs+=['tenFill'+t,b+t]
    if b.endswith('Full'):refs.append(b[:-4]+'Fill'+t)
    if '_NN' in g and g[:-2]+'NH' in p['groups']:refs.append(g[:-2]+'NH')
   if '_cold' in g:refs.append(g.replace('_cold',''))
   for h in refs:
    if h!=g:yield g+side,h if h in ['UU','D60'] else h+side
  yield g+'_D',g
def data(p):
 for k in keys:
  for g in names(p):
   with np.load(Path('results')/k/(g+'.npz')) as f:
    for name,x in f.items():yield k,name,x
  with np.load(Path('../TS9/results/main')/k/'scores.npz') as a:
   for name in ['Frozen','UU','D60']:yield k,name,a[name+'_200']
def evaluate(p):
 for f,h in read('seal.json')['files'].items():assert sha(f)==h,f
 for f,h in read(prior/'history_hashes.json').items():assert sha(f)==h,f
 out.mkdir(exist_ok=True)
 assert not (out/'gate.json').exists()
 write(out/'gate.json',dict(time=time.time(),seal=sha('seal.json'),config=sha('plan.json'),code=sha('evaluate.py')))
 ys={};rows=[]
 for m in set(k.split('/')[0] for k in keys):
  c=np.r_[0,np.load(Path('../TS1/local_private/target_labels')/(m+'.npy')).ravel().cumsum()]
  ys[m]=(c[100:-1]>c[:-101]).astype(int)
 for k,g,x in data(p):
  m,s=k.split('/seed');y=ys[m]
  a=post7._compute_score_metrics(y,x);b=metrics5._independent_metrics(y,x)
  error=max(abs(a[t]-b[t]) for t in METRICS)
  assert error<1e-10
  rows.append(dict(machine=m,seed=int(s),group=g,**{t:a[t] for t in METRICS},threshold=a['best_threshold'],error=error))
  if len(rows)%300==0:print(len(rows),flush=True)
 pd.DataFrame(rows).to_csv(out/'runs.csv',index=False)
def summarize(p):
 r=pd.read_csv(out/'runs.csv')
 assert len(r)==3255
 ps=list(dict.fromkeys(pairs(p)))
 tables(r,out,ps)
 g,dec=choose(r,p);dec.to_csv(out/'decision.csv',index=False)
 write('default.json',dict(version='TS14.1',status='development only',group=g,alignment='D60',steps=200,config=p['groups'][g]['cfg']))
 print(g,len(ps),r.error.max())
 diag=[]
 for k in keys:
  for name in names(p):
   a=read(Path('results')/k/(name+'.json'))
   diag.append(dict(key=k,group=name,mae=a['mae'],trace_ratio=a['trace']/a['raw_trace'],seconds=a.get('extra_seconds',a['seconds']),reused=a.get('reused',False),replay_max_mean=max(a.get('replay',{}).values(),default=None)))
 pd.DataFrame(diag).to_csv(out/'audit.csv',index=False)
if __name__=='__main__':
 p=check()
 if 'tables' not in sys.argv:evaluate(p)
 summarize(p)

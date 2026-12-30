"""One post-seal join. No training imports or model selection."""
from job import *
import pandas as pd
from post.summarize import summarize
sys.path[:0]=['../TS7/eval','../TS5_v2/post']
import post7,metrics5
cols=['best_f1','macro_f1','ap','auroc']
out=Path('analysis')
def pairs():
 for g in [*V,'UU','Frozen','TemSR-R','EC','NC','AS','NL','M','N','MN','D60']:
  if g!='UU':yield g,'UU'
  if g in V and g!='HH':yield g,'HH'
 for g in finalists:
  yield g+'_D','D60'
  yield g+'_D',g
  if g!='HH':yield g+'_D','HH_D'
 for a,bs in dict(UU=['Frozen'],NN=['NH','HN','Late','CH','EC'],NH=['EC'],Normal=['NL'],MN=['M','N'],
       NNGent=['NN'],NNLocal=['HHLocal','NN'],NNPad=['NN','HHPad'],Combo=['NNPad','NoPad','NoN','NN','Shuffle','Corrected'],
       Corrected=['Official','Fixed500','TemSR-R'],Official=['Official500','TemSR-R'],Fixed500=['Official500'],
       Scale=['NN'],Mixed=['HHLocal'],Alt=['EightChannelLocal'],Crop25=['Zero25'],EightSame=['EightLocal'],
       EightLocal=['Zero25','eightFill'],EightChannelLocal=['EightLocal'],Empty=['Read'],Valid=['Empty'],SmallK=['BatchK'],
       Epoch6=['Epoch3','Shuffle'],Epoch3=['Epoch1','Shuffle'],Epoch1=['Shuffle'],
       warm=['online','joint'],joint=['online'],warmGrad=['warm'],jointGrad=['joint'],Refresh=['online'],
       warmShort=['Short','onlineShort','warm'],jointShort=['Short','onlineShort','joint'],onlineShort=['Short','online'],
       LSTMFull=['NoMaskFull','LSTMFill'],LSTMFill=['NoMaskFill'],NoMaskFill=['tenFill'],NoMaskFull=['tenFull']).items():
  for b in bs:yield a,b
 for g in ['ten','low','eight','rate','exact8','shared','perchan','chan','eightChan']:
  yield g+'Full',g+'Fill'
  for suf in ['Full','Fill']:
   if g!='ten':yield g+suf,'ten'+suf
   if g in ('exact8','low','eightChan'):yield g+suf,'eight'+suf
   if g in ('perchan','shared','eightChan'):yield g+suf,'chan'+suf
def check_scores():
 check()
 for f,h in read('seal.json')['files'].items():assert sha(f)==h,f
 for st in stages:validate(st)
 assert read('confirm.json')['proposal']
 for f,h in read('history_hashes.json').items():assert sha(f)==h,f
 for f,h in read('inputs.json').items():assert sha(f)==h,f
 with zipfile.ZipFile('../TemSR-R/TemSR-R_analysis.zip') as z:
  for f,h in json.loads(z.read('manifest.json')).items():assert hashlib.sha256(z.read(f)).hexdigest()==h
def gather():
 for st in stages:
  for k,g in jobs(st):
   with np.load(root/k/(g+'.npz')) as a:
    for name,x in a.items():yield k,name,x
 for k in keys:
  with np.load(Path('../TS9/results/main')/k/'scores.npz') as old:
   for g in ['Frozen','UU','D60']:yield k,g,old[g+'_200']
  for g in ['EC','NC','NL','AS','M','N','MN']:
   yield k,g,np.load(v7/'main'/k/g/'200.npy')
def evaluate():
 check_scores()
 out.mkdir(exist_ok=True)
 gate=dict(time=time.time(),seal=sha('seal.json'),decision=sha('confirm.json'),plan=sha('plan.json'),evaluation=sha('evaluate.py'),tables=sha('post/summarize.py'))
 if (out/'gate.json').exists():raise RuntimeError('gate already recorded')
 write(out/'gate.json',gate)
 ys={};rows=[]
 for m in machines:
  b=np.load(Path('../TS1/local_private/target_labels')/(m+'.npy')).reshape(-1)
  c=np.r_[0,b.cumsum()]
  ys[m]=(c[100:-1]>c[:-101]).astype(int)
 for k,g,x in gather():
  m,s=k.split('/seed')
  a=post7._compute_score_metrics(ys[m],x);b=metrics5._independent_metrics(ys[m],x)
  err=max(abs(a[t]-b[t]) for t in cols)
  assert err<1e-10,(m,s,g,err)
  rows.append(dict(machine=m,seed=int(s),group=g,**{t:a[t] for t in cols},max_error=err,
          best_threshold=a['best_threshold'],ties=a['n_eq_best_threshold'],macro_ge=post7._cutoff_metrics(ys[m],x.astype(float)>=a['best_threshold'])['macro_f1']))
  if len(rows)%100==0:print(len(rows),flush=True)
 df=pd.DataFrame(rows)
 df.to_csv(out/'rescored.csv',index=False)
 with zipfile.ZipFile('../TemSR-R/TemSR-R_analysis.zip') as z:
  t=pd.read_csv(z.open('analysis/runs.csv'))
 t=t[t.method=='TemSR-R'][['machine','seed',*cols]].assign(group='TemSR-R')
 assert len(t)==21
 d=pd.concat([df,t],ignore_index=True)
 assert not d.duplicated(['machine','seed','group']).any()
 d.to_csv(out/'runs.csv',index=False)
 print('rescored',len(df),df.max_error.max(),len(d))
def tables():
 d=pd.read_csv(out/'runs.csv')
 ps=list(dict.fromkeys(pairs()))
 assert set(sum([list(x) for x in ps],[]))<=set(d.group)
 t=summarize(d,out,ps)
 diag=[]
 for st in stages:
  for k,g in jobs(st):
   m,s=k.split('/seed');r=read(root/k/(g+'.json'))
   bank=r.pop('bank')
   for a in ['first','means','grad0','grad250']:
    if a in r:
     for i,v in enumerate(np.ravel(r.pop(a))):r[a+'_'+str(i)]=v
   diag.append(dict(machine=m,seed=int(s),stage=st,**r,**{a:v for a,v in bank.items() if a!='cfg'}))
 pd.DataFrame(diag).to_csv(out/'diagnostics.csv',index=False)
 diff=d[~d.machine.str.endswith('-7')].set_index(['machine','seed','group'])[cols].unstack()
 rows=[]
 for name,p,q,r,s in [('LCA','NN','NH','HN','HH'),('pad','NNPad','NN','HHPad','HH'),
     ('official_views','NNLocal','NN','HHLocal','HH'),('marginal','NNGent','NN','HHGent','HH'),
     ('mask_fill','eightFull','eightFill','tenFull','tenFill'),('lstm_fill','LSTMFull','LSTMFill','NoMaskFull','NoMaskFill'),
     ('warm_budget','warm','online','warmShort','onlineShort'),('joint_budget','joint','online','jointShort','onlineShort'),
     ('shuffle_pad_NN','Combo','NoPad','NNPad','NN'),('D60','Combo_D','HH_D','Combo','HH')]:
  cell=lambda g:diff.xs(g,axis=1,level=1)
  z=(cell(p)-cell(q)-cell(r)+cell(s)).dropna()
  rows.append(dict(effect=name,contrast=f'{p}-{q}-{r}+{s}',cells=len(z),**z.groupby(level=0).mean().mean().to_dict()))
 pd.DataFrame(rows).to_csv(out/'interactions.csv',index=False)
 print(len(diag),len(ps))
if __name__=='__main__':
 if 'tables' not in sys.argv:evaluate()
 tables()

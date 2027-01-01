from verify import *
from post.tables17 import summarize
import time,sys
sys.path[:0]=['../TS7/eval','../TS5_v2/post']
import post7,metrics5
out=Path('analysis')
metrics=['best_f1','macro_f1','ap','auroc']
def evaluate():
 verify()
 gate=dict(seal=sha('seal.json'),reuse=sha('reuse.json'),time=time.time())
 write('gate.json',gate)
 rows=[];counts=[];bg=[]
 dacad=pd.read_csv('../TS15/analysis/dacadr.csv').set_index('target')
 for a,t in tasks:
  old=t.startswith('machine-1-')
  bg.append(dict(source=a,target=t,protocol='code-margin2 Best',available=old)| (dacad.loc[t[8:]].to_dict() if old else {}))
  y=np.loadtxt(Path('D:/Datasets/DACAD/SMD_label')/(t+'.txt'))
  assert set(np.unique(y))<={0,1} and len(y)==read('targets.json')[t]['shape'][0]
  w=np.lib.stride_tricks.sliding_window_view(y,100)[:-1].max(1).astype(int)
  c=np.r_[0,y.cumsum()]
  assert np.array_equal(w,c[100:-1]>c[:-101])
  counts.append(dict(source=a,target=t,negative=int(sum(w==0)),positive=int(w.sum())))
  for s in seeds:
   k=f'{t}/seed{s}';u=a+'/'+k
   z={}
   if a!='machine-3-1':
    z=dict(np.load(Path('result')/u/'scores.npz'))
    if old:
     prev=np.load('../TS16/results/'+k+'/scores.npz')
     z.update({g:prev[g] for g in groups if g!='B10_G60'})
   for g in groups:
    name1,rep=g.rsplit('_',1) if 'Match' in g else (g,1)
    row=dict(source=a,target=t,seed=s,group=name1,rep=int(rep))
    if not z:row['missing']='single-class source validation'
    elif len(np.unique(w))<2:row['missing']='single-class target'
    else:
     x=z[g];v=post7._compute_score_metrics(w,x);b=metrics5._independent_metrics(w,x)
     error=max(abs(v[m]-b[m]) for m in metrics)
     assert error<1e-10
     row.update({m:v[m] for m in metrics},threshold=v['best_threshold'],error=error)
    rows.append(row)
  print(a,t,flush=True)
 df=pd.DataFrame(rows)
 df.to_csv(out/'runs.csv',index=False)
 pd.DataFrame(bg).to_csv(out/'dacadr.csv',index=False)
 pd.DataFrame(counts).to_csv(out/'counts.csv',index=False)
 summarize(df,out)
 print(len(df),df.ap.count(),df.error.max())
if __name__=='__main__':evaluate()

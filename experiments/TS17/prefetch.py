"""Optional overlap: materialize only the locked index, atomically, ahead of alignment."""
from adapt import *
def one(i):
 u=units[i];a,m,s=u.split('/');s=int(s[4:])
 d=Path('result')/u
 if d.exists():return
 tmp=Path('prefetch')/str(i);tmp.mkdir(parents=True,exist_ok=True)
 c=Unit(a,m,s);pools,flows,p=get_pool(c,m,s)
 assert np.array_equal(c.u,flows['UU'])
 write(tmp/'state.json',c.identity)
 np.savez_compressed(tmp/'index.npz',ref=c.ref,**{'p_'+g:pools[g] for g in main+matches+['L','Q']},**{'f_'+g:flows[g] for g in main+matches},Frozen=p)
 d.parent.mkdir(parents=True,exist_ok=True)
 if not d.exists():os.rename(tmp,d)
 print('index',i,time.strftime('%H:%M:%S'),flush=True)
if __name__=='__main__':
 for f,h in plan['code'].items():assert sha(f)==h
 for i in [*range(23,45),*range(75,93)]:
  if not (Path('result')/units[i]).exists():one(i)

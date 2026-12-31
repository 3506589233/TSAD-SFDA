from base9 import *
def verify(stage):
 for f,h in read(stage+'_seal.json')['files'].items():assert sha(f)==h,f
def gate():
 verify('blind')
 files={}
 for m in machines:
  y=np.load(Path('../TS1/local_private/target_labels')/(m+'.npy')).ravel()
  c=np.r_[0,y.cumsum()];w=(c[100:-1]>c[:-101]).astype(int)
  N=np.flatnonzero(w==0)
  for s in seeds:
   k=m+'/seed'+str(s);d=Path('blind')/k
   for g in read('plan.json')['groups']:
    if g.startswith('U_'):
     with np.load(d/(g+'.npz')) as a:
      for x in a.values():assert x.shape==w.shape and np.isfinite(x).all()
   R=np.sort(np.random.default_rng([15,int(m[-1]),s]).choice(len(w),len(N),replace=False))
   assert not w[N].any() and len(np.unique(R))==len(N)
   f=Path('pools')/(k+'.npz');f.parent.mkdir(exist_ok=True,parents=True)
   np.savez(f,N=N,R=R);files[f.as_posix()]=sha(f)
  np.save(Path('pools')/(m+'.npy'),w)
 write('gate.json',dict(time=time.time(),blind=sha('blind_seal.json'),files=files))
 with zipfile.ZipFile('pools.zip','w') as z:
  for f in [*files,'gate.json']:z.write(f)
if __name__=='__main__':gate()

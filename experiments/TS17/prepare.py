from pathlib import Path
import numpy as np,json,shutil,hashlib,zipfile
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def write(f,v):Path(f).write_text(json.dumps(v,indent=1,allow_nan=False),encoding='utf8')
seeds=[42,1234,2026]
def name(i,j):return f'machine-{i}-{j}'
tasks=[(name(i,1),name(i,j)) for i,n in enumerate([8,9,11],1) for j in range(2,n+1)]+[(name(1,1),name(i,j)) for i in (2,3) for j in [2,5,8]]
units=[f'{a}/{b}/seed{s}' for a,b in tasks for s in seeds]
matches=['Match'+g+'_'+str(r) for g in ['TP','TPr'] for r in (1,2,3)]
main='UU D60 G60 TP TPr G_TP'.split()
matrix={'A0':main,'NH':main+matches,'B10':['D60','G60']}
groups=['Frozen']+[r+'_'+g for r,gs in matrix.items() for g in gs]
def prep():
 p13=Path('../TS13');p15=Path('../TS15');p16=Path('../TS16')
 inv=read(p13/'inputs.json');hist=read(p16/'seal.json')['files'];bl=read(p15/'blind_seal.json')['files']
 assert sha(p16/'seal.json')==read(p16/'gate.json')['seal'] and sha(p15/'blind_seal.json')==read(p15/'gate.json')['blind']
 for f in ['engine.py','base9.py','protocol.py','recover/ops.py','align/bank.py']:
  assert sha(p15/f)==read(p15/'plan.json')['code'][f]
  Path(f).parent.mkdir(exist_ok=True);shutil.copyfile(p15/f,f)
 for f,h in inv.items():
  if f.startswith('streams/'):continue
  assert sha(p13/f)==h
  Path(f).parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(p13/f,f)
 shutil.copyfile('../TS5_v2/core/recovery.py','recovery.py')
 mds={};info={}
 root=Path('D:/Datasets/DACAD')
 for m in sorted(set(b for a,b in tasks)):
  path=root/'SMD'/(m+'.txt');assert (root/'SMD_label'/(m+'.txt')).is_file()
  x=np.loadtxt(path,delimiter=',');assert x.shape[1]==38 and np.isfinite(x).all()
  f='cloud_data/targets/'+m+'.npy';dest=Path('bundle')/f
  if m.startswith('machine-1-'):assert np.array_equal(x,np.load(dest))
  else:np.save(dest,x)
  mds[m]=dict(path=f,sha256=sha(dest),shape=list(x.shape),dtype=str(x.dtype),bytes=dest.stat().st_size,raw_sha=sha(path))
 for i,u in enumerate(units[:21]):
  k=u.split('/',1)[1];f='results/'+k+'/scores.npz'
  assert sha(p16/f)==hist[f]
  b='blind/'+k+'/U_Fill_B10.npy';assert sha(p15/b)==bl[b]
  d=p16/'local'/k;h=read(p16/'plan.json')
  assert sha(d/'streams.npz')==h['units'][k]['local/'+k+'/streams.npz']
  assert sha(d/'pools.npz')==h['selectors'][k]['pools.npz']
  z=np.load(p16/f);assert set(groups)-set(z.files)=={'B10_G60'}
  info[u]=dict(scores=hist[f],ref=bl[b],pools=sha(d/'pools.npz'),streams=sha(d/'streams.npz'))
  with zipfile.ZipFile(f'old{i}.zip','w',8,compresslevel=1) as ar:
   ar.write(p15/b,f'old/{i}/ref.npy')
   for n in ['pools.npz','streams.npz']:ar.write(d/n,f'old/{i}/'+n)
   if i==0:
    np.savez('check.npz',Frozen=z['Frozen'],B10_D60=z['B10_D60'])
    ar.write('check.npz')
  print(i,flush=True)
 write('targets.json',mds);write('reuse.json',info)
if __name__=='__main__':prep()

from pathlib import Path
import numpy as np,json,hashlib,zipfile,shutil
from itertools import product
a=Path('../TS14');b=Path('../TS13')
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,x):Path(f).write_text(json.dumps(x,indent=1),encoding='utf8')
def prepare():
 plan=read(a/'plan.json')
 for f,h in plan['code'].items():assert sha(a/f)==h
 assert sha(a/'seal.json')==read(a/'analysis/gate.json')['seal']
 assert plan['parent']==sha(b/'plan.json')
 for f,h in read(b/'history_hashes.json').items():assert sha(f)==h
 for f,h in read(a/'inputs.json').items():assert sha(b/f)==h
 base=read(a/'default.json')['config']
 assert base==plan['groups']['chanFill_NH']['cfg']
 for f in ['engine.py','base9.py','protocol.py','recover/ops.py','align/bank.py','inputs.json']:
  Path(f).parent.mkdir(exist_ok=True);shutil.copyfile(a/f,f)
 groups={}
 for pool,mode,rule in product('UNREF',['Fill','Full'],['P10','B10','B30']):
  if (pool!='U' and rule=='B30') or (pool in 'EF' and mode=='Full'):continue
  groups['_'.join([pool,mode,rule])]=base|dict(rewrite=mode=='Full',basis='pool' if rule=='P10' else 'batch',fraction=.3 if rule=='B30' else .1)
 old=read(a/'seal.json')['files'];inputs=read('inputs.json')
 with zipfile.ZipFile('input.zip','w',8,compresslevel=1) as z:
  for f in list(inputs):z.write(b/f,f)
  for f,h in old.items():
   if '/chanFill_NH.' not in f:continue
   assert sha(a/f)==h
   dest='baseline/'+f[8:];inputs[dest]=h;z.write(a/f,dest)
  assert sum(f.startswith('baseline') for f in inputs)==63
  for path in b.glob('streams/*/*.npz'):
   k=path.relative_to(b/'streams').with_suffix('').as_posix()
   st=np.load(path);pool=np.load(Path('../TS9/pools/main')/(k+'.npz'))['D60']
   assert np.isin(st['D'],pool).all()
 for f in ['design.py','engine.py','align/bank.py']:assert sha(a/f)==plan['code'][f]
 write('plan.json',dict(version='TS15.1',parent=sha(a/'plan.json'),groups=groups,inputs=inputs,
  code={f:sha(f) for f in ['engine.py','protocol.py','base9.py','recover/ops.py','align/bank.py','job.py','prepare.py','gate.py']},
  budget='21 x (6 U + 8 N/R) recovery trajectories, 18 references x 2 target pools. E/F use frozen U features. No adaptive additions.',
  streams='Sorted original starts. PCG64 R by machine/seed, common N/R batch and reference ranks by proportional mapping of U indices. TS14 input mask and local stream. Final and init masks by original start.',
  decision='D60 AP primary. Retain P10 if absolute delta <.005 or seed signs conflict. Follow screening only above .015 with >=4 machines, >=2 seeds and matched-size gain. Stop if Fill N-U,N-R,E-F all below .005 without stable improvement elsewhere, otherwise defer. No oracle selection.'))
 print(len(groups),sha('plan.json'))
if __name__=='__main__':prepare()

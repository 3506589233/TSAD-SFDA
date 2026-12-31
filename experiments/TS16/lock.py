from base9 import *
import shutil
p13=Path('../TS13');h13=read(p13/'plan.json')['code']
code=['base9.py','engine.py','protocol.py','recover/ops.py','align/bank.py']
for f in code:
 assert sha(p13/f)==h13[f];Path(f).parent.mkdir(exist_ok=True)
 shutil.copyfile(p13/f,f)
code+=['lock.py','prepare.py','job.py']
assert read('../TS15/plan.json')['groups']['U_Fill_P10']==read('../TS14/default.json')['config']
ref=read('refs.json');inv=read('inputs.json')
a=read(p13/'inputs.json')
files={f:h for f,h in a.items() if not f.startswith('streams/')}
p=dict(version='TS16.1',code={f:sha(f) for f in code},inputs=files,units={},runs={},selectors={},
 primary='NH_TPr minus NH_TP, AP, equal k, equal machines excluding 1-7. Inspect cross-seed and machine agreement, simple alternatives, matched distributions, UU and D60. No search.',
 history={f:sha(f) for f in ['inputs.json','indices.csv','matches.csv','refs.json','../TS11/plan.json','../TS12/plan.json','../TS15/plan.json','../TS15/blind_seal.json','../TS11/plan/pools.py','../TS11/sig/response.py','../TS12/design/design.py']})
for j,k in enumerate(keys):
 d=Path('local')/k
 flows=dict(np.load(d/'streams.npz'));flows.pop('ref')
 old=np.load(d/'reuse.npz')
 p['selectors'][k]={f:sha(d/f) for f in ['pools.npz','signals.npz']}
 paths={f'refs/{k}/{r}.npy':Path(f) for r,f in ref[k].items()}
 paths.update({(d/f).as_posix():d/f for f in ['streams.npz','reuse.npz']})
 paths['streams/'+k+'.npz']=p13/'streams'/(k+'.npz')
 p['units'][k]={f:sha(v) for f,v in paths.items()}
 for f in ref[k].values():assert sha(f)==inv[f]
 runs={};cache={}
 for r in ['A0','NH','B10']:
  for g,x in sorted(flows.items(),key=lambda q:(r+'_'+q[0]) not in old.files):
   if r=='B10' and g not in ['TP','TPr','G_TP','D60']:continue
   name=r+'_'+g;digest=hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()
   source=cache.setdefault((r,digest),name if name in old.files else 'fit:'+name)
   runs[name]=dict(flow=digest,source=source)
 assert len(runs)==38
 p['runs'][k]=runs
 with zipfile.ZipFile(f'{j}.zip','w',8,compresslevel=1) as z:
  for f,v in paths.items():z.write(v,f)
 print(j,flush=True)
write('plan.json',p)
with zipfile.ZipFile('start.zip','w',8,compresslevel=1) as z:
 for f,h in files.items():
  assert sha(p13/f)==h;z.write(p13/f,f)
 for f in code+['plan.json']:z.write(f)
print(sha('plan.json'))


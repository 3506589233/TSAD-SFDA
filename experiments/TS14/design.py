from pathlib import Path
import sys,json,hashlib,time,zipfile,os
import numpy as np
prior=Path('../TS13')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,d):Path(p).write_text(json.dumps(d,indent=1,allow_nan=False),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
keys=[f'machine-1-{i}/seed{s}' for i in range(2,9) for s in (42,1234,2026)]
focus='sharedFull chanFill rateFill perchanFill'.split()
def configs(old):
 out={}
 def add(name,parent,t=.1,ab='HH',snap=False,**kw):
  c=old[parent]|dict(ab=ab,temp=t,d60=True,**kw)
  out[name]=dict(cfg=c,snapshot=snap,parent=parent)
 add('HH','HH',snap=True);add('Cold','Cold',.01,snap=True)
 for x in ('ten','shared','perchan','chan','rate'):
  for mode in ['Fill','Full']:
   b=x+mode
   for t,tag in [(.1,''),(.01,'_cold')]:
    for ab in (['HH','NH','NN'] if b in focus else ['HH']):
     add(b+tag+('' if ab=='HH' else '_'+ab),b,t,ab,b in focus)
 for t,tag in [(.1,''),(.01,'_cold')]:
  for b in ['tenFull','sharedFill','tenFill']:
   add(b+tag+'_NN',b,t,'NN')
  for ab in ['HH','NH','NN']:
   add('sharedFullCrop'+tag+'_'+ab,'sharedFull',t,ab,view='crop')
 return out
def check():
 p=read('plan.json')
 for f,h in p['code'].items():assert sha(f)==h,f
 return p
def names(p):
 for g,a in p['groups'].items():
  yield g
  if a['snapshot']:yield g+'_250'
def lock():
 a=read(prior/'plan.json')
 for f,h in a['code'].items():assert sha(prior/f)==h,f
 for f,h in read(prior/'inputs.json').items():assert sha(prior/f)==h,f
 for f,h in read(prior/'history_hashes.json').items():assert sha(prior/f)==h,f
 assert sha(prior/'seal.json')==read(prior/'analysis/gate.json')['seal']
 oldseal=read(prior/'seal.json')['files']
 groups=configs(a['configs'])
 files=['base9.py','protocol.py','recover/ops.py','align/bank.py','probe.py','inputs.json']
 for f in files:
  path=Path(f);path.parent.mkdir(exist_ok=True)
  path.write_bytes((prior/f).read_bytes())
 src=(prior/'engine.py').read_text(encoding='utf-8-sig')
 needle="   if g=='Epoch6'"
 assert src.count(needle)==1
 Path('engine.py').write_text(src.replace(needle,"   if j==249 and c.get('snapshot'):\n    self.finish(g+'_250',net,c,out,bank,flat[:32000],values,updates,t,first,diag,None)\n"+needle),encoding='utf8')
 cache={}
 with zipfile.ZipFile('input.zip','w',8,compresslevel=1) as z:
  for f in read('inputs.json'):z.write(prior/f,f)
  for k in keys:
   for g,v in groups.items():
    if v['snapshot'] or not k.endswith('seed42') or g!=v['parent']:continue
    assert v['cfg']==a['configs'][g]|dict(d60=True)
    for ext in ['pt','npz','json']:
     f=f'results/{k}/{g}.{ext}'
     assert sha(prior/f)==oldseal[f]
     z.write(prior/f,'cache/'+f[8:]);cache['cache/'+f[8:]]=oldseal[f]
   for g in ['HH','Cold',*focus]:
    if g!='HH' and not k.endswith('seed42'):continue
    f=f'results/{k}/{g}.npz'
    assert sha(prior/f)==oldseal[f]
    z.write(prior/f,'control/'+f[8:]);cache['control/'+f[8:]]=oldseal[f]
 import io
 k=keys[0];v9=Path('../TS9/results/main')/k
 audit=read(v9/'audit.json')
 buf=io.BytesIO()
 with np.load(v9/'scores.npz') as old:
  np.savez(buf,**{g:old[g+'_200'] for g in ('UU','D60','Frozen')},first=[audit['groups'][g]['fit']['first_loss_M'] for g in ('UU','D60')])
 with zipfile.ZipFile('replay.zip','w',8) as z:
  z.write(Path('../TS5_v2/blind')/k/'recovery/ref.npy','ref.npy');z.writestr('expected.npz',buf.getvalue())
 p=dict(version='TS14.1',parent=sha(prior/'plan.json'),groups=groups,cache=cache,
   code={f:sha(f) for f in files+['engine.py','design.py','train.py','choose.py']},
   pairing='TS13 fixed starts, init, neutral and input orders. Full 7 x 3, fixed MMD 200 x 128 on U and D. Single 500-step trajectory per group. 250 for focus and crop HH/Cold only.',
   decision='Development only. Primary D60 six machines. Stable loss if mean AP <= -0.005 and both 1234/2026 negative, or all three negative and >=4 machine losses. Exclude vs HH or matched parent. Near within .003 AP. Prefer NN then NH then HH only with no clear cost. Exact gates in choose.py. No search after labels.')
 p.update(trajectories=len(groups)*21,reused=sum(f.endswith('.pt') for f in cache),alignments=len(list(names(p)))*42)
 p['first']={f[8:-4]:read(prior/'results'/(f[8:-4]+'.json'))['first'] for f in cache if f.startswith('control/')}
 p['audit_revision']='Retain original outputs. For retraining MAE >= .005 check saved-weight reload MAE < .0005. First two losses always checked. See investigation.json.'
 write('plan.json',p);print(len(groups),p['trajectories'],p['reused'],p['alignments'])
if __name__=='__main__':lock()



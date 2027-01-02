"""Run before training, without opening target label files."""
from pathlib import Path
import hashlib,json,shutil,csv,re
import numpy as np
old=Path('../TS20')
prior=Path('../TS19/train')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,obj):
 p=Path(p);s=json.dumps(obj,ensure_ascii=False,indent=1).encode()
 if p.exists():assert p.read_bytes()==s,p
 else:p.write_bytes(s)
def copy(f,g):
 g=Path(g);g.parent.mkdir(parents=True,exist_ok=True)
 if g.exists():assert sha(g)==sha(f),g
 else:shutil.copyfile(f,g)
def uid(t,s):return '/'.join([t[k] for k in ['dataset','source','target']]+['seed'+str(s)])
def unit(t,s):return {k:t[k] for k in ['dataset','source','target']}|dict(seed=s)
mapping=dict(Frozen='Frozen',F0='F_UU_0',A0='J_UU_A',S0='J_UU_S')
mapping['00']='J_UU_0'
extra='0C 0R AC AR SC SR Ah Sh'.split()
def audit():
 v=read(old/'audit_summary.json')
 assert sha(old/'plan.json')==v['plan_sha256']
 rows=[]
 for ds,rec in v['datasets'].items():
  f=old/rec['seal_file'];assert sha(f)==rec['seal_sha256']
  seal=read(f)
  for rel,h in {**seal['weights'],**seal['inputs']}.items():assert sha(old/rel)==h,rel
  for u in seal['units']:
   key=uid(u,u['seed']);d=old/'result'/key
   assert sha(d/'done.json')==u['done_sha256']
   for rel,h in u['files'].items():assert sha(d/rel)==h
   m=read(d/'meta.json');assert m['plan_file_sha256']==v['plan_sha256'] and m['unit']==key
   assert m['window']==100 and m['steps']==200 and m['batch']==128
   for k in ['source_weights','target_input']:assert sha(old/m[k]['path'])==m[k]['sha256']
   for g in ['F_UU_0','J_UU_0','J_UU_A','J_UU_S']:
    z=m['gradient_paths'][g]['M'];assert z['target_requires_grad'] and z['reference_requires_grad']==g.startswith('J')
    a=m['group_metas'][g];assert a['lr']==1e-5 and a['steps']==200 and a['spec']['target_pool']=='UU' and a['spec']['ref_input']=='nh'
    w=m['fixed_weights'][g];assert w['classifier_unchanged'] and w['source_weight_sha256']==m['source_weights']['sha256']
   nh=re.search(r'"nh_recovered_sha256": "([a-f0-9]{64})"',json.dumps(m['nh']))[1]
   rows.append(dict(unit=key,checkpoint=m['source_weights']['sha256'],target_hash=m['target_input']['sha256'],nh=nh,done=u['done_sha256'],scores=u['files']['scores.npz'],index=u['files']['index.npz'],flows=u['files']['flows.npz']))
 assert len(rows)==135
 with open('reuse.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('verified',len(rows),flush=True)
def prepare():
 p=read(old/'plan.json');s=read('source/audit.json')['selected']
 seeds=p['seeds'];tasks=[];units=[]
 for t in p['tasks']:
  a={k:t[k] for k in ['dataset','source','target']}
  branch=t['dataset']!='MSL'
  tasks.append(a|dict(groups=list(mapping)+(extra if branch else [])))
  if not branch:continue
  for seed in seeds:
   units.append(unit(a,seed)|dict(groups=extra))
   key=uid(a,seed)
   for name in ['index.npz','flows.npz','meta.json']:copy(old/'result'/key/name,Path('history')/key/name)
   for rel in [f"inputs/{a['dataset']}/{a['target']}.npy",f"weights/{a['dataset']}/{a['source']}/seed{seed}.pt"]:copy(old/rel,rel)
 h=read(prior/'input_manifest.json')['files']
 for i in [3,4,6,7,9]:
  b=f'machine-2-{i}';a=dict(dataset='SMD',source='machine-2-1',target=b,groups=list(mapping))
  tasks.append(a)
  rel=f'targets/{b}.npy';assert sha(prior/rel)==h[rel]
  assert np.array_equal(np.load(prior/rel),np.loadtxt(f'D:/Datasets/DACAD/SMD/{b}.txt',delimiter=','))
  copy(prior/rel,f'inputs/SMD/{b}.npy')
  for seed in seeds:
   units.append(unit(a,seed)|dict(groups=a['groups']))
   rel=f'old/machine-2-1/{b}/seed{seed}.npz';assert sha(prior/rel)==h[rel]
   out=Path('inputs/SMD')/rel[4:];out.parent.mkdir(exist_ok=True,parents=True)
   with np.load(prior/rel) as z:np.savez_compressed(out,**{k:z[k] for k in ['ref','f_uu','f_g60','p_g60','frozen']})
 if s:
  for b in sorted({'F-5'}|{a['target'] for a in tasks if a['dataset']=='MSL'}):
   if b==s:continue
   a=dict(dataset='MSL',source=s,target=b,groups=['Frozen','00','A0'])
   tasks.append(a)
   copy(f'D:/Datasets/DACAD/MSL_SMAP/test/{b}.npy',f'inputs/MSL/{b}.npy')
   for seed in seeds:units.append(unit(a,seed)|dict(groups=a['groups']))
 assert len(tasks)==50+26*bool(s) and len(units)==72+78*bool(s)
 assert len({uid(t,t['seed']) for t in units})==len(units)
 files={f.as_posix():sha(f) for base in ['history','weights','inputs'] for f in sorted(Path(base).rglob('*')) if f.is_file() and not f.as_posix().startswith('weights/MSL/')}
 plan={k:p[k] for k in ['model','seeds','adaptation','source_training','streams']}
 plan.update(parent='0ac45557661eab75328f47c64f7f8911a183986e',tasks=tasks,units=units,source=s,ts20_plan=sha(old/'plan.json'),reuse=sha('reuse.csv'),qualification=sha('source/audit.json'),inputs=files,aliases=mapping,
 rule='TS20 NH J_UU, H frozen top40% most stable 10%, N lowest floor20% by p then start excluding H, independent N draws, A CE1 S relu(p0-p)^2 C CE0 R relu(p-p0-0.05)^2, means weight 1 or h half anomalous only. If NH differs replay matched 00r/A0r/S0r for branch only.',
 analysis='All test N-100 stride 1, any positive, no PA. TS20 first ascending PR F1 max, macro strict >, AP, ROC. Equal seeds then directed tasks. Frozen q95 all windows strict >, FPR at min 80% recall. Main 00-Frozen,00-F0,A0-00,S0-00; branch AR-A0,SR-S0,interactions vs 0R-00 and CE/half controls. No pooled datasets.')
 put('plan.json',plan);print(len(tasks),len(units),sha('plan.json'))
if __name__=='__main__':
 import sys
 audit()
 if '--audit' not in sys.argv:prepare()

"""Prepare target features without opening any target label file for evaluation."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,json,sys,shutil
D=Path('D:/Datasets/DACAD')
old=Path('../TS19/train')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding='utf8')
hist=read(old/'input_manifest.json')['files']
seeds=[42,1234,2026]
matrix=['Frozen']+[f'{a}_{b}_{c}' for a in ['F','J'] for b in ['UU','G60'] for c in ['0','S','A']]
add=['J_UU_A_'+k for k in ['top','stable','match1','match2','match3']]+['Only_A','J_UU_0_raw','J_UU_A_raw']
tasks=[];hashes={};mapping={};origin={}
def checkold(path):
 f=old/path;assert sha(f)==hist[path];return f
def task(ds,a,m,extra):
 key=f'{ds}/{m}';f=Path('inputs')/(key+'.npy')
 f.parent.mkdir(exist_ok=True,parents=True)
 if key not in mapping:
  if ds=='SMD':
   raw=D/'SMD'/(m+'.txt')
   x=np.load(checkold('targets/'+m+'.npy'))
   assert np.array_equal(x,np.loadtxt(raw,delimiter=','))
   info=dict(channels='SMD test, original order')
  elif ds=='Boiler':
   raw=D/'Boiler'/(m+'.csv')
   assert sha(raw)==sha(D/'_raw/SASA_Boiler'/m/'test.csv')
   df=pd.read_csv(raw,usecols=list(range(22)))
   mins=df.TIME.str.extract(r'(\d+)hh(\d+)mm').astype(int).values@[60,1]
   x=df.iloc[:,2:].to_numpy(dtype=np.float64)
   info=dict(id=int(df.iloc[0,0]),channels=list(df.columns[2:]),time_step_not_15min=int((np.diff(mins)%1440!=15).sum()),unit='CSV row, file order, no interpolation or concatenation')
   assert df.iloc[:,0].nunique()==1
  else:
   raw=D/'MSL_SMAP/test'/(m+'.npy')
   x=np.load(raw);info=dict(channels='telemetry and command context in stored order')
  assert x.shape[1]==dict(SMD=38,Boiler=20,MSL=55)[ds] and np.isfinite(x).all()
  np.save(f,x);origin[str(raw.relative_to(D).as_posix())]=sha(raw)
  mapping[key]=info|dict(points=len(x),windows=len(x)-100,shape=list(x.shape),sha256=sha(f))
 if ds=='SMD':
  for seed in seeds:
   rel=f'{a}/{m}/seed{seed}.npz'
   u=Path('inputs/SMD')/rel;u.parent.mkdir(parents=True,exist_ok=True)
   with np.load(checkold('old/'+rel)) as z:
    np.savez_compressed(u,**{k:z[k] for k in ['ref','f_uu','f_g60','p_g60','frozen']})
 tasks.append(dict(dataset=ds,source=a,target=m,extra=extra,groups=matrix+add if extra else matrix))
for a in ['machine-1-1','machine-2-1']:
 for seed in seeds:
  p=f'weights/{a}/seed{seed}.pt';out=Path('weights/SMD')/a/Path(p).name;out.parent.mkdir(exist_ok=True,parents=True)
  shutil.copyfile(checkold(p),out)
 if a=='machine-1-1':
  for j in range(2,9):task('SMD',a,f'machine-1-{j}',True)
 for j in (2,5,8):task('SMD',a,f'machine-2-{j}',False)
for a in '123':
 for m in '123':
  if a!=m:task('Boiler',a,m,True)
meta=D/'MSL_SMAP/labeled_anomalies.csv'
ids=pd.read_csv(meta,usecols=['chan_id','spacecraft'])
for m in sorted(ids[ids.spacecraft=='MSL'].chan_id):
 if m!='F-5':task('MSL','F-5',m,False)
assert len(tasks)==45 and sum(len(x['groups'])*3 for x in tasks)==2067
for p in list(Path('inputs').rglob('*.*'))+list(Path('weights/SMD').rglob('*.pt')):hashes[p.as_posix()]=sha(p)
for m in '123':
 f=f'_raw/SASA_Boiler/{m}/train.csv';origin[f]=sha(D/f)
origin['MSL_SMAP/test/F-5.npy']=sha(D/'MSL_SMAP/test/F-5.npy')
origin['MSL_SMAP/labeled_anomalies.csv']=sha(meta)
plan=dict(version='TS20.1',parent='0a81931ddf5446e8c25d19d581cdbb77f3e2e277',seeds=seeds,tasks=tasks,
 sources=[dict(dataset='SMD',source='machine-'+str(i)+'-1',channels=38,split='historical S1') for i in [1,2]],
 origin=origin,mapping=mapping,inputs=hashes,
 provenance=dict(SMD='DACAD/SMD, TS19 sealed S1 weights and streams',Boiler='SASA-pytorch 53b80ea8efd3483e113f2083363d11c11888f698, train for supervised sources, DACAD test for targets',MSL='Telemanom via local DACAD Kaggle v1, DACAD/main/main_MSL.py F-5 to all other MSL, inclusive intervals'),
 permissions='Source train/validation labels only for S1. Separate target feature export. No target labels or source statistics for adaptation. Seal complete dataset before evaluation. Boiler source prefix overlaps other tasks: development only.',
 model=read(old/'plan.json')['model']|dict(num_inputs={'SMD':38,'Boiler':20,'MSL':55}),
 source_training='TS17 S1 ordinary train z-score, CE, 20 epochs Adam 1e-4 betas 0.5/0.99 wd 1e-4 batch128 keep short, source validation AP then AUROC then earliest',
 adaptation='S_target winsor statistics (1/99), original values. N-100 x 100 stride1; independent encoder Adam lr1e-5 200 x128, eval, fixed head, each loss mean coefficient 1; MMD biased sigmas .25/.5/1/2; F detached S1 NH, J shared both sides. TS17 full NH Fill P10 500 steps; raw controls independent samples.',
 pools='G60 smallest mean Euclidean 10NN gap>=100, TS17 tie RNG; H stable 10% inside top 40%, TS19 4x NoiseCos std .02 active channels, ties by start, 2% stratified match x3; S squared one-sided decrease, A CE1. Shared draws per branch, P independent.',
 emphasis='J_UU_A',reuse='SMD Frozen after replay; regenerate NH together per unit since historical reference windows not saved; no mixed-reference endpoints',
 evaluation='PR ascending first maximum F1, macro strict >; AP and AUROC, NA single class, no PA; repeats then seeds then tasks equal; SMD7, six,1-7 and 2x3 separately, Boiler6 and by source, MSL26')
if Path('data/sources.json').exists():
 plan['sources']+=[{k:a[k] for k in ['dataset','source','split','channels','window_counts']} for a in read('data/sources.json')]
 assert len(plan['sources'])==6
plan.update(streams='TS17 PCG64 using target name and seed, suffix jitter seed+100000*numeric suffix, TS19 independent P, 50 bins. G60 ties seeded, H ties by start.',source_boundary='Boiler admissible cut nearest 80% of SASA train without splitting anomaly event. F-5 cut 3625 mid single event, train/validation no common points.',dacad_commit='8a2afa6fe0810c7b52a31f759e393312f28e0069',counts=dict(tasks=45,units=135,scores=2067))
save('plan.json',plan);print(len(tasks),len(plan['sources']),len(hashes))

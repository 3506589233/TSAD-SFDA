from prepare import *
import subprocess as sp,time,sys,concurrent.futures as cf,os
p=read('plan.json')
def run(cmd,log):
 for trial in range(2):
  if cmd[0]=='source/train.py':
   d=Path('source/outputs/s1/machine-2-1')/('seed'+cmd[-1])
   if d.exists() and not (d/'run.json').exists():d.rename(d.with_name(d.name+'.failed'+str(time.time_ns())))
  with open(log,'a') as f:
   if sp.call([sys.executable,'-u',*cmd],stdout=f,stderr=sp.STDOUT)==0:return
  time.sleep(4)
 raise RuntimeError(cmd)
def train(s):
 a='machine-2-1';d=Path('source/outputs/s1')/a/f'seed{s}'
 if not (d/'run.json').exists():run(['source/train.py','s1','--source',a,'--seed',str(s)],f'train{s}.log')
 v=read(d/'run.json');rows=read(d/'epochs.json')
 assert len(rows)==20 and sha(d/'model.pt')==v['checkpoint_sha256']
 assert v['selected_epoch']==min(rows,key=lambda r:(-r['val_average_precision'],-r['val_auroc'],r['epoch']))['epoch']
 dst=Path('weights')/a;dst.mkdir(parents=True,exist_ok=True)
 for name,ext in [('model.pt','.pt'),('run.json','.json'),('epochs.json','.epochs.json')]:shutil.copyfile(d/name,dst/(str(s)+ext))
 print('trained',s,v['selected_epoch'],flush=True)
def worker(i):
 if i<21:
  while not Path(f'old/{i}/streams.npz').exists():time.sleep(2)
 run(['adapt.py',str(i)],f'lane{i}.log')
 print('finished',i,time.strftime('%H:%M:%S'),flush=True)
def mainjob():
 for f,h in p['inputs'].items():assert sha(f)==h,f
 for f,h in p['code'].items():assert sha(f)==h,f
 worker(0)
 with cf.ThreadPoolExecutor(2) as ex:list(ex.map(train,seeds))
 write('models.json',{f.as_posix():sha(f) for f in Path('weights').rglob('*') if f.is_file()})
 todo=[i for i,u in enumerate(units) if not u.startswith('machine-3-1/')]
 assert len(todo)==63
 with cf.ThreadPoolExecutor(2) as ex:
  jobs=[ex.submit(worker,i) for i in todo[21:]+todo[1:21]]
  for j in cf.as_completed(jobs):j.result()
 files={f:sha(f) for f in ['models.json','plan.json',*read('models.json')]}
 for i in todo:
  d=Path('result')/units[i]
  for f,h in read(d/'done.json')['files'].items():
   assert sha(d/f)==h;files[(d/f).as_posix()]=h
  files[(d/'done.json').as_posix()]=sha(d/'done.json')
 write('seal.json',dict(files=files,utc=time.time()))
 with zipfile.ZipFile('archive.zip','w') as z:
  for f in [*files,'seal.json']:z.write(f)
 print('sealed',sha('archive.zip'),flush=True)
if __name__=='__main__':mainjob()


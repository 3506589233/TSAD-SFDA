"""Optional FunHPC transfer helpers. Use a configured SSH alias."""
from base9 import *
import subprocess as sp
root='/data/coding/TSAD-SFDA/experiments/TS16'
opts=['-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=20']
def ssh(cmd):sp.run(['ssh',*opts,'funhpc',cmd],check=True)
def remote(cmd):ssh('cd '+root+' && export PATH=/data/miniconda/envs/torch/bin:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 && '+cmd)
def put(f):
 sp.run(['scp',*opts,f,'funhpc:'+root+'/'],check=True)
 remote(f'echo "{sha(f)}  {f}" | sha256sum -c - && python -m zipfile -e {f} .')
def send(j):
 for t in range(5):
  try:
   put(str(j)+'.zip');remote(f'touch {j}.ready');return
  except sp.CalledProcessError:
   if t==4:raise
   time.sleep(4)
def verify():
 a=read('seal.json')['files']
 assert set(a)=={'plan.json','probe.json'}|{f'results/{k}/{n}' for k in keys for n in ['done.json','scores.npz']}
 for f,h in a.items():assert sha(f)==h,f
 for k in keys:
  d=Path('results')/k
  assert read(d/'done.json')['digest']==sha(d/'scores.npz')
  z=np.load(d/'scores.npz');old=np.load(Path('local')/k/'reuse.npz')
  assert set(z.files)==set(read('plan.json')['runs'][k])|{'Frozen'}
  for g in old.files:assert np.array_equal(z[g],old[g])
  for g in z.files:assert z[g].shape==old['Frozen'].shape and np.isfinite(z[g]).all()
 print('verified',sha('seal.json'),flush=True)
def get():
 f='scores.zip'
 h=sp.check_output(['ssh',*opts,'funhpc','cd '+root+' && sha256sum '+f],text=True).split()[0]
 sp.run(['scp',*opts,'funhpc:'+root+'/'+f,'.'],check=True)
 assert sha(f)==h
 with zipfile.ZipFile(f) as z:
  assert z.read('plan.json')==Path('plan.json').read_bytes()
  for n in z.namelist():
   if n!='plan.json':z.extract(n)
 verify()
if __name__=='__main__':
 for cmd in sys.argv[1:]:
  if cmd=='init':
   ssh('nvidia-smi -L; mkdir -p '+root)
   put('start.zip')
  elif cmd=='send0':send(0)
  elif cmd=='start':remote('test ! -e master.pid && (nohup python -u job.py >master.log 2>&1 </dev/null & echo $! >master.pid)')
  elif cmd=='feed':
   for j in range(1,21):
    if sp.run(['ssh',*opts,'funhpc',f'test -f {root}/{j}.ready']).returncode:send(j)
  elif cmd=='status':remote('tail -n 4 *.log; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv;ls *.ready|wc -l')
  elif cmd=='monitor':remote('while ! grep -q "^sealed" master.log;do if grep -q Traceback *.log;then tail -n 10 *.log;exit 1;fi;sleep 30;done;tail master.log')
  elif cmd=='get':get()
  elif cmd=='verify':verify()
  else:remote(cmd)

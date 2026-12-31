"""Optional FunHPC transfer helpers. Use a configured SSH alias."""
from base9 import *
import subprocess as sp
root='/data/coding/TSAD-SFDA/experiments/TS15'
opts=['-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=20']
def ssh(cmd):sp.run(['ssh',*opts,'funhpc',cmd],check=True)
def remote(cmd):ssh('cd '+root+' && export PATH=/data/miniconda/envs/torch/bin:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 && '+cmd)
def put(f):
 sp.run(['scp',*opts,f,'funhpc:'+root+'/'],check=True)
 remote(f'echo "{sha(f)}  {f}" | sha256sum -c - && python -m zipfile -e {f} .')
def code():
 with zipfile.ZipFile('job.zip','w',8) as z:
  for f in ['plan.json',*read('plan.json')['code']]:
   z.write(f)
 put('job.zip')

def get(stage):
 f=stage+'.zip'
 remote('sha256sum '+f)
 sp.run(['scp',*opts,'funhpc:'+root+'/'+f,'.'],check=True)
 print(sha(f))
 with zipfile.ZipFile(f) as z:
  assert z.read('plan.json')==Path('plan.json').read_bytes()
  for n in z.namelist():
   if n!='plan.json':z.extract(n)
 from gate import verify
 verify(stage);print('verified')
if __name__=='__main__':
 stage=sys.argv[1]
 for cmd in sys.argv[2:]:
  if cmd=='init':
   ssh('nvidia-smi -L; mkdir -p '+root)
   put('input.zip');code()
  elif cmd=='pools':put('pools.zip')
  elif cmd=='start':remote(f'test ! -e {stage}.pid && (nohup python -u job.py {stage} 2 >{stage}.log 2>&1 </dev/null & echo $! >{stage}.pid)')
  elif cmd=='status':remote(f'tail -n 2 {stage}*.log; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv;find {stage} -name "*.json"|wc -l')
  elif cmd=='monitor':remote(f'while ! grep -q "^sealed" {stage}.log;do if grep -q Traceback {stage}*.log;then tail -n 10 {stage}*.log;exit 1;fi;sleep 40;done;tail {stage}.log')
  elif cmd=='get':get(stage)
  else:remote(cmd)

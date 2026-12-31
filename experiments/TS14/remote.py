"""Optional FunHPC transfer helpers. Use a configured SSH alias."""
from base9 import *
import subprocess as sp
root='/data/coding/TSAD-SFDA/experiments/TS14'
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
def collect():
 f='results.zip'
 remote('sha256sum '+f)
 sp.run(['scp',*opts,'funhpc:'+root+'/'+f,'.'],check=True)
 print(sha(f))
 with zipfile.ZipFile(f) as z:
  assert z.read('plan.json')==Path('plan.json').read_bytes()
  for p in z.namelist():
   assert not Path(p).is_absolute() and '..' not in Path(p).parts
   if p!='plan.json':z.extract(p)
 sp.run([sys.executable,'-B','train.py','verify'],check=True)
if __name__=='__main__':
 for cmd in sys.argv[1:]:
  if cmd=='init':
   ssh('nvidia-smi -L; df -h /data; mkdir -p '+root)
   put('input.zip');put('replay.zip');code()
  elif cmd=='code':code()
  elif cmd=='probe':remote('python -u probe.py && sha256sum probe.json | cut -d " " -f1 >probe.ok && cat probe.json')
  elif cmd.startswith('start'):
   n=int(cmd[5:])
   remote(f'test ! -e pid && (nohup python -u train.py start {n} >master.log 2>&1 </dev/null & echo $! >pid)')
  elif cmd=='status':remote('tail -n 2 *.log; nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw --format=csv; find results -name "*.json"|wc -l')
  elif cmd=='monitor':remote('while ! grep -q "^sealed" master.log; do if grep -q Traceback *.log || ! kill -0 $(cat pid) 2>/dev/null; then tail -n 8 *.log;exit 1;fi;sleep 45;done; tail master.log')
  elif cmd=='get':collect()
  else:remote(cmd)


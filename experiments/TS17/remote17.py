from prepare import *
import subprocess as sp,sys,time,concurrent.futures as cf
root='/data/coding/TSAD-SFDA/experiments/TS17'
opts=['-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=20']
def ssh(cmd,**kw):
 return sp.run(['ssh',*opts,'funhpc',cmd],check=True,**kw)
def remote(cmd,**kw):
 return ssh('cd '+root+' && export PATH=/data/miniconda/envs/torch/bin:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 && '+cmd,**kw)
size=4*1024**2
def piece(q):
 f,i=q;dst=f+'.part%04d'%i
 with open(f,'rb') as stream:stream.seek(i*size);x=stream.read(size)
 h=hashlib.sha256(x).hexdigest()
 for j in range(8):
  try:
   remote(f'cat > {dst} && echo "{h}  {dst}"|sha256sum -c --status',input=x,timeout=240)
   return
  except (sp.CalledProcessError,sp.TimeoutExpired):time.sleep(j+1)
 raise RuntimeError(dst)
def send(f):
 with cf.ThreadPoolExecutor(10) as ex:list(ex.map(piece,[(f,i) for i in range((Path(f).stat().st_size+size-1)//size)]))
 remote(f'cat {f}.part* > {f} && echo "{sha(f)}  {f}"|sha256sum -c - && python -m zipfile -e {f} . && touch {f}.ok')
def get(f):
 h=remote('sha256sum '+f,stdout=sp.PIPE).stdout.decode().split()[0]
 sp.run(['scp',*opts,'funhpc:'+root+'/'+f,'.'],check=True)
 assert sha(f)==h
 with zipfile.ZipFile(f) as z:
  assert z.read('plan.json')==Path('plan.json').read_bytes()
  for n in z.namelist():
   if n!='plan.json':z.extract(n)
 print(f,h)
if __name__=='__main__':
 for arg in sys.argv[1:]:
  if arg=='init':
   ssh('nvidia-smi -L; mkdir -p '+root)
   remote('python -c "import torch,numpy,scipy,sklearn;print(torch.__version__,numpy.__version__,scipy.__version__,sklearn.__version__)"')
  elif arg=='send':send('input.zip')
  elif arg=='feed':
   for i in range(1,21):
    if sp.run(['ssh',*opts,'funhpc',f'test -f {root}/old{i}.zip.ok']).returncode:send(f'old{i}.zip')
  elif arg=='start':remote('test ! -e master.pid && (nohup python -u job.py >master.log 2>&1 </dev/null & echo $! >master.pid)')
  elif arg=='status':remote('tail -n 3 master.log lane*.log; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv;find result -name done.json|wc -l')
  elif arg=='monitor':remote('while ! grep -q "^sealed" master.log;do if grep -q Traceback master.log;then tail -n 12 *.log;exit 1;fi;sleep 40;done;tail master.log')
  elif arg=='get':get('archive.zip')
  else:remote(arg)

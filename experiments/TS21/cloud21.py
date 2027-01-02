"""Local TS21 transfer and supervision. Run in TS21. Does not rent or release."""
from prepare21 import *
import subprocess,zipfile,sys,time
base='/data/coding/TSAD-SFDA/TS21'
py='/data/miniconda/envs/torch/bin/python'
def ssh(s):
 subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','funhpc',s],check=True)
def upload(f):
 subprocess.run(['scp','-o','BatchMode=yes',f,'funhpc:'+base+'/'],check=True)
 ssh(f"cd {base} && echo '{sha(f)}  {f}' | sha256sum -c && {py} -m zipfile -e {f} .")
def bundle():
 with zipfile.ZipFile('blind21.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  z.write('plan.json','blind/plan.json')
  for basepath in ['inputs','history','weights/SMD','weights/Boiler']:
   for f in sorted(Path(basepath).rglob('*')):
    if not f.is_file() or f.suffix not in (('.py',) if basepath in ['train','../TS20/engine'] else ('.npy','.npz','.json','.pt')):continue
    z.write(f,(f.as_posix()[3:] if basepath.startswith('../') else 'blind/'+f.as_posix()))
 print(sha('blind21.zip'))
def run(s):
 ssh(f"cd {base} && (nohup env OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 bash -ec \"{s}\" > run.log 2>&1 </dev/null & echo started)")
def stat():
 ssh(f"cd {base};date;tail -5 run.log;find blind/result -name done.json 2>/dev/null|wc -l;nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader;ls *.sha 2>/dev/null || true")
def get(f):
 subprocess.run(['scp','-o','BatchMode=yes','funhpc:'+base+'/'+f,'funhpc:'+base+'/'+f+'.sha','.'],check=True)
 assert sha(f)==Path(f+'.sha').read_text().split()[0]
 with zipfile.ZipFile(f) as z:
  for k in z.namelist():
   path=Path(k)
   assert path.parts[0] in ('result','weights') and not path.is_absolute() and '..' not in path.parts
   if not k.endswith('/'):
    if not path.exists():z.extract(k)
    assert sha(path)==hashlib.sha256(z.read(k)).hexdigest()
 print('verified',f,sha(f))
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='bundle':bundle()
 if cmd=='init':ssh(f'mkdir -p {base} && nvidia-smi && df -h /data && {py} -c "import torch,numpy;print(torch.__version__,numpy.__version__,torch.ones(1,device=\'cuda\'))"')
 if cmd=='upload':upload(sys.argv[2])
 if cmd=='status':stat()
 if cmd=='fetch':get(sys.argv[2])

 if cmd=='code':
  with zipfile.ZipFile('code21.zip','w',zipfile.ZIP_DEFLATED) as z:
   for f in ['plan.json','remote21.py','source/train.py','source/ts3_model.py','source/plan.json','source/data/sources.json']:z.write(f)
   for f in Path('source/data/blind_src').rglob('*.npy'):z.write(f)
   for f in Path('../TS20/engine').rglob('*.py'):z.write(f,f.as_posix()[3:])
   for f in Path('train').rglob('*.py'):z.write(f,'blind/'+f.as_posix())
  print(sha('code21.zip'))
 if cmd=='start':run(py+' -B -u remote21.py')

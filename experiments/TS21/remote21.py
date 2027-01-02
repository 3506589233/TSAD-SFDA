"""On the compute instance. Runs the source and adaptation in separate roots."""
import subprocess,sys,os,hashlib,shutil,zipfile,json
from pathlib import Path
def sha(f):
 h=hashlib.sha256()
 with open(f,'rb') as x:
  for chunk in iter(lambda:x.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def execute(dir,*args):
 subprocess.run([sys.executable,'-B','-u',*args],cwd=dir,check=True)
def collect(cwd,folder,name):
 with zipfile.ZipFile(name,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for f in sorted((cwd/folder).rglob('*')):
   if f.is_file():z.write(f,f.relative_to(cwd))
 Path(name+'.sha').write_text(sha(name)+'  '+name+'\n')
 print('ready',name,sha(name),flush=True)
if __name__=='__main__':
 assert sha('blind/plan.json')==sha('plan.json')
 p=json.loads(Path('plan.json').read_text())
 for rel,h in p['inputs'].items():assert sha(Path('blind')/rel)==h,rel
 execute('source','train.py','--lanes','3','--device','cuda')
 collect(Path('source'),'weights','models21.zip')
 for s in p['seeds']:
  f=Path('weights/MSL')/p['source']/f'seed{s}.pt'
  assert sha('source'/f)==json.loads(('source'/f).with_suffix('.json').read_text())['checkpoint_sha256']
  ('blind'/f).parent.mkdir(exist_ok=True,parents=True)
  shutil.copyfile('source'/f,'blind'/f)
 execute('blind','train/runner.py','--lanes','3','--device','cuda')
 assert len(list(Path('blind/result').rglob('done.json')))==len(p['units'])
 collect(Path('blind'),'result','results21.zip')

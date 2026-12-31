from remote import *
import concurrent.futures as cf
size=4*1024**2
def send_piece(t):
 f,i=t
 with open(f,'rb') as file:
  file.seek(size*i);x=file.read(size)
 dst=f+'.part%04d'%i;h=hashlib.sha256(x).hexdigest()
 for j in range(9):
  try:
   sp.run(['ssh',*opts,'funhpc',f'cd {root} && cat > {dst} && echo "{h}  {dst}"|sha256sum -c --status'],input=x,check=True,timeout=270)
   print(dst,time.strftime('%H:%M:%S'),flush=True);return
  except (sp.CalledProcessError,sp.TimeoutExpired):time.sleep(j+2)
 raise RuntimeError(dst)
def batch():
 todo=['start']+list(map(str,range(21)))
 with cf.ThreadPoolExecutor(12) as ex:
  fs={}
  for j in todo:
   f=j+'.zip';fs[j]=[]
   for i in range((Path(f).stat().st_size+size-1)//size):
    fs[j].append(ex.submit(send_piece,(f,i)))
  for j in todo:
   for x in fs[j]:x.result()
   f=j+'.zip'
   remote(f'cat {f}.part* > joined.zip && echo "{sha(f)}  joined.zip"|sha256sum -c - && python -m zipfile -e joined.zip . && touch {j}.ready')
   if j=='0':remote('test ! -e master.pid && (nohup python -u job.py >master.log 2>&1 </dev/null & echo $! >master.pid)')
if __name__=='__main__':batch()


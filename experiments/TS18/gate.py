from metrics18 import *
import time,hashlib,json,zipfile
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
h={'A/outputA.zip':'5e6f7e66fd6022ea84494910ced28cff1c294f1a2595705b9e66d2847d8e15f3','B/formal.zip':'509aef65654081708082fdb70e8d68b5a8914b48392d41af1a696b277ab4a5b3'}
for p,v in h.items():assert sha(p)==v
Path('formal_gate.json').write_text(json.dumps(dict(archives=h,utc=time.time(),files={f:sha(f) for f in ['A/seal.json','B/formal/_SEAL.json','B/resume.py','design.json']}),indent=1))
d=Path('B/oracle_pools');d.mkdir(exist_ok=True)
with zipfile.ZipFile('B/pools.zip','w',8) as z:
 for m in ['machine-2-2','machine-2-5','machine-2-8']:
  f=d/(m+'.npy');np.save(f,np.flatnonzero(labels(m)==0).astype('int64'));z.write(f,f.relative_to('B'))

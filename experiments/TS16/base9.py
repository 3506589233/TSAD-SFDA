from pathlib import Path
import numpy as np,hashlib,json,sys,zipfile,time
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def write(f,x):Path(f).write_text(json.dumps(x,indent=1,ensure_ascii=False,allow_nan=False),encoding='utf8')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
machines=['machine-1-'+str(i) for i in range(2,9)]
seeds=[42,1234,2026]
keys=[f'{m}/seed{s}' for m in machines for s in seeds]
methods='R L G D CR CL CC CH'.split()
qs=[60,20,80]
groups=[a+str(q) for a in methods for q in qs]
v5=Path('../TS5_v2/blind')
v7=Path('../TS7')
v6=Path('../TS6')


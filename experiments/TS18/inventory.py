"""Local artifact checksums, relative to the TS18 folder."""
from pathlib import Path
import hashlib,json,csv,re
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
gate=read('formal_gate.json')
for f,h in (gate['archives']|gate['files']).items():assert sha(f)==h,f
for f,h in read('A/seal.json')['files'].items():assert sha(Path('A')/f)==h,f
for f,h in read('B/config_sha256.json')['code_sha256'].items():assert sha(Path('B')/f)==h,f
for f in ['A/inputA.zip','B/inputB.zip','B/oracle.zip']:assert Path(f).is_file()
Path('inputs.json').write_text(json.dumps({k:sha(k+'/input'+k+'.zip') for k in 'AB'},indent=2))
with open('artifacts.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['path','bytes','sha256'])
    for p in sorted(Path('.').rglob('*')):
        if p.is_file() and (p.suffix in ['.npz','.pt','.npy','.zip','.jsonl'] or p.name in ['meta.json','done.json']) and p.parts[0] in ('A','B'):
            w.writerow([p.as_posix(),p.stat().st_size,sha(p)])
for f in ('report.md','README.md'):
    for link in re.findall(r'\]\(([^)]+)\)',Path(f).read_text(encoding='utf-8-sig')):
        assert Path(link).is_file(),link
print('PASS')

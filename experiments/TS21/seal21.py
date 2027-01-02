"""Join immutable historical and new results before opening any target labels."""
from prepare21 import *
import sys
sys.path.insert(0,str(old/'engine'))
from selector20 import ts3_alignment_streams

def pools(p,H):
 n=len(p);order=np.lexsort((np.arange(n),p))
 return order[~np.isin(order,H)][:n//5]
def verify_flows(d,t,s,n):
 with np.load(d/'flows.npz') as z:
  a,b=ts3_alignment_streams(t,s,n)
  assert np.array_equal(z['ref'],b) and np.array_equal(z['f_uu'],a),d
def verify_old():
 records=list(csv.DictReader(open('reuse.csv')))
 for row in records:
  d=old/'result'/row['unit']
  ds,a,b,seed=row['unit'].split('/')
  for name in ['index','scores','flows']:assert sha(d/(name+'.npz'))==row[name]
  with np.load(d/'index.npz') as z,np.load(d/'scores.npz') as v:
   p=z['p'];n=len(p);idx=np.arange(n);high=np.lexsort((idx,-p))[:n*4//10]
   h=high[np.lexsort((high,-z['stability'][high]))[:len(high)//10]]
   assert np.array_equal(np.sort(z['H']),np.sort(h))
   assert np.array_equal(v['Frozen'],p)
   verify_flows(d,b,int(seed[4:]),n)
 print('verified original flows and H',len(records),flush=True)
def pack(path,**data):
 if path.exists():
  with np.load(path) as v:assert set(v.files)==set(data) and all(np.array_equal(v[k],x) for k,x in data.items())
 else:np.savez_compressed(path,**data)
def main():
 plan=read('plan.json')
 assert sha('reuse.csv')==plan['reuse'] and sha('source/audit.json')==plan['qualification']
 for f,h in plan['inputs'].items():assert sha(f)==h,f
 past={r['unit']:r for r in csv.DictReader(open('reuse.csv'))}
 new={uid(u,u['seed']):u for u in plan['units']}
 files={'plan.json':sha('plan.json')}
 rows=[]
 for task in plan['tasks']:
  for seed in plan['seeds']:
   key=uid(task,seed);a=old/'result'/key;d=Path('result')/key
   out=Path('sealed')/key;out.mkdir(parents=True,exist_ok=True)
   data={};origin={}
   if key in past:
    with np.load(a/'scores.npz') as v:
     for k,g in mapping.items():data[k]=v[g];origin[k]=a
   with np.load((a if key in past else d)/'index.npz') as z:
    p=z['p'];h=z['H'];normal=pools(p,h)
   if key in new:
    digest=read(d/'done.json')['files']
    for f,m in digest.items():assert sha(d/f)==m
    assert {'index.npz','scores.npz','meta.json','flows.npz','trajectory.jsonl'}<=set(digest)
    with np.load(d/'index.npz') as z:
     assert np.array_equal(p,z['p']) and np.array_equal(h,z['H'])
     assert np.array_equal(np.sort(normal),np.sort(z['N'])),key
    verify_flows(d,task['target'],seed,len(p))
    with np.load(d/'scores.npz') as v:
     required=set(new[key]['groups']);actual=set(v.files)
     assert actual==required or (key in past and actual==required|{'00r','A0r','S0r'}),(key,actual)
     for k in v.files:data[k]=v[k];origin[k]=d
   assert np.array_equal(data['Frozen'],p) and not np.intersect1d(h,normal).size
   assert set(data)-{'00r','A0r','S0r'}==set(task['groups'])
   for k,x in data.items():
    assert x.shape==p.shape and np.isfinite(x).all() and 0<=x.min()<=x.max()<=1
    rows.append([key,k,len(x),str(origin[k].as_posix())+'/scores.npz',mapping[k] if origin[k]==a else k,hashlib.sha256(x.tobytes()).hexdigest()])
   pack(out/'scores.npz',**data);pack(out/'index.npz',p=p,H=h,N=normal)
   for f in ['scores.npz','index.npz']:files[(out/f).as_posix()]=sha(out/f)
 with open('score_index.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['unit','group','windows','local_archive','array_key','sha256_array_bytes']);w.writerows(rows)
 put('seal.json',dict(files=files))
 print('sealed',len(rows),sha('seal.json'))
if __name__=='__main__':
 verify_old()
 if '--old' not in sys.argv:main()

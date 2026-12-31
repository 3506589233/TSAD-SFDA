from evaluate import *
import tempfile
p=check()
a=read(prior/'plan.json')
assert configs(a['configs'])==p['groups']
src=Path('engine.py').read_text()
assert '\n'.join(x for x in src.split('\n') if "c.get('snapshot')" not in x and "self.finish(g+'_250'" not in x)==(prior/'engine.py').read_text(encoding='utf-8-sig')
assert len(list(names(p)))==76
for key,v in p['groups'].items():
 c=v['cfg']
 assert c['align']=='MMD' and c['d60'] and not c['mixed'] and c['anchor']=='H' and c['timing']=='fixed'
 if '_cold' in key:assert c==p['groups'][key.replace('_cold','')]['cfg']|dict(temp=.01)
 if c['ab']!='HH' and 'Crop' not in key:assert c==p['groups'][key[:-3]]['cfg']|dict(ab=c['ab'])
for k in keys:
 with np.load(prior/'streams'/(k+'.npz')) as st:
  assert st['batch'].shape==(500,128)
  assert st['ref'].shape==st['target'].shape==st['D'].shape==(200,128)
  pool=np.load(Path('../TS9/pools/main')/(k+'.npz'))['D60']
  assert np.isin(st['D'],pool).all()
gs=['Frozen','UU','D60']+[n+s for n in names(p) for s in ('','_D')]
rows=[]
for k in keys:
 m,s=k.split('/seed')
 for g in gs:rows.append(dict(machine=m,seed=int(s),group=g,**dict.fromkeys(METRICS,.5)))
r=pd.DataFrame(rows)
assert choose(r,p)[0].endswith('NN')
r.loc[r.group.str.contains('_NN_D$'),'ap']=.48
assert choose(r,p)[0].endswith('NH')
with tempfile.TemporaryDirectory(dir='.') as tmp:
 tables(r,tmp,list(dict.fromkeys(pairs(p))))
 q=pd.read_csv(Path(tmp)/'paired.csv')
 assert abs(q.query("scope=='six' and group=='rateFill_NN_D' and base=='HH_D' and metric=='ap'").delta.item()+.02)<1e-10
print('OK')

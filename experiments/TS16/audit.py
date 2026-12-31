from base9 import *
import ast
def methods_of(f):
 return {a.name:ast.dump(a) for a in ast.walk(ast.parse(Path(f).read_text(encoding='utf-8-sig'))) if getattr(a,'name','') in ['encoder','aloss','mmd','fixed','scores']}
assert methods_of('../TS15/engine.py')==methods_of('engine.py')
assert sha('../TS15/blind_seal.json')==read('../TS15/gate.json')['blind']
assert sha('../TS12/A_indices.json')==read('../TS12/A_seal.json')['A_indices.json']
a15=read('../TS15/plan.json')
rows={}
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
for k in keys:
 a=read('../TS9/results/main/'+k+'/audit.json')['groups']
 d=Path('local')/k
 st=np.load(d/'streams.npz')
 for g in ['D60','G60','UU']:
  assert digest(st[g].astype("int64"))==a[g]['target_indices_sha256']
  assert digest(st['ref'])==a[g]['reference_indices_sha256']
 h='streams/'+k+'.npz'
 assert sha('../TS13/'+h)==a15['inputs'][h]
 h='full/A/'+k+'.npz'
 assert sha('../TS12/'+h)==read('../TS12/A_indices.json')[h]
 pools=np.load('../TS11/results/blind/'+k+'/all.npz')
 z=np.load(d/'signals.npz');Q=np.load(d/'pools.npz')['Q']
 assert np.allclose(z['Pr'],-1-z['P']) and np.allclose(z['TPr'],(z['T']+z['Pr'])/2)
 assert all(np.isfinite(z[f]).all() for f in ['P','T','Pr','TPr'])
 rows[k]={g:dict(count=len(pools[g])-len(pools['L']),sha=digest(pools[g])) for g in ['T','P','TP']}
write('dynamic_history.json',rows)
print('OK')


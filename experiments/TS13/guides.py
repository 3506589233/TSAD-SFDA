"""Audit existing guide placement and the paired alignment streams without labels."""
from engine import *
sys.path.insert(0,'../TS3')
from ts3_recoverer import MaskRecoverer,make_mask
torch.manual_seed(42)
k=keys[0]
src=run5.make_s1_model(proto,run5.load_s1_state('bundle',proto,42),'cpu')
stream=np.load('streams/'+k+'.npz')
x=torch.from_numpy(run5.load_target_windows('bundle',proto,machines[0])[stream['batch'][0,:16]])
mask3=make_mask(torch.from_numpy(stream['blocks'][0,:16]))
net=MaskRecoverer()
y,pred=net(x,mask3)
n=-src(y).log_softmax(1)[:,0]
tau=read('../TS3/outputs/'+k+'/tau.json')['tau']
out={}
for g,v in [('TS3_D',n.mean()),('TS3_E',(n-tau).relu().mean())]:
 out[g]=float(diffnorm(v,net).norm())
enc=copy.deepcopy(src);enc.encoder.requires_grad_(True)
out['TS4_F']=float(diffnorm(-enc(x).log_softmax(1)[:,0].mean(),enc.encoder).norm())
assert min(out.values())>0
norms={g:[] for g in ['shared_N','N','MN','M','UU','D60']}
for k in keys:
 d=v6/'runs'/k;a=read(d/'seal.json')
 f='models/shared_N/summary.json'
 if f in a:
  assert sha(d/f)==a[f]
  r=read(d/f);assert r['N'] and r['encoder_changed'] and r['classifier_unchanged']
  norms['shared_N'].append(r['first_grad_norm_N'])
 else:assert read(d/'models/shared_N/result.json')['skip']=='empty pool'
 d=v7/'main'/k
 assert sha(d/'streams.npz')==read(d/'seal.json')['streams.npz']
 z=np.load(d/'streams.npz');st=np.load('streams/'+k+'.npz')
 for i,j in [('ix','target'),('ir','ref')]:assert np.array_equal(z[i].ravel(),st[j].ravel())
 for g in ['N','MN','M','UU','D60']:
  r=read(d/g/'result.json') if g in ['N','MN','M'] else read(Path('../TS9/results/main')/k/'audit.json')['groups'][g]['fit']
  assert r['observed_steps_N']==(200 if g in ['N','MN'] else 0)
  norms[g].append(r['first_grad_norm_N'])
out['first_norms']={g:dict(count=len(v),minimum=min(v),maximum=max(v)) for g,v in norms.items()}
print(out);write('guides.json',out)

from engine import *
k=keys[0];g='sharedFull'
c=Context(k);cfg=V[g];a=np.load('control/'+k+'/'+g+'.npz')[g]
for path in ['old.pt','results/'+k+'/'+g+'.pt']:
 net=c.start(cfg);net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
 z=c.features(c.full(net,cfg))
 b=c.fixed(z,cfg)
 print(path,float(abs(a-b).mean()),float(abs(np.load('results/'+k+'/'+g+'.npz')[g]-b).mean()),flush=True)
f=Path('diagnose');f.mkdir(exist_ok=True)
c.run(g,cfg,f)
print('without snapshot',float(abs(a-np.load(f/(g+'.npz'))[g]).mean()),read(f/(g+'.json'))['first'])

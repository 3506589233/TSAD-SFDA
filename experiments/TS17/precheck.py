from prepare import *
import re
def inventory():
 out={}
 for a in [1,2,3]:
  m=name(a,1)
  root=Path('D:/Datasets/DACAD')
  f=root/'SMD_label'/(m+'.txt')
  y=np.loadtxt(f).astype(int);n=len(y)
  bounds=[0,n*70//100,n*85//100,n]
  v=dict(bounds=bounds,raw=sha(root/'SMD'/(m+'.txt')),labels=sha(f))
  for stage,l,r in zip(['train','val'],bounds,bounds[1:]):
   w=np.lib.stride_tricks.sliding_window_view(y[l:r],100)[:-1].max(1)
   v[stage]=np.bincount(w,minlength=2).tolist()
  v['eligible']=all(min(v[t])>0 for t in ['train','val'])
  out[m]=v
 assert [a for a,v in out.items() if not v['eligible']]==['machine-3-1']
 p=read('bundle/protocol.json')
 for s in seeds:
  d=Path('../TS1/outputs/s1')/f'seed{s}'
  run=read(d/'run.json');z=p['s1'][str(s)]
  r=min(read(d/'epochs.json'),key=lambda a:(-a['val_average_precision'],-a['val_auroc'],a['epoch']))
  assert run['selected_epoch']==z['selected_epoch']==r['epoch']
  assert sha(d/'model.pt')==run['checkpoint_sha256']==z['source_checkpoint_sha256']
  assert sha(Path('bundle')/z['state_dict_path'])==z['state_dict_sha256']
 v={}
 for g in ['DS1','D0-T','DS1-S','DS2-K-F1','S1-T','DS1_screening_v1']:
  f=Path('..')/g/'report.md'
  v[g]=dict(hash=sha(f),mentioned=sorted(set(re.findall(r'(?:machine-|m)([23]-\d+)',f.read_text(encoding='utf-8-sig')))))
 write('history.json',v);write('eligibility.json',out)
if __name__=='__main__':inventory()

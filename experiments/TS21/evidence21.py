from prepare21 import *
import pandas as pd
def sources():
 audit=read('source/audit.json')
 assert audit['selected']=='C-1' and audit['msl_candidate_selection']['checked_ids']==['C-1']
 assert sha('source/audit.json')==read('plan.json')['qualification']
 rows=[]
 for row in audit['known_source_audit']+read('source/data/sources.json'):
  b=row['boundary'];w=row['window_counts'];split=row['split']
  assert row['eligible'] and row.get('audit_ok',True)
  rows.append(dict(dataset=row['dataset'],source=row['source'],channels=row['channels'],cut=split[1],points=split[2],train_normal=w['train']['normal'],train_pos=w['train']['anomaly'],val_normal=w['val']['normal'],val_pos=w['val']['anomaly'],events=b['event_count'],train_events_touched=len(b['train_events'])+int(not b['event_disjoint']),val_events_touched=len(b['val_events'])+int(not b['event_disjoint']),event_disjoint=b['event_disjoint'],overlap=b['point_overlap_train_val']))
 pd.DataFrame(rows).to_csv('source_checks.csv',index=False)
 print(pd.DataFrame(rows).to_string(index=False))
 rows=[]
 for i in [2,5,8]:
  for seed in [42,1234,2026]:
   u=f'machine-2-1/machine-2-{i}/seed{seed}/scores.npz'
   with np.load('../TS19/result/'+u) as x,np.load('../TS20/result/SMD/'+u) as y:
    rows.append(dict(target=i,seed=seed,frozen_mae=abs(x['Frozen']-y['Frozen']).mean(),fixed_mae=abs(x['NH_UU']-y['F_UU_0']).mean()))
 pd.DataFrame(rows).to_csv('fixed_replay.csv',index=False)
def selections():
 rows=[]
 for seed in [42,1234,2026]:
  path=Path(f'weights/MSL/C-1/seed{seed}.pt')
  rec=read(path.with_suffix('.json'));ep=read(path.with_suffix('.epochs.json'))
  assert len(ep)==20 and sha(path)==rec['checkpoint_sha256']
  assert rec['plan_sha256']==sha('plan.json')
  best=min(ep,key=lambda q:(-q['val_average_precision'],-q['val_auroc'],q['epoch']))
  assert best['epoch']==rec['selected_epoch']
  rows.append(dict(seed=seed,epoch=best['epoch'],ap=best['val_average_precision'],auroc=best['val_auroc'],sha256=sha(path)))
 pd.DataFrame(rows).to_csv('selected.csv',index=False)
if __name__=='__main__':
 sources()
 if Path('weights/MSL').exists():selections()

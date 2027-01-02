from audit20 import plan,read,sha,Path,pd
rows=[]
for p in sorted(Path('weights').glob('*/*/*.pt')):
 ds,a=p.parts[1:3];seed=int(p.stem[4:]);h=sha(p)
 r={'dataset':ds,'source':a,'seed':seed,'sha256':h}
 if ds=='SMD':
  assert h==plan['inputs'][p.as_posix()]
  r['origin']='TS19 S1'
 else:
  meta=read(p.with_suffix('.json'));epochs=p.with_suffix('.epochs.json')
  assert meta['plan_sha256']==sha('plan.json') and meta['checkpoint_sha256']==h
  assert meta['epochs_sha256']==sha(epochs) and meta['train_script_sha256']==sha('data/train.py')
  e=read(epochs);assert len(e)==20
  best=min(e,key=lambda row:(-row['val_average_precision'],-row['val_auroc'],row['epoch']))
  assert best['epoch']==meta['selected_epoch']
  r.update(origin='TS20',epoch=best['epoch'],validation_ap=best['val_average_precision'],validation_auroc=best['val_auroc'])
 rows.append(r)
assert len(rows)==18
pd.DataFrame(rows).to_csv('source_selection.csv',index=False)
print(pd.DataFrame(rows).drop(columns='sha256').round(5).to_string(index=False))

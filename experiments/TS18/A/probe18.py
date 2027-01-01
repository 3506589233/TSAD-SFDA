from adapt import *
import csv
with open('gpu_check.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['target','seed','weights','scores','max_abs','mean_abs','n'])
 for u in plan['units']:
  a,m,s=u.split('/');s=int(s[4:])
  c=Unit(a,m,s)
  p=c.scores(c.src);file=Path('result')/u/'scores.npz'
  v=np.load(file)['Frozen'];err=np.abs(v-p)
  w.writerow([m,s,c.source_weight_sha,sha(file),err.max(),err.mean(),len(v)]);f.flush()
  assert err.max()<.0005
  del c

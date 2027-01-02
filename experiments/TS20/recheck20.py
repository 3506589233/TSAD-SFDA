"""Post-seal cross-check of the anchor comparison with a separate label reader."""
from verify20 import sha,Path,json,pd,np,check_tables,inventory
from sklearn.metrics import f1_score
from scipy.stats import rankdata
import ast
D=Path('D:/Datasets/DACAD')
v=json.loads(Path('validation.json').read_text())
u=json.loads(Path('unlock.json').read_text())
assert sha(Path('plan.json'))==u['plan_sha256']==v['plan_sha256']
for ds in ('SMD','Boiler','MSL'):
    assert sha(Path('seal_'+ds+'.json'))==v['datasets'][ds]['seal_sha256']==u['datasets'][ds]['seal_sha256']
out=check_tables()
runs=pd.read_csv('runs.csv',float_precision='round_trip')
labels={}
diffs=[]
for r in runs[runs.group.isin(['J_UU_A','Frozen'])].itertuples():
    d=Path('result')/r.dataset/r.source/r.target/f'seed{r.seed}'
    key=(r.dataset,r.target)
    if key not in labels:
        if r.dataset=='SMD':
            a=np.loadtxt(D/'SMD_label'/(r.target+'.txt'),dtype=float)
        elif r.dataset=='Boiler':
            a=pd.read_csv(D/'Boiler'/(r.target+'.csv')).iloc[:,-1].to_numpy()
        else:
            m=pd.read_csv(D/'MSL_SMAP/labeled_anomalies.csv')
            line=m[(m.chan_id==r.target)&(m.spacecraft=='MSL')].iloc[0]
            a=np.zeros(int(line.num_values))
            for left,right in ast.literal_eval(line.anomaly_sequences):
                a[left:right+1]=1
        labels[key]=np.lib.stride_tricks.sliding_window_view(a,100)[:-1].max(1).astype(int)
    y=labels[key]
    assert y.sum()==r.n_positive
    with np.load(d/'scores.npz') as z:
        prob=z[r.group].astype(float)
    # Ascending distinct thresholds, group ties without sorting window labels.
    vals,inv=np.unique(prob,return_inverse=True)
    hits=np.bincount(inv,weights=y)[::-1].cumsum()[::-1]
    denom=y.sum()+np.bincount(inv)[::-1].cumsum()[::-1]
    f=2*hits/denom
    th=vals[f.argmax()]
    assert th==r.threshold
    rank=rankdata(prob)
    pos=int(y.sum())
    auc=(rank[y==1].sum()-pos*(pos+1)/2)/(pos*(len(y)-pos))
    ap=(np.bincount(inv,weights=y)*hits/(denom-pos)).sum()/pos
    diffs.append(np.abs([f.max()-r.best_f1,f1_score(y,prob>th,average='macro')-r.macro_f1,
                         ap-r.ap,auc-r.auroc]))
assert len(diffs)==270 and np.max(diffs)<1e-12
out.update(json.loads(Path('training_checks.json').read_text()))
out.update(anchor_checks=len(diffs),max_error=float(np.max(diffs)),plan_sha256=v['plan_sha256'],datasets=v['datasets'])
print(out,flush=True)
Path('audit_summary.json').write_text(json.dumps(out,indent=2))
inventory()

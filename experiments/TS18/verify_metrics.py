"""Independent grouped-score calculation for every sealed B snapshot."""
from metrics18 import *
import json,hashlib
def independent(x,y):
    ix=np.argsort(-x,kind='stable')
    v=x[ix]; j=np.flatnonzero(np.r_[v[:-1]!=v[1:],True])
    positives=y.sum(); negatives=len(y)-positives
    tp=np.cumsum(y[ix])[j]; fp=j+1-tp
    f=2*(tp/positives)*(tp/(j+1))/np.maximum(tp/positives+tp/(j+1),1e-30)
    k=len(j)-1-f[::-1].argmax()
    h=v[j[k]]
    pos=x>h
    macro=sum(np.count_nonzero((pos==c)&(y==c))/((pos==c).sum()+(y==c).sum()) for c in [0,1])
    ap=np.dot(np.diff(np.r_[0,tp])/positives,tp/(j+1))
    auc=np.dot(np.diff(np.r_[0,fp])/negatives,(np.r_[0,tp[:-1]]+tp)/2/positives)
    return [f[k],macro,ap,auc,h]
def verify(mode):
    root=Path('analysis/B')
    df=pd.read_csv(root/(mode+'_runs.csv'))
    err=[];audit=[];sens=[]
    for (s,m,i),rows in df.groupby(['source','target','seed']):
        p=Path('B')/mode/'units'/s/m/('seed'+str(i))
        meta=json.loads((p/'meta.json').read_text())
        def digest(mode):return json.loads((Path('B')/mode/'units'/s/m/p.name/'meta.json').read_text())['recomputed_nh_feature_sha']
        y=np.loadtxt('D:/Datasets/DACAD/SMD_label/'+m+'.txt',dtype=float)
        y=(np.lib.stride_tricks.sliding_window_view(y,100)[:-1].max(1)>0).astype(int)
        assert np.array_equal(y,labels(m))
        if mode=='oracle':assert np.array_equal(np.load(Path('B/oracle_pools')/(m+'.npy')),np.where(y==0)[0])
        audit.append(dict(source=s,target=m,seed=i,sha=digest(mode),equals_formal=digest(mode)==digest('formal'),equals_old=meta['nh_feature_hash_equal']))
        with np.load(p/'scores.npz') as z:
            for r in rows.itertuples():
                key=f'{r.combo}__step{r.step:03d}'
                x=z[key]; m0=independent(x,y)
                err.append(np.abs(np.array(m0)-[r.best_f1,r.macro_f1,r.ap,r.auroc,r.threshold]))
                if mode=='formal' and r.step==200:
                    val=independent(z[key+'_rerun'],y)
                    sens.append(dict(source=s,target=m,seed=i,group=r.combo,**{k:val[j]-m0[j] for j,k in enumerate(metrics)}))
    assert len(err)==576 and np.max(err)<1e-10,np.max(err,axis=0)
    pd.DataFrame(audit).to_csv(root/(mode+'_references.csv'),index=False)
    if sens:pd.DataFrame(sens).to_csv(root/'all_rerun_minus_primary.csv',index=False)
    result=dict(n=len(err),max_error=dict(zip(metrics+['threshold'],np.max(err,axis=0).tolist())))
    (root/(mode+'_validation.json')).write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':verify(sys.argv[1])

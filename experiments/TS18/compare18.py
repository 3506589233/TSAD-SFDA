"""Paired contrasts across sealed evaluations. Never fit or select a checkpoint."""
from metrics18 import *
out=Path("analysis/B")
def read(n):return pd.read_csv(out/(n+'.csv'))
def write(d,n):d.to_csv(out/(n+'.csv'),index=False)
def snapshots(mode):
    x=read(mode+'_snapshots')
    # engine_b broadcasts a static NH-vs-raw diagnostic to every method.
    raw=x.combo.str.startswith('raw')
    x['input_shift_in_frozen_coords']=np.where(raw,0,x.ref_frozen_coord_l2_mean)
    x['group']=x.combo.str.replace(r'random[123]$','random',regex=True)
    keys=['source','target','seed','group','step']
    v=['input_shift_in_frozen_coords','reference_used_feature_change_l2_mean','target_l2_mean','mmd_fixed_eval_batch','grad_norm','score_q10','score_q50','score_q90']
    z=x.groupby(keys)[v].mean().reset_index()
    y=read(mode+'_cells')[keys+['normal_delta','anomaly_delta','anomaly_rank','rank_movement','exit_rate','normal_above_cutoff']+metrics]
    q=z.merge(y,on=keys,validate='one_to_one')
    assert len(q)==len(y)
    write(q.groupby(['source','group','step']).mean(numeric_only=True).drop(columns='seed').reset_index(),mode+'_trajectory_summary')
def contrast():
    df=pd.concat([read(k+'_cells') for k in ['formal','oracle']])
    u=df[(df.step==200)&df.group.str.startswith('NH_')].copy()
    u.group=u.group.str.replace('NH_P10_','',regex=False)
    z=[];a=[];l=[]
    for source,g in u.groupby('source'):
        for k in metrics:
            w=g.pivot(index=['target','seed'],columns='group',values=k)
            w['Frozen']=g.groupby(['target','seed'])[k+'_frozen'].first()
            assert w.shape==(9,9) and w.notna().all().all()
            for h in ['fixed','shared']:
                for t in ['normal','random','G60','UU']:
                    group=h+'_'+t
                    bases=['Frozen']+(['fixed_'+t] if h=='shared' else [])
                    if t=='normal':bases+=[h+'_'+i for i in ['random','UU','G60']]
                    for base in bases:
                        d=w[group]-w[base]; m=d.groupby(level=0).mean()
                        ids=dict(source=source,metric=k,group=group,base=base)
                        for (target,seed),val in d.items():z.append(ids|dict(target=target,seed=seed,delta=val))
                        for i in m.index:l.append(ids|dict(exclude=i,delta=m.drop(i).mean()))
                        a.append(ids|dict(n=len(d),mean=m.mean(),median=d.median(),wins=sum(d>1e-12),ties=sum(abs(d)<=1e-12),losses=sum(d< -1e-12),worst=d.min(),unit=str(d.idxmin()))|{'s'+str(i):v for i,v in d.groupby(level=1).mean().items()})
    for n,r in [('paired',z),('stats',a),('leaveout',l)]:write(pd.DataFrame(r),'cross_phase_'+n)
if __name__=='__main__':
    snapshots('formal')
    if Path(out/'oracle_cells.csv').exists():
        snapshots('oracle');contrast()

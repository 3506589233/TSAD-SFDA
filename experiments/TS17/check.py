from prepare import *
import pandas as pd
out=Path('analysis')
def t(n):return pd.read_csv(out/(n+'.csv'))
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-12,rtol=0,equal_nan=True)
def mk():
 r=t('runs');assert len(r)==1953 and r.ap.count()==1323 and r.error.max()<1e-10
 c=['best_f1','macro_f1','ap','auroc']
 x=r.groupby(['source','target','seed','group'])[c].mean()
 z=x.groupby(['source','target','group']).mean()
 q=t('target_scores').set_index(['source','target','group']).reindex(z.index)
 eq(z,q[c]);q['n_seeds']=q.n_seeds.fillna(0);q['missing_seeds']=q.missing_seeds.astype(object);q.loc[q.n_seeds==0,'missing_seeds']='42,1234,2026';q.to_csv(out/'target_scores.csv')
 old=pd.read_csv('../TS16/analysis/runs.csv').rename(columns={'machine':'target'}).set_index(['target','seed','group','rep'])
 q=r[r.target.str.startswith('machine-1-') & (r.group!='B10_G60')].set_index(old.index.names)
 eq(q[c+['threshold']],old.loc[q.index,c+['threshold']])
 sets={'old_m1_six':tasks[:5]+[tasks[6]],'m1_7':[tasks[5]],'m1_seven':tasks[:7],'m2_within':tasks[7:15],'m3_within':tasks[15:25],'new_within':tasks[7:25],'cross_m1_m2':tasks[25:28],'cross_m1_m3':tasks[28:],'cross_all':tasks[25:],'within_all_machines':tasks[:25],'within_group_equal':tasks[:25]}
 y=t('summary').set_index(['scope','group'])
 for scope,ids in sets.items():
  u=z[z.index.droplevel(2).isin(ids)]
  if scope=='within_group_equal':u=u.groupby(['source','group']).mean()
  v=u.groupby('group').mean()
  eq(v,y.loc[scope].loc[v.index,c])
  eq(v.rank(ascending=False,method='min'),y.loc[scope].loc[v.index,[f+'_rank' for f in c]])
 for key in ['contrasts','paired_frozen','paired_uu']:
  for row in t(key).itertuples():
   eq(row.mean_delta,y.loc[(row.scope,row.group),row.metric]-y.loc[(row.scope,row.base),row.metric])
 ap=x.ap.unstack();rev=[];pairs=[]
 for key in ['contrasts','paired_frozen','paired_uu']:
  for g,b in t(key)[['group','base']].drop_duplicates().values:
   d=(ap[g]-ap[b]).unstack()
   for (a,m),r in d.iterrows():pairs.append(dict(source=a,target=m,group=g,base=b,mean=r.mean(),**{str(s):r[s] for s in seeds}))
   for scope,ids in sets.items():
    if scope=='within_group_equal':continue
    v=d.loc[ids].dropna();mu=v.mean().mean();seed=v.mean();vals=v.mean(axis=1)
    loo=(vals.sum()-vals)/(len(v)-1) if len(v)>1 else pd.Series(dtype=float)
    stable=bool(len(v)>1 and (seed*mu>0).all() and (loo*mu>0).all())
    if scope=='old_m1_six':base=mu;rob=stable
    flip=bool(mu*base<0)
    rev.append(dict(scope=scope,group=g,base=b,delta=mu,m1=base,reversal=flip,n=len(v),seed42=seed[42],seed1234=seed[1234],seed2026=seed[2026],loo_min=loo.min(),loo_max=loo.max(),stable_both=rob and stable,strong=flip and rob and stable and min(abs(mu),abs(base))>=.005))
 pd.DataFrame(rev).to_csv(out/'robustness.csv',index=False);pd.DataFrame(pairs).to_csv(out/'paired_route_ap.csv',index=False)
 for r in t('dual_source_contrasts').itertuples():
  def delta(a):
   return z.loc[(a,r.target,r.group),r.metric]-z.loc[(a,r.target,r.base),r.metric]
  eq([delta(r.own_source),delta(r.m1_source),delta(r.own_source)-delta(r.m1_source)],[r.own_method_diff,r.m1_method_diff,r.method_diff_cross_source_change])
 print('OK',len(rev))
if __name__=='__main__':mk()



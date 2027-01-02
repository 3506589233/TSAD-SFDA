from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score,average_precision_score,roc_auc_score,precision_recall_curve
import pandas as pd
def r(n):return pd.read_csv('analysis/'+n+'.csv',float_precision='round_trip')
m=['best_f1','macro_f1','ap','auroc']
s=r('summary');b=r('branch_summary');p=r('paired');x=r('runs');d=r('branch_diagnostics');h=r('diagnostics')
def show(z):print(z.round(5).to_string(index=False,header=False))

from io import StringIO
out=StringIO()
def put(v):print(v,file=out)
def fmt(x):
 if pd.isna(x):return 'NA'
 if isinstance(x,(float,np.floating)):return f'{x:.5f}'
 return str(x).replace('machine-','')
def table(names,rows):
 put('\n|'+names+'|');put('|'+'---|'*(names.count('|')+1))
 for a in rows:put('|'+'|'.join(map(fmt,a))+'|')
 put('')
sc=['smd_main7','smd_cross_m1','smd_cross_m2','boiler_all6']
def scope(z,i):
 return z[(z.dataset=='Boiler') if i==3 else (z.source==('machine-2-1' if i==2 else 'machine-1-1'))&z.target.str.startswith('machine-1' if i==0 else 'machine-2')]
y=r('branch_runs')
for i,g in enumerate(sc):
 for a,c in [('AR','A0'),('SR','S0'),('0R','00')]:
  j=scope(y,i).pivot(index=['source','target','seed'],columns='group',values='ap')
  delta=(j[a]-j[c]).groupby(level=[0,1]).mean()
  u=p[(p.scope==g)&(p.metric=='ap')&(p.comparison_id=='branch::'+a+'-'+c)].iloc[0]
  assert abs(delta.mean()-u.mean_delta)<1e-12 and abs(delta.min()-u.worst_task_delta)<1e-12
# Standalone check from point labels, including the strict Macro boundary.
errs=[]
for t in ['machine-2-8','machine-2-3','machine-1-6']:
 a='machine-1-1' if t.startswith('machine-1') else 'machine-2-1'
 z=np.loadtxt('D:/Datasets/DACAD/SMD_label/'+t+'.txt')
 lab=np.lib.stride_tricks.sliding_window_view(z,100)[:-1].max(1)>0
 with np.load('sealed/SMD/'+a+'/'+t+'/seed1234/scores.npz') as f:
  for k in f.files:
   v=f[k];pr,re,th=precision_recall_curve(lab,v)
   fs=2*pr*re/np.maximum(pr+re,1e-30);j=fs.argmax()
   vals=[fs[j],f1_score(lab,v>th[j],average='macro'),average_precision_score(lab,v),roc_auc_score(lab,v),th[j]]
   orig=r('replayed_runs') if k.endswith('r') else x
   ref=orig[(orig.target==t)&(orig.source==a)&(orig.seed==1234)&(orig.group==k)].iloc[0]
   errs.append(max(abs(ref[n]-w) for n,w in zip(m+['threshold'],vals)))
print('sklearn',len(errs),max(errs));assert max(errs)<1e-12
put('# TS21 数值附表\n\n范围按 [scopes.csv](analysis/scopes.csv) 定义。00、A0、S0 对应 J0、JA、JS。AP 为 AUPR。\n\n## 主线均值')
table('范围|组|有效任务|Best F1|Macro-F1|AUPR|AUROC',s[s.group.isin(['Frozen','F0','00','S0','A0'])][['scope','group','n_valid_tasks']+m].values)
put('## 主线与支线配对\n\n下表按 AUPR 统计，逐种子列依次为 42、1234、2026 的任务均差。最差列按任务均差从小到大取首项。')
med=r('pairs').groupby(['scope','metric','comparison_id','source','target']).delta.mean().groupby(level=[0,1,2]).median()
med.rename('task_median').to_csv('analysis/medians.csv')
for_check=[]
for f in Path('result/SMD/machine-2-1').glob('*/seed*/meta.json'):
 a=__import__('json').loads(f.read_text())['frozen_replay']
 if a and a.get('reused_old_frozen'):for_check.append(a['frozen_max'])
print('legacy',len(for_check),max(for_check))
rows=[]
for u in p[(p.metric=='ap')&(p.n_tasks_valid>0)].itertuples():
 if not u.comparison_id.startswith('main') and (u.scope not in sc or u.comparison_id not in ['branch::AR-A0','branch::SR-S0','branch::0R-00','branch::AR-Ah','branch::SR-Sh','branch::AR-AC','branch::SR-SC','interaction::(AR-A0)-(0R-00)','interaction::(SR-S0)-(0R-00)']):continue
 rows.append([u.scope,u.comparison_id.split('::')[1],u.mean_delta,med.loc[(u.scope,u.metric,u.comparison_id)],f'{u.wins_tasks}/{u.ties_tasks}/{u.losses_tasks}',u.seed_42_mean,u.seed_1234_mean,u.seed_2026_mean,str(u.worst_task_source)+'→'+str(u.worst_task_target),u.worst_task_delta,u.loo_min_mean,u.loo_max_mean])
table('范围|对比|均差|任务中位|胜/平/负|42|1234|2026|最差|差值|留一低|留一高',rows)
put('## 支线匹配均值')
table('源|范围|组|Best F1|Macro-F1|AUPR|AUROC',b[['source','scope','group']+m].values)
put('## 分数诊断差值\n\n前两列分位数覆盖全部真正常，后两列限 N 外真正常。排名越高越好。FPR 与召回使用同一冻结 q95。末列为固定召回 80% 下的 FPR 变化。')
z=r('diagnostics_paired')
cols=['normal_all_q95','normal_all_q99','normal_outN_q95','normal_outN_q99','anomaly_mean_percentile','frozen_top10_anomaly_retention','frozen_q95_fpr','frozen_q95_recall','recall80_min_fpr']
t=z[z.scope.isin(sc)&z.comparison_id.isin(['main::A0-00','branch::AR-A0','branch::SR-S0','branch::0R-00','branch::AR-Ah','branch::SR-Sh'])].pivot(index=['scope','comparison_id'],columns='metric',values='mean_delta')
table('范围|对比|q95|q99|外 q95|外 q99|排名|留存|FPR|召回|FPR80',t[cols].reset_index().values)
put('## 池与损失\n\n纯度按任务种子平均，漏报仅在 N 含异常时计算。激活与损失取每组全部更新的均值。')
rows=[];lr=[];st=pd.read_csv('steps.csv')
for i,g in enumerate(sc):
 v=scope(d,i)
 for k in ['00','A0','AR','S0','SR']:
  j=v[v.group==k]
  rows.append([g,k,j.H_purity.mean(),j.N_purity.mean(),(j.N_anomaly_count>0).sum(),j.N_anomaly_missed_frozen_q95_rate.mean(),j.N_anomaly_missed_best_f1_rate.mean()])
 for k in ['0R','AR','SR','AC','SC']:
  j=scope(st,i);j=j[j.group==k]
  lr.append([g,k,*j[['loss_M','loss_anomaly','loss_normal','R_active_ratio']].mean()])
table('范围|组|H 异常率|N 正常率|含异常次数|冻结阈值漏报|Best 阈值漏报',rows)
table('范围|组|MMD|异常损失|正常损失|R 激活率',lr)
Path('tables.md').write_text(out.getvalue().rstrip()+'\n',encoding='utf8')

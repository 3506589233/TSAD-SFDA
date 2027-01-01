from check import *
def fmt(v):return 'NA' if pd.isna(v) else f'{v:.5f}'
def table(h,a):
 return '|'+h+'|\n|---|'+'---:|'*(h.count('|'))+'\n'+'\n'.join('|'+str(i)+'|'+'|'.join(fmt(v) for v in x)+'|' for i,x in a.iterrows())
def out_report():
 s=t('summary');g=t('target_scores');c=['best_f1','macro_f1','ap','auroc']
 sc=['old_m1_six','m2_within','cross_m1_m2','cross_m1_m3','cross_all']
 names=['旧六机','2-1→m2','1-1→m2','1-1→m3','跨组合计']
 def scores(scope):
  return table('组别|Best F1|Macro-F1|AUPR|AUROC',s[s.scope==scope].set_index('group')[c].sort_values('ap',ascending=False))
 a=s.pivot(index='scope',columns='group',values='ap')[['Frozen','NH_UU','NH_D60','NH_G60','B10_G60']]
 a=a.loc[sc+['new_within','m3_within','m1_7','m1_seven','within_all_machines','within_group_equal']]
 a.index=names+['新增组内 8/18','3-1→m3 0/10','1-7','旧七机','组内机等权 15/25','组内组等权 2/3']
 b=g.pivot(index=['source','target'],columns='group',values='ap')[['Frozen','NH_UU','NH_D60','NH_G60','B10_G60','NH_TP','NH_TPr']].reindex(tasks)
 b.index=[x[8:]+'→'+y[8:] for x,y in b.index]
 v=t('contrasts').query("metric=='ap'").pivot(index='contrast',columns='scope',values='mean_delta')[sc]
 u=t('dual_source_machine').query("group=='NH_G60' and metric=='ap'").set_index('target')[['own_frozen','m1_frozen','own_adaptation_gain','m1_adaptation_gain','adaptation_gain_cross_source_change']]
 u.index=u.index.str[8:]
 dc=t('paired_route_ap').query("group=='NH_G60' and base=='NH_D60'").pivot(index='target',columns='source',values='mean')
 u['own']=dc.loc['machine-'+u.index,'machine-2-1'].values;u['m1']=dc.loc['machine-'+u.index,'machine-1-1'].values
 u['diff']=u.own-u.m1
 rows=[]
 for scope,label in zip(sc,names):
  for group in ['Frozen','NH_UU','NH_G60','B10_G60']:
   rows.append(pd.Series(s[(s.scope==scope)&(s.group==group)].iloc[0][c],name=label+' '+group))
 md=f"""# TS17｜扩域后，冻结模型与适应方法的次序改变

**2-1 迁移到本组时，应保留冻结模型作为首要基线。** 八机平均 AUPR 为 0.51974，最好的适应组 NH_UU 为 0.41731。分别看八台机器，16 个适应组的三种子均值都低于同机 Frozen。相反，1-1 跨组迁移时 NH_G60 在 18 个机器种子组合全部获益，六机均值从 0.23773 提至 0.44339。B10_G60 均值最高（0.44573），只领先 NH_G60 约 0.0023，有一个组合退化。

**最清楚的筛选次序反转出现在 B10 下。** G60−D60 从旧六机 −0.01283 变为 1-1→m3 的 +0.0382 和跨组合计 +0.0469。两项均通过三种子和逐机剔除检查。1-1→m2 的正差主要由 2-8 驱动。反转扰动方向的 TPr 在各条可评价路线均未超过同参照 TP。

**覆盖限制**　3-1 按 TS1 时序切分后，验证窗 4,205 个全为正常，AUROC 无定义，按原规则不能选轮。其 10 条组内任务保留 NA。新增组内仅有 m2，不能据此推断 m3 组内表现。两条跨组路线均完整。同一批目标曾在 DS1 中评价，本次是扩域开发比较。

## 均值与排名

以下为 AUPR。总榜纳入旧七机，组等权仅在两个有效组间重新归一化，跨组不重复计入。NA 不作零值。

{table('范围|Frozen|NH_UU|NH_D60|NH_G60|B10_G60',a)}

{table('路线与组别|Best F1|Macro-F1|AUPR|AUROC',pd.DataFrame(rows))}

[全矩阵四指标、有效数与各自排名](analysis/summary.csv) · [逐次结果与阈值](analysis/runs.csv) · [逐机四指标](analysis/target_scores.csv) · [全部范围](analysis/scopes.csv)

## 负迁移与同机换源

NH_G60 相对 Frozen 在旧六机为 +0.12140，在 2-1 组内为 −0.15820，三种子分别 −0.0807、−0.0470、−0.3468。逐台剔除后仍在 −0.1707 至 −0.1436。24 个组合仅 3 胜，中位差 −0.08508，最差是 2-8 的 2026（−0.69415）。退化也见于其他指标，2-1 组内 Best F1 从 0.56526 降至 0.41681，AUROC 从 0.82954 降至 0.70986。

下表的增量是 NH_G60 减同源 Frozen，方法差是 NH_G60 减 NH_D60，变化取本组源减 1-1 源。

{table('目标|本组冻结|1-1 冻结|本组增量|1-1 增量|增量变化|本组方法差|1-1 方法差|方法差变化',u)}

2-8 的两份冻结模型相差约 0.6043，较弱的 1-1 源适应后大幅追近。2-5 的冻结差仅约 0.0066，两源适应增量仍相差 0.2303，且符号相反。仅凭冻结模型强弱解释不了全部差异。换源也改变了恢复参照、特征和入池成员，无法把效应单独归给其中一项。

[双源逐方法](analysis/dual_source_machine.csv) · [双源逐对比](analysis/dual_source_contrasts.csv) · [相对冻结](analysis/paired_frozen.csv) · [相对同参照全量](analysis/paired_uu.csv)

## 方向与反例

每行取前项减后项，按同源、同目标、同种子配对。比较对象是旧六机均差的方向。计划预先把两侧绝对均差至少 0.005、三种子和逐台剔除均保持方向的变号列为强反转。这里同时检查旧六机和新路线。该阈值是描述标准，不是显著性检验。

{table('AUPR 差|'+'|'.join(names),v)}

- **B10 的筛选次序。** 旧六机三种子均为负，逐台剔除范围 −0.0161 至 −0.0089。1-1→m3 的三种子差为 +0.0338、+0.0326、+0.0483，逐台剔除范围 +0.0072 至 +0.0558。1-1→m2 中 2-8 单机差为 +0.2091，去掉它后为 −0.0210。2-1 组内仅 +0.0035，且种子有分歧。
- **较小的变号。** A0、NH 下 G60−D60 在跨组合计均为正，但旧域基准仅 −0.0048、−0.0024，未达到强反转门槛。NH_TP 相对等量 G_TP 在 2-1 组内变为 +0.0070，三种子仅两次同向。
- **扰动方向。** NH_TPr 相对自己的 Match 从旧六机 −0.01541 变为跨组 +0.0110，合计满足强反转，两条跨组路线单看均有种子分歧。直接对比 TP 时仍落后。NH_TP 与自身 Match 相比也没有跨路线的优势。
- **更换恢复参照。** 同池 NH−A0 在 UU、D60、G60、G_TP、TPr 的各条有效路线均为正。TP 在旧域和 1-1→m3 为负。B10 与 P10 只改锚点预算，G60 下 1-1→m2 为负、1-1→m3 为正，不能统一认定 B10 更优。

[强反转及剔除范围](analysis/robustness.csv) · [逐种子](analysis/direction_seed.csv) · [逐台剔除](analysis/leave_one_out.csv) · [逐机配对](analysis/paired_route_ap.csv) · [四指标胜平负、中位差、最差退化](analysis/contrasts.csv) · [全部变号](analysis/direction_reversal.csv)

## 方法与建议

Frozen 直接用源模型推理。A0 用 TS5_v2 原恢复器，NH 用 TS15 全量 chanFill_NH Fill P10，B10 将锚点数从全池的 10% 改为批大小的 10%。UU 对齐全量，D60 按全局马氏距离、G60 按全局近邻距离取较小的 60%。TP 结合时间约束近邻和扰动稳定性，TPr 仅反转扰动秩，G_TP 取等量全局近邻。后三者固定原低分 40%，在最高 40% 内补入同样的 k 个，实际 k 为 332 至 5949。Match 保留相应补入窗的冻结分数分层数量，随机替换三次。不同预算的比较同时改变数量与成员。

**建议保留 Frozen、NH_UU 和 NH_G60。** 前两者检验适应是否必要以及筛选是否增益，NH_G60 是跨组候选。B10_G60 可作跨组敏感性对照，D60 继续作等预算参照。当前证据不足以把 TP、TPr 或任一适应方案设为跨域默认。没有使用逐机最优拼接结果。

按 42、1234、2026 配对，先平均匹配重复，再平均种子、目标。全评价窗内任一点异常即正，无 PA。Best F1 取升序 PR 阈值中首次达到最大异常 F1 的点，Macro-F1 在该阈值严格大于时计算，AUPR 用 average_precision_score。目标真值只在封存后用于评价。DACAD-R code-margin2 官方 Best 仅旧七机有记录，旧六机四指标依次为 0.55605、0.74363、0.46742、0.82590。该联合训练协议使用目标真值选轮且截尾，仅作背景。[逐任务 DACAD-R](analysis/dacadr.csv)

## 逐机 AUPR

{table('源→目标|Frozen|NH_UU|NH_D60|NH_G60|B10_G60|NH_TP|NH_TPr',b)}

## 全部适应组及冻结基线

### 2-1 组内，亦为新增组内有效集

{scores('m2_within')}

### 1-1 跨组六机

{scores('cross_all')}

[实现差异与复现命令](README.md) · [锁定配置](plan.json) · [源模型清单](analysis/sources.csv) · [覆盖和本地路径](analysis/coverage.csv) · [索引与重合](analysis/indices.csv) · [封存哈希](seal.json)
"""
 Path('report.md').write_text(md,encoding='utf8')
if __name__=='__main__':out_report()


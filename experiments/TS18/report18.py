from metrics18 import *
import json
def csv(n):return pd.read_csv('analysis/'+n+'.csv')
def table(head,rows):
 def fmt(v):return ('NA' if pd.isna(v) else f'{v:.5f}' if isinstance(v,(float,np.floating)) else str(v).replace('machine-','').replace('NH_P10_','NH_'))
 def row(v):return '|'+'|'.join(map(fmt,v))+'|'
 return '\n'.join([row(head),row(['---']*len(head))]+[row(r) for r in rows])
def tbl(df,cols,names):return table(names.split(),df[cols.split()].itertuples(index=False,name=None))
def b(n):return csv('B/'+n)
def a(n):return csv('A/'+n)
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
M=' best_f1 macro_f1 ap auroc'
H=' Best_F1 Macro-F1 AUPR AUROC'
d=a('summary')
r=a('dual_source_machine').query("metric=='ap' and group=='NH_G60'")
formal=b('formal_summary')
def block(name):
 x=b(name+'_summary')
 f=x[x.step==0].drop_duplicates('source').copy();f.group='Frozen'
 z=pd.concat([f,x[x.step==200]]).sort_values(['source','group'])
 return tbl(z,'source group'+M+' ap_gain','源 组合'+H+' ΔAUPR')
def source(s):
 p=read(f'A/weights/machine-3-3/{s}.json')
 return [s,p['selected_epoch'],p['val_auroc'],read('A/models.json')[f'weights/machine-3-3/{s}.pt']]
def trajectory():
 f=b('formal_trajectory_summary').query("source=='machine-2-1' and group in ['NH_P10_fixed_G60','NH_P10_shared_G60']")
 return tbl(f,'group step ap anomaly_rank exit_rate normal_above_cutoff reference_used_feature_change_l2_mean target_l2_mean mmd_fixed_eval_batch grad_norm','组 步 AUPR 异常均秩 跌出率 正常误报率 参照漂移 目标位移 MMD² 梯度范数')
def contrasts():
 x=a('contrasts').query("metric=='ap' and scope in ['within_all_machines','within_group_equal','m3_within']")
 return table(['比较','25机','三组','m3'],x.pivot(index='contrast',columns='scope',values='mean_delta')[['within_all_machines','within_group_equal','m3_within']].itertuples(name=None))
def oracle():
 if not Path('analysis/B/cross_phase_stats.csv').exists():return ''
 x=b('cross_phase_stats').query("metric=='ap' and (group.str.endswith('normal') or (group.str.endswith('UU') and base=='Frozen'))")
 eq=int(b('oracle_references').equals_formal.sum())
 return f"""
## Oracle 诊断

每个源与种子都以 NH 全量恢复窗为参照，仅改目标侧池。normal 使用所有真实正常窗，random 从全池无放回等量抽三次，先平均重复。全窗评分。以下结果不参加正式排名。

{block('oracle')}

### 配对 AUPR 差

{tbl(x,'source group base mean wins ties losses s42 s1234 s2026','源 组 减去 均差 胜 平 负 42 1234 2026')}

1-1 作源时，固定与共享在三种子上相对冻结均为正。2-1 的固定路径在 2026 损失 0.38165，共享后损失缩小至 0.01110。共享减固定在三个种子均为正，但共享参照平均位移 0.15017，且共享真实正常比共享随机低 0.01104。可见对齐路径影响更大，排除目标异常无法保证改善。

同一 Oracle 单元的两条路径、正常与随机池共享一次恢复。正式阶段与 Oracle 按同一协议分别生成参照，冻结参照特征哈希相同 {eq}/18。跨阶段差包含重算波动，判断目标污染优先依据同阶段等量比较。[逐次](analysis/B/oracle_runs.csv) · [配对](analysis/B/cross_phase_paired.csv) · [统计](analysis/B/cross_phase_stats.csv) · [逐机剔除](analysis/B/cross_phase_leaveout.csv)
"""
def main():
 text=f"""# TS18｜更换 m3 监督源与跨源负迁移

**25 个组内任务中，NH_UU 的 AUPR 从冻结基线 0.3708 提高到 0.3827，AUROC 从 0.8119 降到 0.7538。** 换成 G60 后 AUPR 降到 0.3570。三组等权时两种变化方向相同。NH_UU 对 Frozen 在 75 个任务种子中 40 胜 35 负，差值中位数 +0.00872。NH_G60 为 35 胜 40 负，中位数 −0.00312。各剔除一台后均差范围分别为 +0.00102 至 +0.02069、−0.02445 至 −0.00357。最坏都是 2-1→2-8、2026，分别损失 0.54952 和 0.69415。

**源与对齐方式共同决定迁移方向。** 对 2-2、2-5、2-8，2-1 作源时 NH 固定参照 G60 平均损失 0.164，共享双侧回传平均增加 0.057。1-1 作源时两者都获益。2-5 两源的冻结 AUPR 仅差 0.0065，历史 NH_G60 增量却相差 0.2303。起点高低解释不了这个反例。新源 3-3 的十机平均也有收益，但小于 1-1 在旧六机上的收益。所有域均属开发分析。

**目标池污染无法单独解释退化。** 2-1 作源时，换成真实正常池仍使固定参照 AUPR 低于冻结 0.09965，和等量随机池只差 +0.00233。共享路径高于冻结 0.04048，但九个配对只有四个获益。

## 组内主表

先平均三次匹配，再平均 42、1234、2026，最后按目标机等权。此表含 m1 七机、m2 八机和 m3 十机，末列另列三组各占三分之一的 AUPR。跨组单报。所有有效任务均有两类。

{tbl(d.query("scope=='within_all_machines'").merge(d.query("scope=='within_group_equal'")[['group','ap']].rename(columns={'ap':'g'})),'group'+M+' g','方法'+H+' 三组AUPR')}

Frozen 是 S1 直接推理。A0 用 TS5_v2 恢复，NH 用 TS15 chanFill_NH Fill。P10 按全库 10% 选锚，B10 改按批大小 10%。UU 全量对齐。D60 与 G60 分别取全局马氏距离或近邻距离较小的 60%。TP 按时序近邻与扰动稳定性补窗，TPr 反转扰动秩，G_TP 按全局近邻等量补窗。三者保留低分 40%，从高分 40% 补入。Match 按对应冻结分数分层随机补同样数量。参照端始终全量。

### 按范围拆开看

{tbl(d.query("group in ['Frozen','NH_UU','NH_G60'] and scope not in ['within_all_machines','new_within']"),'scope group n_valid_targets'+M,'范围 组 有效机'+H)}

[全部均值与有效数](analysis/A/summary.csv) · [范围定义](analysis/A/scopes.csv) · [逐次和阈值](analysis/A/runs.csv) · [逐机](analysis/A/target_scores.csv) · [逐机逐种子](analysis/A/paired_route_seed.csv) · [配对统计](analysis/A/paired.csv) · [剔除检验](analysis/A/paired_leave_one_out.csv)

### 预定对照的 AUPR 差

{contrasts()}

25 机中 NH 对 A0 的增益依赖筛选方式，TP 下略负。NH_TP 对等量 G_TP 仅高 0.00209。TP 和 TPr 均低于各自的分层匹配随机对照。B10 对 D60、G60 的平均改善均小于 0.01。预算不同时不能把差值全归给成员选择。[四指标对照](analysis/A/contrasts.csv) · [剔除](analysis/A/leave_one_out.csv)

## 源资格与换源

3-3 是首位候选，训练与验证即通过，未检查后续候选。按点切分 [0,16592)、[16592,20147)、[20147,23703)，前两段正常/异常窗分别 14605/1887、2667/788，异常事件 19、3。调度只收通过与否。[预检记录](A/source/screening/machine-3-3.json) 与 [选择记录](A/selection.json) 分开保存。3-1 在 TS17 资格检查已接触源标签，本次作目标不向适应进程提供标签。原 3-1 作为源的十任务仍为 NA，不能计算与该旧源的增量差。3-2/5/8 都保留了与 1-1 的共同目标配对。

S1 二分类训练 20 轮。按本次指定以源验证 AUROC 优先，同分按 AP、再取早轮。历史 TS1 实现曾以 AP 优先，此处选轮顺序有差异。

{table(['种子','轮','验证AUROC','权重 SHA-256'],[source(i) for i in [42,1234,2026]])}

### 共同目标，TS17 保留端点与新增 m3

{tbl(r,'target m1_frozen own_frozen m1_adaptation_gain own_adaptation_gain adaptation_gain_cross_source_change','目标 1-1冻结 本组冻结 1-1增量 本组增量 本组减1-1')}

表中增量均为 NH_G60 减同源 Frozen，指标为 AUPR。3-5 换成本组源后增益略大，3-2、3-8 则由正变负。[全方法换源](analysis/A/dual_source_machine.csv) · [原 3-1 缺项](analysis/A/source_change.csv)

### 分种子拆解 AUPR

{tbl(a('decomposition').query("metric=='ap' and scope in ['old_m1_six','m2_within','m3_within','cross_m1_m2','cross_m1_m3']"),'scope seed frozen nh_uu nh_g60 delta_frozen_nh_uu delta_nh_uu_nh_g60','范围 种子 Frozen NH_UU NH_G60 恢复与对齐增量 再筛选增量')}

m2 的 2026 在全量对齐已损失约 0.268，筛选再损失约 0.079。其余两种子也有损失，2026 放大了既有方向。同一个 2026 在 1-1→m2 的全量适应显著获益。[逐种子逐机](analysis/A/decomposition_route_seed.csv)

## 六任务机制实验

raw 为原窗，NH 为恢复窗。fixed 用冻结源编码器固定参照，shared 用同一目标编码器对两侧回传。每组独立重置，只优化编码器。原窗两侧独立采样，同池条件跨方法配对。三机均值如下，Δ 相对本源 Frozen。

{block('formal')}

### 全因子效应

rec 为 NH 减 raw，share 为共享减固定，filter 为 G60 减 UU。主效应在其余因素上等权，交互为差的差，三阶为两阶差再作差。

{tbl(b('formal_effects_mean').query('step==200'),'source effect'+M,'源 效应'+H)}

两源共享路径主效应都为正，筛选主效应都为负。恢复与共享的交互却反号。2-1 下原窗固定 G60 也退化，恢复不是唯一原因。NH 共享 UU 三种子 AUPR 增量约 +0.178、+0.036、+0.005。共享 G60 分别为 +0.203、−0.017、−0.014，均值改善主要来自 42，不能称稳定修复。1-1 下 NH 两条路径在两种池上各自的三种子均值方向一致。

### 2-1 作源时的排序变化

{trajectory()}

以 Frozen 分数 90% 分位为固定误报阈值。跌出率指原前 10% 中的异常退出当前前 10% 的比例，并列按起点。均秩归一化到 0–1。固定 G60 的全窗分数平均仅平移 −0.0232，但正常均值变动 −0.0113，异常 −0.0967，AUROC 损失 0.1153，说明相对排序也受损。共享参照确实移动，但异常跌出较少。共享同时改变梯度路径，不能孤立认定漂移有益。MMD² 复用首批索引，梯度取对应更新前，0 步取首次梯度。正式 28,800 步无零梯度或标记为极小的梯度。中间步不选轮。

[逐次含类别分数和秩](analysis/B/formal_runs.csv) · [快照和分位数](analysis/B/formal_snapshots.csv) · [统一坐标轨迹](analysis/B/formal_trajectory_summary.csv) · [梯度](analysis/B/formal_gradient.csv) · [效应](analysis/B/formal_effects.csv) · [逐机](analysis/B/formal_machines.csv) · [配对](analysis/B/formal_pairs.csv) · [胜平负](analysis/B/formal_stats.csv) · [剔除](analysis/B/formal_leaveout.csv)
{oracle()}
## 协议与限制

- 纯目标 S_target，完整 test，100×38、步长 1、N−100 窗。每个源目标独立，固定源与二分类头。Adam 1e−5，200 步，每批 128，仅四核有偏 MMD²。正式封存后解锁目标标签，窗内任一点异常即正，无 PA。PR 阈值升序首个最大异常 F1，Macro-F1 用严格大于该阈值。AUPR 为 average_precision_score，缺项按指标记 NA。
- A 复用 1323 条历史记录，新增 630 条，旧 3-1 保留 630 条空记录。权重、种子、无 BN、异常类方向、标准化、池与参照等 [77 项检查](analysis/A/audit_summary.csv) 通过。[新源 30 次 GPU 全窗复核](A/gpu_check.csv) 最大误差为 0。
- **端点复用有界限。** TS17 未保留恢复窗，B 补轨迹须重建。18 份重建参照特征都与历史哈希不同。36 个可复用端点按全窗概率 MAE ≤0.0005 接受 22 个，另 14 个采用本次终点，最大 MAE 约 0.00871。A 始终沿用历史值，因此 B 与 A 有小差别。快照的特征、梯度和分位数来自本次轨迹，主指标按最终采用的分数算。[复用清单](analysis/B/formal_reuse.csv) · [统一用本次终点的敏感性差值](analysis/B/all_rerun_minus_primary.csv)
- DACAD-R code-margin2 官方 Best 仅旧七机可用，旧六机四指标为 0.55605、0.74363、0.46742、0.82590。联合训练使用目标真值选轮且有截尾，其他同任务缺失 NA。[逐任务背景](analysis/A/dacadr.csv)
- [计划](design.json) · [正式封存门控](formal_gate.json) · [实现差异、复现与审计](README.md) · [大文件清单](artifacts.csv)
"""
 Path('report.md').write_text(text,encoding='utf-8')
if __name__=='__main__':main()


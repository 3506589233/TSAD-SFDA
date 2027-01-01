# TS17 post 汇总实现

入口：`tables17.summarize(df, out)`。只读取指标表，不读取任何目标标签；`threshold` 仅作为必需协议列保留，不参与统计。

## 输入与口径

- 输入列：`source, target, seed, group, rep, best_f1, macro_f1, ap, auroc, threshold`。
- 路线：m1 `1-1→1-2..8`、m2 `2-1→2-2..9`、m3 `3-1→3-2..11` 组内；跨组 `1-1→2/3 的 2,5,8`，共 31 条。
- 组：`Frozen`；`A0_` 与 `NH_` 均有 `UU D60 G60 TP TPr G_TP`；`NH_` 额外 `MatchTP MatchTPr`，这两组 `rep=1,2,3`，其余 `rep=1`；另有 `B10_D60 B10_G60`。
- 聚合：先在 `(source,target,seed,group)` 内对**完整重复**等权平均（Match 三重复、其余单重复），再在 `(source,target,group)` 内对有效种子等权平均，最后对目标机等权。
- 重复不完整、指标/阈值为 NaN 或缺失的行不会被丢弃为不存在：`availability.csv` 保留每个预期单元格的观测重复、缺失重复和非有限行数；无效单元格不进入有效集；组和路线仍在各汇总表中保留为空值行。
- 配对比较只在双方均有效的 `(source,target,seed)` 共同有效集上进行；差值为前组减后组。`mean_delta` 先对目标机内有效种子求均值，再按目标机等权（`within_group_equal` 按 m1/m2/m3 三组各 1/3 等权；某分量全空时在有效分量上重新归一化并记录有效分量数）。
- 胜平负为配对单元（机器×种子）计数，`ties` 使用绝对容差 `1e-12`；另给目标机层面胜平负。`median_delta` 是配对单元差值中位数；`worst_degradation` 是最小单元差值（最差退化）及位置。`delta_seed_*` 是该种子下目标机等权均值。
- 四指标均越大越好；`summary.csv` 的 `*_rank` 与 `rankings.csv` 为每个 scope 内按指标降序排名（并列取平均秩）。全空 scope 的分数和排名均为空，不会产生秩 1。

## Scope 定义

| scope | 含义 | 目标机数 |
|---|---|---:|
| `old_m1_six` | 旧 m1 六机（1-2..1-6,1-8，去 1-7） | 6 |
| `m1_7` | m1 的 1-7 | 1 |
| `m1_seven` | m1 七机（1-2..1-8） | 7 |
| `m2_within` | m2 组内（2-1→2-2..2-9） | 8 |
| `m3_within` | m3 组内（3-1→3-2..3-11） | 10 |
| `cross_m1_m2` | 跨组 1-1→m2 的 2,5,8 | 3 |
| `cross_m1_m3` | 跨组 1-1→m3 的 2,5,8 | 3 |
| `new_within` | 新增组内合计：m2+m3，18 台等权 | 18 |
| `cross_all` | 跨组合计：两条跨组路线 6 台等权 | 6 |
| `within_all_machines` | 三组组内全机等权：m1+m2+m3 共 25 台 | 25 |
| `within_group_equal` | 三组组内组等权：m1/m2/m3 三组各 1/3 | 25 |

## 参照与重点对比

- `paired_frozen.csv` / `paired.csv`：各适应组相对同路线 `Frozen` 的配对增量。
- `paired_uu.csv`：`A0_*` 相对 `A0_UU`、`NH_*` 相对 `NH_UU`（含 NH_Match 组）的同参照 UU 增量；协议中 B10 无 UU 组，因此不计算 B10 的 UU 增量。
- `contrasts.csv` 重点族：`G60-D60`（A0/NH/B10）、`TP-G_TP`（A0/NH）、`TPr-TP`（A0/NH）、`TP-MatchTP` 与 `TPr-MatchTPr`（NH）、`NH_P10-A0`（NH−A0 同后缀 UU/D60/G60/TP/TPr/G_TP，P10 即 NH 参照）、`B10-P10`（B10_D60−NH_D60、B10_G60−NH_G60）。完整对比名在 `contrast` 列（如 `A0_G60-A0_D60`）。
- 方向变号：旧 m1 六机方向取**同一输入**中 `old_m1_six` scope 的配对差值符号；`reversed` 仅在旧符号与当前符号均非零且相反时为真。`direction_reversal.csv` 按 scope 标记，`route_direction.csv` 按每条 source→target 路线标记；`direction_seed.csv` 给三种子方向；`leave_one_out.csv` 给逐台剔除后的差值，`direction_reversal.csv` 汇总 `leaveout_all_reversed`、`n_leaveout_reversed` 及目标列表。
- 配对缺项：`missing_units` 以 `source->target:seed` 分号串列出，`missing_targets` 列出无任何有效配对单元的目标机；`n_valid_units/n_expected_units/n_missing_units` 与 `n_valid_targets/n_expected_targets` 同时给出。

## 六台双来源目标机

- 目标 `machine-2-2/2-5/2-8/3-2/3-5/3-8`，本组源分别为 `machine-2-1`、`machine-3-1`，m1 源为 `machine-1-1`。
- `dual_source_machine.csv`：逐目标×组×指标并排本组源与 m1 源的 `Frozen` 分数、适应增量（组−同路线 Frozen）、跨源变化（本组源−m1 源）。
- `dual_source_contrasts.csv`：逐目标×重点对比×指标给出两源的方法差（前组−后组）、两端适应增量、方法差跨源变化与适应增量差跨源变化；所有“跨源变化”均定义为本组源减 m1 源。

## 输出文件

- `summary.csv`、`rankings.csv`、`scopes.csv`：scope 四指标/排名及 scope 元数据。
- `cells.csv`、`target_scores.csv`：完整重复均值、有效种子均值。
- `availability.csv`、`coverage.csv`：逐单元格观测/缺失/非有限状态与 scope 覆盖计数。
- `paired_frozen.csv`、`paired_uu.csv`、`paired.csv`：参照配对统计。
- `contrasts.csv`、`direction_reversal.csv`、`direction_seed.csv`、`route_direction.csv`、`leave_one_out.csv`：重点对比、方向变号、三种子与逐台剔除。
- `dual_source_machine.csv`、`dual_source_contrasts.csv`：六台双来源逐机表。

## 本地合成验证

命令（工作目录为 `experiments/TS17/post`）：

```text
D:/Tools/venvs/ts6/Scripts/python.exe -B -X utf8 validate_tables17.py
```

`validate_tables17.py` 只构造合成表，不读取任何目标标签；独立复算所有汇总、配对、方向、逐台剔除和双来源数值，并覆盖：完整布局与种植的方向反转/种子分歧/逐台剔除反转；`machine-3-1` 十条组内路线完整行但阈值和四指标全 NaN（保留行、空 scope 排名为空、共同有效集与组等权重归一化、双来源表 m1 源仍有效）；缺行、缺 Match 重复、整组缺失；全表全 NaN；重复键、未知组/路线、非数值/无穷指标、非法种子/重复等错误。全部通过。

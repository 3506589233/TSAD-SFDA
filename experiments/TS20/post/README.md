# TS20 封存后评价

## 文件

- [eval20.py](eval20.py)：按数据集封存校验、封存后标签解锁、四项指标评价、分层汇总、配对对照、诊断与中文自动数据表。
- [test_synthetic20.py](test_synthetic20.py)：仅使用临时合成夹具的回归测试；不读取任何真实目标标签。

## 入口（从 TS20 根目录执行）

~~~powershell
& D:/Tools/venvs/ts6/Scripts/python.exe -B -X utf8 post/eval20.py --seal-only --dataset SMD
& D:/Tools/venvs/ts6/Scripts/python.exe -B -X utf8 post/eval20.py --seal-only --dataset Boiler
& D:/Tools/venvs/ts6/Scripts/python.exe -B -X utf8 post/eval20.py --seal-only --dataset MSL
& D:/Tools/venvs/ts6/Scripts/python.exe -B -X utf8 post/eval20.py --seal-only
& D:/Tools/venvs/ts6/Scripts/python.exe -B -X utf8 post/eval20.py --dataset SMD
& D:/Tools/venvs/ts6/Scripts/python.exe -B -X utf8 post/eval20.py
& D:/Tools/venvs/ts6/Scripts/python.exe -B -X utf8 post/test_synthetic20.py
~~~

缺省根目录为脚本上一级（`experiments/TS20`），输出也默认写回该根；`--out`、`--report`、`--label-root`、`--dacadr` 可覆盖。`--dataset` 可重复，只处理所选数据集；缺省依次处理 SMD、Boiler、MSL。

## 封存与解锁门控

- 封存阶段不打开任何标签路径。每个数据集生成 `seal_<dataset>.json`，写入前一次性构建全部所选数据集封存；任一失败不写出新封存文件。
- 校验内容：plan.json 的任务/路线/extra/groups/seeds、所选数据集源元数据、每单元 `done.json` 全部文件哈希与未列入文件、`scores.npz` 组集合与全窗概率、`index.npz` 必备键与起点/概率、`meta.json` 身份字段、输入数组 `N×C` 头、源权重存在且非空、plan 自带 `mapping`/`inputs` 哈希（若存在）。
- 封存摘要覆盖计划哈希、所选配置、输入/权重哈希与逐单元文件哈希；`verified_utc` 不参与内容摘要。
- 完整评价前重新构建并核对已有 `seal_<dataset>.json` 自身摘要及当前结果；不匹配、缺失或被改动的封存一律拒绝。只有在全部所选封存通过后，才原子写 `unlock.json`，之后才调用标签加载器。
- 封存后若修改 plan.json、输入、权重或结果，必须重新运行对应数据集的 `--seal-only`。`split` 兼容当前 SMD 字符串元数据与后续整数三元组 `[0, 训练结束, 验证结束]`。

## 标签与指标约定

- 标签根默认 `D:/Datasets/DACAD`，且仅在对应数据集解锁后读取：
  - SMD：`SMD_label/{target}.txt`，逐点 0/1，长度必须等于输入点数。
  - Boiler：`Boiler/{target}.csv` 末列标签，跳过首行表头，长度必须等于输入点数。
  - MSL：`MSL_SMAP/labeled_anomalies.csv` 按 `chan_id` 对齐（同 chan_id 优先 `spacecraft=MSL` 行），`anomaly_sequences` 闭区间展开为逐点标签并检查区间界与总长度。
- 窗口长度 100、步长 1，按 TS19 约定取输入前 `N-100` 个完整窗（`sliding_window_view` 后去掉最后一个全窗），窗内任一点异常即正；不做 PA。
- 逐机逐种子逐原始组报 Best F1、Macro-F1、AUPR（`average_precision_score`，异常为正）、AUROC。Best F1 在 PR 阈值升序中取首个最大异常 F1 并记录该阈值；Macro-F1 在同阈值严格 `>` 预测下计算。单类目标四项均 NA 并标注原因，汇总给出有效任务数。
- 平均顺序：先平均重复（`J_UU_A_match1..3` 折叠为 `J_UU_A_match`），再平均种子得 `machines.csv`，最后在范围内任务等权得 `summary.csv`。
- 范围：SMD 七机主结果（`smd_main7`）、六机不含 1-7（`smd_main6`）、1-7 单列（`smd_1_7`）、六补充任务及按源拆开（`smd_supp6`、`smd_supp_m1`、`smd_supp_m2`）；Boiler 六方向（`boiler_all6`）及按源；MSL 26 条跨实体任务（`msl_all26`）。

## 配对与诊断

- `paired.csv` 包含 `vs_frozen`（全部方法相对 Frozen）、`simple`（同背景基线：J−F、G60−UU、S/A−0 的全部匹配层）、`interaction`（路径×保护、筛选×保护、路径×筛选）、`focus`（J_UU_A 对 top/stable/match/Only_A/raw 控制）。每行给出四指标逐项差值、逐机胜负、种子翻转、最差机/最差对退化、留一范围；`paired_pairs.csv` 为逐任务逐种子差，`paired_leaveout.csv` 为逐任务剔除均值。
- `reversals.csv` 对 SMD 六补充任务按 `machine-1-1` 与 `machine-2-1` 两源比较并标记符号翻转。
- `diagnostics.csv` 按任务/种子/方法给出 H 纯度/召回、H 与纯 `stable` 重合及 Jaccard、H∩G60、G60 纯度/召回，以及相对 Frozen 的真异常、正常窗、旧阈值误报、新误报的分数漂移与平均秩/排序漂移；另输出 `index_diagnostics.csv`、`score_diagnostics.csv`、`diagnostics_summary.csv`。
- `dacadr.csv` 只采纳 `../TS19/analysis/dacadr.csv` 已有同任务行（当前为 SMD 七机主结果 7 条），其余任务记 NA，并注明 DACAD-R 与 TS20 冻结源适配协议差异。

## 输出

TS20 根目录默认产出：`seal_SMD.json`、`seal_Boiler.json`、`seal_MSL.json`、`unlock.json`、`validation.json`、`counts.csv`、`runs.csv`、`cells.csv`、`machines.csv`、`summary.csv`、`main_table.csv`、`scopes.csv`、`paired.csv`、`paired_pairs.csv`、`paired_leaveout.csv`、`reversals.csv`、`diagnostics.csv`、`diagnostics_summary.csv`、`index_diagnostics.csv`、`score_diagnostics.csv`、`failures.csv`、`dacadr.csv`、`tables.md`。

`tables.md` 为中文自动数据表，结论见 report.md；脚本重写报告时保留 `<!-- CONCLUSION_START -->` 与 `<!-- CONCLUSION_END -->` 之间已有内容。

# TS16 实现与复核

[实验报告](report.md) · [计划](plan.json) · [历史输入指纹](inputs.json) · [实际参照路径](refs.json) · [历史动态池](dynamic_history.json) · [跨设备复算](probe.json) · [接标签记录](gate.json)

## 先锁定再执行

- [prepare.py](prepare.py) 读取已封存的 TS11 全窗响应。原实现每窗做四次连续 10 步全通道置零、四次标准差 0.02 的高斯扰动，后者仅作用于窗内最大值与最小值不同的通道。每类分别平均冻结异常概率绝对变化和特征余弦距离，四项各转全窗百分位后等权平均，再转百分位 rP。时间信号 T 排除重叠和本事件，按块、间隔和事件去重取三个近邻，得到 rT。百分位用有限值平均秩减 0.5 再除以有效数。21 个组合 T、P 均无缺失，P 最多有 1394 个重复值（总数减唯一值数）。同秩沿用原种子随机键、再按起点升序。Pr=1−rP，TPr=(rT+Pr)/2，TP=(rT+rP)/2，取小优先。诊断表统一为大值更正常。
- L、Q 各取 floor(0.4N)。动态取全窗前 floor(0.6N) 与 Q 相交，再并 L。原动态 T、P 仅作索引审计，本轮 T、P 与其余等量组一律使用动态 TP 的新增数。21 组原 T、P、TP、G_TP 起点均精确复原。Qmatch 在 floor(50×零基排名/N) 层内无放回随机映射，固定 L 和抽样位置，TP 三次流与 TS12 完全一致。索引摘要的 k 表示池减去 L 后的数量，非等量基线不强制包含 L。摘要 flow 按原数组字节计，计划统一为小端 int64。
- [audit.py](audit.py) 核查 TS9 采样、TS12 索引封存、TS15 门控及流，比较 TS15 与本次编码器初始化、损失、更新和推理的语法树。[锁定脚本](lock.py) 逐文件计算 SHA-256。A0 取 TS11 实用的 TS5_v2 全 U 参照，NH 与 B10 直接取 [TS15 封存](../TS15/blind_seal.json) 的 U_Fill_P10、U_Fill_B10 特征，未调用 TS14 重训参照。[TS15 配置](../TS15/plan.json)
- [job.py](job.py) 与 [engine.py](engine.py) 仅调用固定参照流程。S1 权重与目标序列按原协议加载，目标自身标准化，100×38、步长 1。每次从 S1 深拷贝重置，仅 Adam 更新编码器，学习率 1e−5，冻结分类头，200 步 MMD，无熵项。两侧均使用配对流。每组合复用 TS9 冻结和 A0 的 UU/D60/G60、TS11 A0 TP/G_TP、TS12 A0 三个 MatchTP、TS15 NH UU/D60 和 B10 D60。首组合重算 11 个历史对齐，各组概率平均绝对差最大 0.00002279，低于预定 0.0005。该抽查不保证跨 GPU 逐窗逐位相等。
- 计划 SHA-256 为 `aaf09d128ee14e45b4fc9fa36abaf266bfbf2f531dfa56a7798a83703f8557d3`。RTX-4070，PyTorch 2.7.1，CUDA 12.6，Python 3.10，两路独立执行。567 次新对齐加 252 份复用。云端仅有冻结模型、目标数据、无标签中间量和程序。封存压缩文件 SHA-256 为 `bbd9de809852cce967965b6a8d404988577cdcb39a3291404f2a4388eeb6290f`，本地逐项核对后才接入标签。

## 评价与验证

沿用 TS1 至 TS15 的 N−100 个实际评价起点，窗口内任一点异常即正，不做 PA。PR 阈值升序首个最大异常 F1，同阈值严格大于计算 Macro-F1。AUPR 为 average_precision_score。819 份四指标双实现最大差 2.23×10⁻¹⁶ 以内，另用滑窗和 sklearn 复核主比较 42 份阈值与 F1，独立验证 528 行配对汇总。配对差为前减后，绝对值不超过 1e−12 记平。诊断文件中 n_pos 表示异常数，信号 AUROC、AP 以正常为正。互斥窗表为本组减另一组，无额外训练。

[逐窗评价入口](evaluate.py) · [聚合](post/tables.py) · [诊断](diag/signals.py) · [验证](validate.py) · [分层汇总](analysis/layers_six.csv) · [补充分析](followup.py)

## 命令

在本目录按顺序执行。需本地历史工作区的 TS1 标签、TS5_v2/TS7 评价模块、TS9/11/12 封存与选择代码、TS13 模型与流、TS14 配置、TS15 实跑产物。公开仓库不含这些私有输入的完整副本。准备和评价使用 Python 3.12、NumPy、SciPy、pandas、scikit-learn。云端命令需已配置的 funhpc SSH 别名及空白实验目录。并行分块适用于本次单连接上行较慢的环境。

```sh
python prepare.py
python audit.py
python lock.py
ssh funhpc "mkdir -p /data/coding/TSAD-SFDA/experiments/TS16"
python transfer.py
python remote.py monitor get
python remote.py verify
python evaluate.py
python validate.py
python followup.py
```

已有本地封存时从 verify 开始。历史 DACAD-R 表直接复用 [TS15 逐机记录](../TS15/analysis/dacadr.csv)。代码、配置、索引摘要与统计表随报告提交，权重、逐窗数组和标签留在本地。

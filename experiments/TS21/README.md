# TS21 复现与审计

[中文报告](report.md) · [锁定计划](plan.json) · [复用清单](reuse.csv) · [本地文件与 SHA-256](artifacts.csv) · [分数索引](score_index.csv)

基线提交 `0ac45557661eab75328f47c64f7f8911a183986e`。本次改动仅新增 TS21。用 `git diff 0ac45557 HEAD -- experiments/TS21` 查看。沿用相邻 TS20/engine 的模型、NH、抽样和损失实现，新增隔离源选择、正常池与独立抽样、半权及匹配回放、两阶段校验和配对诊断。计划 SHA-256 为 `a8f1e8791bfcb0b7f34fb70b99352be8f3c090668e6bd66be07e6fa5e740afd7`。计划中继承的 TS20 参数由本轮 tasks、units、rule 限定实际组别。

## 复现顺序

从 experiments/TS21 执行，使用独立工作副本。需要本地 DACAD 数据目录 D:/Datasets/DACAD、TS19/TS20 本地缓存及其历史依赖。公开仓库仅提供脚本、统计与索引，原始数据、权重、逐窗数组及轨迹留本地。原始资格记录含事件位置，按下列命令在本地生成。预检时将已发布的 plan.json 放在工作副本外留作比对，随后重新生成。校验文件字节时需保留原始换行和环境。

```powershell
Push-Location source
python prepare21.py
python validate_local.py
Pop-Location
python prepare21.py
python seal21.py --old
python train/runner.py --selftest
python post/test_synthetic21.py
python cloud21.py bundle
python cloud21.py code
```

正式运行用 RTX 4090、Python 3.10、PyTorch 2.7.1+cu126、NumPy 1.26.4。两份输入解到同一空目录，执行下列命令。remote21.py 先在 source 训练，仅把选定的三个模型复制到 blind，再在 blind 下按计划并行三路。保留相同配置和已完成目录即可续行。不同 GPU 批次的浮点差异可能改变 NH，按实际哈希配对。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -u remote21.py
```

回传 models21.zip、results21.zip 与相应 .sha 文件并验证，分别解出 weights、result 至 TS21。实际使用 cloud21.py fetch 逐项校验。以下步骤依次执行，只有 evaluate21.py 及其后的统计可读取目标真值。

```powershell
python evidence21.py
python seal21.py
python check21.py
python evaluate21.py
python tables21.py
```

## 复核入口

- source_checks.csv 与 selected.csv 给出源切分及按验证 AP、AUROC、最早轮依次选择的结果。fixed_replay.csv 中九个历史冻结序列完全相同，固定对齐平均绝对差最大 0.00231，故新补五机沿用 TS20 计算固定对齐。
- 训练合成回放涵盖 00/A0/S0 轨迹、保护方向、空池、冻结、断点和不一致参照。评价合成测试覆盖并列阈值、缺项、封存和配对。自测入口已修正同名模块导入。unit_checks.csv 及 steps.csv 分别记录正式任务与逐组 200 步均值。
- analysis/runs.csv、machines.csv、summary.csv 为计划组，主线读原始对照。双侧消融只读 branch_runs.csv、branch_diagnostics.csv 和对应汇总，actual 列指定真实对照。replayed_* 另存重算。paired、pairs、leaveout 及 diagnostics 同名系列给出配对汇总、逐次差和留一。按有效任务数解读，子集结果不可外推到整个范围。source_pairs 和 source_change 给出同目标跨源差。ts20_pool 仅包含同协议历史筛选对照。
- paired.csv 的 median_delta 是有效任务种子对的中位数，medians.csv 和数值附表为任务均差的中位数。

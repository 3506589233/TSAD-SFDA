# TS20 新域监督源端（Boiler + MSL F-5）

本目录只负责新域监督源端的隔离导出、源资格检查、TS17/source 普通 S1 训练与断点验收；不训练适应阶段、不读取目标真值、不联网。SMD 的历史 S1 权重由 TS19/TS20 `prepare20.py` 单独复用，不在本入口重复训练。

## 允许读取的源端文件

- Boiler `1/2/3`：仅 `D:/Datasets/DACAD/_raw/SASA_Boiler/<source>/train.csv` 各自完整时间序列；`pandas.read_csv` 后取 `2:-1` 共 20 个特征，末列 `== 1` 为正点标签（与 DACAD `BoilerDataset` 读取规则一致）。不打开 `test.csv`、`DACAD/Boiler/*.csv` 或任何目标文件。
- MSL `F-5`：仅 `D:/Datasets/DACAD/MSL_SMAP/test/F-5.npy` 与 `labeled_anomalies.csv` 中过滤出的 `chan_id == F-5` 单行；按 DACAD `MSLDataset` 的闭区间语义 `label[a:b+1] = 1`，仅使用 `[3550, 3700]` 这一事件。其他通道行与任何目标文件均不作为数据读取或使用。
- `prepare.py` 在预检通过后写出 `data/blind_src/` 与 `data/sources.json`；预检包括形状/通道、有限值、二值标签、事件/双类窗计数与写盘哈希回读。

## 切分、窗口与资格规则

- 统一先按源时间点切分，再在每段内部独立构造 `window=100, stride=1` 的窗口；每段窗口数为 `len(segment) - 100`，窗标签为 100 点标签的最大值（任一点为 1 则窗为异常 1）。
- 标准化仅在源训练段 `[0, split[1])` 拟合：`float64` 均值、总体标准差 `ddof=0`，零标准差替换为 1，再以 `(raw-mean)/std` 转 `float32`；验证段复用训练统计量。
- 源资格：训练段与验证段都必须至少各有一个正常窗和一个异常窗（否则 AP/AUROC 无定义）。`train.py` 在创建任何权重前先重算资格并拒绝不合格源。
- Boiler 切点规则：在完整源序列上，选择满足「不切开事件 + 切分后两侧均有正常/异常窗」的切点中，最接近 `0.8 * N` 的一个；等距时取更早（更小）切点。切点 `c` 把事件切成两半当且仅当事件有点落在 `< c` 且有点落在 `>= c`；对连续正标签段等价于 `y[c-1] == y[c] == 1`（这样 `c` 在事件首点或末尾后一位时允许）。
- MSL F-5 固定切点 `3625`，位于单个闭区间异常事件 `[3550, 3700]` 内部：训练点 `[0, 3625)` 与验证点 `[3625, 3922)` 没有任何点重叠，也不共享任何窗口，但两者都包含**同一个异常事件**的片段，因此验证不是事件独立的。该事实在 `sources.json` 的 `boundary.event_disjoint=false`、`shared_event_train_val=true`、`shared_events_train_val=[[3550,3700]]` 以及 `train.py` 生成的运行元数据中显式记录。

## 真实导出结果（`data/sources.json` 列表共 4 项）

| 数据集/源 | 通道 | 点切分 `[0, train_end, val_end]` | 训练窗（正常/异常） | 验证窗（正常/异常） | 事件性质 |
|---|---:|---|---:|---:|---|
| Boiler/1 | 20 | [0, 52210, 72096] | 52110 (43076 / 9034) | 19786 (19785 / **1**) | 不切开事件，事件独立 |
| Boiler/2 | 20 | [0, 56570, 70712] | 56470 (54644 / 1826) | 14042 (13942 / 100) | 不切开事件，事件独立 |
| Boiler/3 | 20 | [0, 8179, 17926] | 8079 (142 / 7937) | 9647 (9574 / 73) | 不切开事件，事件独立 |
| MSL/F-5 | 55 | [0, 3625, 3922] | 3525 (3451 / 74) | 197 (121 / 76) | 固定切在单一事件内，训练/验证同事件、无点重叠 |

说明：Boiler/1 的最后一个异常事件之后到 80% 附近没有任何异常窗，因此资格规则把最接近的合格切点推到 52210（该事件首点，只留 1 个异常验证窗）；Boiler/3 的最后一个事件在 8251 结束，80% 附近同样无异常窗，合格切点为 8179。两源在 TS17 的二值 AP/AUROC 定义下资格均为 `true`，但验证极端不平衡会影响选轮，解释时需与 `sources.json` 的双类计数一并报告。

`data/sources.json` 是列表，每项包含 `dataset/source/channels/split`、点/窗双类计数、`eligible/eligibility`、边界规则与事件区间、`tensors`（相对 TS20 根的路径、形状、dtype、字节数、SHA-256）以及 `source_files` 源文件哈希/许可元数据。`data/blind_src/<dataset>/<source>/{train_x,train_y,val_x,val_y}.npy` 仅保存源训练/验证原始特征与点标签（`float64/int64`），无目标数据、无源测试标签。

## 本地命令

```powershell
cd D:/CodePeojects/TSAD-SFDA/experiments/TS20
& 'D:/Tools/venvs/ts6/Scripts/python.exe' -B -X utf8 data/prepare.py
& 'D:/Tools/venvs/ts6/Scripts/python.exe' -B -X utf8 data/validate_local.py
```

`prepare.py` 幂等：已有输出与重新计算完全一致时只验证并报告 `ALREADY PREPARED`；不一致会拒绝覆盖（确需重建时在确认只覆盖本脚本产物后加 `--overwrite`）。`validate_local.py` 只读允许的源导出/元数据，并用合成极小夹具验证边界规则、TS19 模型兼容、`--lanes 2`、20 轮纯权重、断点续训与已验收跳过，不触发真实全量训练；报告写到 `data/local_validation.json`。

## 云端自含训练（`--lanes 2`）

`transport20.py build` 的 `src.zip` 已自含运行所需文件：`plan.json`、`data/*.py`（含 `train.py` 与本目录复制的 `ts3_model.py`）、`data/sources.json`、`data/blind_src/**`。云端解压后在 TS20 根执行：

```bash
python data/train.py --lanes 2
```

- 生产模式默认要求 CUDA（`--device auto`；无 CUDA 会立即拒绝，避免误在本机启动全量 CPU 训练）。仅合成极小夹具的本地验证使用 `--device cpu`。
- 依赖仅 `numpy`、`torch`、`scikit-learn` 与标准库；训练阶段不需要 `pandas`、原始 DACAD 文件、TS19 目录或任何目标数据。`data/ts3_model.py` 与 `TS19/train/lib/ts3_model.py` 逐字节一致（SHA-256 `a6cbca00cb79175e1d5bb3757c3a8039b8eaacb85752d3031ffcef95e2874db0`）。
- 训练的是 `data/sources.json` 中的 4 个新域源，每源每种子一次：Boiler 1/2/3 × {42,1234,2026} 与 MSL F-5 × {42,1234,2026}，共 12 次独立运行；`--lanes 2` 使用进程隔离并发，保持每个运行的随机数/优化器流独立。
- 协议保持 TS17/source 普通 S1：Adam `lr=1e-4, betas=(0.5,0.99), weight_decay=1e-4`，20 epochs，batch 128，验证 batch 256，无类别权重交叉熵，按 `seed*1000+epoch` 的 CPU `torch.randperm` 顺序；选轮严格按验证 AP 最大 → AUROC 最大 → 最早轮。输入通道数与切分是本目录相对 TS17 的唯一改动。
- 接口产物（权重目录可整体由 `models.zip` 收集）：
  - `weights/<dataset>/<source>/seed<seed>.pt`：纯 `state_dict`（顶层只含张量，无包装/优化器/元数据），可直接由 TS19 `ts3_model`/TS20 engine 严格加载；
  - `weights/<dataset>/<source>/seed<seed>.json`：数据集/源/通道/切分/双类计数/选轮指标/模型协议/优化器/逐轮顺序哈希/源张量哈希/纯权重 SHA-256 与 `state_dict_digest`；
  - `weights/<dataset>/<source>/seed<seed>.epochs.json`：逐轮训练损失、验证 AP/AUROC/损失与耗时；
  - 中断时仅额外保留临时 `seed<seed>.resume.pt`（身份、最后 epoch 状态/优化器/RNG/best 状态），完成后自动删除。
- 断点验收：每次启动先验证已完成三件套的哈希、纯权重往返、模型严格加载、选轮规则与数据身份，通过则 `SKIP` 不重训；若只有合法 resume 则从下一轮续训，并要求与未中断运行逐位相同的权重摘要（已由合成验证覆盖）；源不合格在创建任何权重前拒绝。

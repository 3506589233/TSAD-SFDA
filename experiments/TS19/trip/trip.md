# TS19 trip19 实现与对照说明

## 1. 交付与接口

- 运行时代码：[trip19.py](trip19.py)，只依赖 NumPy 与 Python 标准库，不导入 TS6/TS7/torch，不读取任何标签。
- 合成自测：[selftest_trip19.py](selftest_trip19.py)，最近一次结果在 [selftest_trip19_results.json](selftest_trip19_results.json)。
- 运行环境：`D:\Tools\venvs\ts6\Scripts\python.exe -B -X utf8`（Python 3.12.16、NumPy 1.26.4）。

```python
pos, neg, stats = trip19.build(x, anchors, seed)
```

| 参数/返回 | 形状与类型 | 语义 |
| --- | --- | --- |
| `x` | `[N+100, 38]` 原始未标准化目标完整序列，float32/float64 均可，不修改 | 内部按 `TS6/raw6.RawInjection` 转 float64、缩尾统计、切窗；窗起点为 `0..N-1`，不按标签或异常点筛选 |
| `anchors` | `[200, 128]` int64（实现允许任意二维整数数组），不修改 | 锚点窗起点；`<0` 或 `>=N` 记为越界无效 |
| `seed` | 非负整数 | 构造计数器式样本流，不使用全局 RNG |
| `pos` | 与 `anchors` 同形 int64 | 正例窗起点；无效样本为 `-1` |
| `neg` | `[200,128,100,38]` float32 | 已用同一目标统计标准化的负例；有效行是 TS7 有效编辑且保留未选背景，无效行全零 |
| `stats` | 可 `json.dumps` 的 dict | 计数、类型/重抽直方图、无效原因、`valid_mask` 等，见 §3.5 |

`x` 的预处理与 `TS6/raw6.RawInjection` 逐位一致：`a = seq.astype(float64)`；逐通道 1%/99% 分位缩尾得到 `w`；`st=w.std(0)`、`raw_sd=a.std(0)`；`mu=where(st>1e-8, w.mean(0), a.mean(0))`；`sd=where(st>1e-8, st, where(raw_sd>1e-8, raw_sd, 0))`；常量通道 `sd=0` 时标准化结果为零；窗为 `sliding_window_view(a,100,axis=0)` 沿时间轴滑动后的前 `N=T-100` 个完整窗。负例在原始量纲完成编辑后再做同一标准化，最后转 float32。

## 2. 论文 III-B 式(2) 与本地代码

本地论文 [DACAD PDF](../../../科研资料/参考/DACAD_Domain_Adaptation_Contrastive_Learning_for_Anomaly_Detection_in_Multivariate_Time_Series.pdf) III-B.2 的式(2) 为：

$$
\mathcal{L}_{\mathrm{SelfCont}}
= \frac{1}{|B|}\sum_{i=1}^{|B|}
\max\!\left(
\left\|R(a_i^t)-R(p_i^t)\right\|_2^2
-\left\|R(a_i^t)-R(n_i^t)\right\|_2^2
+m,\ 0\right).
$$

论文文字：`a_i^t` 是目标域锚窗，`p_i^t` 是目标域随机近邻窗，`n_i^t` 是锚窗经 anomaly injection 得到的负例，要求锚点到正例比到负例近至少 margin `m`。论文实验超参数写的是 `m=1`，但代码把两个 triplet loss 调用都写死为 `margin=2`；DACAD-R 又把它做成参数，默认 2，并提供 paper-margin1 对照。TS19 采用 `m=2`。

本地代码对照：

- [DACAD-R dataset.py](../../../DACAD-R/src/utils/dataset.py) `SMDDataset_trg.__getitem__`（335–340 行）：`pid_ = abs(id_ - np.random.randint(1, 11))`，正例从完整窗口序列取；`convert_to_windows`（387–400 行）步长 1、窗长 100、窗内任一点异常即正但这里不筛窗。原代码没有排除 `pid_==id_`，也没有处理小序列越界；TS19 按任务要求显式重抽自身和越界，保持 `abs(i-U{1..10})` 的条件分布。
- [DACAD-R loss.py](../../../DACAD-R/src/utils/loss.py) `get_sup_cont_tripletloss`（106–125 行）：先按 `labels==0` 取锚点/正例/负例；正例距离是 `F.pairwise_distance(...,2)` 的 L2 再平方；负例距离是锚点对 batch 内**所有**负例的 L2 距离矩阵再平方；`loss = relu(dist_pos^2 - dist_neg^2 + margin).mean()`，`tau=1`。所以论文式(2)是每个锚点一个配对负例，代码实现是每锚点对全部负例的全对（all-pairs）均值。
- [DACAD-R algorithms.py](../../../DACAD-R/src/main/algorithms.py)（155–160 行）：源与目标注入分支都调用同一函数；目标 `trg_fake_labels` 全零，因此 batch 内目标锚点全部参与；margin 由 `args.margin` 给出，默认 2。
- [DACAD-R dacad.py](../../../DACAD-R/src/main/models/dacad.py)（140–180 行）：编码器末时刻特征 `q_*` 和 projector 输出 `p_q_*` 均做 L2 归一化；三个分支都留在计算图中。TS19 的 `train/lib/ts3_model.py:encode` 对末时刻特征直接做 `F.normalize(p=2,dim=1)`，训练引擎用同一编码器特征同时算锚点、正例、负例并回传三路梯度。

### TS19 的目标项

实际调用 train/engine19.py 的 _triplet_loss。每个有效锚点仅使用其自身的一个注入负例。三路使用同一目标编码器的 L2 归一化特征，均参与梯度计算。损失为 mean(relu(||za−zp||²−||za−zn||²+2))。训练配置的 all-pairs 字样与代码不符，保留原件供校验。负例先在原始量纲注入，再用目标统计标准化。

| 项目 | 论文 III-B 式(2) | 本地 DACAD-R 代码 | TS19 |
| --- | --- | --- | --- |
| 负例数 | 每锚点 1 个 | 每锚点对 batch 全部负例（all-pairs） | 每锚点 1 个 |
| 距离 | L2 范数平方 | L2 范数平方 | L2 归一化特征平方欧氏距离 |
| margin | 实验写 `m=1` | 算法调用硬编码 2；DACAD-R 可配，默认 2 | 2 |
| 正例 | 目标域随机近邻 | `abs(i-U{1..10})`，完整序列 | 同左，另重抽自身/越界 |
| 注入背景 | anomaly injection | 零背景五类 | TS7 有效四类、保留未选背景 |

## 3. `trip19.build` 的采样与注入

### 3.1 正例

对锚点 `i` 抽 `u ~ Uniform{1,...,10}`，候选 `pid = abs(i-u)`；若 `pid==i` 或 `pid` 不在 `[0,N)` 则重抽 `u`。实现等价于在满足条件的 `u` 集合上均匀抽取，因此与拒绝重抽分布完全一致，且不会出现自指或越界正例。完整 `N=T-100` 序列全部可用，不做任何标签/异常段/白名单筛选。`N=1` 无可用正例时 `pos=-1`；`N=0` 时全部无效。

### 3.2 负例：TS7 有效编辑的移植

1. 随机配方由 63-bit TS7 source seed 决定；每次尝试先按 `TS6/inj/inject6.py` 的 `_recipe_for_key` 生成（四种公开类型等概率）：type 1 trend、2 global、3 contextual、4 shapelet；type 0 seasonal 抽中即丢弃并重抽，不计入失败重抽。
2. 每次尝试选 1 或 2 个通道（允许同通道重复，后抽覆盖前抽），同时抽长度、起点、趋势符号和幅度、shapelet 噪声。trend 从起点到窗尾加 `coef*N(1,0.5)`；global 连续 3 点乘 5；contextual 连续 5 点乘 2；shapelet 用 `raw[start,ch]+U[0,0.1)` 替换 `L` 点。
3. 只改选中通道，未选通道背景保持锚点原始值（不是 DACAD 的零背景五类）。数值是否变化按 `equal_nan=True` 的整体数值比较判断。
4. 前 10 次无变化重抽严格复刻 `TS7/inject/edit7.py`：维护 `used` 集合，用 source seed 的 `RandomState(_seed_words(source))` 本地流抽 attempt key，季节丢弃不占重抽次数；第 11 次尝试仍无效时再做 TS7 之外的有限窗延伸。
5. **保证有效三元组**：若 11 次尝试后仍无变化且原始窗全为有限值，TS19 从同一个本地重抽流继续抽取非季节配方，直到发生数值变化。这样任意有限原始窗、在界锚点/正例都得到有效负例；`stats['extended_valid']` 记录超过 TS7 10 次上限的行数，`stats['extended_redraws_total']` 记录延伸重抽次数。含 NaN/Inf 的窗无法保证可改变，仍按无效置零。
6. 自测中随机数据与 TS7 `edit7.make` 的 keep/valid/kinds/重抽直方图逐位一致；全零窗压力测试中 25,600 行有 4 行在 TS7 参考里会耗尽，TS19 延伸后 25,600 个三元组全部有效，其余 25,596 行（TS7 参考有效的行）与 TS7 逐位一致，4 行延伸负例均为真实改动。

### 3.3 流、序号与可复现性

`_stream_keys(seed, anchors)` 对每个 `(seed, anchor, ordinal)` 用计数器式 SplitMix64 产生两个值：63-bit TS7 source seed 和 64-bit 正例选择器。

```python
ordinal = np.arange(h * w, dtype=np.uint64).reshape(h, w)  # 行主序全局序号
```

- 序号是 `[200,128]` 整个锚点矩阵的全局抽样序号 `0..25599`（行主序），不是列号；不同训练步的同一列不会因序号相同而机械重复负例。
- 同一 `(seed, anchor, ordinal)` 的结果（正例偏移、注入类型、通道、长度、起点、强度、重抽路径）可逐位复现；修改矩阵中其他位置的锚点不会改变该条样本；取前几行子矩阵时这些行仍是原全局序号，结果与完整矩阵对应行一致。
- 同 seed 下不同 ordinal、不同 seed 不会复用同一条样本流。整个 build 不读写 `np.random` 全局状态和 Python `random` 状态，`clear_cache()` 只清配方 LRU，不改变结果。

### 3.4 无效、越界与背景置零

满足以下任一条件时该行无效：锚点 `<0` 或 `>=N`；在界锚点没有合法正例（如 `N=1`）；原始窗非有限且延伸后仍无变化。无效行 `pos=-1`、`neg` 整窗精确为 0。有效行只有选中通道被编辑，未选通背景保持锚点数值；无效原因分别计入 `invalid_anchor`、`invalid_positive`、`invalid_edit`，三者之和等于 `invalid`。

`stats` 字段（全部为 JSON 原生类型；`valid_mask` 是 `[h,w]` 布尔列表）：

- `version`, `seed`, `sequence_length`, `windows`, `anchors_shape`, `window_len`, `n_features`, `max_retries=10`
- `total`, `valid`, `invalid`, `invalid_anchor`, `invalid_positive`, `invalid_edit`
- `valid_mask`：`True` 当且仅当 `pos>=0`；`invalid_rows_zeroed=True`
- `positive_abs_offset_counts`：按绝对偏移 0..10 计数（0 恒为 0，合计等于 `valid`）
- `kind_counts_1_to_4`：有效行的 trend/global/contextual/shapelet 计数
- `retry_histogram_0_to_10_valid`：有效行重抽次数直方图，超过 10 的延伸行并入 bin 10
- `selected_channels_1_to_2`：有效行选中 1/2 个通道的计数
- `seasonal_redraws`：所有活动行丢弃的季节候选总数（含延伸重抽阶段）
- `extended_valid`, `extended_redraws_total`, `extended_policy`：有限窗延伸统计与说明

## 4. 效率

全实验约 380 万次注入，按每池 `200*128=25,600` 行约 148.4 个满池。实现针对热路径做了以下优化：

- 配方生成使用线程本地 `RandomState` 的 `seed(words)` 复用 MT19937 状态，而不是每个 key 新建 `RandomState`（本地微基准约 4.1 倍配方加速）；配方抽样的 `uniform(size=3)` 与原三个标量调用消耗同一随机流，已对 518 个 key 与 TS6 逐位验证。
- 65,536 项 LRU 缓存配方；同一锚点矩阵重复 build 时（不同实验组/池共享缓存）直接命中。
- 窗视图不物化全部 `[N,100,38]`，按 2048 行分块拷贝/编辑/标准化后直接写入最终 float32 输出；锚点、正例与 key 计算向量化。
- 固定开销只在无效/延伸行上付出：`np.isfinite` 检查仅在 TS7 耗尽后执行，普通有效行与 TS7 同路径。

本机最近一次自测（`selftest_trip19_results.json`）：25,600 行冷缓存 9.53 s（372 µs/注入），同池重复调用 2.68 s（105 µs/注入）；单独空载复测为冷 7.84 s（306 µs/注入）、热 2.35 s（92 µs/注入），随机器负载波动。按冷缓存外推约 148.4 个满池：单进程全实验注入约 19–24 分钟量级；若同池复用缓存则约 6–7 分钟量级。相比直接逐行调用 TS7 `edit7.make`（本机约 0.65 ms/行，25,600 行约 17 s）冷启动更快，缓存复用后约 6 倍。

## 5. 合成自测

```powershell
& "D:\Tools\venvs\ts6\Scripts\python.exe" -B -X utf8 selftest_trip19.py
```

覆盖项：

- 返回形状/dtype、输入不修改、只读/空批、`stats` 可 JSON 序列化且 `valid_mask` 与 `pos>=0` 一致、非法输入类型/形状/seed 校验；
- 518 个任意 key 的 TS6 配方逐位对照、`_seed_words` 对照，以及 117 行随机窗与 TS7 `edit7.make` 的负例逐位一致、四类计数、重抽直方图、选中通道计数与未选背景保持；float32 原始序列同样逐位一致；
- 正例 `abs(i-U{1..10})` 的自指/越界重抽分布（锚点 0/1/5 的 χ² 检验）、`N=2`/`N=5`/`N=1`/`N=0` 边界、越界锚点和无效行全零；
- `(seed, anchor, ordinal)` 流可复现、同值不同序号不复用、修改无关矩阵位置不影响该条、前导行子矩阵保持全局序号、清理缓存不改变结果、全局 NumPy/Python RNG 状态不变；
- 200×128 全零窗压力：TS7 参考中 4 行耗尽、TS19 延伸后 25,600 行全部有效；耗尽行延伸负例确实改变且非锚点副本；前 25,596 行与 TS7 逐位一致；
- 200×128 生产形状冷/热性能与全量 stats/有限性检查。

最近结果：`status=ok`，1,628 项断言通过，总耗时 96.52 s；其中全零窗测试 79.05 s（含实际 TS7 参考调用），满形状性能测试冷 9.53 s / 热 2.68 s；正例 χ² 为 `7.896(df=9)`、`8.211(df=8)`、`6.245(df=4)`，均低于 α=0.001 临界值。测试只生成合成 NumPy 数组，不读取目标数据或标签，不联网。

## 6. 与训练侧的衔接

- `pos` 是窗起点索引 `int64[200,128]`，不是正例窗口数组；训练侧应使用 `x_std[model_idx[:,None,:,:]]` 之类的索引取窗或直接用 `pos` 做索引。
- `stats['valid_mask']` 已按 `[steps,batch]` 布尔列表提供，且与 `pos>=0` 完全一致；训练侧可据此保存有效掩码并把无效行排除在 triplet loss 之外（无效行负例已全零，不能当普通负例使用）。
- 本模块只负责目标三元组数据（正例起点、标准化负例与统计），不训练模型、不读取源域、不读取任何标签。

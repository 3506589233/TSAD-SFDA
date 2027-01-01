# TS17 复核与实现差异

[报告](report.md) · [计划](plan.json) · [源资格](eligibility.json) · [历史域记录](history.json) · [目标数据清单](targets.json) · [复用指纹](reuse.json) · [封存](seal.json) · [评价门控](gate.json)

## 范围

D:/Datasets/DACAD/SMD 和 SMD_label 共 28 台，3 个候选源和 25 个不同目标全部存在。新域共 18 台不同目标，24 条路线。DS1 和 D0-T 历史报告已涉及 m2、m3 全部机器。跨组目标也出现在组内候选清单中，不能混入组内总榜。

[源训练](source/train.py) 按 TS1 的 S1 单任务抽取，保留 TCN、末步归一化、二分类头、训练段均值和标准差。顺序按 70% 和 85% 向下取整切分，每段独立取 N−100 窗，任一点为异常即正。20 轮自然频次交叉熵，Adam 学习率 0.0001，权重衰减 0.0001，betas 为 0.5、0.99，批大小 128，尾批保留。每轮按 seed×1000+epoch 生成 CPU 排列。验证 AP 优先、再 AUROC、再较早轮。[独立检查](source/local_validation.json) 覆盖切分、标准化、权重兼容和缺类。3-1 训练有 480 个异常窗，但验证无正类，三种子均不能选模。源测试标签不参与选模。1-1 复核原检查点、纯权重及选轮，仍取 4、2、18 轮。2-1 选 4、1、1 轮。[模型与类别清单](analysis/sources.csv) · [新源文件哈希](models.json)

## 与历史入口的差异

1. [准备](prepare.py) 从 TS13 复制 S1 推理与标准化依赖，按 [TS15 实跑配置](../TS15/plan.json) 复制固定恢复和对齐代码。[适应入口](adapt.py) 按源、目标、种子隔离，缓存另核对计划、源权重和目标哈希。仅载入单一冻结权重和单台目标完整 test，目标每通道按 1%/99% 分位截断后估计参数，退化通道仅用目标自身回退。窗口 100×38、步长 1。全部推理 512 一批。适应不读源序列、源统计或目标标签。
2. [选池](selectors/pool17.py) 复用 TS9 LedoitWolf 马氏距离与全局 KNN，TS11 时间约束近邻和扰动响应，TS12 的 2% 分层替换，TS16 的预算及配对规则。扰动含四次全通道连续十步置零和四次非恒定通道高斯噪声（标准差 0.02），两类的概率绝对变化与特征余弦距离分别转秩再平均。全窗百分位越小越优，TP 取时间秩和扰动秩均值，TPr 只把后者换成一减原秩。k 由全窗 TP 最优 60% 与最高 40% 的交集决定。每个 Match 做三次无放回分层映射。TS3 原始流使用完整机器名，TS9 的均匀小数部分使用完整末段整数。对同一目标换源，原随机流不变，特征、分数和候选池随源重新计算。
3. A0 调用 [TS5_v2 原实现](recovery.py)，两种 NH 调用 [TS15 引擎](engine.py) 的全量 U 训练和最终新掩码生成步骤，各 500 步、批大小 128，同参照固定复用。每次对齐从同一 S1 独立复制并重置 Adam，仅更新编码器，固定头和参照，MMD 200 步，学习率 0.00001，两侧批大小 128。B10 没有 UU，不虚构对应配对。
4. [旧域](../TS16/report.md) 每组合 21 份中复用 20 份，另用 TS15 实际 B10 参照补 G60。[旧域检查](replay.py) 以历史信号、邻域缓存复原 1-2 的 42 种子 14 个池和 12 条流。全部目标种子验证采样，旧域 21 组核对恢复抽样及对齐双侧流。[云端首例](result/machine-1-1/machine-1-2/seed42/probe.json) Frozen 与 B10_D60 逐窗平均绝对差分别为 9.90×10⁻⁸、3.94×10⁻⁷，低于锁定的 0.0005。跨设备不要求逐位相同。
5. [运行调度](job.py) 在 RTX-4070 上双路并行，断点按组合和方法保留，失败自动重试。首批发现选池耗时长，运行中加入可选的 [提前准备索引](prefetch.py)，调用同一个已锁定的 get_pool，按目录原子交接，不改变选择规则。无目标指标参与调度。预取程序不在首版计划内。云端 Python 3.10、PyTorch 2.7.1+cu126、NumPy 1.26.4、SciPy 1.13.1、scikit-learn 1.7.0。

## 封存和统计

计划 SHA-256 为 `6f3279c781b97f93cf43ffb78531d8037d3cb1c2abf1fb266838dc86792b8826`，封存清单为 `45d8d3ffe54e3686fad98299abc42beede1b9dc4c22ab830b02687bdd9bf296a`。回传文件 SHA-256 为 `c24941316b3b2ed0c487268e599eacd72895cb9126a7dcbe19d835862a969038`。[验证](verify.py) 核对实际输入与代码、逐文件哈希、源选轮、池预算、L/Q 排名和每次分层替换。逐窗分数和索引在本机 experiments/TS17/result/源/目标/seed编号/ 下的 scores.npz 和 index.npz。旧域另读 TS16 的原始分数。大文件不推送，逐项路径和哈希见[覆盖表](analysis/coverage.csv)与[模型表](analysis/sources.csv)，均相对 experiments/TS17。

[评价](evaluate.py) 在全部封存核对后才接入目标标签。有效 63 个组合，共 903 份新结果加 420 份复用。另 30 个组合的 630 行显式缺失。[统计规则](post/README.md) 和 [补充复核](check.py) 覆盖有效集、排名、配对、种子与逐台剔除。双实现四指标最大差 2.22×10⁻¹⁶，旧域复用结果连同阈值再次比对。CSV 空字段表示 NA，未观测到完整三组的总体均值。组等权只在有值的组间均分。强反转表仅列机等权范围。DACAD-R 只引用 [TS15 已有记录](../TS15/analysis/dacadr.csv)。

## 命令

在具有历史私有输入的本地工作区 experiments/TS17 执行。准备与统计使用 Python 3.12、NumPy、pandas、SciPy、scikit-learn、PyTorch。公开仓库只含代码与统计，重建需本地 TS1、TS5_v2、TS7、TS9、TS11、TS13、TS15、TS16 及历史报告。重跑使用干净输出目录。预配置 SSH 别名 funhpc，在第二终端执行 feed，预取可在 models.json 生成后另行运行。

```sh
python source/prepare_local.py
python source/verify_local.py
python prepare.py
python precheck.py
python replay.py
python lock.py
python remote17.py init send start
python remote17.py feed
python remote17.py monitor get
python verify.py
python evaluate.py
python check.py
python report17.py
```

使用原本地封存复核从 verify.py 开始。仅检查现有统计表可从 check.py 开始，需要 TS16 的逐次表。

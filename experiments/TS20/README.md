# TS20 复现与核验

[实测报告](report.md) · [锁定计划](plan.json) · [来源与选轮](source_selection.csv) · [封存和交叉核验](audit_summary.json)

基于 TSAD-SFDA 提交 `0a81931ddf5446e8c25d19d581cdbb77f3e2e277`。正式运行前生成的计划 SHA-256 为 `f3f9e4e7ebaff2075dafaac8c7e25a4bbd6a30eb24a0b47471c33538e9ba05b3`。先锁定实体、源边界、文件哈希、任务和随机流，再训练新 S1。新权重以训练记录中的计划哈希、权重哈希和逐轮日志绑定，未事后回写计划。

## 数据与边界

本地 DACAD 代码版本 `8a2afa6fe0810c7b52a31f759e393312f28e0069`。[DACAD 加载器](https://github.com/zamanzadeh/DACAD/blob/8ab87f597350151cb4e5ce46c47e1f09441e744a/utils/dataset.py) 和 [MSL 入口](https://github.com/zamanzadeh/DACAD/blob/8ab87f597350151cb4e5ce46c47e1f09441e744a/main/main_MSL.py) 为任务定义依据。各实体按文件行序独立切窗，起点从 0 到 N−101，窗长 100、步长 1，共 N−100 窗。最后一个原始点不进入窗口。无跨实体或跨训练验证边界的窗口，无 PA。[封存后各目标点、窗与事件计数](counts.csv)

- **SMD** 使用完整 test，38 个指标，逐值核对 TS19 输入与本地原始序列。主七机与 2×3 个换源任务共用十份目标序列，每份 23,589 至 23,607 窗。沿用 TS19 所存 1-1 和 2-1 三种子纯权重。
- **Boiler** 使用 [SASA Boiler](https://github.com/DMIRLAB-Group/SASA-pytorch/tree/53b80ea8efd3483e113f2083363d11c11888f698/datasets/Boiler) 的各实体 train 和 DACAD 对应的完整 test，核实后者与 SASA test 文件哈希相同。编号 1、2、3 对应物理编号 3、8、10。每行一个观测点，剔除编号、TIME 及末列故障标记 Abnormal Blow Down，按 2:-1 的顺序取同名 20 列。末列 1 为正。时间按日内分钟差模 1440 核对，三份 test 分别有 110、240、352 个间隔不等于 15 分钟。沿用加载器行序，不补点、不重排、不拼接文件，因此比较的是行窗，实际覆盖时长可能不同。各实体 train 特征是自身 test 的前缀。不同方向之间存在角色重叠，单一方向的源和目标实体始终不同。
- **MSL** 使用本地 DACAD 数据镜像的 [Telemanom](https://github.com/khundman/telemanom) 序列。按 DACAD 的 F-5 单源设置，无候选轮询。只用公开元数据中的航天器与 ID 枚举另外 26 个目标，每个 test 有 996 至 6,000 窗。55 维按原顺序保留遥测与命令上下文。各实体的遥测物理含义、时间原点不能视为相同。标签按 chan_id 关联，依照[官方检测代码](https://github.com/khundman/telemanom/blob/master/telemanom/detector.py#L104) 包含区间两端。监督源使用带标注的 F-5 test，在源端单独导出。其官方无标签 train 未用于监督。
- Boiler 切点为满足两侧双类且不切开事件的最近 80% 位置，等距取早。F-5 唯一事件跨越预定切点，训练和验证无共同时间点，但共享一次事件。源 1 的一个阳性验证窗和源 3 的高度偏斜训练分布都可能放大选轮波动。未用目标标签补救。

|监督源|训练段、验证段的边界（左闭右开）|训练正常/异常窗|验证正常/异常窗|所选轮次 42 / 1234 / 2026|
|---|---|---:|---:|---:|
|Boiler 1|0 / 52210 / 72096|43076 / 9034|19785 / 1|7 / 4 / 1|
|Boiler 2|0 / 56570 / 70712|54644 / 1826|13942 / 100|2 / 1 / 19|
|Boiler 3|0 / 8179 / 17926|142 / 7937|9574 / 73|5 / 7 / 14|
|MSL F-5|0 / 3625 / 3922|3451 / 74|121 / 76|2 / 1 / 3|

## 代码差异与执行协议

1. [源端](data/train.py) 沿用 TS17 普通二分类 S1，扩展输入维数与切分。仅用源训练段的均值、总体标准差标准化。20 轮无权重 CE，Adam 学习率 1e-4，betas 0.5/0.99，权重衰减 1e-4，批量 128。每轮 CPU 打乱种子 seed×1000+epoch。按源验证 AP、AUROC 由高到低、轮次由早到晚选取。12 次训练各自产生一份跨目标复用的纯权重。
2. [输入准备](prepare20.py) 在适应进程之外剥离标签。[目标预处理](engine/proto20.py) 仅从当前完整 test 按通道以 1%/99% 缩尾值估计统计量，应用到原值。退化通道回退到自身原序列统计，常量置零。每组重新加载同一源权重，冻结分类头和源模型，独立目标编码器处于 eval 模式。Adam 学习率 1e-5，betas 0.9/0.999，无权重衰减，固定 200 步、批量 128，仅保留末轮评价。
3. [NH 恢复](engine/nh20.py) 沿用 TS17/19 全量 chanFill_NH Fill P10，500 步，10 段遮 3 段，预填充记忆库。按通道数参数化，修正库中写死的设备。每单元只生成一套全量恢复窗和冻结特征，在同单元各组间缓存复用。历史未保存足以重现共享分支的全量 NH 窗，因此重新执行全部适应，不拼接旧终点。
4. [对齐](engine/engine20.py) 复用 TS18 的共享路径，J 用同一目标编码器对参照与目标双侧回传，F 的参照特征由冻结源模型生成并分离。MMD² 含对角，核宽度 0.25、0.5、1、2。原窗对照也独立抽取两侧批次。各有效损失均值系数为 1，无额外正常 CE、注入或三元组。
5. [筛选](engine/selector20.py) 在冻结特征上以全局十近邻平均欧氏距离升序取 60%，排除起点相距小于 100 的邻居，并列用种子随机键再按起点排序。仅改变目标侧采样。TS19 的稳定度取四次扰动后余弦相似度减一的均值，仅对窗内变化通道加标准差 0.02 的高斯噪声。高分与稳定度并列取早，40% 和 10% 分两次向下取整。S 为单侧概率下降量的平方均值，A 为类 1 的 CE。H 独立于 G60。匹配随机按冻结分数升序分 50 层，每层保留 H 数量，先在 H 外无放回抽取，不足才在 H 内补齐。各保护组共用独立均匀采样流。
6. [评价](post/eval20.py) 按数据集先验证全组、权重、输入、流、配置与分数文件，生成封存清单，重新核验后解锁真值。窗内任一点异常即正。按 PR 阈值升序取首个最大异常 F1，记录阈值，Macro-F1 严格用大于该阈值的预测。AP 用 average_precision_score，AUROC 用 roc_auc_score。单类记 NA。表中平局容差 1e-12。报告的阈值仅用于事后评价。
7. 预检时修正评价端对源原始序列和未训练权重的要求，改核验适应目录的目标输入、模型及新源选轮记录。统计复核中发现原路径与筛选的交互名称不符，改名为 path_x_pool，补齐 path_x_protect、pool_x_S、pool_x_A 和无保护的 NH 对原窗差。复用同一封存全量重算，不改变实验配置与训练。

## 复现顺序

从本目录执行。原始资料位于 `D:/Datasets/DACAD`，需要 SMD、SMD_label、Boiler、_raw/SASA_Boiler、MSL_SMAP 及相邻 TS19/train 的历史清单、目标、权重、old 流和 TS19/analysis/dacadr.csv。公共仓库不含这些大文件。使用 Python 3.11+ 做本地核验，依赖 NumPy、pandas、SciPy、scikit-learn 和 PyTorch。新建复现实验副本执行准备命令，避免重写已封存计划。

~~~bash
python data/prepare.py
python data/validate_local.py
python prepare20.py
python audit20.py --cpu
python engine/job.py --selftest
python post/test_synthetic20.py
~~~

云端用 RTX 4090，Python 3.10、PyTorch 2.7.1+cu126。源端工作区仅放计划、data 下的代码、sources.json 及 blind_src。适应工作区仅放计划、engine、inputs、weights/SMD 和新源训练后复制的纯 .pt 文件，源数据、源统计与标签均不进入该目录。

~~~bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# 在源端工作区
python -u data/train.py --lanes 3 --device cuda
# 在独立适应工作区
python -u engine/job.py --lanes 3 --device cuda
python engine/job.py --verify-only
~~~

原命令可校验断点并跳过完成单元。单个单元可用 `--unit SMD/machine-1-1/machine-1-2/seed42`。同单元有共享缓存，修复时保留完整匹配的缓存和已验组。单元完成后释放大缓存。源端的 weights 与适应端的 result 全量回传，核对传输哈希和解压文件后，本地执行下列步骤。

~~~bash
python check_source.py
python audit20.py
python post/eval20.py --seal-only
python post/eval20.py
python verify20.py --steps
python recheck20.py
~~~

## 证据与本地产物

- [源权重与选轮](source_selection.csv) 共 18 份。源端验证覆盖双类、边界、合成 20 轮及断点。适应自测覆盖三种通道、分支梯度、旧流、断点和损坏检测。评价合成回归通过封存门控、单类 NA、指标、交互、按实体对齐及分层聚合。
- [独立 CPU 抽样](cpu_replay.json) 在 2-2 上两源各三个种子各 32 窗，最大批均概率误差 1.83×10⁻⁵。云端 39 份 SMD 全窗重放的最大单元 MAE 为 1.30×10⁻⁷，最大单窗差 0.0005894，按预先的单元 MAE ≤ 0.0005 验收。旧流、G60 和模型核验后复用原始 Frozen，存档差为零。[135 个单元核验](checks.csv)
- [逐步核验](verify20.py) 检查 386,400 步的路径、损失、总梯度、批量、学习率和分类头状态。总梯度为零的步骤数为 0。[独立复核](recheck20.py) 重读三域标签，使用独立窗口化、分组计数和秩公式对 270 份 Frozen 与候选结果复算，阈值全部相同，四指标最大绝对误差 2.22×10⁻¹⁶。重算 663 行任务均值和 2,480 个有效配对统计，另外 156 行无对应组合，保留 NA。[汇总证据](audit_summary.json)
- [本地索引](local_index.csv) 按目录给出文件数、大小和清单摘要。多文件目录的摘要为按相对路径排序后逐行拼接“路径 空格 SHA256 换行符 LF”的 UTF-8 内容的 SHA-256。完整 `artifacts.csv` 位于本地本实验目录，逐项记录相对路径、大小与 SHA-256。原始输入、逐窗分数、权重、索引、轨迹与封存文件仅保留在本地。单元目录为 `result/<dataset>/<source>/<target>/seed<seed>/`，含 scores.npz、flows.npz、index.npz、trajectory.jsonl、meta.json、done.json。验证时以 seal 文件哈希为准。
- [逐次](runs.csv) → [合并匹配重复](cells.csv) → [逐任务](machines.csv) → [分范围汇总](summary.csv)。范围定义见 [scopes.csv](scopes.csv)，集合与排序细节见 [index_diagnostics.csv](index_diagnostics.csv) 和 [score_diagnostics.csv](score_diagnostics.csv)。

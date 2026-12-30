# TS13 历史审计：TS9 的 UU/D60、正常引导与 TemSR 对照

## 结论摘要

- **TS9 的 UU 和 D60 都没有使用正常引导。** 两组的训练配置完全相同：`M=fixed`，`N=False`，`I=False`，`P=none`；差别只在目标采样池（UU 全窗、D60 为 D 规则选出的 60% 池）。见 `experiments/TS9/train/fit9.py:825-870`、`experiments/TS9/train/fit9.py:1140-1151`、`experiments/TS9/screen9.py:18`、`experiments/TS9/selection/select9.py:704-709`。
- **A0 不是 TS6 `recovery6` 训练出来的，也不是带正常引导的恢复器。** TS9 的 A0 缓存来自 TS5-v2 的 `core/recovery.py`：500 步、Adam 1e-3、批 128、`LCA(entropy)+ARDM`，没有 `anchor='normal'` 或 `local='ce'/'cut'`。`TS6/rec/recovery6.py` 在 TS9 中只通过 `load_recovered()` 调用 `load_windows()` 重建缓存，不参与梯度更新。见 `experiments/TS9/train/fit9.py:271-275`、`340-350`、`experiments/TS5_v2/core/recovery.py:411-416`、`experiments/TS5_v2/blind/machine-1-2/seed42/recovery/summary.json`。
- **正常引导确实存在于别的版本。** TS3-D 的持续正常 CE、TS4-F 的原窗正常 CE、TS6 `recovery6` 的 normal anchor / local CE / cutoff CE、TS7 `fit7` 的 N 分支都可以实际产生梯度；但它们都没有被 TS9 的 UU/D60 调用。仓库中不存在 TS8 目录、文件或受检训练入口引用。
- **500 步是历史超参，不是论文或官方实现的要求。** 当前代码树里最早可追到 TS3 协议固定 `steps=500`（`experiments/TS3/prepare_local.py:61`），之后被 TS5-v2、TS6、TS7 的恢复/对齐协议继承；未找到消融、推导或论文依据。恢复的 500 步与 TS9 对齐的 200 步是两回事。
- **官方四视图存在跨窗错误。** 官方按 `[full(B), segmented(B), first(B), last(B)]` 拼接后在 `Temporal_EntropyLoss_v1` 中用 `rearrange(..., '(b n) -> b n', b=bs)` 重排；当 `B>1` 时会把不同窗口分到同一组。`TemSR-R/adapt/core.py` 忠实保留了该行为（并在文件头声明），TS5-v2/TS6 则改用 `[B,4,2]` 的窗口优先堆叠，未跨窗。自测 `B=3` 时官方/逐窗损失的差为 `0.0114145`，梯度最大绝对差为 `0.00525131`；`B=1` 时差为 0。
- **还需区分实现错误与公式差异。** 包括首批空库（`zeros/ones` 初始化、先算 ARDM 后写库）、ARDM 把正样本放进 softmax 分母并乘熵、`CORAL` 在 `B=1` 尾批除以 `ns-1=0` 产生 NaN、`last_model` 缺独立深拷贝等。详见下文。
- **历史回放与修正保持分离。** 本次没有修改任何历史源码或权重；`TemSR-R/adapt/core.py` 继续作为官方忠实回放，TS5-v2/TS6 的修正作为独立协议，`checks.py` 中新增的逐窗参考与安全 `CORAL` 只用于检查，不回写历史代码。

## 1. 审计范围

本附录按本地完整实验树定位历史实现。历史输入、分数、配对采样及实批复核分别见 [prepare.py](../prepare.py)、[guides.py](../guides.py) 和 [probe.json](../probe.json)。附录中的合成测试和实批梯度测试不使用标签。论文见 [TemSR](https://arxiv.org/pdf/2409.19635)，源码见 [固定提交](https://github.com/Frank-Wang-oss/TemSR/tree/21e14339b14868faf270fcc10046d9fc138bf2e4)。

## 2. 实际运行的版本与调用链

```text
TS9 fit9 (每组 200 步，M=fixed，N/I/P 全关)
  ├─ 模型/数据/冻结 S1: TS6/bundle + run5.py（与 TS5-v2 engine/run5.py 同哈希）
  ├─ 训练函数: TS7/learn/fit7.py 的 fit()，cfg = {M: fixed, N: False, I: False, P: none}
  ├─ 目标采样池: UU=全窗；D60=D 规则选出的 60% 全窗
  └─ A0 参照特征: TS5-v2 blind 的 recovery.py（500 步，LCA(entropy)+ARDM）
       └─ TS6/rec/recovery6.py: 只调用 load_windows() 重建已缓存的 A0 窗
```

### 2.1 TS9 的实际入口

| 事实 | 源码/配置位置 | 说明 |
|---|---|---|
| TS9 导入 `run5`、`rec.recovery6`、`learn.fit7` | `experiments/TS9/train/fit9.py:271-275` | `backend.fit()` 最终调用 `fit7.fit`（`fit9.py:349-350`） |
| A0 由 `recovery6.load_windows` 读取 | `experiments/TS9/train/fit9.py:340-341`、`448-642` | 检查已存恢复器、参照特征、概率、MAE；没有调用 `recovery6.recover()` |
| 训练只用固定参照 MMD | `experiments/TS9/train/fit9.py:859-870` | `cfg = {"id": group, "M": "fixed", "N": False, "I": False, "P": "none"}` |
| 200 步、批 128、Adam 1e-5 | `experiments/TS9/train/fit9.py:24-28`、`859-870`、`1050-1071` | 协议字段 `objective` 为 TS7 fixed-reference MMD；`parameter_updates` 期望 200 |
| UU 全池 | `experiments/TS9/screen9.py:18`、`experiments/TS9/train/fit9.py:1140-1141` | `pools['UU'] = np.arange(n)`；训练时也用全窗起点 |
| D60 是 D 规则池 | `experiments/TS9/selection/select9.py:591`、`704-709` | D 使用全局 Mahalanobis 距离排序；60% 池；不是正常标签池 |
| 组审计配置字段 | `experiments/TS9/results/main/machine-1-2/seed42/audit.json` 的 `protocol`、`groups.UU.checks`、`groups.D60.checks` | 两组的 `N_false=True`、`M_fixed=True`、`parameter_updates=200`；此处只读配置字段，未读分数值 |

**哈希闭环。** `checks.py` 按 `experiments/TS9/inputs.json` 逐项核对并确认 7 个条目与本地文件一致，包括 `TS6/bundle/ts3_model.py`、`ts3_protocol.py`、`protocol.json`、`TS6/run5.py`、`TS6/rec/recovery6.py`、`TS7/learn/fit7.py`，以及 A0 的 `TS5_v2/blind/machine-1-2/seed42/recovery/recoverer_final.pt`。`experiments/TS5_v2/engine/run5.py` 与 `experiments/TS6/run5.py` 的 SHA-256 都是 `27ce9866fd3bae47d3ea07a1366b6c5b1be7798a3172d6d6661d9e81e218c4f3`。

### 2.2 A0 的真实生成函数

- `experiments/TS5_v2/engine/run5.py:389-402` 从 `protocol.json` 读取恢复步数；`experiments/TS6/bundle/protocol.json:68-127` 固定 `steps=500`、`batch_size=128`、Adam 1e-3、`n_blocks=10`、`mask_blocks=3`。
- `experiments/TS5_v2/engine/run5.py:731-746` 动态加载 `recovery.py`；`766-788` 调用 `rec_mod.recover(..., steps=settings['recovery_steps'], batch=settings['recovery_batch_size'])`。
- `experiments/TS5_v2/core/recovery.py:411-416` 的接口只有 `steps=500, batch=128`，没有 `anchor`/`local` 参数；损失固定为 `LCA(entropy)+ARDM`（`537` 行，`loss_weights={lca:1, ardm:1}`，见 `716-740`）。
- 生产 A0 summary（`experiments/TS5_v2/blind/machine-1-2/seed42/recovery/summary.json`，检查器读取的是配置字段）：`schema=ts5-v2-recovery-evidence-v1`、`steps=500`、`batch_size=128`、`loss_weights={'lca':1.0,'ardm':1.0}`，`settings` 中没有 `anchor`/`local` 开关，且冻结 S1 的前后 `state_dict_digest` 相等。
- `experiments/TS5_v2/implementation.md:13-17` 明确写了 TS5-v2 的 500 步、`10x10` 掩码、四视图、全池库、ARDM 的式 (6) 口径，以及“没有正常类 CE/重建项”。`experiments/TS6/implementation.md:14-19` 说明 TS6 的 A0 复用 TS5-v2，TS6 只新增 EC/EH/NL/NC/AS 等恢复方案；`experiments/TS7/implementation.md:11-15` 说明 TS7 的 A0 固定 MMD 直接复用 TS5-v2 UU 检查点，并用 TS6 A0_00 复核。
- 因而旧记录中的“TS9→TS7→TS6 A0→TS5-v2”应精确读成：**TS9 的 fit9 → TS7 的 fit7（仅 M=fixed）→ TS6 的 bundle/run5 和 S1/数据协议 → TS5-v2 的 A0 恢复器**。TS6 `recovery6` 在 TS9 里只做加载；TS6 的 A0_00 是 `entropy+lca`（`experiments/TS6/groups6.py:12`），不是 normal guidance。

## 3. 正常引导各版本逐一核实

| 版本/入口 | 实际作用位置 | 起始步 | 实际梯度路径 | 是否进入 TS9 UU/D60 |
|---|---|---|---|---|
| TS3-D 持续正常 CE | `experiments/TS3/ts3_train.py:453-497`；正常项在 `480-487`，总损失 `495`，反传/步进 `496-497` | 第 1 步（`while step < steps` 中 `s=step+1`） | 重建 `SmoothL1` + `-log pN` 经冻结 S1 回传到恢复器 | 否 |
| TS4-F 原窗正常 CE | `experiments/TS4/train4.py:171-201`；正常 CE 在 `179-182`；`196-201` 反传并步进 | 第 1 步 | 目标编码器对原窗的 `-log pN` 均值；不构造恢复器 | 否 |
| TS5-v2 原始恢复器 | `experiments/TS5_v2/core/recovery.py:281-326`、`411-560` | — | 仅 `LCA(entropy)+ARDM`，无 normal CE/cut | **A0 来自它；无正常引导** |
| TS6 `recovery6` 可选 normal anchor | `experiments/TS6/rec/recovery6.py:288-298`、`596-601` | `s=0`（`for s in range(S)`） | 用最高 `pN` 锚点替换低熵锚点；排序和锚点特征均截断梯度，改变 ARDM 对恢复分支的梯度 | 否；TS9 只调用其 `load_windows` |
| TS6 `recovery6` 可选 local CE/cut | `experiments/TS6/rec/recovery6.py:314-358`、`584`、`792-801` | 第 1 个恢复步 | `normal_ce_loss` 或 `normal_cut_loss` 进入四视图主项，再进入恢复器梯度 | 否；默认 `lca/entropy`，TS9 不训练它 |
| TS7 `fit7` N 分支 | `experiments/TS7/learn/fit7.py:166-188`（开关）、`347-371`（每步计算 N）、`419-465`（梯度/更新） | 第 1 步（`for step in range(1, STEPS+1)`） | 对参照窗特征做 class 0 的 CE；分类头冻结，梯度到目标编码器 | **否：TS9 传 `N=False`** |
| TS7 `fit7` I/P 分支 | `experiments/TS7/learn/fit7.py:373-402` | 对应分支有有效样本的步 | I 为注入窗异常 CE；P 为 margin 对比项 | **否：TS9 传 `I=False, P='none'`** |
| TS6/TS7 其它组配置 | `experiments/TS6/groups6.py:12-18`、`23-30`；TS7 的组生成在 `experiments/TS7/plan7.py:25-34,47-74` | 视组别 | `N=True` 等只在相应组配置中启用 | TS9 不调用这些组；TS7 的 A0 没有启用 |
| TS10/11/12 的 `fit9` 副本 | 各自 `train/fit9.py` 的 cfg 行（TS10/11/12 均为同一行：`M=fixed,N=False,I=False,P=none`） | — | 仍只优化固定参照 MMD | 否；后续入口延续 TS9 的无引导配置 |
| TS13 当前目录 | `experiments/TS13/base9.py:1-55` | — | 只有打包/输入准备逻辑；没有训练入口 | 未实现，不能声称有正常引导 |
| TS8 | 全仓库无可匹配目录/文件，受检训练入口无 `TS8` 标记 | — | — | **不存在可核实的 TS8 源码** |

补充：TS6 的 A0_00 由 `groups6.py:12` 的 `(entropy, lca)` 组合得到；TS6 的 EC/EH/NL/NC/AS 是别的恢复方案，其中 NL/NC/AS 才含 normal anchor，EC/EH 含 normal local 主项。TS6 `implementation.md:14`、TS7 `implementation.md:11` 明确 A0 复用 TS5-v2。正常引导不是 TS9 的隐藏默认值。

### 补充核验

TS3-E 在 TS3-D 同一位置换为 ReLU(N−τ)。[实批检查](../guides.py) 使用 1-2 的种子 42 首批中 16 个起点、TS3 恢复器和当时阈值，按历史公式分别反向传播。TS3-D、E 正常项对恢复器的梯度范数为 0.10096、0.10095，TS4-F 原窗正常项对编码器为 0.63906。这里只复核分支，未重演当年的初始化轨迹。

TS6 除了恢复项，`train/fit6.py:362,459–462` 从第 1 步可对恢复窗加独立正常 CE，更新目标编码器。shared_N 有 7/21 组实际执行，首步梯度范数 0.00228–0.15483，其余空池跳过。F/T 是离散筛选，没有反向梯度。TS7-N 和 MN 的 21 组均记录 200 步 N，首步范数 0.28568–6.25864。M、TS9 UU、D60 均为 0。见 [guides.json](../guides.json)。TS7 另存 EC、NL、NC、AS 四个全池固定 MMD 参照，分别对应低熵锚加正常 CE、正常锚加熵、正常锚加正常 CE、正常锚加截断正常 CE。

## 4. 500 步的来源与 200 步的区别

- 当前代码树中最早的 500 步配置是 `experiments/TS3/prepare_local.py:61`：`batch_size=128, steps=500, replacement=True, checkpoint_every=50`；TS3 协议在 `experiments/TS6/bundle/protocol.json:102` 也写 `recovery.steps=500`，对齐部分是 `136` 行 `alignment.steps=200`。
- TS5-v2 在 `experiments/TS5_v2/implementation.md:13` 明确“固定 500 步”；TS5 的 `core/recovery.py:411-416` 将 500 作为默认；TS6 `implementation.md:16`、TS7 `implementation.md:13` 继续写“每池 500 步”。
- 官方 TemSR 的 HAR 配置是 `num_epochs=40`、`batch_size=32`、`learning_rate=0.0005`、`num_splits=8`、`num_masked=1`、`anchor_percent=0.3`，不是“500 个单窗步”（`TemSR/configs/hparams.py:7-24`）；论文只给出式 (1)–(7) 和算法 1，没有 500 步的来源。
- **判定：500 步是历史超参，缺少本地依据、消融或与 200 步对齐步数的必要性证明。** 现有记录不能把“500 步恢复”当作论文复现条件；TS9 的 200 步是固定参照 MMD 对齐，不应当作恢复步数。

## 5. 官方 TemSR、论文与各实现的对照

### 5.1 官方调用链与论文

本地官方仓库 `TemSR` 的 HEAD 为 `21e14339b14868faf270fcc10046d9fc138bf2e4`；`algorithms/algorithms.py`、`models/loss.py`、`models/models.py`、`configs/hparams.py` 在该提交上没有本地改动。

- `TemSR/algorithms/algorithms.py:119-261` 是 `TemSR.update()`：复制并冻结源特征提取器、冻结分类头（`126-133`）；初始化 `zeros` 样本库和 `ones` 熵库（`140-142`）；掩码、恢复、调用 `Bank_info_max_anchor_min`（`161-172`）；随后写回库（`173-175`）；再生成锚点系数、原始特征、CORAL 熵和四视图（`177-218`）；按 epoch 周期选 `src_like` / `disc` 损失（`224-241`）；反传、两个 optimizer step（`239-241`）；每 epoch 更新 scheduler（`249`）。
- `TemSR/models/loss.py:77-93` 的 `Temporal_EntropyLoss_v1`：先 `EntropyLoss_single`，再 `rearrange(entropy_single, '(b n) -> b n', b=bs)`，对 4x4 对熵差取均值，返回 `entropy_src_like + 0.1*loss_entropy_diff`。`EntropyLoss_single` 在 `53-57` 使用 `-p*log(p+1e-5)`。
- `TemSR/models/loss.py:136-198` 的 `Bank_info_max_anchor_min`：按 `num_samples=recovered_data.size(0)` 决定 `k=int(B*percent)`，从完整 `entropy_bank` 做 `topk`（`143-151`）；正相似度、原窗负相似度、批内恢复负相似度拼成 logits（`165-184`）；对 `log_softmax` 第一列再乘熵权重（`186-194`）。
- 论文 PDF `科研研究资料/参考/TemSR.pdf` 第 5–7 页给出式 (1)–(7) 和 Algorithm 1：式 (1) 对四类上下文求熵和；式 (2) 是带符号的熵差；式 (3) 是恢复样本+熵的锚点库；式 (4)–(5) 按低熵选 k 个并平均；式 (6) 的 ARDM 分母只有原窗和其他恢复窗，不含锚点正项；式 (7) 将对齐、目标熵、LCA、ARDM 合并；算法 1 的步骤是 mask/recover → 更新库 → ARDM → LCA → 对齐/目标熵 → 周期选择损失 → backward/step。

### 5.2 差异表（必要适配 / 实现错误 / 待验证选择）

| 方面 | 论文 / 官方 | 本地历史回放（`TemSR-R/adapt/core.py`） | TS5-v2/TS6 实际实现 | 分类与影响 |
|---|---|---|---|---|
| 100 点分成 8 段 | 官方 `masking2` 用 einops 要求整除；100/8 不整除 | `segment_lengths(100,8)=[13,13,13,13,12,12,12,12]`；掩码与首尾视图保持 100 长度（`core.py:90-191`） | TS5/6 改用 10 个 10 点块、遮 3 块（`N_BLOCKS=10, MASK_BLOCKS=3`，`recovery.py:41-46`） | 非整除网格是**必要适配**；10x10 是另一套待验证设计 |
| 四视图 | 论文：full + early/late + recovered context；官方：full、segmented（按最高排序遮一段）、first、last | 按官方“view-major 拼接 → 连续 4 行一组”忠实回放（`core.py:233-242,837-851`） | 固定 `[B,4,2]` 窗口优先堆叠：full100、prefix75、suffix75、masked30；`lca_loss` 显式 `reshape(b*4,2)`（`TS5_v2/core/recovery.py:281-299,511-515`；TS6 同） | 官方跨窗是**实现错误**；TS5/6 修复了分组；视图定义/比例是待验证选择 |
| LCA 归约 | 式 (1) 是四视图/样本熵和；式 (2) 是带符号差；官方代码取均值并 `abs` 差，含对角线共 16 项 | 保留官方 `abs`、16 项、0.1 系数，但用跨窗分组 | TS5/6 用每窗 `H.mean + 0.1*abs`，16 项含对角，再批均（`recovery.py:281-299`） | 式 (1)/(2) 与实现有**尺度/符号约定差异**；TS5 用均值而非和的常数尺度，属于待验证选择 |
| 库初始化/更新 | 算法 1：先更新库再选锚点；论文文字称 FIFO | 官方忠实：`entropy_bank=ones`、`sample_bank=zeros`；ARDM 读取**更新前**库（`core.py:629-632,789-801,819-822`）；首批 k 个中会选到未填充零窗（`core.py:946-959`） | TS5/6：先用全池固定掩码无梯度前向填充库，再每步用 batch 末次出现位置覆盖，之后选锚点（`TS5_v2/core/recovery.py:466-481,517-536`；`recovery6.py:532-550,586-612`） | 初始化与先读顺序有空槽风险，偏离算法 1；TS5 修复了顺序，但全池覆盖不是 FIFO，属于待验证选择 |
| 锚点数量/范围 | 式 (4) k 由 anchor ratio 决定；官方 `anchor_percent=0.3`，`k=int(B*percent)` 但 topk 全库 | 与官方一致（`core.py:256-265`） | k=`max(1,floor(P/10))`，topk 全池；同分按起点（`recovery.py:262-272`；`recovery6.py:275-298`） | 官方 k 依赖 batch 大小，属**实现不一致**；TS5 的 10% 全池比例是待验证选择 |
| ARDM 式 (6) | 分母不含锚点；plain sample mean | 官方：正项也在 softmax 中，且乘 `recovered_entropy` 权重（`core.py:275-292`） | TS5/6：`logsumexp(负项)-正项`，锚点/原窗 detach，排除锚点（`recovery.py:302-326`；`recovery6.py:361-385`） | 官方偏离论文式 (6)，属于需实测的实现选择；TS5 与式 (6) 一致；自测 loss 差 `0.1174335`、梯度最大差 `0.692328` |
| 优化流程/目标 | 式 (7) 联合 LCA/ARDM/对齐/目标熵；算法 1 周期切换 | 官方按 epoch 在 `src_like`/`disc` 间切换，但每批仍同时 step 网络和恢复器；`trg_ent_loss` 一直加入（`core.py:744-883`） | TS5-v2：先 500 步恢复，再 200 步固定参照 MMD；无联合 target entropy；对齐/恢复分阶段；TS9 只跑第二阶段（`TS5_v2/implementation.md:17-21`；`fit9.py:865`） | 这是**协议适配/待验证选择**，不是论文 Algorithm 1 的逐字实现；会改变梯度和容量分配 |
| 恢复器/掩码 | 官方 `Signal_Recover` LSTM（`models.py:73-92`）；HAR 8 段、`num_masked=1`（`configs/hparams.py:17-24`） | `Signal_Recover` LSTM；8 段规则做非整除适配 | TS5/6 用三层 Conv1d 39→64→64→38（`recovery.py:59-88`）；10 块遮 3 块；批 128、500 步 | LSTM→Conv1d 及 8→10 块是**重大待验证选择**；不能把 TS5 结果当作官方复现 |
| 尾批/对齐损失 | 官方 DataLoader `shuffle=True, drop_last=False`；`CORAL` 用 `ns-1`、`nt-1` 作分母（`loss.py:474-492`）；`B=1` 为 0/0 | 官方忠实实现 `CORAL` | TS5/6 用多核有偏 MMD，不含 `n-1` 除法；固定 500×128 有放回，不出现 batch=1 | 官方 `B=1` 是**实现错误**（尾批 NaN）；TS5 改用 MMD 可避免，但也改变了目标 |
| 官方返回状态 | `last_model` 为浅 state_dict，共享参数存储，不可视为初始快照，循环中深拷贝被注释（`260` 行注释）；`best_model` 条件使用 `(epoch+1)%10` 与 `Src_cls_loss`（`252-254`） | 未保留源码风险检查；检查器日志显示每批真实 delta | TS5/6 显式保存快照和完整状态 | 官方状态管理有**实现错误/风险**；不改变单步 loss，但影响官方回放结果与选轮 |

**必要的 S1 任务适配**（不是论文原义）：窗口长 100、38 通道、二分类头、末端单位特征；冻结 S1/分类头；S1 无 BN、eval 模式；纯目标标准化；确定性 PCG64 抽样；4 核 RBF MMD；这些在 `TS5_v2/implementation.md:5-21`、`TS6/implementation.md:5-28` 中有明确记录。

**判定**　跨窗归组和单元素协方差除零可以直接证伪。ARDM 分母、权重和库顺序属于公式或实现差异，其效果需配对测量。

### 5.3 历史回放与修正单列

- **保留不变的历史回放：** `experiments/TemSR-R/adapt/core.py` 的默认 `train()`、`masking2/segment_mask_v1/segment_mask_v3`、`Temporal_EntropyLoss_v1`、`Bank_info_max_anchor_min`、`CORAL` 继续按官方行为运行。文件头 `1-55` 已声明“100/8 非整除的段长适配”和“不重做官方归一化、不更新被省略的 best/last 检查点”等偏差。`checks.py` 直接调用其实际函数，确认它确实复现了跨窗、空库和 `B=1` CORAL 问题。
- **已有的独立修正：** TS5-v2/TS6 的 `[B,4,2]` 窗口优先排列、`lca_loss` 的 `reshape(b*4,2)`、式 (6) ARDM、先写库再选锚点的顺序；这些已在各自源码中，不应回写到 `TemSR-R` 的忠实回放里。
- **本次检查新增的修正参考：** `checks.py` 的 `_per_window_vector`、`_per_window_loop` 把同一窗的四视图真正放在一起；`safe_coral` 在 `B=1` 时使用分母 1（单样本协方差为 0）使前向有限，`B=2` 时与官方相等。它们是**检查用参考实现**，没有改动任何生产/历史模块。
- **仍需验证，不应称为修复：** conv 恢复器、10 块/3 块掩码、75/75/30 四视图、全池覆盖库、10% 全池锚点、温度 0.1、500 步、分阶段恢复+MMD、删掉目标熵、删掉正常引导等，都是会改变目标的协议选择，需要单独实验或回放。

## 6. `checks.py` 的实测结果

运行环境：指定 `ts6` 虚拟环境，`python -B -X utf8 checks.py`，CPU；结果 `passed=10 failed=0`。测试全部为小型合成模型/窗口或 4 个真实窗口，不执行正式训练。

| 检查 | 观测值/结果 | 说明 |
|---|---|---|
| 四视图 `B=3` | 官方分组窗 ID `[[0,1,2,0],[1,2,0,1],[2,0,1,2]]`；正确分组 `[[0,0,0,0],[1,1,1,1],[2,2,2,2]]` | 官方 view-major 连续 4 行一组会混窗；正确版本逐窗 |
| 四视图值与梯度 | 官方−逐窗 loss `0.0114145`；梯度最大绝对差 `0.00525131`；逐窗循环 vs 向量化梯度最大差 `7.45e-9`；`B=1` 差 `0` | 值/梯度都不同；`B=1` 的尾批掩盖问题 |
| 100/8 段长 | `[13,13,13,13,12,12,12,12]`，总长 100；每通道被遮 12 或 13 点；首/尾补零跨 13/12 点；形状保持 `[2,38,100]` | 非整除适配不丢点；官方原始 einops 路径在 100/8 会失败 |
| TS5/TS6 `lca_loss` | TS5 = TS6 = 逐窗循环 = `0.5746830`；TS6 `local` 为 lca/ce/cut 时分别为 `0.4051/2.1087/2.0574`，窗口循环值与梯度一致 | TS5/6 的 `[B,4,2]` 路径未跨窗；normal CE/cut 确实进入 local 项 |
| 重复索引 | batch `[1,2,0,0]` 唯一项 3；`last_occurrence_positions([2,0,2,1,0])=[2,3,4]`；6 种 `recovery6` 模式首步 `lca_grad_norm`、`ardm_grad_norm`、总梯度均非零 | TS5/6 用有放回批，重复取末次；TS5 与 TS6 默认输出最大绝对差 `0.0` |
| TS7 `fit7` N 开关 | N=False：`observed_steps_N=0`，`first_grad_norm_N=0`；N=True：`observed_steps_N=200`，`first_grad_norm_N=0.589152`；M 均为 `0.560472`；encoder 改变、classifier 不变 | N 从第 1 步到第 200 步生效，梯度真实；测试使用生产 batch 128，仅模型是 tiny |
| 官方回放尾批/空库/切换 | batch 大小 `[3,2,3,2]`；stage `[src_like,disc]`；首批 `filled_before=0`、锚点为零、选中未填槽 1；disc 编码器/恢复器 delta `0.096495/0.056588`；尾批恢复器 delta `0.046351`；classifier 未变 | 官方空库先算 ARDM 后写库、两个 optimizer 每批 step；`B=2` 尾批不触发 CORAL 除零 |
| 官方 `CORAL B=1` | `official_b1_is_nan=True`；独立安全版 `safe_b1=0.0`；`B=2` 与官方相等 | 官方尾批 `B=1` 会污染参数；修正参考另行保留，不改历史回放 |
| 真实 S1 小批 | 4 个真实目标窗 + 4 行 TS5-v2 A0 特征；MMD loss `1.49e-7`，编码器梯度范数 `5.169e-4`；一次 Adam 后编码器变、分类头不变；真实 S1+合成窗正常 CE 梯度范数 `0.0177396` | 验证真实 S1 权重和真实数据路径；值仅用于连通性/梯度实测，不是历史检测指标 |
| 官方 ARDM 对式 (6) | 官方/式 (6) loss `6.558920/6.676354`（差 `0.117434`）；梯度最大差 `0.692328`；TS6 与式 (6) 差 `0.0` | 官方正项入分母+熵权重导致；TS5/6 走式 (6) |
| 溯源静态检查 | 7 个输入哈希匹配；A0 schema/steps/配置匹配；TS9 cfg 为 fixed-only；后续 TS10/11/12 fit9 也是 fixed-only；`TS8` 路径数 0 | 防止把 TS7/TS6 的开关误认为 TS9 已启用 |

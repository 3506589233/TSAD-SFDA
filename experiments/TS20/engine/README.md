# TS20 适应端操作说明

本目录是自包含的 TS20 本地/云端适应端；从 TS20 根目录执行：

```powershell
cd D:\CodePeojects\TSAD-SFDA\experiments\TS20
& 'D:/Tools/venvs/ts6/Scripts/python.exe' -B -X utf8 engine/job.py --lanes 3
```

默认读取根 `plan.json`（若存在 `data/sources.json` 会自动合并新源元数据），只读 `inputs/`、`weights/` 与 `plan.json` 中实际映射；不读取目标标签、不联网、不执行 git 操作。

## 运行入口

- `engine/job.py --lanes 3`：按单元并行；每个单元一个独立子进程，日志写到 `logs/<dataset>__<source>__<target>__seedN.log`。
- `--dataset SMD` / `--dataset Boiler,MSL`：按数据集单独执行。缺少权重或输入时先运行 preflight 报错；云端备齐后可分批运行。
- `--unit SMD/machine-1-1/machine-1-2/seed42`：只跑指定单元（可用子串筛选）。
- `--verify-only`：逐单元复核 `done.json` 哈希、分数、索引、流、轨迹、元数据与缓存清理；不训练。
- `--selftest`：本地无标签合成/数值回归测试，覆盖 38/20/55 通道、旧流复核、断点续跑、结果/损坏校验。
- `--device auto|cpu|cuda|cuda:0`：默认 auto；`--retries 1` 控制失败单元重试次数。

云端 24GB 建议：SMD 可用 `--lanes 3`；Boiler 较长，建议 `--lanes 2` 或 `3` 并按数据集运行；单路显存预期远低于 10GB（NH 恢复窗/冻结特征写 CPU memmap，`Bank` 只在模型设备上保留 recovered-window 缓存，Boiler 约 0.72GB，其余为模型和 batch 激活）。每单元完成后自动删除 `work/<unit>` 大缓存，之后可校验跳过。

## 计划与数据约定

- `plan.json`：`seeds` 为种子列表；`tasks` 每项 `{dataset,source,target,extra,groups}`；`sources` 每项 `{dataset,source,channels,split}`（`split` 可为字符串或 `[0,训练结束,验证结束]` 数组，仅记录于元数据，不用于目标标签）。
- 支持通道数 38（SMD）、20（Boiler）、55（MSL）；目标原始序列路径 `inputs/{dataset}/{target}.npy`，权重纯 state_dict 路径 `weights/{dataset}/{source}/seedN.pt`。
- SMD 旧流路径 `inputs/SMD/{source}/{target}/seedN.npz`，只接受五个约定键 `ref,f_uu,f_g60,p_g60,frozen`；任何额外/缺失键、形状/范围/关系不合法或 Frozen 重放 MAE > 5e-4 时，整套流与 Frozen 统一重算，不做混合参照。
- 任务 `extra=false` 必须有基础 13 组；`extra=true` 必须有基础 13 组加 8 个扩展组：
  `J_UU_A_top, J_UU_A_stable, J_UU_A_match1, J_UU_A_match2, J_UU_A_match3, Only_A, J_UU_0_raw, J_UU_A_raw`。

## 数值协议（固定，不由命令行改写）

- 窗口 100、步长 1、共 `N=input_len-100` 窗；目标仅用纯目标序列的 1%/99% winsor 标准化（与 TS19 相同）。
- 模型按 TS19 TCN 结构严格加载纯 state_dict；每个组从源权重重新建立模型与 Adam，eval 模式，分类头冻结，仅目标 encoder 可训练。
- Adam：lr=1e-5、betas=(0.9,0.999)、eps=1e-8、weight_decay=0、batch=128、固定 200 步；每步从目标 encoder 反传。
- 组语义：`F` = 固定/分离的源模型 NH 恢复窗冻结特征（参考特征不需梯度）；`J` = 同一个目标 encoder 对参考支与目标支同时编码并双支反传；`UU` 与 `G60` 只改变目标抽样，参考流始终独立全窗抽样。
- 损失：MMD2 使用 biased diag、sigmas=(0.25,0.5,1.0,2.0)，参考支在前、目标支在后；S 为 `mean(relu(p_frozen-p_target)^2)`；A 为对类别 1 的交叉熵；各分支损失均值权重均为 1。
- 扩展组：`J_UU_A_{top,stable,match1,match2,match3}` 只替换保护池；`Only_A` 仅保留 H 池 A 保护损失；`J_UU_0_raw`/`J_UU_A_raw` 把 J 的参考窗改回原始标准化窗；`J_UU_A` 默认 H 池。
- 全组共享一次 TS19 NH Fill P10 全量恢复（500 步，batch 128，segments 10，removed 3，conv，预填充 Bank，P10 pool anchor）；全组共享冻结源特征 `z_nh` 与恢复窗缓存。
- G60：在冻结源全窗特征上计算全局 10 近邻平均欧氏距离，排除 `|i-j| < 100`，取距离最小的 `floor(0.60*N)` 窗；tie key 为 `numpy.random.default_rng(seed).random(N)`，再按起始索引定序；实现直接复用复制进 `_vendor/selectors` 的 TS17/TS9 数值路径。
- NoiseCos：`SeedSequence([seed, 0x4E4F4953])`，4 次扰动，每次按整批 256（末批为剩余真实窗数）消耗随机噪声，`std=0.02`，对每个窗逐通道判断 `max_t != min_t` 才加噪；`1-cos` 在 float64 累加/平均，`stability=-NoiseCos`。
- H/top/stable/match1..3 完全复用 TS19 `engine19.select_pools`：H 为 top40% 内 stability 最高的 10%（上界/平局规则一致），match 为按冻结分数 2% rank 分层、保留 H 各层数量并随机替换三次；全部保护池共用独立 `P_u` 均匀流，与目标/参考流独立。

## 新域随机种子映射规则

旧 SMD 有 `seedN.npz` 时先复核并复用合法旧流/Frozen；没有旧流或旧流不一致时，对每个 `(target, seed)` 按以下同一原则生成：

1. 对齐流：`material = "ts3-sampling-v1|{target}|{seed}"`；`sha256(material)` 取 8 个小端 uint32 组成 `np.random.SeedSequence` → PCG64。按 TS3 `build_sampling` 顺序消耗：`rng.integers(0,N,(500,128),int32)`、`rng.random((500,128,10),float32)`、`rng.random((N,10),float32)`、`alignment_orig_idx=rng.integers(0,N,(200,128),int32)`、`alignment_ref_idx=rng.integers(0,N,(200,128),int32)`。`f_uu=orig`，`ref=ref`（独立全窗参照）。
2. G60 目标流：`suffix` = 目标标签末尾十进制整数（例如 `machine-1-2→2`、`2→2`、`F-5→5`、`D-14→14`；不含尾部数字时用 `sha256("ts20-target-suffix-v1|{target}")` 取模 1,000,000）；`jitter = numpy.random.default_rng(seed + suffix*100000).random((200,128))`（float64）；`u=(orig+jitter)/N`；`f_g60 = G60_pool[floor(u*|G60_pool|)]`，`p_g60=G60_pool`。
3. 保护流：`np_rng` 的种子材料为 `"ts19-p-u-v1|{target}|{seed}"`（同样 8×uint32 SeedSequence → PCG64），生成 `(200,128)` float64 均匀流 `P_u`；每个 H/top/stable/match 流为 `pool[floor(P_u*|pool|)]`，独立于对齐/参考流。冻结分数分层 match 的重复种子材料为 `"ts19-match-v1|{target}|{seed}|{r}"`，`r=1,2,3`。
4. NH 种子与控制流仍按 TS19 原有 `ts5-v2-recovery-*`、`ts19-p-u-v1` 等字符串材料确定；噪声使用上文 `SeedSequence([seed,0x4E4F4953])`。

## 输出与断点

结果目录 `result/{dataset}/{source}/{target}/seedN/` 仅保留：

- `scores.npz`：任务 `groups` 中每组一个全长 float32 概率数组 `[N]`。
- `index.npz`：固定含 `p,stability,H,top,stable,match1,match2,match3,G60`；`p`/`stability` 全长，其余为一维严格递增 start 索引；`p` 与 `Frozen` 分数一致。
- `flows.npz`：`ref,f_uu,f_g60,P_u,P_H,P_top,P_stable,P_match1,P_match2,P_match3`（复现/审计用，非训练输入）。
- `trajectory.jsonl`：每组每步 loss（总/M/P）、分支梯度范数与余弦/冲突、参考/目标/保护是否带梯度、J 双支连通标记、F 冻结参考标记、分类头无梯度与 eval 标记、优化器步长与批大小。
- `meta.json`：计划/输入/权重/代码哈希、通道、组、旧流复核与回退、种子映射规则、冻结重放误差、NoiseCos、H/G60 大小与边界、索引/流哈希、NH 诊断与缓存哈希、每组梯度路径、固定分类头摘要、临时缓存清单及已清理标记。
- `done.json`：`files` 为相对文件名到 SHA-256 字符串的映射；缺失/额外/哈希不符均会在 `--verify-only` 报错。

断点行为：单元未完成时 `work/<unit>/` 缓存 `prep`、共享 NH 恢复窗/冻结特征与已完成组结果；重跑只训练缺失组。单元全部完成并校验后先记录所有临时缓存哈希/字节数，删除 `work/<unit>/`，再写最终 `meta.json`/`done.json`（不保存完整目标模型）。实测中断后恢复只补其余组；损坏 `done.json`/结果文件会被检查拒绝。

## 已验证（本地无标签）

- `job.py --selftest`：全部通过；含 38/20/55 通道严格 state_dict、动态 recoverer、G60/H/top/stable/match 规则、P_u 独立性、SMD 旧流关系复核、真实 SMD 权重 8 窗 Frozen 重放 MAE≈2.2e-8、缩小步骤的完整 21/13 组端到端、断点仅补缺失组、完成后校验跳过、结果篡改检测。
- 与 TS19 对拍（本机可执行部分）：C=38 动态 NH 恢复窗/冻结特征逐位一致；NoiseCos、H/top/stable/match 池、P_u 流逐位一致；G60 池与 TS17 selector 逐位一致。
- 设备审计：`_vendor/align/bank.py` 所有 `_rec/_entropy/_normal/_valid/_anchor_seen/_anchor_seen_valid/_anchor_count/_last_*` 与 `_orig_feat` 统一使用模型设备；`x` 可留 CPU。已用“模型 meta 设备 + CPU 输入”验证初始化不会混用 `x.device`，并在初始化/fill/step 加设备一致性断言；其他模块仅在明确边界做 CPU↔设备拷贝。
- 本机 venv 是 CPU 版 torch（`torch.cuda.is_available()==False`），因此未在本地执行真实 CUDA kernel；云端运行前可用 `--device cuda:0 --unit ...` 先跑一个检查单元确认真实 GPU 路径，再按数据集放量。

## 目录说明

- `job.py`：入口/预检/并行调度/校验；`worker.py`：单单元子进程；`plan20.py`：计划规范化与 21 组语法。
- `proto20.py`：IO/哈希/模型/目标标准化/MMD；`selector20.py`：G60、旧流复核、新域流、NoiseCos、TS19 P 池；`nh20.py`：动态通道 TS19 NH。
- `engine20.py`：训练、缓存、断点、结果封装、逐单元校验；`selftest.py`：本地测试。
- `_vendor/`：从 TS19/TS17 复制的数值依赖（`ts3_model.py`、`recover/ops.py`、`align/bank.py`、`recovery.py`、`selectors/_pool17_select9.py`），仅对通道数和设备边界做必要参数化；C=38 时保持 TS19 数值。

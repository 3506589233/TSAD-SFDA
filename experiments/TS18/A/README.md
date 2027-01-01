# TS18 A 独立实现（基于../../../TS17 实际代码）

## 本次锁定

- 隔离源筛选顺序：`machine-3-3,4,6,7,9,10,11,2,5,8`（即 3、4、6、7、9、10、11、2、5、8）。
- 首个训练/验证窗均双类的候选：**machine-3-3**。
- 切点（TS1 原时序 70%/85%）：`[0, 16592, 20147, 23703]`；训练窗 14605 正常 / 1887 异常（异常事件 19），验证窗 2667 正常 / 788 异常（异常事件 3），源标签只读 train+val 前缀 `[0,20147)`。
- 10 个独立目标（含 3-1，不读任何目标标签）：`machine-3-1,3-2,3-4,3-5,3-6,3-7,3-8,3-9,3-10,3-11`。
- 源训练严格复用 `TS17/source`：TS1 切分/窗口、仅源训练段标准化、TCN+末步 L2+线性头、Adam 1e-4、20 轮、batch 128、CPU 排列 `seed*1000+epoch`。唯一显式变更：验证 **AUROC 优先，再 AP，再最早轮**。
- 目标适应严格复用 TS17 的 21 个分数数组（Frozen + A0×6 + NH×12 + B10×2）：同一 `engine.py`/`run5.py`/`recovery.py`/`selectors/pool17.py`（与 TS17 逐字节一致），10 目标 × 3 种子 = 30 个单元，全部新算，不使用历史复用/`old/`/`check.npz`。
- 预取调用同一个 `get_pool`，原子发布 `index.npz`；`job.py` 自动启动预取进程，两路并行适应，失败重试，已完成单元按哈希续跑跳过。

## 本地命令（本机测试用 D:/Tools/venvs/ts6/Scripts/python.exe -B -X utf8）

```powershell
cd D:/CodePeojects/TSAD-SFDA/experiments/TS18/A
& 'D:/Tools/venvs/ts6/Scripts/python.exe' -B -X utf8 source/screen.py --candidate machine-3-3  # 仅源候选可读其源标签
& 'D:/Tools/venvs/ts6/Scripts/python.exe' -B -X utf8 source/select_source.py
& 'D:/Tools/venvs/ts6/Scripts/python.exe' -B -X utf8 prepare.py
& 'D:/Tools/venvs/ts6/Scripts/python.exe' -B -X utf8 source/local_validate.py
& 'D:/Tools/venvs/ts6/Scripts/python.exe' -B -X utf8 local_validate.py
& 'D:/Tools/venvs/ts6/Scripts/python.exe' -B -X utf8 finalize.py
```

`prepare.py` 生成 `inputA.zip` 并直接解压到 A 下（成员为相对 A 的路径），严格白名单：仅选中源的 train+val 数据与 10 个目标原始序列，不含任何目标标签、源 test 标签、失败候选筛查记录、历史大数据、result/weights/work。`local_validate.py` 为本地 CPU 审计与合成冒烟（不作为实验分数）；本地 `outputA.zip` 状态为 `local_validation_only`，不含伪造结果。

## 云端命令（GPU 12GB，独立运行）

在云端 A 目录解压 `inputA.zip` 后：

```bash
unzip -o inputA.zip
python job.py
```

`job.py` 校验全部代码/输入哈希；两路并行训练 3 个源种子（仅接受 AUROC 优先的 20 轮选轮）；写入 `weights/源/seedN.{pt,json,epochs.json}`、`bundle/cloud_data/s1/seedN_state_dict.pt`、`bundle/protocol.json`、`models.json`、`config_hashes.json`；自动启动 `prefetch.py` 并两路并行运行 `adapt.py`，单命令失败有重试，断点续跑跳过已校验 `done.json`；全部 30 单元结束后运行 `verify.py` 封存并生成 `outputA.zip`。

输出目录：`result/<源>/<目标>/seed<N>/{scores.npz,index.npz,state.json,done.json}`、`weights/<源>/`、`plan.json`、`workflow.json`、`bundle/protocol.json`、`models.json`、`config_hashes.json`、`seal.json`、`verify_report.json`、`analysis/*.csv`；`outputA.zip` 包含上述结果与全部验证/配置哈希文件。

验收命令：

```powershell
# 本地交付验收
& 'D:/Tools/venvs/ts6/Scripts/python.exe' -B -X utf8 local_validate.py
& 'D:/Tools/venvs/ts6/Scripts/python.exe' -B -X utf8 finalize.py
# 云端结果验收（在云端 A 目录）
python job.py
python verify.py
```

详细约束见 `source/README.md` 与脚本内注释；`selection.json` 仅含调度收到的 PASS/FAIL，不含窗数/异常事件数（详细计数在隔离筛选器写的 `source/screening/<候选>.json`）。

# TS18 复现

以 [设计](design.json)、[A 配置](A/plan.json)、[B 配置](B/config.json) 为准。父版本 a64bec920ed06b90fe992348af0ddcb0e9b1727c。A 子目录的说明为封存时的准备文档，实际命令和调整见下文。复现实验用独立副本，保留原始封存。依赖本地 SMD、TS17 原始权重、分数与池索引，Git 只含代码、审计记录和统计。路径以 experiments/TS18 为基准，SMD 位于 D:/Datasets/DACAD 下的 SMD 与 SMD_label。本地 Python 3.12、NumPy 1.26、SciPy、pandas、scikit-learn、PyTorch 2.7，训练用 CUDA。权重和逐窗数组见 [本地清单](artifacts.csv)。

## 变更与验收

- A/source/select_source.py 逐个隔离调用 screen.py，成功即停。source/train.py 改源和验证选轮优先级。prepare.py、job.py、adapt.py、prefetch.py 绑定新源及十个目标，恢复和适应按 TS17。用 git diff a64bec9 HEAD -- experiments/TS18 查看新增内容，用 git diff --no-index experiments/TS17/source/train.py experiments/TS18/A/source/train.py 查看训练差异。A/local_test18.py 使用符合当前协议的测试夹具，取代原 local_validate.py 的旧夹具。
- B/engine_b.py 在相同采样下增加原窗和共享编码器，核尺度 0.25、0.5、1、2，含对角。NH 时间顺序校正为 TS17 的 _order_grid，废弃校正前试验。B/resume.py 对超过容差的旧终点拒绝复用，B/check18.py 按实际决策复核。B/config_sha256.json 记录基底，补丁另见 formal_gate.json。inputs.json 记录最终本地输入包，B 正式运行前以增量同步更新。
- A 的 CPU 子集检查存在跨设备误差，最终在原 GPU 上重放全部 Frozen。B 轨迹中 ref_frozen_coord_* 原始列是每单元共用的 NH 相对原窗静态对照。compare18.py 将实际原窗组输入位移置零，另保留共享编码器漂移。正式主指标用所接受的端点，verify_metrics.py 按独立的分组累计计数复核阈值、F1、AP 和 ROC 面积。
- 训练和封存按源、目标、种子续接。A 用完成标记及哈希跳过成功单元，B 可用 --only-unit machine-2-1/machine-2-5/seed2026 定点恢复，再去掉参数汇总。已封存结果不得覆盖，损坏时从本地校验副本恢复后仅重建受影响的单元。

## 本地准备

~~~bash
(cd A && python source/select_source.py && python prepare.py && python local_test18.py)
(cd B && python prepare.py && python precheck.py --frozen-probe && python test_synthetic.py && python test_pipeline.py)
~~~

云端分别解开 inputA.zip、inputB.zip 至 A、B，另带 A/probe18.py 和 B/resume.py。正式适应不传目标标签或 oracle_pools。A 的状态路径在读取时会再次拼接 bundle，B 的配置保留本地路径，Linux 下按下列形式映射。原运行 A 起初遇到重复路径，创建映射后补齐缺项。B 首次预检缺少快照字段，修复后使用当前配置。

~~~bash
(cd A && mkdir -p bundle/bundle && ln -sfn ../cloud_data bundle/bundle/cloud_data && python -u job.py && python probe18.py)
(cd B && dest='D:/CodePeojects/TSAD-SFDA/experiments/TS18/B' && mkdir -p "$dest" && ln -sfn "$PWD/inputs" "$dest/inputs" && python -u resume.py formal --lanes 1)
~~~

本地核对回传归档 SHA-256 及内容，保留 A/outputA.zip、A/gpu_check.csv、B/formal.zip 并按归档相对路径解开。gate.py 的两个归档摘要锁定本次运行，新实验需对照新封存独立核验并记录新摘要。两份正式归档都通过后才执行 gate.py 生成正常池。将 B/pools.zip 在云端 B 解开，运行 python -u job.py oracle --lanes 1。回传并核验 B/oracle.zip 后解开。重做统计时可从下列命令开始。

~~~bash
(cd B && python check18.py formal.zip oracle.zip --json-out local_acceptance.json)
(cd post && python evalA.py machine-3-3)
python evalB.py formal
python evalB.py oracle
python verify_metrics.py formal
python verify_metrics.py oracle
python compare18.py
python report18.py
python inventory.py
~~~


# TS19 复现

父提交 216a19cef5ab61f180c00a111ca6418867aefe79。相对 TS17 增加 TS18 的 3-3 源、独立保护与注入分支、固定索引对照、逐步诊断和封存门控。实际代码以 train/engine19.py 为准。train/plan.json 的 T 描述中 all-pairs 为遗留文字，实际每个负例与其锚点一一对应。保留封存字节。仓库根目录执行 git diff 216a19c HEAD -- experiments/TS19 可查看增量。

本地数据路径沿用 TS17、TS18，需原权重、目标序列和封存索引及概率。Python 3.12、NumPy 1.26、pandas、SciPy、sklearn、PyTorch 2.7。以下从 experiments/TS19 的独立副本执行。

~~~bash
(cd train && python build_input.py && python synthetic_test.py)
(cd trip && python selftest_trip19.py)
(cd post && python test_synthetic19.py)
~~~

把 train/input.zip 解开到 GPU 主机 train，另复制 trip/trip19.py 到其同级 trip 目录。在 train 执行 python -u job.py --lanes 3，RTX 4070、PyTorch 2.7.1、Python 3.10、CUDA 12.6。重启同命令可跳过已验证单元并利用组缓存。不得混用不同计划、旧索引或权重。此次三路约 7 小时 44 分钟。GPU 预检、封存和输入清单保留在本地 archives、analysis、train，路径与哈希见本地 artifacts.csv。返回包 SHA-256 逐段核对后，在 TS19 下按相对路径解出 result，云端 seal.json、verify_report.json、precheck/old_example.json 与日志放 archives。标签只在全部正式组通过本地核验后由评价入口读取。

~~~bash
python post/eval19.py --seal-only
python post/eval19.py --quiet
python audit19.py
python finish19.py
~~~

S_target 纯目标标准化，N−100 个 100×38 窗。NoiseCos 在活动通道加标准差 0.02 的高斯噪声，四次平均 1 减余弦后取负。按冻结概率前 40% 中最稳 10% 构造 H，并列起点升序。M 复用原始双侧索引，P 与 T 各自独立均匀流，分支内同序号映射不同池。每项均值权重 1，Adam 1e-5、批 128、200 步。原始损失与冲突逐步记录在各单元 trajectory.jsonl。评估脚本对四指标作双实现核对。全部实验属于开发域。

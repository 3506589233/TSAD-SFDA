# TS18 A 云端包说明

- 入口：`python job.py`（需 CUDA，目标 GPU 12GB；要求 torch、numpy、scipy、scikit-learn）。
- 输入包 `inputA.zip` 已解压在 A 下；直接在当前目录运行，不要重命名或移动文件（plan 中的哈希按相对路径校验）。
- 仅选中源 `machine-3-3` 的 train+val 标签与 10 个目标原始序列在包内，无目标标签/源 test 标签。
- 源训练三种子两路并行；适应 30 个单元两路并行，`prefetch.py` 自动预取索引；失败重试且可重复运行 `python job.py` 续跑。
- 完成后生成 `outputA.zip`，包含 `result/`、`weights/`、配置/协议/封存哈希与验证报告。
- 预取与适应均不读取目标标签；不要运行任何标签评估脚本。

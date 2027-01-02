from pathlib import Path
import json,hashlib,csv,re
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
with open('artifacts.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['relative_path','bytes','sha256'])
 for d in ['result','archives','train']:
  for p in sorted(Path(d).rglob('*')):
   if p.is_file() and p.suffix not in ['.py','.md','.pyc']:w.writerow([p.as_posix(),p.stat().st_size,sha(p)])
for k,h in json.load(open('archives/seal.json'))['files'].items():
 p=Path(k) if k.startswith('result/') else Path('train')/k if k in ['plan.json','input_manifest.json'] else Path('archives')/Path(k).name
 assert sha(p)==h
p=Path('report.md')
s=p.read_text(encoding='utf-8-sig')
pre="""**没有一种新增组合同时消除 2-1 的退化并保住 1-1 的跨组收益。** 共同目标 2-2、2-5、2-8 上，加入全量锚点三元组后，2-1 的 AUPR 从固定 MMD 的 0.40914 升至 0.48102，仍低于冻结的 0.58219。换成 1-1 则从 0.62396 降至 0.34393，原有收益几乎消失。扩到 m2 八机时这组达到 0.52606，略高于冻结 0.51974，但跨组六机从 0.44339 降至 0.23617。

**保护集更纯，排序收益却依赖对齐背景。** 无三元组时，核心六任务上 H 相对同分层随机的 AUPR 优势为 S +0.10186、A +0.11799。加入 G 三元组后仅为 +0.00254、+0.01450。2-1 的 S 单侧保护在无三元组时还低于匹配随机约 0.010，不能把稳定性认定为跨源有效。M 开且不保护时，G 比 U 低 0.06051，比等量随机锚低 0.05539，不支持用 G60 筛锚。25 机 M1PAT0 仅领先 NH_UU 约 0.00063，不能据此替换基线。

**实施与解释限制**

- 采用 [预设矩阵](plan.json)。随训练封存的 train/plan.json 中 T 的英文说明误写为 all-pairs。实际 [训练函数](train/engine19.py) 在训练前已改为每个锚点仅配自己的注入负例，三路均回传，平方距离、margin 2。保留原封存文本以便验哈希。[论文与官方实现差异](trip/trip.md)
- 仅 S 的 18 个单元均实际更新 200 步，无一通过逐位零漂移条件，因此均用实测值。最大单元平均绝对概率差约 0.0000154，单窗最大约 0.00271。初始冻结分数与训练批的计算批量不同，微小数值差可能触发单侧梯度。无 BN、关闭失活、Adam 无权重衰减。[复用与漂移](analysis/reuse19.csv)
- 参照按相同配方重建，旧基线直接取封存分数。1-1→2-2 种子 42 的 Frozen 重放完全一致，NH_G60、NH_UU 重放 MAE 分别为 0.0000351、0.0000916。其余任务未逐一验证重建参照逐位一致，微小增益需谨慎。
- 260400 次更新中，三元组启用时的样本有效率均为 100%。M1PSTG、M1PATG 的 hinge 激活率均超过 99.99%。不加 T 时，M 与 S 的梯度冲突率约 73.8%，M 与 A 约 88.8%。分支范数为各参数张量 L2 范数之和，总梯度为整体 L2。日志 cos 字段用分支范数乘积归一化，保留点积符号，幅值不能当作标准余弦。[逐单元诊断](analysis/grad19.csv) · [按组汇总](analysis/grad_mean19.csv) · [复现命令和代码差异](README.md) · 本地 artifacts.csv

"""
if '没有一种新增组合' not in s:s=s.replace('## 结论与均值\n','## 结论与均值\n\n'+pre)
s=s.replace('核心六机','核心六任务').replace('后才解锁标签并写出 seal.json','并写出 seal.json 后才解锁标签').replace('；','。')
p.write_text(s,encoding='utf-8')
for link in re.findall(r'\]\(([^)]+)\)',s):assert Path(link).exists(),link

# TS20 自动数据表

> 本文件由 post/eval20.py 自动生成，只包含封存审计、统计表与诊断表；研究结论见主报告。NA 表示缺失标签、单类目标、未配置该对照/方法或无官方参照；平均顺序为重复→种子→任务等权。

## 结论

<!-- CONCLUSION_START -->
详见[实验报告](report.md)。
<!-- CONCLUSION_END -->

计划 SHA-256：f3f9e4e7ebaff2075dafaac8c7e25a4bbd6a30eb24a0b47471c33538e9ba05b3

## 1. 封存与标签概览

| 数据集 | 封存验证 | 任务 | 种子 | 单元 | 组记录 | 标签目标 | 缺失标签 | 单类目标 | 正窗口/总窗口 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMD | 通过 | 13 | 3 | 39 | 675 | 10 | 0 | 0 | 26482/235987 |
| Boiler | 通过 | 6 | 3 | 18 | 378 | 3 | 0 | 0 | 22579/267849 |
| MSL | 通过 | 26 | 3 | 78 | 1014 | 26 | 0 | 0 | 10600/67207 |

## 2. 各数据集主均值

主范围：SMD 七机主结果、Boiler 六方向、MSL 26 条跨实体任务；各任务等权。

| 数据集 | 范围 | 方法 | Best F1 | Macro-F1 | AUPR | AUROC | 有效/期望任务 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | Frozen | 0.45172 | 0.66612 | 0.36628 | 0.80200 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | F_UU_0 | 0.51620 | 0.72703 | 0.45963 | 0.78905 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | F_UU_S | 0.53817 | 0.73939 | 0.47325 | 0.81442 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | F_UU_A | 0.53772 | 0.73726 | 0.45723 | 0.81498 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | F_G60_0 | 0.51435 | 0.72585 | 0.45509 | 0.80470 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | F_G60_S | 0.53653 | 0.73865 | 0.45474 | 0.82685 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | F_G60_A | 0.50154 | 0.71599 | 0.42179 | 0.81952 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_0 | 0.49998 | 0.72109 | 0.43394 | 0.70444 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_S | 0.53543 | 0.73901 | 0.45863 | 0.77217 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A | 0.54976 | 0.74699 | 0.46169 | 0.79198 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_G60_0 | 0.46540 | 0.68318 | 0.37460 | 0.72877 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_G60_S | 0.50146 | 0.69677 | 0.39946 | 0.78223 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_G60_A | 0.45938 | 0.67019 | 0.39357 | 0.78164 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A_top | 0.45744 | 0.68830 | 0.35080 | 0.73588 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A_stable | 0.53428 | 0.73992 | 0.46192 | 0.75020 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A_match | 0.44378 | 0.67752 | 0.33717 | 0.76835 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | Only_A | 0.34257 | 0.58273 | 0.26917 | 0.70671 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_0_raw | 0.47038 | 0.66838 | 0.38845 | 0.75165 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A_raw | 0.45409 | 0.66896 | 0.38493 | 0.76450 | 7/7 |
| Boiler | boiler_all6 | Boiler 六方向等权 | Frozen | 0.35547 | 0.50459 | 0.30513 | 0.62227 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | F_UU_0 | 0.28318 | 0.39863 | 0.23642 | 0.54504 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | F_UU_S | 0.28919 | 0.42796 | 0.24005 | 0.55051 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | F_UU_A | 0.27714 | 0.41033 | 0.20978 | 0.56156 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | F_G60_0 | 0.29972 | 0.46760 | 0.23426 | 0.59513 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | F_G60_S | 0.32026 | 0.49129 | 0.27169 | 0.60634 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | F_G60_A | 0.29910 | 0.44239 | 0.22814 | 0.61189 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_0 | 0.30627 | 0.54193 | 0.24685 | 0.60493 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_S | 0.31546 | 0.51926 | 0.26827 | 0.61395 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A | 0.33749 | 0.50483 | 0.28407 | 0.61459 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_G60_0 | 0.31863 | 0.50661 | 0.25595 | 0.61031 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_G60_S | 0.34400 | 0.51542 | 0.29389 | 0.63149 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_G60_A | 0.31619 | 0.51344 | 0.24880 | 0.61996 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A_top | 0.36260 | 0.53933 | 0.30901 | 0.64346 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A_stable | 0.33088 | 0.48046 | 0.27428 | 0.58859 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A_match | 0.33377 | 0.52180 | 0.26849 | 0.62811 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | Only_A | 0.28226 | 0.41350 | 0.18671 | 0.58402 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_0_raw | 0.34748 | 0.53750 | 0.28505 | 0.60039 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A_raw | 0.32133 | 0.46194 | 0.25337 | 0.59735 | 6/6 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | Frozen | 0.41148 | 0.51033 | 0.33153 | 0.61029 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | F_UU_0 | 0.33242 | 0.31342 | 0.20730 | 0.43739 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | F_UU_S | 0.33249 | 0.31332 | 0.20732 | 0.43743 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | F_UU_A | 0.33511 | 0.33594 | 0.21849 | 0.46467 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | F_G60_0 | 0.31747 | 0.27528 | 0.18909 | 0.41764 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | F_G60_S | 0.31751 | 0.28111 | 0.18916 | 0.41812 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | F_G60_A | 0.38948 | 0.41990 | 0.29034 | 0.55102 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | J_UU_0 | 0.36543 | 0.46411 | 0.27986 | 0.55339 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | J_UU_S | 0.36530 | 0.46218 | 0.27978 | 0.55319 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | J_UU_A | 0.36534 | 0.47195 | 0.27785 | 0.56467 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | J_G60_0 | 0.37144 | 0.48939 | 0.28406 | 0.56120 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | J_G60_S | 0.37088 | 0.48830 | 0.28382 | 0.56110 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | J_G60_A | 0.36356 | 0.46830 | 0.27882 | 0.56337 | 26/26 |

完整数值见 [main_table.csv](main_table.csv) 与 [summary.csv](summary.csv)。

## 3. SMD 分范围结果

七机主结果、六机（不含 1-7）、1-7 单列，以及六补充任务及按源拆分；全部方法均按任务等权。

| 数据集 | 范围 | 方法 | Best F1 | Macro-F1 | AUPR | AUROC | 有效/期望任务 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | Frozen | 0.45172 | 0.66612 | 0.36628 | 0.80200 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | F_UU_0 | 0.51620 | 0.72703 | 0.45963 | 0.78905 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | F_UU_S | 0.53817 | 0.73939 | 0.47325 | 0.81442 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | F_UU_A | 0.53772 | 0.73726 | 0.45723 | 0.81498 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | F_G60_0 | 0.51435 | 0.72585 | 0.45509 | 0.80470 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | F_G60_S | 0.53653 | 0.73865 | 0.45474 | 0.82685 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | F_G60_A | 0.50154 | 0.71599 | 0.42179 | 0.81952 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_0 | 0.49998 | 0.72109 | 0.43394 | 0.70444 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_S | 0.53543 | 0.73901 | 0.45863 | 0.77217 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A | 0.54976 | 0.74699 | 0.46169 | 0.79198 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_G60_0 | 0.46540 | 0.68318 | 0.37460 | 0.72877 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_G60_S | 0.50146 | 0.69677 | 0.39946 | 0.78223 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_G60_A | 0.45938 | 0.67019 | 0.39357 | 0.78164 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A_top | 0.45744 | 0.68830 | 0.35080 | 0.73588 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A_stable | 0.53428 | 0.73992 | 0.46192 | 0.75020 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A_match | 0.44378 | 0.67752 | 0.33717 | 0.76835 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | Only_A | 0.34257 | 0.58273 | 0.26917 | 0.70671 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_0_raw | 0.47038 | 0.66838 | 0.38845 | 0.75165 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A_raw | 0.45409 | 0.66896 | 0.38493 | 0.76450 | 7/7 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | Frozen | 0.42084 | 0.64682 | 0.32790 | 0.79034 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | F_UU_0 | 0.49552 | 0.71590 | 0.42729 | 0.78698 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | F_UU_S | 0.51725 | 0.72832 | 0.44535 | 0.81977 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | F_UU_A | 0.50840 | 0.72112 | 0.41807 | 0.81348 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | F_G60_0 | 0.52018 | 0.73043 | 0.44499 | 0.81425 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | F_G60_S | 0.52114 | 0.73090 | 0.43110 | 0.83529 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | F_G60_A | 0.48281 | 0.70608 | 0.39373 | 0.82635 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | J_UU_0 | 0.47495 | 0.70807 | 0.40129 | 0.69726 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | J_UU_S | 0.51308 | 0.72737 | 0.43038 | 0.77675 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | J_UU_A | 0.52235 | 0.73235 | 0.42651 | 0.79654 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | J_G60_0 | 0.44864 | 0.67299 | 0.34273 | 0.72541 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | J_G60_S | 0.47871 | 0.68159 | 0.36440 | 0.78101 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | J_G60_A | 0.42850 | 0.65002 | 0.35853 | 0.78114 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | J_UU_A_top | 0.42420 | 0.67027 | 0.31421 | 0.72586 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | J_UU_A_stable | 0.50427 | 0.72412 | 0.42501 | 0.74629 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | J_UU_A_match | 0.41354 | 0.66151 | 0.31141 | 0.76379 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | Only_A | 0.33085 | 0.58761 | 0.25243 | 0.70322 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | J_UU_0_raw | 0.43088 | 0.64149 | 0.33622 | 0.74449 | 6/6 |
| SMD | smd_main6 | SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7） | J_UU_A_raw | 0.41285 | 0.64289 | 0.33825 | 0.75621 | 6/6 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | Frozen | 0.63696 | 0.78189 | 0.59657 | 0.87194 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | F_UU_0 | 0.64025 | 0.79383 | 0.65371 | 0.80149 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | F_UU_S | 0.66367 | 0.80579 | 0.64067 | 0.78237 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | F_UU_A | 0.71367 | 0.83411 | 0.69217 | 0.82396 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | F_G60_0 | 0.47937 | 0.69840 | 0.51564 | 0.74738 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | F_G60_S | 0.62890 | 0.78515 | 0.59663 | 0.77619 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | F_G60_A | 0.61393 | 0.77543 | 0.59019 | 0.77856 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | J_UU_0 | 0.65014 | 0.79916 | 0.62982 | 0.74750 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | J_UU_S | 0.66954 | 0.80885 | 0.62816 | 0.74470 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | J_UU_A | 0.71417 | 0.83478 | 0.67274 | 0.76457 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | J_G60_0 | 0.56598 | 0.74437 | 0.56583 | 0.74893 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | J_G60_S | 0.63800 | 0.78788 | 0.60979 | 0.78955 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | J_G60_A | 0.64465 | 0.79118 | 0.60377 | 0.78463 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | J_UU_A_top | 0.65688 | 0.79647 | 0.57033 | 0.79602 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | J_UU_A_stable | 0.71435 | 0.83472 | 0.68338 | 0.77368 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | J_UU_A_match | 0.62520 | 0.77358 | 0.49171 | 0.79566 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | Only_A | 0.41290 | 0.55344 | 0.36959 | 0.72765 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | J_UU_0_raw | 0.70739 | 0.82968 | 0.70185 | 0.79459 | 1/1 |
| SMD | smd_1_7 | SMD 1-7 单列（machine-1-1 → machine-1-7） | J_UU_A_raw | 0.70155 | 0.82539 | 0.66504 | 0.81421 | 1/1 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | Frozen | 0.55044 | 0.73654 | 0.46358 | 0.88582 | 6/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | F_UU_0 | 0.60107 | 0.74673 | 0.54479 | 0.82649 | 6/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | F_UU_S | 0.58615 | 0.74158 | 0.52811 | 0.83245 | 6/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | F_UU_A | 0.53833 | 0.74208 | 0.45784 | 0.87907 | 6/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | F_G60_0 | 0.57035 | 0.71706 | 0.51031 | 0.81690 | 6/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | F_G60_S | 0.54678 | 0.72093 | 0.48297 | 0.83706 | 6/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | F_G60_A | 0.50417 | 0.72160 | 0.44098 | 0.89264 | 6/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | J_UU_0 | 0.68648 | 0.81887 | 0.65058 | 0.87813 | 6/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | J_UU_S | 0.64483 | 0.80015 | 0.60123 | 0.87767 | 6/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | J_UU_A | 0.53717 | 0.73201 | 0.45731 | 0.82388 | 6/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | J_G60_0 | 0.64891 | 0.78510 | 0.59114 | 0.86743 | 6/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | J_G60_S | 0.56511 | 0.74208 | 0.50698 | 0.87792 | 6/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | J_G60_A | 0.45133 | 0.67738 | 0.37503 | 0.81954 | 6/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | J_UU_A_top | NA | NA | NA | NA | 0/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | J_UU_A_stable | NA | NA | NA | NA | 0/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | J_UU_A_match | NA | NA | NA | NA | 0/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | Only_A | NA | NA | NA | NA | 0/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | J_UU_0_raw | NA | NA | NA | NA | 0/6 |
| SMD | smd_supp6 | SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8） | J_UU_A_raw | NA | NA | NA | NA | 0/6 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | Frozen | 0.45817 | 0.68008 | 0.34496 | 0.88896 | 3/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | F_UU_0 | 0.65061 | 0.79976 | 0.61269 | 0.87730 | 3/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | F_UU_S | 0.60099 | 0.77867 | 0.56365 | 0.87786 | 3/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | F_UU_A | 0.57478 | 0.76456 | 0.50007 | 0.87112 | 3/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | F_G60_0 | 0.65442 | 0.80178 | 0.60782 | 0.87005 | 3/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | F_G60_S | 0.56724 | 0.76101 | 0.52232 | 0.89246 | 3/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | F_G60_A | 0.50990 | 0.72723 | 0.44335 | 0.87149 | 3/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | J_UU_0 | 0.65976 | 0.80408 | 0.63612 | 0.88157 | 3/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | J_UU_S | 0.59911 | 0.77793 | 0.57567 | 0.88354 | 3/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | J_UU_A | 0.61738 | 0.78596 | 0.54291 | 0.86200 | 3/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | J_G60_0 | 0.65369 | 0.77759 | 0.56989 | 0.86646 | 3/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | J_G60_S | 0.50699 | 0.70181 | 0.41983 | 0.88943 | 3/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | J_G60_A | 0.48169 | 0.70245 | 0.40608 | 0.86367 | 3/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | J_UU_A_top | NA | NA | NA | NA | 0/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | J_UU_A_stable | NA | NA | NA | NA | 0/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | J_UU_A_match | NA | NA | NA | NA | 0/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | Only_A | NA | NA | NA | NA | 0/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | J_UU_0_raw | NA | NA | NA | NA | 0/3 |
| SMD | smd_supp_m1 | SMD 六补充任务按源：machine-1-1 | J_UU_A_raw | NA | NA | NA | NA | 0/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | Frozen | 0.64271 | 0.79300 | 0.58219 | 0.88269 | 3/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | F_UU_0 | 0.55152 | 0.69369 | 0.47689 | 0.77567 | 3/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | F_UU_S | 0.57132 | 0.70450 | 0.49257 | 0.78705 | 3/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | F_UU_A | 0.50187 | 0.71959 | 0.41561 | 0.88701 | 3/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | F_G60_0 | 0.48629 | 0.63235 | 0.41280 | 0.76374 | 3/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | F_G60_S | 0.52633 | 0.68084 | 0.44363 | 0.78167 | 3/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | F_G60_A | 0.49844 | 0.71597 | 0.43861 | 0.91379 | 3/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | J_UU_0 | 0.71320 | 0.83366 | 0.66505 | 0.87469 | 3/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | J_UU_S | 0.69056 | 0.82236 | 0.62679 | 0.87179 | 3/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | J_UU_A | 0.45695 | 0.67805 | 0.37171 | 0.78575 | 3/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | J_G60_0 | 0.64412 | 0.79261 | 0.61240 | 0.86840 | 3/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | J_G60_S | 0.62323 | 0.78234 | 0.59412 | 0.86640 | 3/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | J_G60_A | 0.42097 | 0.65230 | 0.34398 | 0.77541 | 3/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | J_UU_A_top | NA | NA | NA | NA | 0/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | J_UU_A_stable | NA | NA | NA | NA | 0/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | J_UU_A_match | NA | NA | NA | NA | 0/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | Only_A | NA | NA | NA | NA | 0/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | J_UU_0_raw | NA | NA | NA | NA | 0/3 |
| SMD | smd_supp_m2 | SMD 六补充任务按源：machine-2-1 | J_UU_A_raw | NA | NA | NA | NA | 0/3 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | Frozen | 0.49728 | 0.69862 | 0.41119 | 0.84069 | 13/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | F_UU_0 | 0.55537 | 0.73612 | 0.49893 | 0.80633 | 13/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | F_UU_S | 0.56032 | 0.74040 | 0.49857 | 0.82275 | 13/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | F_UU_A | 0.53800 | 0.73949 | 0.45751 | 0.84456 | 13/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | F_G60_0 | 0.54020 | 0.72180 | 0.48058 | 0.81033 | 13/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | F_G60_S | 0.54126 | 0.73047 | 0.46777 | 0.83156 | 13/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | F_G60_A | 0.50276 | 0.71858 | 0.43065 | 0.85327 | 13/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | J_UU_0 | 0.58606 | 0.76622 | 0.53393 | 0.78460 | 13/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | J_UU_S | 0.58592 | 0.76723 | 0.52445 | 0.82086 | 13/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | J_UU_A | 0.54394 | 0.74007 | 0.45967 | 0.80670 | 13/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | J_G60_0 | 0.55009 | 0.73022 | 0.47454 | 0.79277 | 13/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | J_G60_S | 0.53084 | 0.71768 | 0.44908 | 0.82639 | 13/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | J_G60_A | 0.45567 | 0.67351 | 0.38501 | 0.79913 | 13/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | J_UU_A_top | 0.45744 | 0.68830 | 0.35080 | 0.73588 | 7/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | J_UU_A_stable | 0.53428 | 0.73992 | 0.46192 | 0.75020 | 7/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | J_UU_A_match | 0.44378 | 0.67752 | 0.33717 | 0.76835 | 7/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | Only_A | 0.34257 | 0.58273 | 0.26917 | 0.70671 | 7/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | J_UU_0_raw | 0.47038 | 0.66838 | 0.38845 | 0.75165 | 7/13 |
| SMD | smd_all13 | SMD 全部 13 任务等权（诊断用） | J_UU_A_raw | 0.45409 | 0.66896 | 0.38493 | 0.76450 | 7/13 |

## 4. Boiler 六方向及按源结果

| 数据集 | 范围 | 方法 | Best F1 | Macro-F1 | AUPR | AUROC | 有效/期望任务 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Boiler | boiler_all6 | Boiler 六方向等权 | Frozen | 0.35547 | 0.50459 | 0.30513 | 0.62227 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | F_UU_0 | 0.28318 | 0.39863 | 0.23642 | 0.54504 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | F_UU_S | 0.28919 | 0.42796 | 0.24005 | 0.55051 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | F_UU_A | 0.27714 | 0.41033 | 0.20978 | 0.56156 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | F_G60_0 | 0.29972 | 0.46760 | 0.23426 | 0.59513 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | F_G60_S | 0.32026 | 0.49129 | 0.27169 | 0.60634 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | F_G60_A | 0.29910 | 0.44239 | 0.22814 | 0.61189 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_0 | 0.30627 | 0.54193 | 0.24685 | 0.60493 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_S | 0.31546 | 0.51926 | 0.26827 | 0.61395 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A | 0.33749 | 0.50483 | 0.28407 | 0.61459 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_G60_0 | 0.31863 | 0.50661 | 0.25595 | 0.61031 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_G60_S | 0.34400 | 0.51542 | 0.29389 | 0.63149 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_G60_A | 0.31619 | 0.51344 | 0.24880 | 0.61996 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A_top | 0.36260 | 0.53933 | 0.30901 | 0.64346 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A_stable | 0.33088 | 0.48046 | 0.27428 | 0.58859 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A_match | 0.33377 | 0.52180 | 0.26849 | 0.62811 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | Only_A | 0.28226 | 0.41350 | 0.18671 | 0.58402 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_0_raw | 0.34748 | 0.53750 | 0.28505 | 0.60039 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A_raw | 0.32133 | 0.46194 | 0.25337 | 0.59735 | 6/6 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | Frozen | 0.47949 | 0.70698 | 0.44781 | 0.74042 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | F_UU_0 | 0.44524 | 0.70088 | 0.43529 | 0.72706 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | F_UU_S | 0.44161 | 0.69809 | 0.42948 | 0.72812 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | F_UU_A | 0.42295 | 0.64611 | 0.41149 | 0.74266 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | F_G60_0 | 0.40250 | 0.67154 | 0.33804 | 0.71122 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | F_G60_S | 0.42649 | 0.68520 | 0.41236 | 0.72291 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | F_G60_A | 0.40729 | 0.63069 | 0.37765 | 0.73726 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | J_UU_0 | 0.44224 | 0.71007 | 0.40079 | 0.67573 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | J_UU_S | 0.45529 | 0.71710 | 0.43459 | 0.69440 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | J_UU_A | 0.48605 | 0.72351 | 0.46360 | 0.72750 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | J_G60_0 | 0.39866 | 0.66864 | 0.34958 | 0.68078 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | J_G60_S | 0.46038 | 0.70060 | 0.43814 | 0.73754 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | J_G60_A | 0.45261 | 0.70161 | 0.42772 | 0.72218 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | J_UU_A_top | 0.47700 | 0.69901 | 0.44533 | 0.74435 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | J_UU_A_stable | 0.47627 | 0.70890 | 0.45371 | 0.71841 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | J_UU_A_match | 0.39841 | 0.64523 | 0.31160 | 0.71798 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | Only_A | 0.36507 | 0.62863 | 0.29451 | 0.71789 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | J_UU_0_raw | 0.49636 | 0.73578 | 0.47054 | 0.71748 | 2/2 |
| Boiler | boiler_source_1 | Boiler 按源：源 1 | J_UU_A_raw | 0.46481 | 0.71325 | 0.45543 | 0.73231 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | Frozen | 0.43980 | 0.62893 | 0.39666 | 0.69564 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | F_UU_0 | 0.25738 | 0.29164 | 0.20560 | 0.47411 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | F_UU_S | 0.27910 | 0.38260 | 0.22233 | 0.48957 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | F_UU_A | 0.26830 | 0.35101 | 0.15645 | 0.52218 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | F_G60_0 | 0.34262 | 0.48326 | 0.29235 | 0.59467 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | F_G60_S | 0.38038 | 0.54066 | 0.33034 | 0.61651 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | F_G60_A | 0.33769 | 0.45802 | 0.23529 | 0.63244 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | J_UU_0 | 0.30801 | 0.47770 | 0.25131 | 0.60138 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | J_UU_S | 0.32352 | 0.47666 | 0.28220 | 0.60879 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | J_UU_A | 0.37130 | 0.52161 | 0.30291 | 0.63458 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | J_G60_0 | 0.39071 | 0.50248 | 0.33213 | 0.63015 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | J_G60_S | 0.40521 | 0.49622 | 0.35832 | 0.63913 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | J_G60_A | 0.33694 | 0.50803 | 0.23574 | 0.64828 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | J_UU_A_top | 0.44592 | 0.59044 | 0.39422 | 0.69099 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | J_UU_A_stable | 0.36923 | 0.45573 | 0.30004 | 0.62445 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | J_UU_A_match | 0.43710 | 0.58914 | 0.39417 | 0.68054 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | Only_A | 0.33601 | 0.44287 | 0.19795 | 0.63278 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | J_UU_0_raw | 0.31902 | 0.47488 | 0.25911 | 0.52315 | 2/2 |
| Boiler | boiler_source_2 | Boiler 按源：源 2 | J_UU_A_raw | 0.35314 | 0.47152 | 0.23490 | 0.64869 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | Frozen | 0.14713 | 0.17786 | 0.07092 | 0.43074 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | F_UU_0 | 0.14692 | 0.20336 | 0.06837 | 0.43395 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | F_UU_S | 0.14687 | 0.20318 | 0.06834 | 0.43385 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | F_UU_A | 0.14015 | 0.23386 | 0.06139 | 0.41985 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | F_G60_0 | 0.15404 | 0.24799 | 0.07239 | 0.47951 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | F_G60_S | 0.15392 | 0.24802 | 0.07237 | 0.47961 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | F_G60_A | 0.15230 | 0.23847 | 0.07149 | 0.46599 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | J_UU_0 | 0.16857 | 0.43803 | 0.08844 | 0.53769 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | J_UU_S | 0.16757 | 0.36401 | 0.08800 | 0.53864 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | J_UU_A | 0.15512 | 0.26936 | 0.08570 | 0.48170 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | J_G60_0 | 0.16652 | 0.34869 | 0.08614 | 0.52000 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | J_G60_S | 0.16640 | 0.34944 | 0.08523 | 0.51781 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | J_G60_A | 0.15904 | 0.33069 | 0.08295 | 0.48941 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | J_UU_A_top | 0.16487 | 0.32853 | 0.08746 | 0.49505 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | J_UU_A_stable | 0.14715 | 0.27674 | 0.06909 | 0.42292 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | J_UU_A_match | 0.16580 | 0.33105 | 0.09970 | 0.48580 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | Only_A | 0.14571 | 0.16901 | 0.06767 | 0.40139 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | J_UU_0_raw | 0.22706 | 0.40185 | 0.12551 | 0.56053 | 2/2 |
| Boiler | boiler_source_3 | Boiler 按源：源 3 | J_UU_A_raw | 0.14603 | 0.20106 | 0.06979 | 0.41106 | 2/2 |

## 5. MSL 单列结果

| 数据集 | 范围 | 方法 | Best F1 | Macro-F1 | AUPR | AUROC | 有效/期望任务 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | Frozen | 0.41148 | 0.51033 | 0.33153 | 0.61029 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | F_UU_0 | 0.33242 | 0.31342 | 0.20730 | 0.43739 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | F_UU_S | 0.33249 | 0.31332 | 0.20732 | 0.43743 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | F_UU_A | 0.33511 | 0.33594 | 0.21849 | 0.46467 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | F_G60_0 | 0.31747 | 0.27528 | 0.18909 | 0.41764 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | F_G60_S | 0.31751 | 0.28111 | 0.18916 | 0.41812 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | F_G60_A | 0.38948 | 0.41990 | 0.29034 | 0.55102 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | J_UU_0 | 0.36543 | 0.46411 | 0.27986 | 0.55339 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | J_UU_S | 0.36530 | 0.46218 | 0.27978 | 0.55319 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | J_UU_A | 0.36534 | 0.47195 | 0.27785 | 0.56467 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | J_G60_0 | 0.37144 | 0.48939 | 0.28406 | 0.56120 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | J_G60_S | 0.37088 | 0.48830 | 0.28382 | 0.56110 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | J_G60_A | 0.36356 | 0.46830 | 0.27882 | 0.56337 | 26/26 |

## 6. 逐机收益（J_UU_A 相对 Frozen）

按任务列出 J_UU_A 的四项指标及相对 Frozen 的配对差（先种子平均再逐机）；NA 不计入均值。

| 数据集 | 源 | 目标 | J_BestF1 | J_MacroF1 | J_AUPR | J_AUROC | ΔBestF1 | ΔMacroF1 | ΔAUPR | ΔAUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMD | machine-1-1 | machine-1-2 | 0.45889 | 0.70364 | 0.33699 | 0.82555 | 0.17913 | 0.09995 | 0.15196 | 0.03430 |
| SMD | machine-1-1 | machine-1-3 | 0.58208 | 0.76816 | 0.44578 | 0.82467 | 0.07146 | 0.04700 | 0.10606 | -0.03808 |
| SMD | machine-1-1 | machine-1-4 | 0.58238 | 0.76759 | 0.48550 | 0.89495 | 0.11484 | 0.06448 | 0.16254 | 0.06064 |
| SMD | machine-1-1 | machine-1-5 | 0.37053 | 0.66982 | 0.21568 | 0.81787 | 0.20381 | 0.14476 | 0.13727 | 0.05694 |
| SMD | machine-1-1 | machine-1-6 | 0.79192 | 0.86241 | 0.82261 | 0.84300 | -0.08060 | -0.04888 | -0.07854 | -0.09978 |
| SMD | machine-1-1 | machine-1-7 | 0.71417 | 0.83478 | 0.67274 | 0.76457 | 0.07721 | 0.05290 | 0.07618 | -0.10736 |
| SMD | machine-1-1 | machine-1-8 | 0.34832 | 0.62251 | 0.25250 | 0.57322 | 0.12043 | 0.20587 | 0.11237 | 0.02320 |
| Boiler | 1 | 2 | 0.11079 | 0.52382 | 0.07182 | 0.54737 | 0.01791 | 0.03536 | 0.01496 | -0.01646 |
| Boiler | 1 | 3 | 0.86131 | 0.92320 | 0.85538 | 0.90763 | -0.00479 | -0.00230 | 0.01661 | -0.00938 |
| Boiler | 2 | 1 | 0.23425 | 0.31744 | 0.11856 | 0.49682 | -0.01738 | -0.14368 | -0.01988 | -0.06364 |
| Boiler | 2 | 3 | 0.50834 | 0.72578 | 0.48725 | 0.77234 | -0.11962 | -0.07095 | -0.16762 | -0.05848 |
| Boiler | 3 | 1 | 0.24352 | 0.47787 | 0.14302 | 0.57262 | 0.01566 | 0.16640 | 0.02734 | 0.09635 |
| Boiler | 3 | 2 | 0.06672 | 0.06084 | 0.02838 | 0.39077 | 0.00033 | 0.01659 | 0.00223 | 0.00556 |
| MSL | F-5 | C-1 | 0.35941 | 0.32232 | 0.35861 | 0.53712 | -0.01629 | -0.04213 | -0.00518 | -0.01251 |
| MSL | F-5 | C-2 | 0.31208 | 0.25606 | 0.25514 | 0.51253 | -0.08815 | -0.28169 | -0.07538 | -0.07482 |
| MSL | F-5 | D-14 | 0.36003 | 0.46885 | 0.26760 | 0.61389 | -0.17843 | -0.23202 | -0.19927 | -0.14932 |
| MSL | F-5 | D-15 | 0.49276 | 0.29095 | 0.33865 | 0.50037 | 0.00630 | -0.00327 | 0.02965 | 0.03729 |
| MSL | F-5 | D-16 | 0.53368 | 0.28868 | 0.38176 | 0.49780 | -0.03648 | -0.20790 | -0.03511 | -0.07063 |
| MSL | F-5 | F-4 | 0.12137 | 0.43201 | 0.05266 | 0.52054 | -0.03881 | -0.09593 | -0.02508 | -0.01154 |
| MSL | F-5 | F-7 | 0.25445 | 0.16097 | 0.11428 | 0.38519 | -0.06140 | -0.27202 | -0.09535 | -0.21687 |
| MSL | F-5 | F-8 | 0.38215 | 0.30506 | 0.26528 | 0.54205 | -0.06415 | -0.12723 | -0.07221 | -0.02582 |
| MSL | F-5 | M-1 | 0.70079 | 0.38564 | 0.50548 | 0.46769 | -0.01044 | -0.05585 | -0.02957 | -0.02623 |
| MSL | F-5 | M-2 | 0.69758 | 0.34859 | 0.53851 | 0.48958 | -0.00876 | -0.11427 | -0.06976 | -0.10241 |
| MSL | F-5 | M-3 | 0.37955 | 0.57762 | 0.27025 | 0.61547 | 0.00632 | -0.04259 | -0.07495 | 0.01582 |
| MSL | F-5 | M-4 | 0.32848 | 0.41768 | 0.19706 | 0.53111 | -0.04961 | -0.05876 | -0.13192 | -0.05646 |
| MSL | F-5 | M-5 | 0.38267 | 0.59463 | 0.32524 | 0.56956 | 0.03512 | 0.12997 | 0.02645 | 0.00114 |
| MSL | F-5 | M-6 | 0.45937 | 0.69652 | 0.36321 | 0.65401 | -0.19151 | -0.11139 | -0.27350 | -0.10716 |
| MSL | F-5 | M-7 | 0.35032 | 0.61773 | 0.31365 | 0.61084 | -0.05737 | -0.05659 | -0.10717 | -0.11130 |
| MSL | F-5 | P-10 | 0.22561 | 0.59215 | 0.11527 | 0.64509 | -0.17130 | -0.08975 | -0.13604 | -0.20535 |
| MSL | F-5 | P-11 | 0.28947 | 0.56704 | 0.25081 | 0.56002 | 0.00070 | 0.12104 | 0.01382 | 0.03247 |
| MSL | F-5 | P-14 | 0.26928 | 0.61215 | 0.13797 | 0.65026 | -0.11034 | -0.05599 | -0.09201 | -0.12542 |
| MSL | F-5 | P-15 | 0.19234 | 0.41501 | 0.10291 | 0.54206 | 0.05355 | -0.00716 | 0.05221 | -0.04489 |
| MSL | F-5 | S-2 | 0.29554 | 0.62094 | 0.17349 | 0.53983 | -0.19156 | -0.10329 | -0.30198 | -0.29885 |
| MSL | F-5 | T-12 | 0.30351 | 0.62431 | 0.29584 | 0.64179 | 0.00374 | 0.00661 | 0.08834 | 0.10805 |
| MSL | F-5 | T-13 | 0.34541 | 0.44105 | 0.27933 | 0.54876 | 0.01557 | 0.23702 | 0.02545 | 0.02306 |
| MSL | F-5 | T-4 | 0.17730 | 0.30033 | 0.08236 | 0.55779 | 0.02784 | 0.11619 | 0.02193 | 0.17719 |
| MSL | F-5 | T-5 | 0.32905 | 0.63724 | 0.28739 | 0.71779 | -0.06267 | -0.03813 | -0.06360 | -0.04982 |
| MSL | F-5 | T-8 | 0.41531 | 0.59813 | 0.36165 | 0.63951 | 0.06511 | 0.41817 | 0.17303 | 0.21877 |
| MSL | F-5 | T-9 | 0.54141 | 0.69891 | 0.58966 | 0.59072 | -0.07662 | -0.03099 | -0.03846 | -0.11048 |

任务级均值见 [machines.csv](machines.csv)。

## 7. SMD 六补充任务按源拆分与增量反转

六补充任务按源拆为 machine-1-1 与 machine-2-1；下表列出非空配对差及两源符号是否反转。完整见 [reversals.csv](reversals.csv)。

### 7.1 best_f1

| 类型 | 对照 | 处理 | 参照 | 源 m1-1 Δ | 源 m2-1 Δ | 源间差 | 符号翻转 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| interaction | interaction::path_x_pool::0 | interaction | zero | -0.00987 | -0.00385 | -0.00603 | 否 |
| interaction | interaction::path_x_pool::A | interaction | zero | -0.07081 | -0.03255 | -0.03826 | 否 |
| interaction | interaction::path_x_pool::S | interaction | zero | -0.05836 | -0.02235 | -0.03601 | 否 |
| interaction | interaction::path_x_protect::G60_A | interaction | zero | -0.02749 | -0.23530 | 0.20782 | 否 |
| interaction | interaction::path_x_protect::G60_S | interaction | zero | -0.05952 | -0.06093 | 0.00142 | 否 |
| interaction | interaction::path_x_protect::UU_A | interaction | zero | 0.03345 | -0.20660 | 0.24005 | 是 |
| interaction | interaction::path_x_protect::UU_S | interaction | zero | -0.01103 | -0.04243 | 0.03140 | 否 |
| interaction | interaction::pool_x_A::F | interaction | zero | -0.06868 | 0.06181 | -0.13050 | 是 |
| interaction | interaction::pool_x_A::J | interaction | zero | -0.12962 | 0.03310 | -0.16272 | 是 |
| interaction | interaction::pool_x_S::F | interaction | zero | -0.03755 | 0.02025 | -0.05780 | 是 |
| interaction | interaction::pool_x_S::J | interaction | zero | -0.08604 | 0.00174 | -0.08778 | 是 |
| simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | -0.14452 | 0.01215 | -0.15667 | 是 |
| simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | -0.07583 | -0.04966 | -0.02617 | 否 |
| simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | -0.17200 | -0.22315 | 0.05115 | 否 |
| simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | -0.04238 | -0.25625 | 0.21387 | 否 |
| simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | 0.00380 | -0.06523 | 0.06904 | 是 |
| simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | -0.06488 | -0.00342 | -0.06146 | 否 |
| simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | -0.03375 | -0.04499 | 0.01124 | 否 |
| simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | -0.00607 | -0.06908 | 0.06301 | 否 |
| simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | -0.13569 | -0.03598 | -0.09972 | 否 |
| simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | -0.09211 | -0.06734 | -0.02477 | 否 |
| simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | -0.00073 | 0.15783 | -0.15856 | 是 |
| simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | -0.02821 | -0.07747 | 0.04926 | 否 |
| simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | -0.06024 | 0.09690 | -0.15714 | 是 |
| simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | 0.00915 | 0.16168 | -0.15253 | 否 |
| simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | 0.04260 | -0.04492 | 0.08752 | 是 |
| simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | -0.00188 | 0.11925 | -0.12113 | 是 |
| simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | -0.08718 | 0.04004 | -0.12722 | 是 |
| simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | -0.04963 | 0.01979 | -0.06942 | 是 |
| simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | -0.14670 | -0.02090 | -0.12580 | 否 |
| simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | -0.06066 | -0.02264 | -0.03802 | 否 |
| vs_frozen | vs_Frozen::F_G60_0 | F_G60_0 | Frozen | 0.19624 | -0.15642 | 0.35267 | 是 |
| vs_frozen | vs_Frozen::F_G60_A | F_G60_A | Frozen | 0.05173 | -0.14427 | 0.19600 | 是 |
| vs_frozen | vs_Frozen::F_G60_S | F_G60_S | Frozen | 0.10906 | -0.11638 | 0.22545 | 是 |
| vs_frozen | vs_Frozen::F_UU_0 | F_UU_0 | Frozen | 0.19244 | -0.09119 | 0.28363 | 是 |
| vs_frozen | vs_Frozen::F_UU_A | F_UU_A | Frozen | 0.11661 | -0.14085 | 0.25746 | 是 |
| vs_frozen | vs_Frozen::F_UU_S | F_UU_S | Frozen | 0.14281 | -0.07140 | 0.21421 | 是 |
| vs_frozen | vs_Frozen::J_G60_0 | J_G60_0 | Frozen | 0.19552 | 0.00141 | 0.19411 | 否 |
| vs_frozen | vs_Frozen::J_G60_A | J_G60_A | Frozen | 0.02351 | -0.22174 | 0.24525 | 是 |
| vs_frozen | vs_Frozen::J_G60_S | J_G60_S | Frozen | 0.04882 | -0.01949 | 0.06831 | 是 |
| vs_frozen | vs_Frozen::J_UU_0 | J_UU_0 | Frozen | 0.20159 | 0.07049 | 0.13110 | 否 |
| vs_frozen | vs_Frozen::J_UU_A | J_UU_A | Frozen | 0.15921 | -0.18576 | 0.34497 | 是 |
| vs_frozen | vs_Frozen::J_UU_S | J_UU_S | Frozen | 0.14093 | 0.04785 | 0.09308 | 否 |

### 7.2 macro_f1

| 类型 | 对照 | 处理 | 参照 | 源 m1-1 Δ | 源 m2-1 Δ | 源间差 | 符号翻转 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| interaction | interaction::path_x_pool::0 | interaction | zero | -0.02851 | 0.02029 | -0.04879 | 是 |
| interaction | interaction::path_x_pool::A | interaction | zero | -0.04617 | -0.02213 | -0.02404 | 否 |
| interaction | interaction::path_x_pool::S | interaction | zero | -0.05848 | -0.01636 | -0.04212 | 否 |
| interaction | interaction::path_x_protect::G60_A | interaction | zero | -0.00059 | -0.22393 | 0.22334 | 否 |
| interaction | interaction::path_x_protect::G60_S | interaction | zero | -0.03502 | -0.05875 | 0.02373 | 否 |
| interaction | interaction::path_x_protect::UU_A | interaction | zero | 0.01708 | -0.18151 | 0.19859 | 是 |
| interaction | interaction::path_x_protect::UU_S | interaction | zero | -0.00505 | -0.02211 | 0.01706 | 否 |
| interaction | interaction::pool_x_A::F | interaction | zero | -0.03934 | 0.05771 | -0.09705 | 是 |
| interaction | interaction::pool_x_A::J | interaction | zero | -0.05701 | 0.01529 | -0.07230 | 是 |
| interaction | interaction::pool_x_S::F | interaction | zero | -0.01966 | 0.03768 | -0.05734 | 是 |
| interaction | interaction::pool_x_S::J | interaction | zero | -0.04963 | 0.00103 | -0.05067 | 是 |
| simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | -0.07454 | 0.08362 | -0.15816 | 是 |
| simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | -0.03520 | 0.02591 | -0.06111 | 是 |
| simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | -0.07513 | -0.14031 | 0.06518 | 否 |
| simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | -0.01813 | -0.15561 | 0.13748 | 否 |
| simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | 0.00201 | -0.06134 | 0.06335 | 是 |
| simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | -0.03733 | -0.00363 | -0.03370 | 否 |
| simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | -0.01765 | -0.02366 | 0.00601 | 否 |
| simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | -0.02650 | -0.04105 | 0.01455 | 否 |
| simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | -0.08350 | -0.02576 | -0.05774 | 否 |
| simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | -0.07613 | -0.04002 | -0.03611 | 否 |
| simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | -0.02419 | 0.16026 | -0.18445 | 是 |
| simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | -0.02478 | -0.06367 | 0.03889 | 否 |
| simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | -0.05921 | 0.10151 | -0.16072 | 是 |
| simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | 0.00432 | 0.13997 | -0.13565 | 否 |
| simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | 0.02139 | -0.04154 | 0.06293 | 是 |
| simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | -0.00073 | 0.11786 | -0.11860 | 是 |
| simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | -0.04076 | 0.04849 | -0.08925 | 是 |
| simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | -0.02110 | 0.01081 | -0.03191 | 是 |
| simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | -0.07578 | -0.01027 | -0.06552 | 否 |
| simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | -0.02615 | -0.01130 | -0.01485 | 否 |
| vs_frozen | vs_Frozen::F_G60_0 | F_G60_0 | Frozen | 0.12169 | -0.16065 | 0.28235 | 是 |
| vs_frozen | vs_Frozen::F_G60_A | F_G60_A | Frozen | 0.04715 | -0.07704 | 0.12418 | 是 |
| vs_frozen | vs_Frozen::F_G60_S | F_G60_S | Frozen | 0.08093 | -0.11217 | 0.19310 | 是 |
| vs_frozen | vs_Frozen::F_UU_0 | F_UU_0 | Frozen | 0.11968 | -0.09932 | 0.21900 | 是 |
| vs_frozen | vs_Frozen::F_UU_A | F_UU_A | Frozen | 0.08448 | -0.07341 | 0.15789 | 是 |
| vs_frozen | vs_Frozen::F_UU_S | F_UU_S | Frozen | 0.09858 | -0.08851 | 0.18709 | 是 |
| vs_frozen | vs_Frozen::J_G60_0 | J_G60_0 | Frozen | 0.09751 | -0.00039 | 0.09790 | 是 |
| vs_frozen | vs_Frozen::J_G60_A | J_G60_A | Frozen | 0.02237 | -0.14071 | 0.16308 | 是 |
| vs_frozen | vs_Frozen::J_G60_S | J_G60_S | Frozen | 0.02172 | -0.01066 | 0.03238 | 是 |
| vs_frozen | vs_Frozen::J_UU_0 | J_UU_0 | Frozen | 0.12400 | 0.04066 | 0.08334 | 否 |
| vs_frozen | vs_Frozen::J_UU_A | J_UU_A | Frozen | 0.10587 | -0.11495 | 0.22082 | 是 |
| vs_frozen | vs_Frozen::J_UU_S | J_UU_S | Frozen | 0.09785 | 0.02936 | 0.06849 | 否 |

### 7.3 ap

| 类型 | 对照 | 处理 | 参照 | 源 m1-1 Δ | 源 m2-1 Δ | 源间差 | 符号翻转 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| interaction | interaction::path_x_pool::0 | interaction | zero | -0.06136 | 0.01143 | -0.07279 | 是 |
| interaction | interaction::path_x_pool::A | interaction | zero | -0.08012 | -0.05073 | -0.02939 | 否 |
| interaction | interaction::path_x_pool::S | interaction | zero | -0.11451 | 0.01627 | -0.13078 | 是 |
| interaction | interaction::path_x_protect::G60_A | interaction | zero | 0.00066 | -0.29422 | 0.29488 | 是 |
| interaction | interaction::path_x_protect::G60_S | interaction | zero | -0.06455 | -0.04910 | -0.01545 | 否 |
| interaction | interaction::path_x_protect::UU_A | interaction | zero | 0.01941 | -0.23207 | 0.25148 | 是 |
| interaction | interaction::path_x_protect::UU_S | interaction | zero | -0.01140 | -0.05394 | 0.04254 | 否 |
| interaction | interaction::pool_x_A::F | interaction | zero | -0.05185 | 0.08708 | -0.13893 | 是 |
| interaction | interaction::pool_x_A::J | interaction | zero | -0.07060 | 0.02493 | -0.09553 | 是 |
| interaction | interaction::pool_x_S::F | interaction | zero | -0.03646 | 0.01514 | -0.05160 | 是 |
| interaction | interaction::pool_x_S::J | interaction | zero | -0.08961 | 0.01998 | -0.10959 | 是 |
| simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | -0.16447 | 0.02581 | -0.19027 | 是 |
| simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | -0.11262 | -0.06128 | -0.05134 | 否 |
| simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | -0.16381 | -0.26841 | 0.10461 | 否 |
| simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | -0.09320 | -0.29334 | 0.20014 | 否 |
| simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | -0.00487 | -0.06408 | 0.05921 | 否 |
| simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | -0.05672 | 0.02300 | -0.07972 | 是 |
| simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | -0.04133 | -0.04894 | 0.00761 | 否 |
| simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | -0.06623 | -0.05266 | -0.01357 | 否 |
| simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | -0.13683 | -0.02773 | -0.10911 | 否 |
| simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | -0.15584 | -0.03267 | -0.12317 | 否 |
| simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | -0.03793 | 0.19959 | -0.23752 | 是 |
| simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | -0.03728 | -0.09463 | 0.05735 | 否 |
| simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | -0.10249 | 0.15049 | -0.25297 | 是 |
| simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | 0.02343 | 0.18817 | -0.16474 | 否 |
| simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | 0.04284 | -0.04390 | 0.08674 | 是 |
| simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | 0.01203 | 0.13422 | -0.12219 | 否 |
| simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | -0.08550 | 0.03082 | -0.11632 | 是 |
| simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | -0.04904 | 0.01568 | -0.06472 | 是 |
| simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | -0.15005 | -0.01828 | -0.13177 | 否 |
| simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | -0.06044 | -0.03826 | -0.02218 | 否 |
| vs_frozen | vs_Frozen::F_G60_0 | F_G60_0 | Frozen | 0.26286 | -0.16939 | 0.43225 | 是 |
| vs_frozen | vs_Frozen::F_G60_A | F_G60_A | Frozen | 0.09839 | -0.14358 | 0.24197 | 是 |
| vs_frozen | vs_Frozen::F_G60_S | F_G60_S | Frozen | 0.17736 | -0.13856 | 0.31592 | 是 |
| vs_frozen | vs_Frozen::F_UU_0 | F_UU_0 | Frozen | 0.26773 | -0.10531 | 0.37303 | 是 |
| vs_frozen | vs_Frozen::F_UU_A | F_UU_A | Frozen | 0.15511 | -0.16658 | 0.32169 | 是 |
| vs_frozen | vs_Frozen::F_UU_S | F_UU_S | Frozen | 0.21869 | -0.08962 | 0.30831 | 是 |
| vs_frozen | vs_Frozen::J_G60_0 | J_G60_0 | Frozen | 0.22493 | 0.03021 | 0.19472 | 否 |
| vs_frozen | vs_Frozen::J_G60_A | J_G60_A | Frozen | 0.06112 | -0.23821 | 0.29933 | 是 |
| vs_frozen | vs_Frozen::J_G60_S | J_G60_S | Frozen | 0.07487 | 0.01193 | 0.06295 | 否 |
| vs_frozen | vs_Frozen::J_UU_0 | J_UU_0 | Frozen | 0.29116 | 0.08286 | 0.20829 | 否 |
| vs_frozen | vs_Frozen::J_UU_A | J_UU_A | Frozen | 0.19795 | -0.21048 | 0.40843 | 是 |
| vs_frozen | vs_Frozen::J_UU_S | J_UU_S | Frozen | 0.23071 | 0.04460 | 0.18611 | 否 |

### 7.4 auroc

| 类型 | 对照 | 处理 | 参照 | 源 m1-1 Δ | 源 m2-1 Δ | 源间差 | 符号翻转 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| interaction | interaction::path_x_pool::0 | interaction | zero | -0.00785 | 0.00563 | -0.01348 | 是 |
| interaction | interaction::path_x_pool::A | interaction | zero | 0.00129 | -0.03712 | 0.03841 | 是 |
| interaction | interaction::path_x_pool::S | interaction | zero | -0.00872 | -0.00001 | -0.00871 | 否 |
| interaction | interaction::path_x_protect::G60_A | interaction | zero | -0.00423 | -0.24304 | 0.23880 | 否 |
| interaction | interaction::path_x_protect::G60_S | interaction | zero | 0.00055 | -0.01991 | 0.02047 | 是 |
| interaction | interaction::path_x_protect::UU_A | interaction | zero | -0.01338 | -0.20028 | 0.18691 | 否 |
| interaction | interaction::path_x_protect::UU_S | interaction | zero | 0.00142 | -0.01427 | 0.01570 | 是 |
| interaction | interaction::pool_x_A::F | interaction | zero | 0.00762 | 0.03871 | -0.03109 | 否 |
| interaction | interaction::pool_x_A::J | interaction | zero | 0.01676 | -0.00405 | 0.02081 | 是 |
| interaction | interaction::pool_x_S::F | interaction | zero | 0.02185 | 0.00655 | 0.01530 | 否 |
| interaction | interaction::pool_x_S::J | interaction | zero | 0.02098 | 0.00091 | 0.02008 | 否 |
| simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | 0.00143 | 0.15005 | -0.14861 | 否 |
| simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | -0.00619 | 0.11134 | -0.11753 | 是 |
| simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | -0.00280 | -0.09299 | 0.09019 | 否 |
| simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | -0.01956 | -0.08894 | 0.06938 | 否 |
| simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | -0.00725 | -0.01193 | 0.00468 | 否 |
| simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | 0.00037 | 0.02678 | -0.02641 | 否 |
| simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | 0.01460 | -0.00538 | 0.01998 | 是 |
| simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | -0.01510 | -0.00630 | -0.00880 | 否 |
| simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | 0.00166 | -0.01034 | 0.01200 | 是 |
| simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | 0.00588 | -0.00539 | 0.01127 | 是 |
| simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | -0.00359 | 0.10465 | -0.10824 | 是 |
| simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | -0.00782 | -0.13838 | 0.13056 | 否 |
| simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | -0.00303 | 0.08474 | -0.08777 | 是 |
| simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | 0.00426 | 0.09902 | -0.09476 | 否 |
| simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | -0.00911 | -0.10126 | 0.09215 | 否 |
| simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | 0.00568 | 0.08475 | -0.07906 | 否 |
| simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | 0.02241 | 0.01792 | 0.00449 | 否 |
| simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | 0.00056 | 0.01137 | -0.01082 | 否 |
| simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | 0.02296 | -0.00199 | 0.02496 | 是 |
| simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | 0.00198 | -0.00290 | 0.00488 | 是 |
| vs_frozen | vs_Frozen::F_G60_0 | F_G60_0 | Frozen | -0.01891 | -0.11894 | 0.10003 | 否 |
| vs_frozen | vs_Frozen::F_G60_A | F_G60_A | Frozen | -0.01747 | 0.03111 | -0.04858 | 是 |
| vs_frozen | vs_Frozen::F_G60_S | F_G60_S | Frozen | 0.00350 | -0.10102 | 0.10452 | 是 |
| vs_frozen | vs_Frozen::F_UU_0 | F_UU_0 | Frozen | -0.01166 | -0.10701 | 0.09536 | 否 |
| vs_frozen | vs_Frozen::F_UU_A | F_UU_A | Frozen | -0.01784 | 0.00433 | -0.02217 | 是 |
| vs_frozen | vs_Frozen::F_UU_S | F_UU_S | Frozen | -0.01110 | -0.09564 | 0.08454 | 否 |
| vs_frozen | vs_Frozen::J_G60_0 | J_G60_0 | Frozen | -0.02250 | -0.01429 | -0.00821 | 否 |
| vs_frozen | vs_Frozen::J_G60_A | J_G60_A | Frozen | -0.02529 | -0.10728 | 0.08198 | 否 |
| vs_frozen | vs_Frozen::J_G60_S | J_G60_S | Frozen | 0.00047 | -0.01628 | 0.01675 | 是 |
| vs_frozen | vs_Frozen::J_UU_0 | J_UU_0 | Frozen | -0.00740 | -0.00799 | 0.00060 | 否 |
| vs_frozen | vs_Frozen::J_UU_A | J_UU_A | Frozen | -0.02696 | -0.09694 | 0.06998 | 否 |
| vs_frozen | vs_Frozen::J_UU_S | J_UU_S | Frozen | -0.00542 | -0.01089 | 0.00548 | 否 |

## 8. 配对消融与全对照

所有配对行的完整范围、逐对差值、逐任务剔除见 [paired.csv](paired.csv)、[paired_pairs.csv](paired_pairs.csv)、[paired_leaveout.csv](paired_leaveout.csv)。以下展示主范围的逐机胜负、种子翻转、最差机退化与留一范围。

### 8.1 对 Frozen 基线

| 数据集 | 方法 | 指标 | Δ均值 | 胜/平/负(机) | 种子翻转 | 最差机Δ | 留一最小 | 留一最大 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMD | F_UU_0 | best_f1 | 0.06448 | 5/0/2 | 否 | -0.14487 | 0.02663 | 0.09938 |
| SMD | F_UU_S | best_f1 | 0.08646 | 6/0/1 | 否 | -0.06545 | 0.06776 | 0.11177 |
| SMD | F_UU_A | best_f1 | 0.08601 | 6/0/1 | 否 | -0.06726 | 0.07010 | 0.11155 |
| SMD | F_G60_0 | best_f1 | 0.06264 | 5/0/2 | 否 | -0.15760 | 0.01997 | 0.09934 |
| SMD | F_G60_S | best_f1 | 0.08482 | 5/0/2 | 否 | -0.05791 | 0.06512 | 0.10860 |
| SMD | F_G60_A | best_f1 | 0.04983 | 3/0/4 | 否 | -0.06695 | 0.02457 | 0.06929 |
| SMD | J_UU_0 | best_f1 | 0.04826 | 4/0/3 | 否 | -0.21106 | 0.00963 | 0.09148 |
| SMD | J_UU_S | best_f1 | 0.08371 | 6/0/1 | 否 | -0.09797 | 0.06253 | 0.11399 |
| SMD | J_UU_A | best_f1 | 0.09804 | 6/0/1 | 否 | -0.08060 | 0.08041 | 0.12781 |
| SMD | J_G60_0 | best_f1 | 0.01368 | 3/0/4 | 是 | -0.09929 | -0.01132 | 0.03251 |
| SMD | J_G60_S | best_f1 | 0.04975 | 6/0/1 | 否 | -0.09938 | 0.02771 | 0.07460 |
| SMD | J_G60_A | best_f1 | 0.00767 | 4/0/3 | 是 | -0.11315 | -0.00934 | 0.02780 |
| SMD | J_UU_A_top | best_f1 | 0.00573 | 5/0/2 | 是 | -0.08833 | -0.00350 | 0.02140 |
| SMD | J_UU_A_stable | best_f1 | 0.08256 | 5/0/2 | 否 | -0.08104 | 0.06221 | 0.10983 |
| SMD | J_UU_A_match | best_f1 | -0.00794 | 3/0/4 | 是 | -0.04863 | -0.01810 | -0.00116 |
| SMD | Only_A | best_f1 | -0.10914 | 2/0/5 | 否 | -0.27020 | -0.13326 | -0.08230 |
| SMD | J_UU_0_raw | best_f1 | 0.01867 | 5/0/2 | 否 | -0.06154 | 0.01004 | 0.03204 |
| SMD | J_UU_A_raw | best_f1 | 0.00238 | 5/0/2 | 是 | -0.07829 | -0.00799 | 0.01582 |
| SMD | F_UU_0 | macro_f1 | 0.06092 | 5/0/2 | 否 | -0.08983 | 0.03313 | 0.08604 |
| SMD | F_UU_S | macro_f1 | 0.07327 | 6/0/1 | 否 | -0.03971 | 0.05129 | 0.09210 |
| SMD | F_UU_A | macro_f1 | 0.07115 | 6/0/1 | 否 | -0.04152 | 0.05150 | 0.08993 |
| SMD | F_G60_0 | macro_f1 | 0.05974 | 5/0/2 | 否 | -0.09298 | 0.03013 | 0.08519 |
| SMD | F_G60_S | macro_f1 | 0.07253 | 6/0/1 | 否 | -0.03827 | 0.04712 | 0.09100 |
| SMD | F_G60_A | macro_f1 | 0.04987 | 3/0/4 | 否 | -0.04820 | 0.02237 | 0.06622 |
| SMD | J_UU_0 | macro_f1 | 0.05497 | 5/0/2 | 否 | -0.13400 | 0.02911 | 0.08647 |
| SMD | J_UU_S | macro_f1 | 0.07289 | 6/0/1 | 否 | -0.06005 | 0.05085 | 0.09505 |
| SMD | J_UU_A | macro_f1 | 0.08087 | 6/0/1 | 否 | -0.04888 | 0.06004 | 0.10249 |
| SMD | J_G60_0 | macro_f1 | 0.01707 | 3/0/4 | 是 | -0.08246 | 0.00383 | 0.03366 |
| SMD | J_G60_S | macro_f1 | 0.03066 | 6/0/1 | 是 | -0.08303 | 0.01878 | 0.04961 |
| SMD | J_G60_A | macro_f1 | 0.00407 | 4/0/3 | 是 | -0.09426 | -0.00768 | 0.02046 |
| SMD | J_UU_A_top | macro_f1 | 0.02219 | 5/0/2 | 否 | -0.05436 | 0.00741 | 0.03494 |
| SMD | J_UU_A_stable | macro_f1 | 0.07380 | 6/0/1 | 否 | -0.04916 | 0.05028 | 0.09430 |
| SMD | J_UU_A_match | macro_f1 | 0.01140 | 2/0/5 | 否 | -0.03251 | -0.00876 | 0.01872 |
| SMD | Only_A | macro_f1 | -0.08339 | 2/0/5 | 否 | -0.22844 | -0.10884 | -0.05921 |
| SMD | J_UU_0_raw | macro_f1 | 0.00226 | 4/0/3 | 是 | -0.04900 | -0.00533 | 0.01080 |
| SMD | J_UU_A_raw | macro_f1 | 0.00285 | 4/0/3 | 是 | -0.04372 | -0.00676 | 0.01061 |
| SMD | F_UU_0 | ap | 0.09335 | 6/0/1 | 否 | -0.09721 | 0.07282 | 0.12511 |
| SMD | F_UU_S | ap | 0.10697 | 6/0/1 | 否 | -0.05224 | 0.08577 | 0.13351 |
| SMD | F_UU_A | ap | 0.09094 | 6/0/1 | 否 | -0.05439 | 0.07910 | 0.11517 |
| SMD | F_G60_0 | ap | 0.08880 | 5/0/2 | 否 | -0.10859 | 0.06368 | 0.12170 |
| SMD | F_G60_S | ap | 0.08846 | 6/0/1 | 否 | -0.04641 | 0.07405 | 0.11094 |
| SMD | F_G60_A | ap | 0.05551 | 4/0/3 | 否 | -0.07158 | 0.03249 | 0.07669 |
| SMD | J_UU_0 | ap | 0.06765 | 6/0/1 | 否 | -0.18999 | 0.03831 | 0.11060 |
| SMD | J_UU_S | ap | 0.09235 | 6/0/1 | 否 | -0.09001 | 0.07462 | 0.12274 |
| SMD | J_UU_A | ap | 0.09540 | 6/0/1 | 否 | -0.07854 | 0.08422 | 0.12440 |
| SMD | J_G60_0 | ap | 0.00832 | 4/0/3 | 是 | -0.23505 | -0.01481 | 0.04888 |
| SMD | J_G60_S | ap | 0.03317 | 6/0/1 | 是 | -0.23496 | 0.01427 | 0.07786 |
| SMD | J_G60_A | ap | 0.02728 | 6/0/1 | 是 | -0.22061 | 0.01247 | 0.06860 |
| SMD | J_UU_A_top | ap | -0.01548 | 3/0/4 | 否 | -0.10192 | -0.02666 | -0.00108 |
| SMD | J_UU_A_stable | ap | 0.09564 | 6/0/1 | 否 | -0.08115 | 0.08405 | 0.12511 |
| SMD | J_UU_A_match | ap | -0.02911 | 2/0/5 | 是 | -0.10485 | -0.04025 | -0.01649 |
| SMD | Only_A | ap | -0.09711 | 2/0/5 | 否 | -0.31386 | -0.11878 | -0.06099 |
| SMD | J_UU_0_raw | ap | 0.02217 | 5/0/2 | 否 | -0.06563 | 0.00832 | 0.03680 |
| SMD | J_UU_A_raw | ap | 0.01865 | 5/0/2 | 否 | -0.01965 | 0.01034 | 0.02503 |
| SMD | F_UU_0 | auroc | -0.01295 | 3/0/4 | 是 | -0.12619 | -0.04063 | 0.00593 |
| SMD | F_UU_S | auroc | 0.01243 | 4/0/3 | 是 | -0.08957 | -0.00976 | 0.02943 |
| SMD | F_UU_A | auroc | 0.01298 | 4/0/3 | 是 | -0.06263 | -0.00928 | 0.02558 |
| SMD | F_G60_0 | auroc | 0.00270 | 3/0/4 | 是 | -0.12455 | -0.02350 | 0.02391 |
| SMD | F_G60_S | auroc | 0.02485 | 5/0/2 | 否 | -0.09575 | 0.00419 | 0.04495 |
| SMD | F_G60_A | auroc | 0.01753 | 4/0/3 | 是 | -0.09338 | -0.00203 | 0.03601 |
| SMD | J_UU_0 | auroc | -0.09756 | 2/0/5 | 否 | -0.21356 | -0.12666 | -0.07823 |
| SMD | J_UU_S | auroc | -0.02982 | 3/0/4 | 否 | -0.12724 | -0.04698 | -0.01359 |
| SMD | J_UU_A | auroc | -0.01002 | 4/0/3 | 否 | -0.10736 | -0.02180 | 0.00620 |
| SMD | J_G60_0 | auroc | -0.07323 | 1/0/6 | 否 | -0.13628 | -0.08755 | -0.06272 |
| SMD | J_G60_S | auroc | -0.01976 | 3/0/4 | 是 | -0.08239 | -0.02758 | -0.00933 |
| SMD | J_G60_A | auroc | -0.02035 | 4/0/3 | 是 | -0.08731 | -0.02969 | -0.00920 |
| SMD | J_UU_A_top | auroc | -0.06611 | 1/0/6 | 否 | -0.14012 | -0.07927 | -0.05378 |
| SMD | J_UU_A_stable | auroc | -0.05179 | 3/0/4 | 否 | -0.17543 | -0.06994 | -0.03119 |
| SMD | J_UU_A_match | auroc | -0.03365 | 1/0/6 | 否 | -0.07628 | -0.04265 | -0.02655 |
| SMD | Only_A | auroc | -0.09529 | 0/0/7 | 否 | -0.20597 | -0.11038 | -0.07684 |
| SMD | J_UU_0_raw | auroc | -0.05035 | 1/0/6 | 否 | -0.14145 | -0.06128 | -0.03517 |
| SMD | J_UU_A_raw | auroc | -0.03750 | 1/0/6 | 否 | -0.10807 | -0.04686 | -0.02574 |
| Boiler | F_UU_0 | best_f1 | -0.07229 | 2/0/4 | 否 | -0.31438 | -0.09122 | -0.02388 |
| Boiler | F_UU_S | best_f1 | -0.06628 | 2/0/4 | 否 | -0.27129 | -0.08273 | -0.02528 |
| Boiler | F_UU_A | best_f1 | -0.07834 | 1/0/5 | 否 | -0.29650 | -0.09423 | -0.03470 |
| Boiler | F_G60_0 | best_f1 | -0.05575 | 3/0/3 | 否 | -0.16149 | -0.06873 | -0.03460 |
| Boiler | F_G60_S | best_f1 | -0.03521 | 3/0/3 | 否 | -0.11299 | -0.04404 | -0.01965 |
| Boiler | F_G60_A | best_f1 | -0.05638 | 2/0/4 | 否 | -0.16088 | -0.06915 | -0.03548 |
| Boiler | J_UU_0 | best_f1 | -0.04920 | 3/0/3 | 否 | -0.23433 | -0.06435 | -0.01217 |
| Boiler | J_UU_S | best_f1 | -0.04001 | 3/0/3 | 否 | -0.18996 | -0.05276 | -0.01002 |
| Boiler | J_UU_A | best_f1 | -0.01798 | 3/0/3 | 是 | -0.11962 | -0.02516 | 0.00234 |
| Boiler | J_G60_0 | best_f1 | -0.03684 | 3/0/3 | 是 | -0.17422 | -0.04951 | -0.00937 |
| Boiler | J_G60_S | best_f1 | -0.01148 | 3/0/3 | 是 | -0.04989 | -0.01904 | -0.00379 |
| Boiler | J_G60_A | best_f1 | -0.03928 | 3/0/3 | 否 | -0.20717 | -0.05160 | -0.00570 |
| Boiler | J_UU_A_top | best_f1 | 0.00712 | 3/0/3 | 否 | -0.00514 | 0.00154 | 0.00958 |
| Boiler | J_UU_A_stable | best_f1 | -0.02459 | 2/0/4 | 否 | -0.12466 | -0.03021 | -0.00458 |
| Boiler | J_UU_A_match | best_f1 | -0.02170 | 3/0/3 | 否 | -0.14846 | -0.03342 | 0.00365 |
| Boiler | Only_A | best_f1 | -0.07321 | 1/0/5 | 否 | -0.23654 | -0.09364 | -0.04055 |
| Boiler | J_UU_0_raw | best_f1 | -0.00799 | 4/0/2 | 是 | -0.20097 | -0.03401 | 0.03060 |
| Boiler | J_UU_A_raw | best_f1 | -0.03415 | 2/0/4 | 否 | -0.18431 | -0.04317 | -0.00411 |
| Boiler | F_UU_0 | macro_f1 | -0.10596 | 2/0/4 | 否 | -0.35163 | -0.16093 | -0.05683 |
| Boiler | F_UU_S | macro_f1 | -0.07663 | 2/0/4 | 否 | -0.34920 | -0.12566 | -0.02212 |
| Boiler | F_UU_A | macro_f1 | -0.09426 | 1/0/5 | 否 | -0.32453 | -0.14419 | -0.04821 |
| Boiler | F_G60_0 | macro_f1 | -0.03699 | 3/0/3 | 是 | -0.20546 | -0.07101 | -0.00330 |
| Boiler | F_G60_S | macro_f1 | -0.01329 | 3/0/3 | 是 | -0.13241 | -0.04267 | 0.01053 |
| Boiler | F_G60_A | macro_f1 | -0.06220 | 1/0/5 | 否 | -0.23840 | -0.09901 | -0.02696 |
| Boiler | J_UU_0 | macro_f1 | 0.03735 | 3/0/3 | 是 | -0.16153 | -0.04845 | 0.07712 |
| Boiler | J_UU_S | macro_f1 | 0.01467 | 3/0/3 | 是 | -0.19434 | -0.04566 | 0.05647 |
| Boiler | J_UU_A | macro_f1 | 0.00024 | 3/0/3 | 是 | -0.14368 | -0.03300 | 0.02902 |
| Boiler | J_G60_0 | macro_f1 | 0.00202 | 3/0/3 | 是 | -0.20789 | -0.05989 | 0.04400 |
| Boiler | J_G60_S | macro_f1 | 0.01083 | 3/0/3 | 是 | -0.24430 | -0.04930 | 0.06186 |
| Boiler | J_G60_A | macro_f1 | 0.00886 | 3/0/3 | 是 | -0.13186 | -0.02117 | 0.03700 |
| Boiler | J_UU_A_top | macro_f1 | 0.03474 | 3/0/3 | 否 | -0.08583 | 0.00553 | 0.05885 |
| Boiler | J_UU_A_stable | macro_f1 | -0.02413 | 3/0/3 | 是 | -0.21610 | -0.06222 | 0.01426 |
| Boiler | J_UU_A_match | macro_f1 | 0.01722 | 2/0/4 | 是 | -0.08655 | -0.01656 | 0.03797 |
| Boiler | Only_A | macro_f1 | -0.09108 | 0/0/6 | 否 | -0.30458 | -0.10925 | -0.04839 |
| Boiler | J_UU_0_raw | macro_f1 | 0.03291 | 4/0/2 | 是 | -0.19817 | -0.03588 | 0.07913 |
| Boiler | J_UU_A_raw | macro_f1 | -0.04265 | 2/0/4 | 是 | -0.26528 | -0.06174 | 0.00188 |
| Boiler | F_UU_0 | ap | -0.06871 | 2/0/4 | 否 | -0.34489 | -0.08735 | -0.01348 |
| Boiler | F_UU_S | ap | -0.06508 | 2/0/4 | 否 | -0.30285 | -0.08112 | -0.01753 |
| Boiler | F_UU_A | ap | -0.09535 | 1/0/5 | 否 | -0.42367 | -0.11521 | -0.02969 |
| Boiler | F_G60_0 | ap | -0.07087 | 1/0/5 | 否 | -0.21324 | -0.08674 | -0.04240 |
| Boiler | F_G60_S | ap | -0.03344 | 1/0/5 | 否 | -0.10801 | -0.04182 | -0.01853 |
| Boiler | F_G60_A | ap | -0.07699 | 1/0/5 | 否 | -0.28050 | -0.09427 | -0.03628 |
| Boiler | J_UU_0 | ap | -0.05828 | 3/0/3 | 否 | -0.27952 | -0.07566 | -0.01403 |
| Boiler | J_UU_S | ap | -0.03686 | 3/0/3 | 否 | -0.20005 | -0.04884 | -0.00423 |
| Boiler | J_UU_A | ap | -0.02106 | 4/0/2 | 是 | -0.16762 | -0.03074 | 0.00825 |
| Boiler | J_G60_0 | ap | -0.04918 | 3/0/3 | 是 | -0.21017 | -0.06357 | -0.01698 |
| Boiler | J_G60_S | ap | -0.01124 | 3/0/3 | 是 | -0.06642 | -0.01778 | -0.00020 |
| Boiler | J_G60_A | ap | -0.05633 | 2/0/4 | 否 | -0.31523 | -0.07174 | -0.00455 |
| Boiler | J_UU_A_top | ap | 0.00388 | 3/0/3 | 是 | -0.00969 | -0.00137 | 0.00659 |
| Boiler | J_UU_A_stable | ap | -0.03085 | 2/0/4 | 否 | -0.17861 | -0.04009 | -0.00130 |
| Boiler | J_UU_A_match | ap | -0.03664 | 3/0/3 | 否 | -0.25640 | -0.05494 | 0.00731 |
| Boiler | Only_A | ap | -0.11842 | 1/0/5 | 否 | -0.39988 | -0.14260 | -0.06213 |
| Boiler | J_UU_0_raw | ap | -0.02008 | 4/0/2 | 是 | -0.24287 | -0.04410 | 0.02448 |
| Boiler | J_UU_A_raw | ap | -0.05176 | 3/0/3 | 否 | -0.33152 | -0.06418 | 0.00420 |
| Boiler | F_UU_0 | auroc | -0.07722 | 1/0/5 | 否 | -0.27751 | -0.09676 | -0.03717 |
| Boiler | F_UU_S | auroc | -0.07175 | 1/0/5 | 否 | -0.24536 | -0.09018 | -0.03703 |
| Boiler | F_UU_A | auroc | -0.06070 | 2/0/4 | 否 | -0.19724 | -0.07573 | -0.03339 |
| Boiler | F_G60_0 | auroc | -0.02713 | 2/0/4 | 是 | -0.11894 | -0.04784 | -0.00877 |
| Boiler | F_G60_S | auroc | -0.01592 | 2/0/4 | 是 | -0.09938 | -0.03443 | 0.00077 |
| Boiler | F_G60_A | auroc | -0.01037 | 2/0/4 | 是 | -0.11704 | -0.02671 | 0.01096 |
| Boiler | J_UU_0 | auroc | -0.01733 | 2/0/4 | 是 | -0.12395 | -0.05214 | 0.00399 |
| Boiler | J_UU_S | auroc | -0.00832 | 2/0/4 | 是 | -0.09281 | -0.04153 | 0.00858 |
| Boiler | J_UU_A | auroc | -0.00767 | 2/0/4 | 是 | -0.06364 | -0.02848 | 0.00352 |
| Boiler | J_G60_0 | auroc | -0.01196 | 2/0/4 | 是 | -0.10589 | -0.04230 | 0.00683 |
| Boiler | J_G60_S | auroc | 0.00923 | 3/0/3 | 是 | -0.07289 | -0.01583 | 0.02565 |
| Boiler | J_G60_A | auroc | -0.00231 | 2/0/4 | 是 | -0.06126 | -0.02256 | 0.00948 |
| Boiler | J_UU_A_top | auroc | 0.02120 | 4/0/2 | 是 | -0.02530 | 0.00459 | 0.03050 |
| Boiler | J_UU_A_stable | auroc | -0.03367 | 0/0/6 | 是 | -0.09664 | -0.03984 | -0.02108 |
| Boiler | J_UU_A_match | auroc | 0.00584 | 3/0/3 | 是 | -0.04587 | -0.01162 | 0.01618 |
| Boiler | Only_A | auroc | -0.03825 | 0/0/6 | 是 | -0.10097 | -0.04384 | -0.02571 |
| Boiler | J_UU_0_raw | auroc | -0.02188 | 2/0/4 | 是 | -0.21541 | -0.06399 | 0.01683 |
| Boiler | J_UU_A_raw | auroc | -0.02491 | 1/0/5 | 是 | -0.07481 | -0.03047 | -0.01493 |
| MSL | F_UU_0 | best_f1 | -0.07907 | 6/0/20 | 是 | -0.46094 | -0.08413 | -0.06379 |
| MSL | F_UU_S | best_f1 | -0.07899 | 6/0/20 | 是 | -0.46107 | -0.08406 | -0.06371 |
| MSL | F_UU_A | best_f1 | -0.07637 | 8/0/18 | 是 | -0.43527 | -0.08089 | -0.06201 |
| MSL | F_G60_0 | best_f1 | -0.09402 | 5/0/21 | 否 | -0.45563 | -0.09970 | -0.07955 |
| MSL | F_G60_S | best_f1 | -0.09397 | 5/0/21 | 否 | -0.45565 | -0.09966 | -0.07951 |
| MSL | F_G60_A | best_f1 | -0.02200 | 11/0/15 | 是 | -0.15907 | -0.02792 | -0.01652 |
| MSL | J_UU_0 | best_f1 | -0.04605 | 8/0/18 | 否 | -0.41772 | -0.05243 | -0.03118 |
| MSL | J_UU_S | best_f1 | -0.04618 | 8/0/18 | 否 | -0.41826 | -0.05257 | -0.03129 |
| MSL | J_UU_A | best_f1 | -0.04614 | 9/0/17 | 否 | -0.19156 | -0.05059 | -0.04032 |
| MSL | J_G60_0 | best_f1 | -0.04004 | 8/0/18 | 否 | -0.32181 | -0.04635 | -0.02877 |
| MSL | J_G60_S | best_f1 | -0.04060 | 8/0/18 | 否 | -0.33082 | -0.04692 | -0.02899 |
| MSL | J_G60_A | best_f1 | -0.04792 | 9/0/17 | 否 | -0.22406 | -0.05242 | -0.04088 |
| MSL | F_UU_0 | macro_f1 | -0.19690 | 3/0/23 | 否 | -0.59630 | -0.21115 | -0.18093 |
| MSL | F_UU_S | macro_f1 | -0.19701 | 3/0/23 | 否 | -0.59651 | -0.21126 | -0.18103 |
| MSL | F_UU_A | macro_f1 | -0.17439 | 6/0/20 | 否 | -0.53316 | -0.18515 | -0.16004 |
| MSL | F_G60_0 | macro_f1 | -0.23505 | 4/0/22 | 否 | -0.59417 | -0.25097 | -0.22069 |
| MSL | F_G60_S | macro_f1 | -0.22922 | 4/0/22 | 否 | -0.58369 | -0.24490 | -0.21504 |
| MSL | F_G60_A | macro_f1 | -0.09043 | 8/0/18 | 否 | -0.50492 | -0.09872 | -0.07385 |
| MSL | J_UU_0 | macro_f1 | -0.04621 | 9/0/17 | 是 | -0.30479 | -0.06600 | -0.03587 |
| MSL | J_UU_S | macro_f1 | -0.04815 | 9/0/17 | 是 | -0.30471 | -0.06802 | -0.03788 |
| MSL | J_UU_A | macro_f1 | -0.03838 | 6/0/20 | 是 | -0.28169 | -0.05664 | -0.02865 |
| MSL | J_G60_0 | macro_f1 | -0.02094 | 9/0/17 | 是 | -0.23982 | -0.03983 | -0.01218 |
| MSL | J_G60_S | macro_f1 | -0.02203 | 10/0/16 | 是 | -0.24110 | -0.04101 | -0.01327 |
| MSL | J_G60_A | macro_f1 | -0.04203 | 7/0/19 | 是 | -0.29227 | -0.05995 | -0.03202 |
| MSL | F_UU_0 | ap | -0.12423 | 4/0/22 | 是 | -0.55119 | -0.13419 | -0.10715 |
| MSL | F_UU_S | ap | -0.12421 | 4/0/22 | 是 | -0.55106 | -0.13417 | -0.10713 |
| MSL | F_UU_A | ap | -0.11304 | 4/0/22 | 是 | -0.50653 | -0.11920 | -0.09730 |
| MSL | F_G60_0 | ap | -0.14243 | 4/0/22 | 否 | -0.54869 | -0.15237 | -0.12618 |
| MSL | F_G60_S | ap | -0.14236 | 4/0/22 | 否 | -0.54881 | -0.15230 | -0.12611 |
| MSL | F_G60_A | ap | -0.04119 | 10/0/16 | 是 | -0.23021 | -0.05148 | -0.03363 |
| MSL | J_UU_0 | ap | -0.05166 | 7/0/19 | 否 | -0.52238 | -0.06141 | -0.03284 |
| MSL | J_UU_S | ap | -0.05175 | 7/0/19 | 否 | -0.52312 | -0.06149 | -0.03289 |
| MSL | J_UU_A | ap | -0.05368 | 8/0/18 | 否 | -0.30198 | -0.06275 | -0.04375 |
| MSL | J_G60_0 | ap | -0.04747 | 8/0/18 | 否 | -0.45989 | -0.05693 | -0.03097 |
| MSL | J_G60_S | ap | -0.04771 | 8/0/18 | 否 | -0.46502 | -0.05720 | -0.03102 |
| MSL | J_G60_A | ap | -0.05271 | 8/0/18 | 否 | -0.30753 | -0.06164 | -0.04252 |
| MSL | F_UU_0 | auroc | -0.17290 | 3/0/23 | 是 | -0.55864 | -0.18479 | -0.15747 |
| MSL | F_UU_S | auroc | -0.17286 | 3/0/23 | 是 | -0.55842 | -0.18476 | -0.15744 |
| MSL | F_UU_A | auroc | -0.14562 | 3/0/23 | 否 | -0.38002 | -0.15587 | -0.13624 |
| MSL | F_G60_0 | auroc | -0.19265 | 2/0/24 | 否 | -0.55052 | -0.20489 | -0.17834 |
| MSL | F_G60_S | auroc | -0.19217 | 2/0/24 | 否 | -0.55065 | -0.20438 | -0.17783 |
| MSL | F_G60_A | auroc | -0.05927 | 8/0/18 | 是 | -0.24775 | -0.06974 | -0.05173 |
| MSL | J_UU_0 | auroc | -0.05689 | 7/0/19 | 否 | -0.28761 | -0.06892 | -0.04766 |
| MSL | J_UU_S | auroc | -0.05709 | 7/0/19 | 否 | -0.28716 | -0.06912 | -0.04789 |
| MSL | J_UU_A | auroc | -0.04562 | 8/0/18 | 否 | -0.29885 | -0.05620 | -0.03549 |
| MSL | J_G60_0 | auroc | -0.04909 | 7/0/19 | 否 | -0.26969 | -0.06084 | -0.04026 |
| MSL | J_G60_S | auroc | -0.04919 | 7/0/19 | 否 | -0.27233 | -0.06096 | -0.04027 |
| MSL | J_G60_A | auroc | -0.04691 | 8/0/18 | 否 | -0.29885 | -0.05758 | -0.03684 |

### 8.2 同背景基线、交互与重点对照

| 数据集 | 类型 | 对照 | 处理 | 参照 | 指标 | Δ均值 | 胜/平/负(机) | 种子翻转 | 最差机Δ | 留一最小 | 留一最大 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMD | simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | best_f1 | -0.01622 | 2/0/5 | 是 | -0.06619 | -0.02296 | -0.00789 |
| SMD | simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | best_f1 | -0.00274 | 4/0/3 | 是 | -0.03253 | -0.00523 | 0.00222 |
| SMD | simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | best_f1 | 0.01203 | 4/0/3 | 否 | -0.01334 | 0.00331 | 0.01626 |
| SMD | simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | best_f1 | -0.04895 | 2/0/5 | 是 | -0.21166 | -0.07154 | -0.02183 |
| SMD | simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | best_f1 | -0.03507 | 2/0/5 | 否 | -0.11885 | -0.04263 | -0.02111 |
| SMD | simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | best_f1 | -0.04216 | 3/0/4 | 否 | -0.10509 | -0.05580 | -0.03167 |
| SMD | simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | best_f1 | -0.00185 | 5/0/2 | 是 | -0.16088 | -0.01738 | 0.02466 |
| SMD | simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | best_f1 | -0.00164 | 4/0/3 | 是 | -0.03478 | -0.00386 | 0.00388 |
| SMD | simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | best_f1 | -0.03618 | 3/0/4 | 否 | -0.11746 | -0.05086 | -0.02263 |
| SMD | simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | best_f1 | -0.03458 | 1/0/6 | 否 | -0.17306 | -0.05897 | -0.01150 |
| SMD | simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | best_f1 | -0.03397 | 0/0/7 | 否 | -0.13117 | -0.03939 | -0.01777 |
| SMD | simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | best_f1 | -0.09037 | 0/0/7 | 否 | -0.14212 | -0.10001 | -0.08175 |
| SMD | simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | best_f1 | 0.02197 | 4/0/3 | 是 | -0.09297 | 0.00497 | 0.04113 |
| SMD | simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | best_f1 | 0.02218 | 4/0/3 | 否 | -0.12012 | 0.00096 | 0.04590 |
| SMD | simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | best_f1 | 0.03545 | 6/0/1 | 否 | -0.06921 | 0.02251 | 0.05289 |
| SMD | simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | best_f1 | 0.03606 | 5/0/2 | 否 | -0.02731 | 0.02596 | 0.04662 |
| SMD | simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | best_f1 | 0.02153 | 4/0/3 | 是 | -0.11194 | 0.00616 | 0.04377 |
| SMD | simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | best_f1 | -0.01281 | 2/0/5 | 否 | -0.14197 | -0.03751 | 0.00872 |
| SMD | simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | best_f1 | 0.04978 | 6/0/1 | 否 | -0.07623 | 0.03633 | 0.07078 |
| SMD | simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | best_f1 | -0.00602 | 1/0/6 | 是 | -0.05402 | -0.02013 | 0.00198 |
| SMD | interaction | interaction::path_x_protect::UU_S | interaction | zero | best_f1 | 0.01348 | 5/0/2 | 是 | -0.02040 | 0.01011 | 0.01912 |
| SMD | interaction | interaction::path_x_protect::UU_A | interaction | zero | best_f1 | 0.02825 | 5/0/2 | 是 | -0.00940 | 0.02060 | 0.03453 |
| SMD | interaction | interaction::path_x_protect::G60_S | interaction | zero | best_f1 | 0.01388 | 5/0/2 | 是 | -0.09299 | 0.00073 | 0.03169 |
| SMD | interaction | interaction::path_x_protect::G60_A | interaction | zero | best_f1 | 0.00679 | 4/0/3 | 是 | -0.14928 | -0.00984 | 0.03280 |
| SMD | interaction | interaction::path_x_pool::0 | interaction | zero | best_f1 | -0.03273 | 2/0/5 | 是 | -0.20009 | -0.05781 | -0.00484 |
| SMD | interaction | interaction::path_x_pool::S | interaction | zero | best_f1 | -0.03233 | 2/0/5 | 否 | -0.13104 | -0.03880 | -0.01588 |
| SMD | interaction | interaction::path_x_pool::A | interaction | zero | best_f1 | -0.05419 | 1/0/6 | 否 | -0.12923 | -0.06826 | -0.04169 |
| SMD | interaction | interaction::pool_x_S::F | interaction | zero | best_f1 | 0.00021 | 3/0/4 | 是 | -0.10785 | -0.02077 | 0.01822 |
| SMD | interaction | interaction::pool_x_S::J | interaction | zero | best_f1 | 0.00061 | 5/0/2 | 是 | -0.11317 | -0.00806 | 0.01958 |
| SMD | interaction | interaction::pool_x_A::F | interaction | zero | best_f1 | -0.03433 | 3/0/4 | 是 | -0.19795 | -0.05024 | -0.00706 |
| SMD | interaction | interaction::pool_x_A::J | interaction | zero | best_f1 | -0.05579 | 2/0/5 | 否 | -0.14432 | -0.07190 | -0.04104 |
| SMD | simple | simple::NH_minus_raw::J_UU_0 | J_UU_0 | J_UU_0_raw | best_f1 | 0.02959 | 4/0/3 | 否 | -0.21742 | -0.00592 | 0.07076 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_top | J_UU_A | J_UU_A_top | best_f1 | 0.09231 | 7/0/0 | 否 | 0.00773 | 0.08391 | 0.10641 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A | J_UU_A_stable | best_f1 | 0.01548 | 3/0/4 | 是 | -0.01283 | -0.00175 | 0.02019 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_match | J_UU_A | J_UU_A_match | best_f1 | 0.10598 | 6/0/1 | 否 | -0.05995 | 0.09427 | 0.13363 |
| SMD | focus | focus::J_UU_A_minus_Only_A | J_UU_A | Only_A | best_f1 | 0.20718 | 7/0/0 | 否 | 0.08486 | 0.19150 | 0.22757 |
| SMD | focus | focus::J_UU_A_minus_J_UU_0_raw | J_UU_A | J_UU_0_raw | best_f1 | 0.07937 | 6/0/1 | 否 | -0.08695 | 0.06486 | 0.10709 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A | J_UU_A_raw | best_f1 | 0.09566 | 6/0/1 | 否 | -0.08981 | 0.08216 | 0.12658 |
| SMD | simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | macro_f1 | -0.00595 | 3/0/4 | 是 | -0.04417 | -0.01114 | 0.00043 |
| SMD | simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | macro_f1 | -0.00038 | 4/0/3 | 是 | -0.02034 | -0.00173 | 0.00295 |
| SMD | simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | macro_f1 | 0.00972 | 5/0/2 | 否 | -0.00736 | 0.00521 | 0.01257 |
| SMD | simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | macro_f1 | -0.04267 | 2/0/5 | 否 | -0.15478 | -0.05744 | -0.02398 |
| SMD | simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | macro_f1 | -0.04187 | 2/0/5 | 否 | -0.13933 | -0.04969 | -0.02563 |
| SMD | simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | macro_f1 | -0.04580 | 3/0/4 | 否 | -0.14030 | -0.06027 | -0.03005 |
| SMD | simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | macro_f1 | -0.00118 | 5/0/2 | 是 | -0.09543 | -0.00985 | 0.01453 |
| SMD | simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | macro_f1 | -0.00074 | 4/0/3 | 是 | -0.02064 | -0.00416 | 0.00258 |
| SMD | simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | macro_f1 | -0.02127 | 3/0/4 | 否 | -0.08014 | -0.02975 | -0.01146 |
| SMD | simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | macro_f1 | -0.03790 | 1/0/6 | 否 | -0.12754 | -0.05281 | -0.02296 |
| SMD | simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | macro_f1 | -0.04223 | 0/0/7 | 否 | -0.11949 | -0.04884 | -0.02936 |
| SMD | simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | macro_f1 | -0.07680 | 0/0/7 | 否 | -0.13130 | -0.08233 | -0.06771 |
| SMD | simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | macro_f1 | 0.01235 | 4/0/3 | 是 | -0.04997 | 0.00224 | 0.02274 |
| SMD | simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | macro_f1 | 0.01280 | 4/0/3 | 否 | -0.06847 | 0.00047 | 0.02634 |
| SMD | simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | macro_f1 | 0.01792 | 5/0/2 | 否 | -0.03452 | 0.00858 | 0.02666 |
| SMD | simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | macro_f1 | 0.01359 | 5/0/2 | 否 | -0.05372 | 0.00754 | 0.02481 |
| SMD | simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | macro_f1 | 0.01023 | 4/0/3 | 是 | -0.06206 | 0.00065 | 0.02228 |
| SMD | simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | macro_f1 | -0.00986 | 2/0/5 | 否 | -0.07673 | -0.02501 | 0.00128 |
| SMD | simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | macro_f1 | 0.02590 | 4/0/3 | 否 | -0.03982 | 0.01603 | 0.03685 |
| SMD | simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | macro_f1 | -0.01300 | 2/0/5 | 是 | -0.05360 | -0.02296 | -0.00623 |
| SMD | interaction | interaction::path_x_protect::UU_S | interaction | zero | macro_f1 | 0.00557 | 5/0/2 | 是 | -0.02155 | 0.00252 | 0.01009 |
| SMD | interaction | interaction::path_x_protect::UU_A | interaction | zero | macro_f1 | 0.01567 | 5/0/2 | 是 | -0.01607 | 0.01214 | 0.02096 |
| SMD | interaction | interaction::path_x_protect::G60_S | interaction | zero | macro_f1 | 0.00079 | 5/0/2 | 是 | -0.05527 | -0.00566 | 0.01014 |
| SMD | interaction | interaction::path_x_protect::G60_A | interaction | zero | macro_f1 | -0.00313 | 4/0/3 | 是 | -0.09282 | -0.01461 | 0.01181 |
| SMD | interaction | interaction::path_x_pool::0 | interaction | zero | macro_f1 | -0.03672 | 2/0/5 | 否 | -0.13730 | -0.05196 | -0.01996 |
| SMD | interaction | interaction::path_x_pool::S | interaction | zero | macro_f1 | -0.04150 | 1/0/6 | 否 | -0.13931 | -0.04864 | -0.02519 |
| SMD | interaction | interaction::path_x_pool::A | interaction | zero | macro_f1 | -0.05552 | 2/0/5 | 否 | -0.15717 | -0.06729 | -0.03858 |
| SMD | interaction | interaction::pool_x_S::F | interaction | zero | macro_f1 | 0.00044 | 3/0/4 | 是 | -0.06264 | -0.01195 | 0.01096 |
| SMD | interaction | interaction::pool_x_S::J | interaction | zero | macro_f1 | -0.00433 | 4/0/3 | 是 | -0.07451 | -0.01069 | 0.00736 |
| SMD | interaction | interaction::pool_x_A::F | interaction | zero | macro_f1 | -0.02009 | 4/0/3 | 是 | -0.13096 | -0.02957 | -0.00162 |
| SMD | interaction | interaction::pool_x_A::J | interaction | zero | macro_f1 | -0.03890 | 1/0/6 | 否 | -0.09692 | -0.04724 | -0.02923 |
| SMD | simple | simple::NH_minus_raw::J_UU_0 | J_UU_0 | J_UU_0_raw | macro_f1 | 0.05271 | 4/0/3 | 否 | -0.13864 | 0.01831 | 0.08460 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_top | J_UU_A | J_UU_A_top | macro_f1 | 0.05868 | 7/0/0 | 否 | 0.00548 | 0.05263 | 0.06755 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A | J_UU_A_stable | macro_f1 | 0.00707 | 3/0/4 | 是 | -0.00910 | -0.00191 | 0.00976 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_match | J_UU_A | J_UU_A_match | macro_f1 | 0.06947 | 6/0/1 | 否 | -0.03610 | 0.05936 | 0.08707 |
| SMD | focus | focus::J_UU_A_minus_Only_A | J_UU_A | Only_A | macro_f1 | 0.16426 | 7/0/0 | 否 | 0.11745 | 0.14474 | 0.17206 |
| SMD | focus | focus::J_UU_A_minus_J_UU_0_raw | J_UU_A | J_UU_0_raw | macro_f1 | 0.07861 | 6/0/1 | 否 | -0.05352 | 0.04923 | 0.10063 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A | J_UU_A_raw | macro_f1 | 0.07802 | 6/0/1 | 否 | -0.05598 | 0.05881 | 0.10036 |
| SMD | simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | ap | -0.02570 | 2/0/5 | 是 | -0.09279 | -0.03452 | -0.01452 |
| SMD | simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | ap | -0.01462 | 2/0/5 | 否 | -0.03778 | -0.02245 | -0.01076 |
| SMD | simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | ap | 0.00446 | 3/0/4 | 是 | -0.02813 | -0.00336 | 0.00989 |
| SMD | simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | ap | -0.08049 | 1/0/6 | 否 | -0.15228 | -0.10227 | -0.06852 |
| SMD | simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | ap | -0.05529 | 1/0/6 | 否 | -0.18855 | -0.06669 | -0.03308 |
| SMD | simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | ap | -0.02823 | 3/0/4 | 否 | -0.18462 | -0.06422 | -0.00216 |
| SMD | simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | ap | -0.00455 | 4/0/3 | 是 | -0.13807 | -0.01918 | 0.01771 |
| SMD | simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | ap | -0.01851 | 2/0/5 | 是 | -0.05921 | -0.02341 | -0.01173 |
| SMD | simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | ap | -0.03544 | 3/0/4 | 否 | -0.18275 | -0.04661 | -0.01088 |
| SMD | simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | ap | -0.05934 | 0/0/7 | 否 | -0.15648 | -0.06632 | -0.04315 |
| SMD | simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | ap | -0.05917 | 0/0/7 | 否 | -0.14495 | -0.06597 | -0.04488 |
| SMD | simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | ap | -0.06812 | 0/0/7 | 否 | -0.14207 | -0.07476 | -0.05580 |
| SMD | simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | ap | 0.01362 | 3/0/4 | 是 | -0.08446 | -0.01027 | 0.02997 |
| SMD | simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | ap | -0.00034 | 3/0/4 | 是 | -0.11235 | -0.01390 | 0.01832 |
| SMD | simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | ap | 0.02469 | 5/0/2 | 否 | -0.07933 | 0.01061 | 0.04203 |
| SMD | simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | ap | 0.02486 | 4/0/3 | 是 | -0.01833 | 0.01097 | 0.03206 |
| SMD | simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | ap | -0.00241 | 3/0/4 | 是 | -0.10483 | -0.01433 | 0.01466 |
| SMD | simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | ap | -0.03329 | 2/0/5 | 否 | -0.15577 | -0.05127 | -0.01288 |
| SMD | simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | ap | 0.02775 | 4/0/3 | 是 | -0.10647 | 0.01380 | 0.05012 |
| SMD | simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | ap | 0.01897 | 4/0/3 | 是 | -0.05418 | 0.00652 | 0.03116 |
| SMD | interaction | interaction::path_x_protect::UU_S | interaction | zero | ap | 0.01107 | 6/0/1 | 是 | -0.04776 | 0.00375 | 0.02088 |
| SMD | interaction | interaction::path_x_protect::UU_A | interaction | zero | ap | 0.03016 | 6/0/1 | 是 | -0.00164 | 0.02185 | 0.03546 |
| SMD | interaction | interaction::path_x_protect::G60_S | interaction | zero | ap | 0.02520 | 5/0/2 | 是 | -0.06209 | 0.01373 | 0.03975 |
| SMD | interaction | interaction::path_x_protect::G60_A | interaction | zero | ap | 0.05226 | 4/0/3 | 否 | -0.05815 | 0.01999 | 0.07066 |
| SMD | interaction | interaction::path_x_pool::0 | interaction | zero | ap | -0.05479 | 1/0/6 | 否 | -0.17951 | -0.07627 | -0.03400 |
| SMD | interaction | interaction::path_x_pool::S | interaction | zero | ap | -0.04066 | 3/0/4 | 否 | -0.15078 | -0.05172 | -0.02231 |
| SMD | interaction | interaction::path_x_pool::A | interaction | zero | ap | -0.03269 | 2/0/5 | 否 | -0.16046 | -0.06086 | -0.01139 |
| SMD | interaction | interaction::pool_x_S::F | interaction | zero | ap | -0.01396 | 3/0/4 | 是 | -0.11602 | -0.03196 | 0.00305 |
| SMD | interaction | interaction::pool_x_S::J | interaction | zero | ap | 0.00016 | 3/0/4 | 是 | -0.09989 | -0.00997 | 0.01684 |
| SMD | interaction | interaction::pool_x_A::F | interaction | zero | ap | -0.03089 | 3/0/4 | 是 | -0.15302 | -0.04205 | -0.01053 |
| SMD | interaction | interaction::pool_x_A::J | interaction | zero | ap | -0.00878 | 3/0/4 | 是 | -0.09701 | -0.02252 | 0.00592 |
| SMD | simple | simple::NH_minus_raw::J_UU_0 | J_UU_0 | J_UU_0_raw | ap | 0.04548 | 5/0/2 | 否 | -0.18933 | 0.01663 | 0.08462 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_top | J_UU_A | J_UU_A_top | ap | 0.11089 | 7/0/0 | 否 | 0.02338 | 0.09902 | 0.12547 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A | J_UU_A_stable | ap | -0.00024 | 2/0/5 | 是 | -0.05879 | -0.01536 | 0.00952 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_match | J_UU_A | J_UU_A_match | ap | 0.12452 | 6/0/1 | 否 | -0.03888 | 0.10786 | 0.15175 |
| SMD | focus | focus::J_UU_A_minus_Only_A | J_UU_A | Only_A | ap | 0.19252 | 7/0/0 | 否 | 0.07947 | 0.17408 | 0.21136 |
| SMD | focus | focus::J_UU_A_minus_J_UU_0_raw | J_UU_A | J_UU_0_raw | ap | 0.07323 | 5/0/2 | 否 | -0.07788 | 0.05682 | 0.09842 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A | J_UU_A_raw | ap | 0.07676 | 6/0/1 | 否 | -0.06508 | 0.05918 | 0.10040 |
| SMD | simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | auroc | -0.08461 | 1/0/6 | 否 | -0.14102 | -0.10364 | -0.07521 |
| SMD | simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | auroc | -0.04225 | 1/0/6 | 是 | -0.11362 | -0.05318 | -0.03035 |
| SMD | simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | auroc | -0.02300 | 3/0/4 | 是 | -0.12335 | -0.03646 | -0.00627 |
| SMD | simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | auroc | -0.07593 | 2/0/5 | 是 | -0.14724 | -0.09346 | -0.06404 |
| SMD | simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | auroc | -0.04462 | 1/0/6 | 是 | -0.13126 | -0.05428 | -0.03017 |
| SMD | simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | auroc | -0.03788 | 3/0/4 | 是 | -0.11888 | -0.04989 | -0.02438 |
| SMD | simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | auroc | 0.01565 | 5/0/2 | 是 | -0.05410 | -0.00205 | 0.02727 |
| SMD | simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | auroc | 0.01242 | 5/0/2 | 否 | -0.00618 | 0.00827 | 0.01553 |
| SMD | simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | auroc | 0.00455 | 4/0/3 | 否 | -0.04541 | -0.00288 | 0.01287 |
| SMD | simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | auroc | 0.02433 | 6/0/1 | 否 | -0.13606 | 0.00451 | 0.05106 |
| SMD | simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | auroc | 0.01006 | 4/0/3 | 是 | -0.11900 | -0.00140 | 0.03157 |
| SMD | simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | auroc | -0.01033 | 3/0/4 | 是 | -0.09803 | -0.01851 | 0.00428 |
| SMD | simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | auroc | 0.02537 | 4/0/3 | 否 | -0.01912 | 0.01275 | 0.03279 |
| SMD | simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | auroc | 0.02215 | 5/0/2 | 否 | -0.01664 | 0.01319 | 0.02862 |
| SMD | simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | auroc | 0.06774 | 5/0/2 | 否 | -0.00388 | 0.05179 | 0.07967 |
| SMD | simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | auroc | 0.05346 | 7/0/0 | 否 | 0.00188 | 0.04008 | 0.06206 |
| SMD | simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | auroc | 0.02592 | 4/0/3 | 是 | -0.01619 | 0.01596 | 0.03294 |
| SMD | simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | auroc | 0.01483 | 3/0/4 | 否 | -0.02504 | 0.00296 | 0.02147 |
| SMD | simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | auroc | 0.08754 | 6/0/1 | 否 | -0.02008 | 0.05989 | 0.10548 |
| SMD | simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | auroc | 0.05287 | 6/0/1 | 否 | -0.00112 | 0.03808 | 0.06187 |
| SMD | interaction | interaction::path_x_protect::UU_S | interaction | zero | auroc | 0.04236 | 6/0/1 | 否 | -0.00626 | 0.03355 | 0.05047 |
| SMD | interaction | interaction::path_x_protect::UU_A | interaction | zero | auroc | 0.06162 | 5/0/2 | 否 | -0.01327 | 0.04200 | 0.07410 |
| SMD | interaction | interaction::path_x_protect::G60_S | interaction | zero | auroc | 0.03131 | 6/0/1 | 是 | -0.05937 | 0.01702 | 0.04643 |
| SMD | interaction | interaction::path_x_protect::G60_A | interaction | zero | auroc | 0.03805 | 6/0/1 | 是 | -0.08716 | 0.01887 | 0.05891 |
| SMD | interaction | interaction::path_x_pool::0 | interaction | zero | auroc | 0.00869 | 4/0/3 | 是 | -0.15294 | -0.01510 | 0.03562 |
| SMD | interaction | interaction::path_x_pool::S | interaction | zero | auroc | -0.00237 | 4/0/3 | 是 | -0.11686 | -0.01127 | 0.01672 |
| SMD | interaction | interaction::path_x_pool::A | interaction | zero | auroc | -0.01488 | 3/0/4 | 否 | -0.10351 | -0.02827 | -0.00011 |
| SMD | interaction | interaction::pool_x_S::F | interaction | zero | auroc | -0.00322 | 3/0/4 | 是 | -0.08445 | -0.01175 | 0.01032 |
| SMD | interaction | interaction::pool_x_S::J | interaction | zero | auroc | -0.01427 | 3/0/4 | 是 | -0.10000 | -0.02389 | 0.00001 |
| SMD | interaction | interaction::pool_x_A::F | interaction | zero | auroc | -0.01110 | 3/0/4 | 是 | -0.10189 | -0.02249 | 0.00403 |
| SMD | interaction | interaction::pool_x_A::J | interaction | zero | auroc | -0.03467 | 2/0/5 | 否 | -0.11489 | -0.04678 | -0.02130 |
| SMD | simple | simple::NH_minus_raw::J_UU_0 | J_UU_0 | J_UU_0_raw | auroc | -0.04721 | 2/0/5 | 否 | -0.19927 | -0.06538 | -0.02187 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_top | J_UU_A | J_UU_A_top | auroc | 0.05609 | 6/0/1 | 否 | -0.03144 | 0.04696 | 0.07068 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A | J_UU_A_stable | auroc | 0.04177 | 4/0/3 | 否 | -0.00911 | 0.00939 | 0.05025 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_match | J_UU_A | J_UU_A_match | auroc | 0.02363 | 5/0/2 | 否 | -0.04713 | 0.01147 | 0.03542 |
| SMD | focus | focus::J_UU_A_minus_Only_A | J_UU_A | Only_A | auroc | 0.08527 | 7/0/0 | 否 | 0.02794 | 0.07188 | 0.09482 |
| SMD | focus | focus::J_UU_A_minus_J_UU_0_raw | J_UU_A | J_UU_0_raw | auroc | 0.04033 | 5/0/2 | 否 | -0.08549 | 0.01911 | 0.06130 |
| SMD | focus | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A | J_UU_A_raw | auroc | 0.02748 | 5/0/2 | 否 | -0.08423 | 0.00394 | 0.04610 |
| Boiler | simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | best_f1 | 0.02309 | 5/0/1 | 是 | -0.00637 | 0.01170 | 0.02899 |
| Boiler | simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | best_f1 | 0.02627 | 5/0/1 | 是 | -0.00640 | 0.01526 | 0.03280 |
| Boiler | simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | best_f1 | 0.06035 | 5/0/1 | 是 | -0.00081 | 0.03705 | 0.07259 |
| Boiler | simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | best_f1 | 0.01891 | 5/0/1 | 是 | -0.01273 | 0.00568 | 0.02524 |
| Boiler | simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | best_f1 | 0.02373 | 6/0/0 | 是 | 0.00328 | 0.01586 | 0.02782 |
| Boiler | simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | best_f1 | 0.01710 | 3/0/3 | 是 | -0.04629 | 0.00052 | 0.02978 |
| Boiler | simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | best_f1 | 0.01654 | 3/0/3 | 是 | -0.07062 | -0.01242 | 0.03397 |
| Boiler | simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | best_f1 | 0.03107 | 3/0/3 | 是 | -0.02703 | -0.00140 | 0.04269 |
| Boiler | simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | best_f1 | 0.02196 | 5/0/1 | 否 | -0.04027 | -0.00077 | 0.03441 |
| Boiler | simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | best_f1 | 0.01235 | 1/0/5 | 是 | -0.08374 | -0.01844 | 0.03157 |
| Boiler | simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | best_f1 | 0.02854 | 5/0/1 | 否 | -0.00493 | 0.00311 | 0.03523 |
| Boiler | simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | best_f1 | -0.02130 | 3/0/3 | 否 | -0.08755 | -0.02932 | -0.00805 |
| Boiler | simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | best_f1 | 0.00601 | 4/0/2 | 是 | -0.01216 | -0.00140 | 0.00964 |
| Boiler | simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | best_f1 | 0.02054 | 3/0/3 | 否 | -0.00052 | 0.00961 | 0.02476 |
| Boiler | simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | best_f1 | 0.00919 | 3/0/3 | 是 | -0.01336 | 0.00215 | 0.01369 |
| Boiler | simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | best_f1 | 0.02537 | 2/0/4 | 是 | -0.00475 | 0.00557 | 0.03139 |
| Boiler | simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | best_f1 | -0.00604 | 3/0/3 | 是 | -0.03241 | -0.01083 | -0.00077 |
| Boiler | simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | best_f1 | -0.00062 | 1/0/5 | 是 | -0.00863 | -0.00439 | 0.00098 |
| Boiler | simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | best_f1 | 0.03121 | 4/0/2 | 否 | -0.02625 | 0.01452 | 0.04271 |
| Boiler | simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | best_f1 | -0.00244 | 3/0/3 | 是 | -0.13916 | -0.02910 | 0.02491 |
| Boiler | interaction | interaction::path_x_protect::UU_S | interaction | zero | best_f1 | 0.00318 | 3/0/3 | 是 | -0.01370 | -0.00287 | 0.00655 |
| Boiler | interaction | interaction::path_x_protect::UU_A | interaction | zero | best_f1 | 0.03726 | 4/0/2 | 否 | -0.01130 | 0.02514 | 0.04697 |
| Boiler | interaction | interaction::path_x_protect::G60_S | interaction | zero | best_f1 | 0.00482 | 2/0/4 | 是 | -0.04148 | -0.00938 | 0.01409 |
| Boiler | interaction | interaction::path_x_protect::G60_A | interaction | zero | best_f1 | -0.00181 | 3/0/3 | 是 | -0.13134 | -0.02472 | 0.02410 |
| Boiler | interaction | interaction::path_x_pool::0 | interaction | zero | best_f1 | -0.00418 | 3/0/3 | 是 | -0.02965 | -0.00730 | 0.00091 |
| Boiler | interaction | interaction::path_x_pool::S | interaction | zero | best_f1 | -0.00254 | 3/0/3 | 是 | -0.03777 | -0.00891 | 0.00451 |
| Boiler | interaction | interaction::path_x_pool::A | interaction | zero | best_f1 | -0.04326 | 2/0/4 | 否 | -0.22317 | -0.05504 | -0.00727 |
| Boiler | interaction | interaction::pool_x_S::F | interaction | zero | best_f1 | 0.01453 | 4/0/2 | 否 | -0.00019 | 0.00872 | 0.01748 |
| Boiler | interaction | interaction::pool_x_S::J | interaction | zero | best_f1 | 0.01618 | 4/0/2 | 否 | -0.01063 | 0.00221 | 0.02154 |
| Boiler | interaction | interaction::pool_x_A::F | interaction | zero | best_f1 | 0.00542 | 3/0/3 | 是 | -0.02569 | 0.00043 | 0.01164 |
| Boiler | interaction | interaction::pool_x_A::J | interaction | zero | best_f1 | -0.03365 | 4/0/2 | 是 | -0.25387 | -0.04942 | 0.01039 |
| Boiler | simple | simple::NH_minus_raw::J_UU_0 | J_UU_0 | J_UU_0_raw | best_f1 | -0.04121 | 1/0/5 | 否 | -0.10567 | -0.05172 | -0.02831 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_top | J_UU_A | J_UU_A_top | best_f1 | -0.02511 | 1/0/5 | 否 | -0.13700 | -0.03378 | -0.00273 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A | J_UU_A_stable | best_f1 | 0.00661 | 4/0/2 | 否 | -0.00318 | 0.00410 | 0.00857 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_match | J_UU_A | J_UU_A_match | best_f1 | 0.00372 | 2/0/4 | 是 | -0.10330 | -0.02427 | 0.02512 |
| Boiler | focus | focus::J_UU_A_minus_Only_A | J_UU_A | Only_A | best_f1 | 0.05523 | 5/0/1 | 否 | -0.04634 | 0.02396 | 0.07554 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_0_raw | J_UU_A | J_UU_0_raw | best_f1 | -0.00999 | 2/0/4 | 是 | -0.12175 | -0.02826 | 0.01236 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A | J_UU_A_raw | best_f1 | 0.01616 | 5/0/1 | 否 | -0.02838 | 0.00646 | 0.02507 |
| Boiler | simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | macro_f1 | 0.14331 | 6/0/0 | 否 | 0.00094 | 0.11248 | 0.17178 |
| Boiler | simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | macro_f1 | 0.09130 | 6/0/0 | 否 | 0.01873 | 0.07479 | 0.10581 |
| Boiler | simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | macro_f1 | 0.09450 | 5/0/1 | 是 | -0.13878 | 0.07144 | 0.14116 |
| Boiler | simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | macro_f1 | 0.03901 | 4/0/2 | 是 | -0.00724 | 0.01112 | 0.04826 |
| Boiler | simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | macro_f1 | 0.02413 | 4/0/2 | 是 | -0.11189 | -0.00664 | 0.05133 |
| Boiler | simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | macro_f1 | 0.07105 | 5/0/1 | 否 | -0.02844 | 0.05334 | 0.09095 |
| Boiler | simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | macro_f1 | 0.06897 | 3/0/3 | 是 | -0.04023 | 0.03535 | 0.09081 |
| Boiler | simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | macro_f1 | 0.06334 | 3/0/3 | 是 | -0.03493 | 0.03265 | 0.08299 |
| Boiler | simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | macro_f1 | 0.03206 | 3/0/3 | 是 | -0.03354 | 0.01290 | 0.04519 |
| Boiler | simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | macro_f1 | -0.03533 | 1/0/5 | 否 | -0.15478 | -0.06158 | -0.01144 |
| Boiler | simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | macro_f1 | -0.00383 | 2/0/4 | 是 | -0.04995 | -0.02242 | 0.00539 |
| Boiler | simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | macro_f1 | 0.00862 | 2/0/4 | 是 | -0.06091 | -0.01568 | 0.02252 |
| Boiler | simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | macro_f1 | 0.02933 | 3/0/3 | 是 | -0.00832 | -0.00070 | 0.03686 |
| Boiler | simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | macro_f1 | 0.02370 | 4/0/2 | 否 | -0.00043 | 0.01383 | 0.02853 |
| Boiler | simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | macro_f1 | -0.02268 | 3/0/3 | 是 | -0.15001 | -0.03336 | 0.00279 |
| Boiler | simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | macro_f1 | 0.00882 | 3/0/3 | 是 | -0.03641 | -0.00359 | 0.01786 |
| Boiler | simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | macro_f1 | 0.01170 | 3/0/3 | 是 | -0.10189 | -0.00429 | 0.03442 |
| Boiler | simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | macro_f1 | -0.02520 | 1/0/5 | 是 | -0.09128 | -0.03216 | -0.01199 |
| Boiler | simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | macro_f1 | -0.03711 | 4/0/2 | 是 | -0.44974 | -0.06701 | 0.04542 |
| Boiler | simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | macro_f1 | 0.00684 | 3/0/3 | 是 | -0.16486 | -0.01757 | 0.04118 |
| Boiler | interaction | interaction::path_x_protect::UU_S | interaction | zero | macro_f1 | -0.05201 | 3/0/3 | 是 | -0.14966 | -0.06608 | -0.03248 |
| Boiler | interaction | interaction::path_x_protect::UU_A | interaction | zero | macro_f1 | -0.04881 | 3/0/3 | 否 | -0.43626 | -0.07487 | 0.02868 |
| Boiler | interaction | interaction::path_x_protect::G60_S | interaction | zero | macro_f1 | -0.01488 | 2/0/4 | 否 | -0.10947 | -0.02655 | 0.00403 |
| Boiler | interaction | interaction::path_x_protect::G60_A | interaction | zero | macro_f1 | 0.03204 | 4/0/2 | 是 | -0.15362 | 0.01112 | 0.06918 |
| Boiler | interaction | interaction::path_x_pool::0 | interaction | zero | macro_f1 | -0.10430 | 0/0/6 | 是 | -0.19253 | -0.12352 | -0.08665 |
| Boiler | interaction | interaction::path_x_pool::S | interaction | zero | macro_f1 | -0.06717 | 2/0/4 | 是 | -0.26675 | -0.08663 | -0.02726 |
| Boiler | interaction | interaction::path_x_pool::A | interaction | zero | macro_f1 | -0.02345 | 2/0/4 | 是 | -0.18880 | -0.06086 | 0.00963 |
| Boiler | interaction | interaction::pool_x_S::F | interaction | zero | macro_f1 | -0.00563 | 4/0/2 | 是 | -0.13774 | -0.02088 | 0.02079 |
| Boiler | interaction | interaction::pool_x_S::J | interaction | zero | macro_f1 | 0.03149 | 3/0/3 | 是 | -0.00685 | 0.00780 | 0.03916 |
| Boiler | interaction | interaction::pool_x_A::F | interaction | zero | macro_f1 | -0.03691 | 3/0/3 | 是 | -0.10918 | -0.04773 | -0.02245 |
| Boiler | interaction | interaction::pool_x_A::J | interaction | zero | macro_f1 | 0.04395 | 5/0/1 | 是 | -0.15682 | -0.00424 | 0.08410 |
| Boiler | simple | simple::NH_minus_raw::J_UU_0 | J_UU_0 | J_UU_0_raw | macro_f1 | 0.00443 | 3/0/3 | 是 | -0.05824 | -0.01257 | 0.01697 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_top | J_UU_A | J_UU_A_top | macro_f1 | -0.03450 | 2/0/4 | 否 | -0.10396 | -0.05118 | -0.02061 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A | J_UU_A_stable | macro_f1 | 0.02437 | 4/0/2 | 是 | -0.14973 | 0.00021 | 0.05919 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_match | J_UU_A | J_UU_A_match | macro_f1 | -0.01698 | 2/0/4 | 是 | -0.10370 | -0.03722 | 0.00036 |
| Boiler | focus | focus::J_UU_A_minus_Only_A | J_UU_A | Only_A | macro_f1 | 0.09132 | 5/0/1 | 否 | -0.07615 | 0.06286 | 0.12482 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_0_raw | J_UU_A | J_UU_0_raw | macro_f1 | -0.03268 | 3/0/3 | 否 | -0.36028 | -0.05827 | 0.03284 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A | J_UU_A_raw | macro_f1 | 0.04288 | 5/0/1 | 否 | -0.09414 | 0.01260 | 0.07029 |
| Boiler | simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | ap | 0.01043 | 5/0/1 | 是 | -0.07314 | -0.00056 | 0.02714 |
| Boiler | simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | ap | 0.02822 | 6/0/0 | 是 | 0.00326 | 0.01330 | 0.03321 |
| Boiler | simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | ap | 0.07429 | 5/0/1 | 是 | -0.00171 | 0.03794 | 0.08949 |
| Boiler | simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | ap | 0.02169 | 6/0/0 | 是 | 0.00308 | 0.01453 | 0.02541 |
| Boiler | simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | ap | 0.02220 | 6/0/0 | 是 | 0.01231 | 0.01833 | 0.02418 |
| Boiler | simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | ap | 0.02066 | 4/0/2 | 是 | -0.03473 | 0.00593 | 0.03174 |
| Boiler | simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | ap | -0.00216 | 3/0/3 | 是 | -0.16371 | -0.03484 | 0.03015 |
| Boiler | simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | ap | 0.03164 | 3/0/3 | 否 | -0.02223 | -0.00100 | 0.04242 |
| Boiler | simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | ap | 0.01837 | 4/0/2 | 是 | -0.06055 | -0.00659 | 0.03415 |
| Boiler | simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | ap | 0.00910 | 2/0/4 | 是 | -0.08749 | -0.01976 | 0.02842 |
| Boiler | simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | ap | 0.02563 | 3/0/3 | 否 | -0.00667 | 0.00403 | 0.03209 |
| Boiler | simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | ap | -0.03527 | 2/0/4 | 是 | -0.14762 | -0.04498 | -0.01280 |
| Boiler | simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | ap | 0.00363 | 2/0/4 | 是 | -0.01954 | -0.00405 | 0.00826 |
| Boiler | simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | ap | 0.03743 | 4/0/2 | 否 | -0.00076 | 0.01504 | 0.04507 |
| Boiler | simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | ap | 0.02142 | 2/0/4 | 是 | -0.01770 | 0.00883 | 0.02924 |
| Boiler | simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | ap | 0.03794 | 2/0/4 | 是 | -0.00846 | 0.00842 | 0.04722 |
| Boiler | simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | ap | -0.02664 | 0/0/6 | 否 | -0.07879 | -0.03142 | -0.01621 |
| Boiler | simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | ap | -0.00612 | 2/0/4 | 是 | -0.09685 | -0.02429 | 0.01203 |
| Boiler | simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | ap | 0.03722 | 3/0/3 | 否 | -0.02130 | 0.01681 | 0.04892 |
| Boiler | simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | ap | -0.00715 | 2/0/4 | 是 | -0.18910 | -0.04377 | 0.02924 |
| Boiler | interaction | interaction::path_x_protect::UU_S | interaction | zero | ap | 0.01779 | 3/0/3 | 是 | -0.00911 | 0.00607 | 0.02317 |
| Boiler | interaction | interaction::path_x_protect::UU_A | interaction | zero | ap | 0.06386 | 5/0/1 | 否 | -0.01008 | 0.03849 | 0.07865 |
| Boiler | interaction | interaction::path_x_protect::G60_S | interaction | zero | ap | 0.00051 | 1/0/5 | 是 | -0.01593 | -0.00662 | 0.00380 |
| Boiler | interaction | interaction::path_x_protect::G60_A | interaction | zero | ap | -0.00103 | 3/0/3 | 是 | -0.09225 | -0.01948 | 0.01721 |
| Boiler | interaction | interaction::path_x_pool::0 | interaction | zero | ap | 0.01126 | 3/0/3 | 是 | -0.01858 | -0.00173 | 0.01723 |
| Boiler | interaction | interaction::path_x_pool::S | interaction | zero | ap | -0.00602 | 3/0/3 | 是 | -0.06122 | -0.01442 | 0.00502 |
| Boiler | interaction | interaction::path_x_pool::A | interaction | zero | ap | -0.05363 | 1/0/5 | 是 | -0.29079 | -0.06631 | -0.00620 |
| Boiler | interaction | interaction::pool_x_S::F | interaction | zero | ap | 0.03380 | 5/0/1 | 否 | -0.00001 | 0.01227 | 0.04056 |
| Boiler | interaction | interaction::pool_x_S::J | interaction | zero | ap | 0.01653 | 3/0/3 | 是 | -0.01977 | -0.00042 | 0.02378 |
| Boiler | interaction | interaction::pool_x_A::F | interaction | zero | ap | 0.02053 | 4/0/2 | 是 | -0.01806 | 0.00400 | 0.02824 |
| Boiler | interaction | interaction::pool_x_A::J | interaction | zero | ap | -0.04437 | 3/0/3 | 是 | -0.30101 | -0.06058 | 0.00696 |
| Boiler | simple | simple::NH_minus_raw::J_UU_0 | J_UU_0 | J_UU_0_raw | ap | -0.03820 | 3/0/3 | 否 | -0.14851 | -0.05006 | -0.01614 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_top | J_UU_A | J_UU_A_top | ap | -0.02494 | 2/0/4 | 否 | -0.16491 | -0.03485 | 0.00306 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A | J_UU_A_stable | ap | 0.00979 | 5/0/1 | 否 | -0.00526 | 0.00522 | 0.01280 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_match | J_UU_A | J_UU_A_match | ap | 0.01558 | 2/0/4 | 是 | -0.17106 | -0.03590 | 0.05291 |
| Boiler | focus | focus::J_UU_A_minus_Only_A | J_UU_A | Only_A | ap | 0.09736 | 5/0/1 | 否 | -0.02236 | 0.05547 | 0.12130 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_0_raw | J_UU_A | J_UU_0_raw | ap | -0.00098 | 3/0/3 | 是 | -0.09783 | -0.01623 | 0.01838 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A | J_UU_A_raw | ap | 0.03069 | 5/0/1 | 是 | -0.02789 | 0.00405 | 0.04241 |
| Boiler | simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | auroc | 0.05989 | 4/0/2 | 是 | -0.06220 | 0.04116 | 0.08431 |
| Boiler | simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | auroc | 0.06343 | 4/0/2 | 是 | -0.03732 | 0.04561 | 0.08358 |
| Boiler | simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | auroc | 0.05303 | 4/0/2 | 是 | -0.03091 | 0.03691 | 0.06981 |
| Boiler | simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | auroc | 0.01518 | 4/0/2 | 是 | -0.07088 | 0.00129 | 0.03239 |
| Boiler | simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | auroc | 0.02515 | 5/0/1 | 是 | -0.01401 | 0.01833 | 0.03298 |
| Boiler | simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | auroc | 0.00806 | 3/0/3 | 是 | -0.05288 | -0.01027 | 0.02025 |
| Boiler | simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | auroc | 0.05009 | 4/0/2 | 是 | -0.02299 | 0.02121 | 0.06471 |
| Boiler | simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | auroc | 0.05583 | 5/0/1 | 否 | -0.01183 | 0.02970 | 0.06936 |
| Boiler | simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | auroc | 0.05033 | 4/0/2 | 否 | -0.00625 | 0.03233 | 0.06165 |
| Boiler | simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | auroc | 0.00538 | 3/0/3 | 是 | -0.03167 | -0.00190 | 0.01279 |
| Boiler | simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | auroc | 0.01755 | 4/0/2 | 是 | -0.02322 | 0.01233 | 0.02570 |
| Boiler | simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | auroc | 0.00536 | 4/0/2 | 是 | -0.01124 | 0.00040 | 0.00868 |
| Boiler | simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | auroc | 0.00547 | 2/0/4 | 否 | -0.00123 | 0.00013 | 0.00681 |
| Boiler | simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | auroc | 0.01121 | 5/0/1 | 否 | -0.00032 | 0.00863 | 0.01351 |
| Boiler | simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | auroc | 0.00901 | 5/0/1 | 否 | -0.01631 | 0.00459 | 0.01408 |
| Boiler | simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | auroc | 0.02118 | 4/0/2 | 否 | -0.00577 | 0.00552 | 0.02657 |
| Boiler | simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | auroc | 0.01652 | 3/0/3 | 是 | -0.03170 | -0.00574 | 0.02617 |
| Boiler | simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | auroc | 0.01676 | 4/0/2 | 是 | -0.02193 | 0.00539 | 0.02450 |
| Boiler | simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | auroc | 0.00966 | 5/0/1 | 是 | -0.15115 | -0.00150 | 0.04182 |
| Boiler | simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | auroc | 0.00964 | 4/0/2 | 是 | -0.12133 | -0.00785 | 0.03584 |
| Boiler | interaction | interaction::path_x_protect::UU_S | interaction | zero | auroc | 0.00354 | 4/0/2 | 是 | -0.01508 | -0.00073 | 0.00727 |
| Boiler | interaction | interaction::path_x_protect::UU_A | interaction | zero | auroc | -0.00686 | 4/0/2 | 是 | -0.14091 | -0.02079 | 0.01994 |
| Boiler | interaction | interaction::path_x_protect::G60_S | interaction | zero | auroc | 0.00997 | 3/0/3 | 是 | -0.02534 | -0.00319 | 0.01703 |
| Boiler | interaction | interaction::path_x_protect::G60_A | interaction | zero | auroc | -0.00712 | 2/0/4 | 是 | -0.11622 | -0.02496 | 0.01471 |
| Boiler | interaction | interaction::path_x_pool::0 | interaction | zero | auroc | -0.04472 | 1/0/5 | 是 | -0.16719 | -0.06375 | -0.02022 |
| Boiler | interaction | interaction::path_x_pool::S | interaction | zero | auroc | -0.03829 | 2/0/4 | 是 | -0.16656 | -0.05684 | -0.01263 |
| Boiler | interaction | interaction::path_x_pool::A | interaction | zero | auroc | -0.04497 | 1/0/5 | 是 | -0.14310 | -0.05533 | -0.02534 |
| Boiler | interaction | interaction::pool_x_S::F | interaction | zero | auroc | 0.00574 | 4/0/2 | 是 | -0.00804 | 0.00200 | 0.00849 |
| Boiler | interaction | interaction::pool_x_S::J | interaction | zero | auroc | 0.01217 | 3/0/3 | 否 | -0.00742 | -0.00046 | 0.01609 |
| Boiler | interaction | interaction::pool_x_A::F | interaction | zero | auroc | 0.00024 | 4/0/2 | 是 | -0.05420 | -0.00644 | 0.01112 |
| Boiler | interaction | interaction::pool_x_A::J | interaction | zero | auroc | -0.00001 | 3/0/3 | 是 | -0.05301 | -0.00647 | 0.01059 |
| Boiler | simple | simple::NH_minus_raw::J_UU_0 | J_UU_0 | J_UU_0_raw | auroc | 0.00455 | 2/0/4 | 是 | -0.07210 | -0.01284 | 0.01988 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_top | J_UU_A | J_UU_A_top | auroc | -0.02887 | 0/0/6 | 否 | -0.07964 | -0.03324 | -0.01872 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A | J_UU_A_stable | auroc | 0.02600 | 5/0/1 | 否 | -0.01791 | 0.00936 | 0.03478 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_match | J_UU_A | J_UU_A_match | auroc | -0.01352 | 3/0/3 | 否 | -0.07414 | -0.01925 | -0.00139 |
| Boiler | focus | focus::J_UU_A_minus_Only_A | J_UU_A | Only_A | auroc | 0.03058 | 5/0/1 | 否 | -0.03888 | 0.00774 | 0.04447 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_0_raw | J_UU_A | J_UU_0_raw | auroc | 0.01421 | 4/0/2 | 是 | -0.18310 | -0.01434 | 0.05367 |
| Boiler | focus | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A | J_UU_A_raw | auroc | 0.01724 | 4/0/2 | 否 | -0.04457 | -0.00350 | 0.02960 |
| MSL | simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | best_f1 | 0.03302 | 19/0/7 | 是 | -0.06023 | 0.02679 | 0.03675 |
| MSL | simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | best_f1 | 0.03281 | 19/0/7 | 是 | -0.06050 | 0.02661 | 0.03654 |
| MSL | simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | best_f1 | 0.03023 | 16/0/10 | 是 | -0.06735 | 0.02169 | 0.03413 |
| MSL | simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | best_f1 | 0.05397 | 19/0/7 | 否 | -0.05922 | 0.04475 | 0.05850 |
| MSL | simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | best_f1 | 0.05337 | 19/0/7 | 是 | -0.05963 | 0.04417 | 0.05789 |
| MSL | simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | best_f1 | -0.02592 | 11/0/15 | 否 | -0.26366 | -0.03211 | -0.01641 |
| MSL | simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | best_f1 | -0.01495 | 10/2/14 | 否 | -0.08241 | -0.01612 | -0.01225 |
| MSL | simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | best_f1 | -0.01498 | 10/2/14 | 否 | -0.08347 | -0.01615 | -0.01224 |
| MSL | simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | best_f1 | 0.05437 | 23/0/3 | 否 | -0.04926 | 0.03754 | 0.05851 |
| MSL | simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | best_f1 | 0.00600 | 17/1/8 | 是 | -0.02605 | 0.00241 | 0.00729 |
| MSL | simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | best_f1 | 0.00557 | 18/1/7 | 是 | -0.02292 | 0.00230 | 0.00671 |
| MSL | simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | best_f1 | -0.00178 | 12/1/13 | 否 | -0.03254 | -0.00265 | -0.00055 |
| MSL | simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | best_f1 | 0.00008 | 11/10/5 | 是 | -0.00046 | 0.00003 | 0.00010 |
| MSL | simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | best_f1 | 0.00004 | 8/7/11 | 是 | -0.00073 | -0.00003 | 0.00007 |
| MSL | simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | best_f1 | -0.00013 | 8/2/16 | 是 | -0.00337 | -0.00028 | 0.00000 |
| MSL | simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | best_f1 | -0.00056 | 10/1/15 | 否 | -0.00902 | -0.00091 | -0.00022 |
| MSL | simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | best_f1 | 0.00270 | 14/0/12 | 是 | -0.05323 | 0.00023 | 0.00493 |
| MSL | simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | best_f1 | 0.07201 | 18/0/8 | 否 | -0.02351 | 0.05508 | 0.07583 |
| MSL | simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | best_f1 | -0.00009 | 13/1/12 | 是 | -0.16598 | -0.00914 | 0.00654 |
| MSL | simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | best_f1 | -0.00788 | 14/1/11 | 否 | -0.17027 | -0.01210 | -0.00138 |
| MSL | interaction | interaction::path_x_protect::UU_S | interaction | zero | best_f1 | -0.00020 | 7/1/18 | 是 | -0.00349 | -0.00035 | -0.00007 |
| MSL | interaction | interaction::path_x_protect::UU_A | interaction | zero | best_f1 | -0.00279 | 11/0/15 | 是 | -0.19476 | -0.01092 | 0.00489 |
| MSL | interaction | interaction::path_x_protect::G60_S | interaction | zero | best_f1 | -0.00060 | 10/0/16 | 否 | -0.00900 | -0.00096 | -0.00027 |
| MSL | interaction | interaction::path_x_protect::G60_A | interaction | zero | best_f1 | -0.07989 | 8/0/18 | 否 | -0.39749 | -0.08544 | -0.06719 |
| MSL | interaction | interaction::path_x_pool::0 | interaction | zero | best_f1 | 0.02096 | 17/0/9 | 否 | -0.01934 | 0.01796 | 0.02257 |
| MSL | interaction | interaction::path_x_pool::S | interaction | zero | best_f1 | 0.02056 | 18/0/8 | 否 | -0.01594 | 0.01756 | 0.02202 |
| MSL | interaction | interaction::path_x_pool::A | interaction | zero | best_f1 | -0.05615 | 3/0/23 | 否 | -0.50742 | -0.06036 | -0.03810 |
| MSL | interaction | interaction::pool_x_S::F | interaction | zero | best_f1 | -0.00003 | 10/4/12 | 是 | -0.00147 | -0.00011 | 0.00002 |
| MSL | interaction | interaction::pool_x_S::J | interaction | zero | best_f1 | -0.00043 | 13/1/12 | 是 | -0.01167 | -0.00079 | 0.00002 |
| MSL | interaction | interaction::pool_x_A::F | interaction | zero | best_f1 | 0.06932 | 22/0/4 | 否 | -0.01919 | 0.05331 | 0.07286 |
| MSL | interaction | interaction::pool_x_A::J | interaction | zero | best_f1 | -0.00779 | 7/1/18 | 是 | -0.12846 | -0.00899 | -0.00296 |
| MSL | simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | macro_f1 | 0.15069 | 19/0/7 | 否 | -0.21721 | 0.13964 | 0.16541 |
| MSL | simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | macro_f1 | 0.14886 | 19/0/7 | 否 | -0.21712 | 0.13772 | 0.16350 |
| MSL | simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | macro_f1 | 0.13601 | 19/0/7 | 否 | -0.14297 | 0.12052 | 0.14717 |
| MSL | simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | macro_f1 | 0.21411 | 22/0/4 | 否 | -0.21228 | 0.20394 | 0.23117 |
| MSL | simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | macro_f1 | 0.20719 | 22/0/4 | 否 | -0.21244 | 0.19676 | 0.22397 |
| MSL | simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | macro_f1 | 0.04840 | 13/0/13 | 是 | -0.26610 | 0.02982 | 0.06098 |
| MSL | simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | macro_f1 | -0.03815 | 7/2/17 | 否 | -0.19384 | -0.04334 | -0.03192 |
| MSL | simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | macro_f1 | -0.03221 | 7/2/17 | 否 | -0.19223 | -0.03717 | -0.02581 |
| MSL | simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | macro_f1 | 0.08396 | 21/0/5 | 否 | -0.06931 | 0.06510 | 0.09009 |
| MSL | simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | macro_f1 | 0.02528 | 19/1/6 | 否 | -0.08777 | 0.01958 | 0.02980 |
| MSL | simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | macro_f1 | 0.02612 | 16/1/9 | 否 | -0.08448 | 0.02035 | 0.03054 |
| MSL | simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | macro_f1 | -0.00365 | 10/1/15 | 否 | -0.05146 | -0.00526 | -0.00174 |
| MSL | simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | macro_f1 | -0.00011 | 8/9/9 | 是 | -0.00274 | -0.00016 | -0.00000 |
| MSL | simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | macro_f1 | 0.00584 | 6/8/12 | 是 | -0.00209 | 0.00031 | 0.00615 |
| MSL | simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | macro_f1 | -0.00193 | 13/2/11 | 是 | -0.04945 | -0.00219 | -0.00003 |
| MSL | simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | macro_f1 | -0.00109 | 13/1/12 | 是 | -0.07812 | -0.00482 | 0.00199 |
| MSL | simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | macro_f1 | 0.02251 | 15/0/11 | 是 | -0.16907 | 0.01634 | 0.03018 |
| MSL | simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | macro_f1 | 0.14462 | 19/0/7 | 否 | -0.11718 | 0.12575 | 0.15509 |
| MSL | simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | macro_f1 | 0.00783 | 13/1/12 | 是 | -0.09841 | 0.00063 | 0.01208 |
| MSL | simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | macro_f1 | -0.02109 | 8/1/17 | 是 | -0.20448 | -0.02634 | -0.01376 |
| MSL | interaction | interaction::path_x_protect::UU_S | interaction | zero | macro_f1 | -0.00183 | 14/1/11 | 是 | -0.05062 | -0.00208 | 0.00013 |
| MSL | interaction | interaction::path_x_protect::UU_A | interaction | zero | macro_f1 | -0.01468 | 12/0/14 | 是 | -0.25077 | -0.02633 | -0.00524 |
| MSL | interaction | interaction::path_x_protect::G60_S | interaction | zero | macro_f1 | -0.00693 | 13/0/13 | 否 | -0.14371 | -0.01089 | -0.00145 |
| MSL | interaction | interaction::path_x_protect::G60_A | interaction | zero | macro_f1 | -0.16571 | 7/0/19 | 否 | -0.50619 | -0.17660 | -0.15209 |
| MSL | interaction | interaction::path_x_pool::0 | interaction | zero | macro_f1 | 0.06342 | 20/0/6 | 否 | -0.10305 | 0.05150 | 0.07008 |
| MSL | interaction | interaction::path_x_pool::S | interaction | zero | macro_f1 | 0.05832 | 20/0/6 | 否 | -0.10480 | 0.04628 | 0.06485 |
| MSL | interaction | interaction::path_x_pool::A | interaction | zero | macro_f1 | -0.08761 | 6/0/20 | 否 | -0.57360 | -0.09387 | -0.06817 |
| MSL | interaction | interaction::pool_x_S::F | interaction | zero | macro_f1 | 0.00594 | 10/4/12 | 否 | -0.00193 | 0.00041 | 0.00626 |
| MSL | interaction | interaction::pool_x_S::J | interaction | zero | macro_f1 | 0.00084 | 13/1/12 | 是 | -0.03457 | -0.00285 | 0.00226 |
| MSL | interaction | interaction::pool_x_A::F | interaction | zero | macro_f1 | 0.12210 | 19/0/7 | 否 | -0.04823 | 0.10486 | 0.12892 |
| MSL | interaction | interaction::pool_x_A::J | interaction | zero | macro_f1 | -0.02893 | 9/1/16 | 否 | -0.15730 | -0.03154 | -0.02379 |
| MSL | simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | ap | 0.07257 | 23/0/3 | 是 | -0.12748 | 0.06605 | 0.08057 |
| MSL | simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | ap | 0.07246 | 23/0/3 | 是 | -0.12896 | 0.06597 | 0.08052 |
| MSL | simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | ap | 0.05936 | 21/0/5 | 是 | -0.10778 | 0.05229 | 0.06604 |
| MSL | simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | ap | 0.09497 | 23/0/3 | 否 | -0.10686 | 0.08624 | 0.10304 |
| MSL | simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | ap | 0.09465 | 23/0/3 | 否 | -0.10710 | 0.08601 | 0.10272 |
| MSL | simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | ap | -0.01152 | 14/0/12 | 是 | -0.33941 | -0.02137 | 0.00160 |
| MSL | simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | ap | -0.01820 | 7/0/19 | 否 | -0.12905 | -0.01928 | -0.01377 |
| MSL | simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | ap | -0.01816 | 7/0/19 | 否 | -0.12913 | -0.01924 | -0.01372 |
| MSL | simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | ap | 0.07185 | 20/0/6 | 否 | -0.03439 | 0.05318 | 0.07610 |
| MSL | simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | ap | 0.00420 | 13/0/13 | 是 | -0.03094 | 0.00187 | 0.00560 |
| MSL | simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | ap | 0.00404 | 13/0/13 | 是 | -0.02931 | 0.00187 | 0.00537 |
| MSL | simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | ap | 0.00097 | 16/0/10 | 是 | -0.03567 | -0.00004 | 0.00244 |
| MSL | simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | ap | 0.00002 | 14/0/12 | 否 | -0.00013 | 0.00002 | 0.00003 |
| MSL | simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | ap | 0.00007 | 13/0/13 | 是 | -0.00019 | 0.00002 | 0.00008 |
| MSL | simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | ap | -0.00008 | 11/0/15 | 是 | -0.00191 | -0.00020 | -0.00001 |
| MSL | simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | ap | -0.00024 | 13/0/13 | 是 | -0.00513 | -0.00033 | -0.00005 |
| MSL | simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | ap | 0.01119 | 13/0/13 | 是 | -0.08564 | 0.00602 | 0.01507 |
| MSL | simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | ap | 0.10124 | 20/0/6 | 否 | -0.10132 | 0.08207 | 0.10934 |
| MSL | simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | ap | -0.00201 | 12/0/14 | 是 | -0.21840 | -0.01205 | 0.00664 |
| MSL | simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | ap | -0.00524 | 12/0/14 | 是 | -0.20160 | -0.01155 | 0.00261 |
| MSL | interaction | interaction::path_x_protect::UU_S | interaction | zero | ap | -0.00011 | 11/0/15 | 是 | -0.00210 | -0.00022 | -0.00003 |
| MSL | interaction | interaction::path_x_protect::UU_A | interaction | zero | ap | -0.01321 | 14/0/12 | 是 | -0.26368 | -0.02191 | -0.00319 |
| MSL | interaction | interaction::path_x_protect::G60_S | interaction | zero | ap | -0.00031 | 12/0/14 | 是 | -0.00501 | -0.00039 | -0.00013 |
| MSL | interaction | interaction::path_x_protect::G60_A | interaction | zero | ap | -0.10648 | 9/0/17 | 否 | -0.54635 | -0.11381 | -0.08889 |
| MSL | interaction | interaction::path_x_pool::0 | interaction | zero | ap | 0.02240 | 20/0/6 | 否 | -0.02631 | 0.01776 | 0.02435 |
| MSL | interaction | interaction::path_x_pool::S | interaction | zero | ap | 0.02219 | 20/0/6 | 否 | -0.02444 | 0.01763 | 0.02406 |
| MSL | interaction | interaction::path_x_pool::A | interaction | zero | ap | -0.07088 | 5/0/21 | 否 | -0.57243 | -0.07506 | -0.05081 |
| MSL | interaction | interaction::pool_x_S::F | interaction | zero | ap | 0.00005 | 10/0/16 | 是 | -0.00026 | -0.00000 | 0.00006 |
| MSL | interaction | interaction::pool_x_S::J | interaction | zero | ap | -0.00016 | 14/0/12 | 是 | -0.00476 | -0.00026 | 0.00002 |
| MSL | interaction | interaction::pool_x_A::F | interaction | zero | ap | 0.09005 | 23/0/3 | 否 | -0.01567 | 0.07221 | 0.09428 |
| MSL | interaction | interaction::pool_x_A::J | interaction | zero | ap | -0.00323 | 14/0/12 | 是 | -0.09652 | -0.00461 | 0.00050 |
| MSL | simple | simple::J_minus_F::UU_0 | J_UU_0 | F_UU_0 | auroc | 0.11600 | 21/0/5 | 是 | -0.18650 | 0.10685 | 0.12810 |
| MSL | simple | simple::J_minus_F::UU_S | J_UU_S | F_UU_S | auroc | 0.11577 | 21/0/5 | 是 | -0.18992 | 0.10668 | 0.12800 |
| MSL | simple | simple::J_minus_F::UU_A | J_UU_A | F_UU_A | auroc | 0.10000 | 22/0/4 | 是 | -0.15558 | 0.08879 | 0.11022 |
| MSL | simple | simple::J_minus_F::G60_0 | J_G60_0 | F_G60_0 | auroc | 0.14357 | 23/0/3 | 是 | -0.10107 | 0.13561 | 0.15335 |
| MSL | simple | simple::J_minus_F::G60_S | J_G60_S | F_G60_S | auroc | 0.14298 | 23/0/3 | 是 | -0.10310 | 0.13534 | 0.15282 |
| MSL | simple | simple::J_minus_F::G60_A | J_G60_A | F_G60_A | auroc | 0.01235 | 15/0/11 | 是 | -0.32342 | -0.00175 | 0.02579 |
| MSL | simple | simple::G60_minus_UU::F_0 | F_G60_0 | F_UU_0 | auroc | -0.01975 | 8/0/18 | 否 | -0.12155 | -0.02304 | -0.01568 |
| MSL | simple | simple::G60_minus_UU::F_S | F_G60_S | F_UU_S | auroc | -0.01931 | 8/0/18 | 否 | -0.11644 | -0.02258 | -0.01542 |
| MSL | simple | simple::G60_minus_UU::F_A | F_G60_A | F_UU_A | auroc | 0.08635 | 20/0/6 | 否 | -0.05763 | 0.07392 | 0.09211 |
| MSL | simple | simple::G60_minus_UU::J_0 | J_G60_0 | J_UU_0 | auroc | 0.00781 | 12/0/14 | 是 | -0.06707 | 0.00314 | 0.01080 |
| MSL | simple | simple::G60_minus_UU::J_S | J_G60_S | J_UU_S | auroc | 0.00790 | 12/0/14 | 是 | -0.06186 | 0.00333 | 0.01069 |
| MSL | simple | simple::G60_minus_UU::J_A | J_G60_A | J_UU_A | auroc | -0.00129 | 15/0/11 | 是 | -0.04211 | -0.00273 | 0.00034 |
| MSL | simple | simple::S_minus_0::F_UU | F_UU_S | F_UU_0 | auroc | 0.00004 | 16/0/10 | 是 | -0.00027 | 0.00001 | 0.00005 |
| MSL | simple | simple::S_minus_0::F_G60 | F_G60_S | F_G60_0 | auroc | 0.00048 | 15/0/11 | 是 | -0.00024 | 0.00026 | 0.00051 |
| MSL | simple | simple::S_minus_0::J_UU | J_UU_S | J_UU_0 | auroc | -0.00020 | 11/0/15 | 是 | -0.00334 | -0.00038 | -0.00007 |
| MSL | simple | simple::S_minus_0::J_G60 | J_G60_S | J_G60_0 | auroc | -0.00010 | 14/0/12 | 是 | -0.00862 | -0.00038 | 0.00024 |
| MSL | simple | simple::A_minus_0::F_UU | F_UU_A | F_UU_0 | auroc | 0.02728 | 15/0/11 | 是 | -0.15469 | 0.02122 | 0.03456 |
| MSL | simple | simple::A_minus_0::F_G60 | F_G60_A | F_G60_0 | auroc | 0.13338 | 20/0/6 | 否 | -0.12818 | 0.11601 | 0.14385 |
| MSL | simple | simple::A_minus_0::J_UU | J_UU_A | J_UU_0 | auroc | 0.01127 | 13/0/13 | 是 | -0.12977 | 0.00573 | 0.01691 |
| MSL | simple | simple::A_minus_0::J_G60 | J_G60_A | J_G60_0 | auroc | 0.00217 | 12/0/14 | 是 | -0.11502 | -0.00175 | 0.00686 |
| MSL | interaction | interaction::path_x_protect::UU_S | interaction | zero | auroc | -0.00024 | 11/0/15 | 是 | -0.00342 | -0.00041 | -0.00011 |
| MSL | interaction | interaction::path_x_protect::UU_A | interaction | zero | auroc | -0.01600 | 12/0/14 | 是 | -0.23289 | -0.02097 | -0.00733 |
| MSL | interaction | interaction::path_x_protect::G60_S | interaction | zero | auroc | -0.00059 | 12/0/14 | 是 | -0.00849 | -0.00085 | -0.00027 |
| MSL | interaction | interaction::path_x_protect::G60_A | interaction | zero | auroc | -0.13121 | 6/0/20 | 否 | -0.60209 | -0.14107 | -0.11237 |
| MSL | interaction | interaction::path_x_pool::0 | interaction | zero | auroc | 0.02756 | 18/0/8 | 否 | -0.07056 | 0.01949 | 0.03149 |
| MSL | interaction | interaction::path_x_pool::S | interaction | zero | auroc | 0.02721 | 18/0/8 | 否 | -0.06713 | 0.01946 | 0.03098 |
| MSL | interaction | interaction::path_x_pool::A | interaction | zero | auroc | -0.08765 | 6/0/20 | 否 | -0.42330 | -0.09338 | -0.07422 |
| MSL | interaction | interaction::pool_x_S::F | interaction | zero | auroc | 0.00045 | 14/0/12 | 是 | -0.00072 | 0.00022 | 0.00049 |
| MSL | interaction | interaction::pool_x_S::J | interaction | zero | auroc | 0.00009 | 15/0/11 | 是 | -0.00673 | -0.00021 | 0.00037 |
| MSL | interaction | interaction::pool_x_A::F | interaction | zero | auroc | 0.10611 | 22/0/4 | 否 | -0.04239 | 0.09449 | 0.11205 |
| MSL | interaction | interaction::pool_x_A::J | interaction | zero | auroc | -0.00910 | 12/0/14 | 是 | -0.10061 | -0.01152 | -0.00544 |

## 9. 重点 J_UU_A：匹配、筛选与原窗对照

### 9.1 主范围重点方法均值

| 数据集 | 范围 | 方法 | Best F1 | Macro-F1 | AUPR | AUROC | 有效/期望任务 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | Frozen | 0.45172 | 0.66612 | 0.36628 | 0.80200 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | F_UU_A | 0.53772 | 0.73726 | 0.45723 | 0.81498 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A | 0.54976 | 0.74699 | 0.46169 | 0.79198 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A_top | 0.45744 | 0.68830 | 0.35080 | 0.73588 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A_stable | 0.53428 | 0.73992 | 0.46192 | 0.75020 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A_match | 0.44378 | 0.67752 | 0.33717 | 0.76835 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | Only_A | 0.34257 | 0.58273 | 0.26917 | 0.70671 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_0_raw | 0.47038 | 0.66838 | 0.38845 | 0.75165 | 7/7 |
| SMD | smd_main7 | SMD 七机主结果（machine-1-1 → machine-1-2..8） | J_UU_A_raw | 0.45409 | 0.66896 | 0.38493 | 0.76450 | 7/7 |
| Boiler | boiler_all6 | Boiler 六方向等权 | Frozen | 0.35547 | 0.50459 | 0.30513 | 0.62227 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | F_UU_A | 0.27714 | 0.41033 | 0.20978 | 0.56156 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A | 0.33749 | 0.50483 | 0.28407 | 0.61459 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A_top | 0.36260 | 0.53933 | 0.30901 | 0.64346 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A_stable | 0.33088 | 0.48046 | 0.27428 | 0.58859 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A_match | 0.33377 | 0.52180 | 0.26849 | 0.62811 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | Only_A | 0.28226 | 0.41350 | 0.18671 | 0.58402 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_0_raw | 0.34748 | 0.53750 | 0.28505 | 0.60039 | 6/6 |
| Boiler | boiler_all6 | Boiler 六方向等权 | J_UU_A_raw | 0.32133 | 0.46194 | 0.25337 | 0.59735 | 6/6 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | Frozen | 0.41148 | 0.51033 | 0.33153 | 0.61029 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | F_UU_A | 0.33511 | 0.33594 | 0.21849 | 0.46467 | 26/26 |
| MSL | msl_all26 | MSL F-5 → 其余 26 个同维实体等权 | J_UU_A | 0.36534 | 0.47195 | 0.27785 | 0.56467 | 26/26 |

### 9.2 match1/2/3 原始重复

| 数据集 | 原始重复键 | Best F1 | Macro-F1 | AUPR | AUROC | 原始单元数 |
| --- | --- | --- | --- | --- | --- | --- |
| SMD | J_UU_A_match1 | 0.44651 | 0.68233 | 0.33982 | 0.77185 | 21 |
| SMD | J_UU_A_match2 | 0.44214 | 0.67457 | 0.33378 | 0.76620 | 21 |
| SMD | J_UU_A_match3 | 0.44268 | 0.67565 | 0.33791 | 0.76698 | 21 |
| Boiler | J_UU_A_match1 | 0.33389 | 0.52269 | 0.26248 | 0.62905 | 18 |
| Boiler | J_UU_A_match2 | 0.33342 | 0.52053 | 0.27091 | 0.62770 | 18 |
| Boiler | J_UU_A_match3 | 0.33400 | 0.52220 | 0.27207 | 0.62757 | 18 |

### 9.3 J_UU_A 对匹配/原窗/筛选对照的配对差

| 数据集 | 对照 | 参照 | 指标 | Δ均值 | 胜/平/负(机) | 种子翻转 | 最差机Δ | 留一最小 | 留一最大 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMD | focus::J_UU_A_minus_J_UU_A_top | J_UU_A_top | best_f1 | 0.09231 | 7/0/0 | 否 | 0.00773 | 0.08391 | 0.10641 |
| SMD | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A_stable | best_f1 | 0.01548 | 3/0/4 | 是 | -0.01283 | -0.00175 | 0.02019 |
| SMD | focus::J_UU_A_minus_J_UU_A_match | J_UU_A_match | best_f1 | 0.10598 | 6/0/1 | 否 | -0.05995 | 0.09427 | 0.13363 |
| SMD | focus::J_UU_A_minus_Only_A | Only_A | best_f1 | 0.20718 | 7/0/0 | 否 | 0.08486 | 0.19150 | 0.22757 |
| SMD | focus::J_UU_A_minus_J_UU_0_raw | J_UU_0_raw | best_f1 | 0.07937 | 6/0/1 | 否 | -0.08695 | 0.06486 | 0.10709 |
| SMD | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A_raw | best_f1 | 0.09566 | 6/0/1 | 否 | -0.08981 | 0.08216 | 0.12658 |
| SMD | focus::J_UU_A_minus_J_UU_A_top | J_UU_A_top | macro_f1 | 0.05868 | 7/0/0 | 否 | 0.00548 | 0.05263 | 0.06755 |
| SMD | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A_stable | macro_f1 | 0.00707 | 3/0/4 | 是 | -0.00910 | -0.00191 | 0.00976 |
| SMD | focus::J_UU_A_minus_J_UU_A_match | J_UU_A_match | macro_f1 | 0.06947 | 6/0/1 | 否 | -0.03610 | 0.05936 | 0.08707 |
| SMD | focus::J_UU_A_minus_Only_A | Only_A | macro_f1 | 0.16426 | 7/0/0 | 否 | 0.11745 | 0.14474 | 0.17206 |
| SMD | focus::J_UU_A_minus_J_UU_0_raw | J_UU_0_raw | macro_f1 | 0.07861 | 6/0/1 | 否 | -0.05352 | 0.04923 | 0.10063 |
| SMD | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A_raw | macro_f1 | 0.07802 | 6/0/1 | 否 | -0.05598 | 0.05881 | 0.10036 |
| SMD | focus::J_UU_A_minus_J_UU_A_top | J_UU_A_top | ap | 0.11089 | 7/0/0 | 否 | 0.02338 | 0.09902 | 0.12547 |
| SMD | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A_stable | ap | -0.00024 | 2/0/5 | 是 | -0.05879 | -0.01536 | 0.00952 |
| SMD | focus::J_UU_A_minus_J_UU_A_match | J_UU_A_match | ap | 0.12452 | 6/0/1 | 否 | -0.03888 | 0.10786 | 0.15175 |
| SMD | focus::J_UU_A_minus_Only_A | Only_A | ap | 0.19252 | 7/0/0 | 否 | 0.07947 | 0.17408 | 0.21136 |
| SMD | focus::J_UU_A_minus_J_UU_0_raw | J_UU_0_raw | ap | 0.07323 | 5/0/2 | 否 | -0.07788 | 0.05682 | 0.09842 |
| SMD | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A_raw | ap | 0.07676 | 6/0/1 | 否 | -0.06508 | 0.05918 | 0.10040 |
| SMD | focus::J_UU_A_minus_J_UU_A_top | J_UU_A_top | auroc | 0.05609 | 6/0/1 | 否 | -0.03144 | 0.04696 | 0.07068 |
| SMD | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A_stable | auroc | 0.04177 | 4/0/3 | 否 | -0.00911 | 0.00939 | 0.05025 |
| SMD | focus::J_UU_A_minus_J_UU_A_match | J_UU_A_match | auroc | 0.02363 | 5/0/2 | 否 | -0.04713 | 0.01147 | 0.03542 |
| SMD | focus::J_UU_A_minus_Only_A | Only_A | auroc | 0.08527 | 7/0/0 | 否 | 0.02794 | 0.07188 | 0.09482 |
| SMD | focus::J_UU_A_minus_J_UU_0_raw | J_UU_0_raw | auroc | 0.04033 | 5/0/2 | 否 | -0.08549 | 0.01911 | 0.06130 |
| SMD | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A_raw | auroc | 0.02748 | 5/0/2 | 否 | -0.08423 | 0.00394 | 0.04610 |
| Boiler | focus::J_UU_A_minus_J_UU_A_top | J_UU_A_top | best_f1 | -0.02511 | 1/0/5 | 否 | -0.13700 | -0.03378 | -0.00273 |
| Boiler | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A_stable | best_f1 | 0.00661 | 4/0/2 | 否 | -0.00318 | 0.00410 | 0.00857 |
| Boiler | focus::J_UU_A_minus_J_UU_A_match | J_UU_A_match | best_f1 | 0.00372 | 2/0/4 | 是 | -0.10330 | -0.02427 | 0.02512 |
| Boiler | focus::J_UU_A_minus_Only_A | Only_A | best_f1 | 0.05523 | 5/0/1 | 否 | -0.04634 | 0.02396 | 0.07554 |
| Boiler | focus::J_UU_A_minus_J_UU_0_raw | J_UU_0_raw | best_f1 | -0.00999 | 2/0/4 | 是 | -0.12175 | -0.02826 | 0.01236 |
| Boiler | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A_raw | best_f1 | 0.01616 | 5/0/1 | 否 | -0.02838 | 0.00646 | 0.02507 |
| Boiler | focus::J_UU_A_minus_J_UU_A_top | J_UU_A_top | macro_f1 | -0.03450 | 2/0/4 | 否 | -0.10396 | -0.05118 | -0.02061 |
| Boiler | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A_stable | macro_f1 | 0.02437 | 4/0/2 | 是 | -0.14973 | 0.00021 | 0.05919 |
| Boiler | focus::J_UU_A_minus_J_UU_A_match | J_UU_A_match | macro_f1 | -0.01698 | 2/0/4 | 是 | -0.10370 | -0.03722 | 0.00036 |
| Boiler | focus::J_UU_A_minus_Only_A | Only_A | macro_f1 | 0.09132 | 5/0/1 | 否 | -0.07615 | 0.06286 | 0.12482 |
| Boiler | focus::J_UU_A_minus_J_UU_0_raw | J_UU_0_raw | macro_f1 | -0.03268 | 3/0/3 | 否 | -0.36028 | -0.05827 | 0.03284 |
| Boiler | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A_raw | macro_f1 | 0.04288 | 5/0/1 | 否 | -0.09414 | 0.01260 | 0.07029 |
| Boiler | focus::J_UU_A_minus_J_UU_A_top | J_UU_A_top | ap | -0.02494 | 2/0/4 | 否 | -0.16491 | -0.03485 | 0.00306 |
| Boiler | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A_stable | ap | 0.00979 | 5/0/1 | 否 | -0.00526 | 0.00522 | 0.01280 |
| Boiler | focus::J_UU_A_minus_J_UU_A_match | J_UU_A_match | ap | 0.01558 | 2/0/4 | 是 | -0.17106 | -0.03590 | 0.05291 |
| Boiler | focus::J_UU_A_minus_Only_A | Only_A | ap | 0.09736 | 5/0/1 | 否 | -0.02236 | 0.05547 | 0.12130 |
| Boiler | focus::J_UU_A_minus_J_UU_0_raw | J_UU_0_raw | ap | -0.00098 | 3/0/3 | 是 | -0.09783 | -0.01623 | 0.01838 |
| Boiler | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A_raw | ap | 0.03069 | 5/0/1 | 是 | -0.02789 | 0.00405 | 0.04241 |
| Boiler | focus::J_UU_A_minus_J_UU_A_top | J_UU_A_top | auroc | -0.02887 | 0/0/6 | 否 | -0.07964 | -0.03324 | -0.01872 |
| Boiler | focus::J_UU_A_minus_J_UU_A_stable | J_UU_A_stable | auroc | 0.02600 | 5/0/1 | 否 | -0.01791 | 0.00936 | 0.03478 |
| Boiler | focus::J_UU_A_minus_J_UU_A_match | J_UU_A_match | auroc | -0.01352 | 3/0/3 | 否 | -0.07414 | -0.01925 | -0.00139 |
| Boiler | focus::J_UU_A_minus_Only_A | Only_A | auroc | 0.03058 | 5/0/1 | 否 | -0.03888 | 0.00774 | 0.04447 |
| Boiler | focus::J_UU_A_minus_J_UU_0_raw | J_UU_0_raw | auroc | 0.01421 | 4/0/2 | 是 | -0.18310 | -0.01434 | 0.05367 |
| Boiler | focus::J_UU_A_minus_J_UU_A_raw | J_UU_A_raw | auroc | 0.01724 | 4/0/2 | 否 | -0.04457 | -0.00350 | 0.02960 |

## 10. 集合与分数诊断

集合诊断按主范围列出 H 的纯度/召回、H 与纯稳定集合重合、H∩G60；分数诊断相对 Frozen，列出真异常、正常窗、旧阈值误报与新误报的分数漂移及排序变化。

### 10.1 H/G60 集合诊断

| 数据集 | H纯度 | H召回 | H与stable重合/H | H与stable Jaccard | H∩G60/H | H与G60 Jaccard | G60纯度 | G60召回 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMD | 0.63401 | 0.26823 | 0.78122 | 0.71250 | 0.68192 | 0.04485 | 0.08444 | 0.41734 |
| Boiler | 0.15054 | 0.06422 | 0.60421 | 0.49420 | 0.80117 | 0.05276 | 0.06644 | 0.45264 |
| MSL | 0.25315 | 0.07334 | 0.57310 | 0.44835 | 0.52744 | 0.03437 | 0.13344 | 0.38573 |

### 10.2 分数漂移与排序

| 数据集 | 方法 | 真异常漂移 | 正常漂移 | 旧阈值误报漂移 | 新误报漂移 | 正常排序漂移 | 真异常排序漂移 | Spearman |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMD | Frozen | 0.00000 | 0.00000 | 0.00000 | NA | 0.00000 | 0.00000 | 1.00000 |
| SMD | F_UU_0 | -0.42524 | -0.18611 | -0.70440 | 0.00024 | 0.00427 | -0.00868 | 0.28318 |
| SMD | F_UU_S | -0.19487 | -0.14982 | -0.49925 | 0.00018 | 0.00150 | 0.01393 | 0.33740 |
| SMD | F_UU_A | -0.14446 | -0.13689 | -0.45038 | 0.17757 | 0.00100 | 0.01397 | 0.35174 |
| SMD | F_G60_0 | -0.44881 | -0.17939 | -0.64602 | 0.10253 | 0.00383 | 0.00653 | 0.37441 |
| SMD | F_G60_S | -0.14093 | -0.13704 | -0.40114 | 0.13082 | -0.00011 | 0.02474 | 0.48984 |
| SMD | F_G60_A | -0.04997 | -0.07669 | -0.31032 | 0.20810 | -0.00019 | 0.01734 | 0.55815 |
| SMD | J_UU_0 | -0.39853 | -0.18244 | -0.69197 | 0.00443 | 0.01584 | -0.08172 | 0.25195 |
| SMD | J_UU_S | -0.16961 | -0.10310 | -0.44595 | 0.01406 | 0.00747 | -0.02235 | 0.39193 |
| SMD | J_UU_A | -0.05523 | 0.02749 | -0.35049 | 0.21611 | 0.00522 | -0.00480 | 0.43813 |
| SMD | J_G60_0 | -0.23509 | -0.03076 | -0.40057 | 0.33813 | 0.00882 | -0.06441 | 0.46088 |
| SMD | J_G60_S | -0.03770 | 0.01636 | -0.20390 | 0.30559 | 0.00413 | -0.01564 | 0.61058 |
| SMD | J_G60_A | 0.05522 | 0.18723 | -0.10182 | 0.37261 | 0.00430 | -0.01605 | 0.68726 |
| SMD | J_UU_A_top | -0.18789 | -0.06197 | -0.27094 | 0.16430 | 0.01037 | -0.05574 | 0.48308 |
| SMD | J_UU_A_stable | -0.03594 | 0.10826 | -0.32416 | 0.35545 | 0.00859 | -0.04320 | 0.27222 |
| SMD | J_UU_A_match | 0.05500 | 0.23807 | -0.02698 | 0.20976 | 0.00526 | -0.02839 | 0.66338 |
| SMD | Only_A | 0.12632 | 0.38760 | 0.00720 | 0.53043 | 0.01496 | -0.08033 | 0.61060 |
| SMD | J_UU_0_raw | -0.11875 | -0.04256 | -0.23528 | 0.23230 | 0.00561 | -0.04474 | 0.55384 |
| SMD | J_UU_A_raw | 0.04735 | 0.15499 | -0.08556 | 0.28675 | 0.00428 | -0.03322 | 0.75095 |
| Boiler | Frozen | 0.00000 | 0.00000 | 0.00000 | NA | 0.00000 | 0.00000 | 1.00000 |
| Boiler | F_UU_0 | -0.07427 | 0.03733 | -0.20546 | 0.26281 | 0.00845 | -0.06878 | 0.46515 |
| Boiler | F_UU_S | -0.04759 | 0.04127 | -0.18711 | 0.26130 | 0.00790 | -0.06386 | 0.49486 |
| Boiler | F_UU_A | 0.14560 | 0.23566 | 0.00119 | 0.50017 | 0.00695 | -0.05375 | 0.41856 |
| Boiler | F_G60_0 | -0.04188 | 0.05741 | -0.08985 | 0.25778 | 0.00361 | -0.02352 | 0.54114 |
| Boiler | F_G60_S | -0.00209 | 0.06209 | -0.06141 | 0.21471 | 0.00240 | -0.01352 | 0.57275 |
| Boiler | F_G60_A | 0.21865 | 0.27317 | 0.11981 | 0.41238 | 0.00218 | -0.00819 | 0.50750 |
| Boiler | J_UU_0 | -0.10520 | -0.02141 | -0.25318 | 0.02404 | 0.00309 | -0.01425 | 0.10299 |
| Boiler | J_UU_S | -0.07318 | -0.01692 | -0.23208 | 0.01990 | 0.00231 | -0.00601 | 0.13785 |
| Boiler | J_UU_A | 0.31900 | 0.48723 | 0.19820 | 0.53748 | 0.00066 | -0.00701 | 0.30160 |
| Boiler | J_G60_0 | -0.07161 | -0.01648 | -0.16915 | 0.07790 | 0.00280 | -0.00915 | 0.23071 |
| Boiler | J_G60_S | -0.03195 | -0.00888 | -0.11762 | 0.06214 | 0.00065 | 0.00988 | 0.27703 |
| Boiler | J_G60_A | 0.32792 | 0.50517 | 0.21466 | 0.52524 | 0.00009 | -0.00223 | 0.26459 |
| Boiler | J_UU_A_top | -0.00283 | -0.00109 | -0.05861 | 0.05991 | -0.00193 | 0.01926 | 0.37914 |
| Boiler | J_UU_A_stable | 0.31728 | 0.48601 | 0.19683 | 0.53591 | 0.00319 | -0.03048 | 0.32785 |
| Boiler | J_UU_A_match | 0.32711 | 0.49351 | 0.21642 | 0.52295 | -0.00070 | 0.00514 | 0.27334 |
| Boiler | Only_A | 0.32983 | 0.51095 | 0.21912 | 0.53342 | 0.00377 | -0.03448 | 0.43088 |
| Boiler | J_UU_0_raw | -0.04736 | -0.02062 | -0.23572 | 0.01848 | 0.00413 | -0.01775 | 0.14442 |
| Boiler | J_UU_A_raw | 0.33079 | 0.51085 | 0.21917 | 0.53970 | 0.00228 | -0.02263 | 0.43072 |
| MSL | Frozen | 0.00000 | 0.00000 | 0.00000 | NA | 0.00000 | 0.00000 | 1.00000 |
| MSL | F_UU_0 | 0.00229 | 0.00190 | 0.00281 | 0.00158 | 0.02403 | -0.14887 | 0.14908 |
| MSL | F_UU_S | 0.00229 | 0.00190 | 0.00281 | 0.00158 | 0.02403 | -0.14883 | 0.14899 |
| MSL | F_UU_A | 0.00646 | 0.00647 | 0.00943 | 0.00357 | 0.02043 | -0.12519 | 0.29123 |
| MSL | F_G60_0 | 0.00217 | 0.00188 | 0.00273 | 0.00179 | 0.02723 | -0.16542 | 0.11138 |
| MSL | F_G60_S | 0.00217 | 0.00188 | 0.00273 | 0.00179 | 0.02720 | -0.16496 | 0.11222 |
| MSL | F_G60_A | 0.00978 | 0.00689 | 0.01165 | 0.00397 | 0.00963 | -0.04964 | 0.35627 |
| MSL | J_UU_0 | 0.00369 | 0.00372 | 0.00359 | 0.00383 | 0.00673 | -0.05016 | -0.23361 |
| MSL | J_UU_S | 0.00369 | 0.00372 | 0.00359 | 0.00383 | 0.00681 | -0.05028 | -0.23394 |
| MSL | J_UU_A | 0.11980 | 0.11978 | 0.11957 | 0.11994 | 0.00694 | -0.03868 | -0.11988 |
| MSL | J_G60_0 | 0.00350 | 0.00353 | 0.00341 | 0.00364 | 0.00681 | -0.04228 | -0.21793 |
| MSL | J_G60_S | 0.00350 | 0.00353 | 0.00342 | 0.00364 | 0.00679 | -0.04241 | -0.21741 |
| MSL | J_G60_A | 0.12021 | 0.12019 | 0.11999 | 0.12024 | 0.00756 | -0.03936 | -0.12612 |

完整明细见 [diagnostics.csv](diagnostics.csv)、[diagnostics_summary.csv](diagnostics_summary.csv)、[index_diagnostics.csv](index_diagnostics.csv)、[score_diagnostics.csv](score_diagnostics.csv)。

## 11. 失败案例（自动筛选）

仅按 J_UU_A 对 Frozen、同背景基线和重点控制的逐机分数差 delta < -1e-12 自动列出；每个数据集最多显示最差的 20 行，完整见 [failures.csv](failures.csv)。

| 数据集 | 对照 | 源 | 目标 | 指标 | Δ(处理−参照) | 处理值 | 参照值 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SMD | J_UU_A_vs_F_UU_A | machine-1-1 | machine-1-8 | auroc | -0.12335 | 0.57322 | 0.69657 |
| SMD | J_UU_A_vs_Frozen | machine-1-1 | machine-1-7 | auroc | -0.10736 | 0.76457 | 0.87194 |
| SMD | J_UU_A_vs_J_UU_0 | machine-1-1 | machine-1-5 | ap | -0.10647 | 0.21568 | 0.32216 |
| SMD | J_UU_A_vs_Frozen | machine-1-1 | machine-1-6 | auroc | -0.09978 | 0.84300 | 0.94278 |
| SMD | J_UU_A_vs_J_UU_A_raw | machine-1-1 | machine-1-6 | best_f1 | -0.08981 | 0.79192 | 0.88173 |
| SMD | J_UU_A_vs_J_UU_0_raw | machine-1-1 | machine-1-6 | best_f1 | -0.08695 | 0.79192 | 0.87887 |
| SMD | J_UU_A_vs_J_UU_0_raw | machine-1-1 | machine-1-6 | auroc | -0.08549 | 0.84300 | 0.92849 |
| SMD | J_UU_A_vs_J_UU_A_raw | machine-1-1 | machine-1-6 | auroc | -0.08423 | 0.84300 | 0.92723 |
| SMD | J_UU_A_vs_Frozen | machine-1-1 | machine-1-6 | best_f1 | -0.08060 | 0.79192 | 0.87251 |
| SMD | J_UU_A_vs_Frozen | machine-1-1 | machine-1-6 | ap | -0.07854 | 0.82261 | 0.90115 |
| SMD | J_UU_A_vs_J_UU_0_raw | machine-1-1 | machine-1-6 | ap | -0.07788 | 0.82261 | 0.90049 |
| SMD | J_UU_A_vs_J_UU_0 | machine-1-1 | machine-1-5 | best_f1 | -0.07623 | 0.37053 | 0.44676 |
| SMD | J_UU_A_vs_J_UU_A_raw | machine-1-1 | machine-1-6 | ap | -0.06508 | 0.82261 | 0.88769 |
| SMD | J_UU_A_vs_J_UU_A_match | machine-1-1 | machine-1-6 | best_f1 | -0.05995 | 0.79192 | 0.85187 |
| SMD | J_UU_A_vs_F_UU_A | machine-1-1 | machine-1-7 | auroc | -0.05939 | 0.76457 | 0.82396 |
| SMD | J_UU_A_vs_J_UU_A_stable | machine-1-1 | machine-1-3 | ap | -0.05879 | 0.44578 | 0.50458 |
| SMD | J_UU_A_vs_J_UU_A_raw | machine-1-1 | machine-1-6 | macro_f1 | -0.05598 | 0.86241 | 0.91839 |
| SMD | J_UU_A_vs_J_UU_0_raw | machine-1-1 | machine-1-6 | macro_f1 | -0.05352 | 0.86241 | 0.91593 |
| SMD | J_UU_A_vs_J_UU_A_raw | machine-1-1 | machine-1-7 | auroc | -0.04964 | 0.76457 | 0.81421 |
| SMD | J_UU_A_vs_Frozen | machine-1-1 | machine-1-6 | macro_f1 | -0.04888 | 0.86241 | 0.91129 |
| Boiler | J_UU_A_vs_J_UU_0 | 3 | 2 | macro_f1 | -0.44974 | 0.06084 | 0.51058 |
| Boiler | J_UU_A_vs_J_UU_0_raw | 3 | 2 | macro_f1 | -0.36028 | 0.06084 | 0.42112 |
| Boiler | J_UU_A_vs_J_UU_0_raw | 3 | 2 | auroc | -0.18310 | 0.39077 | 0.57387 |
| Boiler | J_UU_A_vs_J_UU_A_match | 2 | 3 | ap | -0.17106 | 0.48725 | 0.65831 |
| Boiler | J_UU_A_vs_Frozen | 2 | 3 | ap | -0.16762 | 0.48725 | 0.65487 |
| Boiler | J_UU_A_vs_J_UU_A_top | 2 | 3 | ap | -0.16491 | 0.48725 | 0.65216 |
| Boiler | J_UU_A_vs_J_UU_0 | 3 | 2 | auroc | -0.15115 | 0.39077 | 0.54192 |
| Boiler | J_UU_A_vs_J_UU_A_stable | 3 | 2 | macro_f1 | -0.14973 | 0.06084 | 0.21057 |
| Boiler | J_UU_A_vs_Frozen | 2 | 1 | macro_f1 | -0.14368 | 0.31744 | 0.46113 |
| Boiler | J_UU_A_vs_F_UU_A | 3 | 2 | macro_f1 | -0.13878 | 0.06084 | 0.19963 |
| Boiler | J_UU_A_vs_J_UU_A_top | 2 | 3 | best_f1 | -0.13700 | 0.50834 | 0.64534 |
| Boiler | J_UU_A_vs_J_G60_A | 3 | 2 | macro_f1 | -0.13010 | 0.06084 | 0.19094 |
| Boiler | J_UU_A_vs_J_UU_0_raw | 3 | 2 | best_f1 | -0.12175 | 0.06672 | 0.18847 |
| Boiler | J_UU_A_vs_Frozen | 2 | 3 | best_f1 | -0.11962 | 0.50834 | 0.62796 |
| Boiler | J_UU_A_vs_J_UU_A_top | 3 | 2 | macro_f1 | -0.10396 | 0.06084 | 0.16480 |
| Boiler | J_UU_A_vs_J_UU_A_match | 3 | 2 | macro_f1 | -0.10370 | 0.06084 | 0.16454 |
| Boiler | J_UU_A_vs_J_UU_A_match | 2 | 3 | best_f1 | -0.10330 | 0.50834 | 0.61164 |
| Boiler | J_UU_A_vs_J_UU_0_raw | 3 | 2 | ap | -0.09783 | 0.02838 | 0.12622 |
| Boiler | J_UU_A_vs_J_UU_A_raw | 2 | 1 | macro_f1 | -0.09414 | 0.31744 | 0.41158 |
| Boiler | J_UU_A_vs_J_UU_A_top | 2 | 3 | macro_f1 | -0.07980 | 0.72578 | 0.80557 |
| MSL | J_UU_A_vs_Frozen | F-5 | S-2 | ap | -0.30198 | 0.17349 | 0.47547 |
| MSL | J_UU_A_vs_Frozen | F-5 | S-2 | auroc | -0.29885 | 0.53983 | 0.83868 |
| MSL | J_UU_A_vs_Frozen | F-5 | C-2 | macro_f1 | -0.28169 | 0.25606 | 0.53775 |
| MSL | J_UU_A_vs_Frozen | F-5 | M-6 | ap | -0.27350 | 0.36321 | 0.63671 |
| MSL | J_UU_A_vs_Frozen | F-5 | F-7 | macro_f1 | -0.27202 | 0.16097 | 0.43299 |
| MSL | J_UU_A_vs_Frozen | F-5 | D-14 | macro_f1 | -0.23202 | 0.46885 | 0.70086 |
| MSL | J_UU_A_vs_J_UU_0 | F-5 | S-2 | ap | -0.21840 | 0.17349 | 0.39190 |
| MSL | J_UU_A_vs_Frozen | F-5 | F-7 | auroc | -0.21687 | 0.38519 | 0.60206 |
| MSL | J_UU_A_vs_Frozen | F-5 | D-16 | macro_f1 | -0.20790 | 0.28868 | 0.49658 |
| MSL | J_UU_A_vs_Frozen | F-5 | P-10 | auroc | -0.20535 | 0.64509 | 0.85044 |
| MSL | J_UU_A_vs_Frozen | F-5 | D-14 | ap | -0.19927 | 0.26760 | 0.46687 |
| MSL | J_UU_A_vs_Frozen | F-5 | S-2 | best_f1 | -0.19156 | 0.29554 | 0.48710 |
| MSL | J_UU_A_vs_Frozen | F-5 | M-6 | best_f1 | -0.19151 | 0.45937 | 0.65088 |
| MSL | J_UU_A_vs_Frozen | F-5 | D-14 | best_f1 | -0.17843 | 0.36003 | 0.53845 |
| MSL | J_UU_A_vs_Frozen | F-5 | P-10 | best_f1 | -0.17130 | 0.22561 | 0.39690 |
| MSL | J_UU_A_vs_J_UU_0 | F-5 | S-2 | best_f1 | -0.16598 | 0.29554 | 0.46152 |
| MSL | J_UU_A_vs_F_UU_A | F-5 | P-15 | auroc | -0.15558 | 0.54206 | 0.69764 |
| MSL | J_UU_A_vs_Frozen | F-5 | D-14 | auroc | -0.14932 | 0.61389 | 0.76321 |
| MSL | J_UU_A_vs_F_UU_A | F-5 | F-7 | macro_f1 | -0.14297 | 0.16097 | 0.30394 |
| MSL | J_UU_A_vs_Frozen | F-5 | P-10 | ap | -0.13604 | 0.11527 | 0.25132 |

## 12. DACAD-R 官方选轮参照

仅取自 ../TS19/analysis/dacadr.csv 已有同任务行；其余任务记 NA，并注明 DACAD-R 与 TS20 冻结源适配协议的差异。

| 数据集 | 源 | 目标 | 可用 | Best F1 | Macro-F1 | AUPR | AUROC | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMD | machine-1-1 | machine-1-2 | 是 | 0.57508 | 0.77251 | 0.47576 | 0.85926 | 联合训练、使用目标真值选轮且有截尾；与 TS19 冻结源适配协议不同，仅作参照。；协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。 |
| SMD | machine-1-1 | machine-1-3 | 是 | 0.34609 | 0.60631 | 0.18474 | 0.77487 | 联合训练、使用目标真值选轮且有截尾；与 TS19 冻结源适配协议不同，仅作参照。；协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。 |
| SMD | machine-1-1 | machine-1-4 | 是 | 0.37482 | 0.62930 | 0.22565 | 0.73639 | 联合训练、使用目标真值选轮且有截尾；与 TS19 冻结源适配协议不同，仅作参照。；协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。 |
| SMD | machine-1-1 | machine-1-5 | 是 | 0.64444 | 0.81616 | 0.54282 | 0.85794 | 联合训练、使用目标真值选轮且有截尾；与 TS19 冻结源适配协议不同，仅作参照。；协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。 |
| SMD | machine-1-1 | machine-1-6 | 是 | 0.82841 | 0.88049 | 0.88893 | 0.93091 | 联合训练、使用目标真值选轮且有截尾；与 TS19 冻结源适配协议不同，仅作参照。；协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。 |
| SMD | machine-1-1 | machine-1-7 | 是 | 0.76934 | 0.86650 | 0.82002 | 0.90888 | 联合训练、使用目标真值选轮且有截尾；与 TS19 冻结源适配协议不同，仅作参照。；协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。 |
| SMD | machine-1-1 | machine-1-8 | 是 | 0.56743 | 0.75699 | 0.48659 | 0.79602 | 联合训练、使用目标真值选轮且有截尾；与 TS19 冻结源适配协议不同，仅作参照。；协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。 |
| SMD | machine-1-1 | machine-2-2 | 否 | NA | NA | NA | NA | 同任务官方选轮结果缺失，按协议记 NA。；结果缺失记 NA；协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。 |
| SMD | machine-1-1 | machine-2-5 | 否 | NA | NA | NA | NA | 同任务官方选轮结果缺失，按协议记 NA。；结果缺失记 NA；协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。 |
| SMD | machine-1-1 | machine-2-8 | 否 | NA | NA | NA | NA | 同任务官方选轮结果缺失，按协议记 NA。；结果缺失记 NA；协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。 |
| SMD | machine-2-1 | machine-2-2 | 否 | NA | NA | NA | NA | 同任务官方选轮结果缺失，按协议记 NA。；结果缺失记 NA；协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。 |
| SMD | machine-2-1 | machine-2-5 | 否 | NA | NA | NA | NA | 同任务官方选轮结果缺失，按协议记 NA。；结果缺失记 NA；协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。 |
| SMD | machine-2-1 | machine-2-8 | 否 | NA | NA | NA | NA | 同任务官方选轮结果缺失，按协议记 NA。；结果缺失记 NA；协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。 |

## 13. 输出文件

| 文件 | 内容 |
| --- | --- |
| counts.csv | 逐数据集逐目标标签点数/窗口数/正负窗/事件数及缺失状态 |
| runs.csv | 逐任务逐种子逐原始组（含 match1..3）指标 |
| cells.csv | 逐任务逐种子方法级指标（先平均重复） |
| machines.csv | 逐任务方法均值（再平均种子） |
| summary.csv | 分范围方法均值（再按任务等权） |
| main_table.csv | 各数据集主范围均值 |
| paired.csv | 全部配对统计（对 Frozen、同背景基线、交互、重点对照） |
| paired_pairs.csv | 配对逐任务逐种子差值 |
| paired_leaveout.csv | 逐任务剔除配对均值 |
| reversals.csv | SMD 六补充任务按源拆分与符号反转 |
| diagnostics.csv | 逐任务逐种子方法级集合与分数诊断 |
| diagnostics_summary.csv | 分范围诊断汇总 |
| index_diagnostics.csv | 逐单元集合诊断 |
| score_diagnostics.csv | 逐任务逐种子方法级分数诊断 |
| failures.csv | J_UU_A 负增量失败案例明细 |
| dacadr.csv | DACAD-R 同任务参照与 NA 说明 |
| seal_SMD.json / seal_Boiler.json / seal_MSL.json | 按数据集封存记录 |
| unlock.json / validation.json | 解锁审计与运行校验记录 |

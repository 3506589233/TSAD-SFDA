#!/usr/bin/env python3
"""Human-readable data dictionary for TS18 A output CSV tables."""
from __future__ import annotations
import pandas as pd
from pathlib import Path

STAT = {
 'mean_delta': '配对差均值（前项减后项）；先目标机内有效种子等权，再按 scope 目标机/组权重等权。',
 'median_delta': '全部有效 (源,目标,种子) 配对单元差值的中位数。',
 'median_target_delta': '目标机层面（种子内先均值）差值中位数。',
 'wins': '配对单元差值 > +1e-12 的个数。',
 'ties': '配对单元 |差值| <= 1e-12 的个数。',
 'losses': '配对单元差值 < -1e-12 的个数。',
 'target_wins': '目标机层面胜数。',
 'target_ties': '目标机层面平数。',
 'target_losses': '目标机层面负数。',
 'worst_degradation': '最差配对单元差值（最小 delta）。',
 'worst_source': '最差配对单元来源 source。',
 'worst_target': '最差配对单元目标 target。',
 'worst_seed': '最差配对单元 seed。',
 'worst_target_degradation': '最差目标机层面差值。',
 'worst_target_source': '最差目标机层面 source。',
 'worst_target_target': '最差目标机层面 target。',
 'delta_seed_42': 'seed=42 下 scope 加权配对差。',
 'delta_seed_1234': 'seed=1234 下 scope 加权配对差。',
 'delta_seed_2026': 'seed=2026 下 scope 加权配对差。',
 'n_valid_targets_seed_42': 'seed=42 有效目标机数。',
 'n_valid_targets_seed_1234': 'seed=1234 有效目标机数。',
 'n_valid_targets_seed_2026': 'seed=2026 有效目标机数。',
 'n_valid_units': '有效配对 (目标,种子) 单元数。',
 'n_expected_units': '预期配对单元数（scope 目标机数 × 3 种子）。',
 'n_missing_units': '缺失配对单元数。',
 'n_valid_targets': '有至少一个有效配对单元的目标机数。',
 'n_expected_targets': 'scope 预期目标机数。',
 'n_valid_components': '有效 scope 组件数（目标机等权或三组等权；全空组件不计）。',
 'n_expected_components': 'scope 组件总数。',
 'missing_units': '缺失配对单元列表 source->target:seed，分号分隔。',
 'missing_targets': '无任何有效配对单元的目标机列表 source->target，分号分隔。',
}

COMMON = {
 'scope': '统计范围名；详见 scopes.csv。',
 'reference': '配对参照：Frozen 或同前缀 UU。',
 'family': '重点对比族。',
 'contrast': '对比名 前组-后组。',
 'group': '方法/来源组（17 个组名之一，含 Match 平均后名称）。',
 'base': '配对后项组名。',
 'metric': '指标名：best_f1/macro_f1/ap/auroc，均越大越好。',
 'source': '源机器（machine-3-3 等）。',
 'target': '目标机（machine-3-1 等）。',
 'seed': '随机种子 42/1234/2026。',
 'group_rep': '重复编号（Match 组 1/2/3，其余 1）。',
 'rep': '重复编号。',
 'best_f1': 'Best F1：TS17 升序 PR 阈值中首次最大异常 F1 点。',
 'macro_f1': 'Macro-F1：在该阈值上严格大于判别后计算。',
 'ap': 'AUPR / average_precision_score。',
 'auroc': 'AUROC / roc_auc_score。',
 'threshold': 'TS17 评价得到的最佳阈值；单类目标/旧 3-1 为 NA。',
 'error': 'TS17 双实现四指标最大绝对差。',
 'missing': '缺失原因；旧 3-1 组内为 single-class source validation，单类目标为 single-class target。',
 'origin': '行来源：TS17_reused / TS17_old_3_1_NA / TS18A_new。',
 'n_reps': '纳入求和的完整重复数。',
 'n_seeds': '有效种子数。',
 'seeds': '有效种子列表，分号分隔。',
 'missing_seeds': '缺失种子列表，分号分隔。',
 'expected_reps': '预期重复编号。',
 'observed_reps': '观测重复编号。',
 'missing_reps': '缺失重复编号。',
 'complete': '所有预期重复均有且四指标非 NA/无穷。',
 'nonfinite_rows': '有 NA/无穷指标的行数。',
 'n_expected_cells': 'scope 预期目标×种子单元格数。',
 'n_valid_cells': '有效单元格数。',
 'n_missing_cells': '缺失单元格数。',
 'missing_cells': '缺失单元格 source->target:seed 列表。',
 'scope_name': 'scope 标识名。',
 'description': 'scope 中文说明。',
 'n_targets': 'scope 目标机数。',
 'n_seeds': '种子数。',
 'n_expected_units_per_group': '每组预期配对数。',
 'n_components': 'scope 组件数。',
 'component_weights': '组件名及权重。',
 'routes': 'scope 内路线 source->target 列表。',
 'rank': 'scope 内按指标降序排名（平均秩，并列同秩）。',
 'score': '排名表中的指标值。',
 'negative': '目标窗标签阴性数（TS17 口径，窗口任一点异常即正）。',
 'positive': '目标窗标签阳性数。',
 'protocol': 'DACAD-R 协议标记：code-margin2 Best。',
 'available': 'DACAD-R 是否有已有记录。',
 'metric_rank': '该指标 scope 内排名（平均秩）。',
 'best_f1_rank': 'best_f1 scope 内排名。',
 'macro_f1_rank': 'macro_f1 scope 内排名。',
 'ap_rank': 'ap scope 内排名。',
 'auroc_rank': 'auroc scope 内排名。',
}

TABLES = {
 'summary': ['scope','group','best_f1','macro_f1','ap','auroc','best_f1_rank','macro_f1_rank','ap_rank','auroc_rank','n_valid_targets','n_expected_targets','n_valid_cells','n_expected_cells','n_valid_components','missing_targets'],
 'rankings': ['scope','metric','rank','group','score','n_valid_targets','n_expected_targets'],
 'scopes': ['scope','description','n_targets','n_seeds','n_expected_units_per_group','n_components','component_weights','routes'],
 'cells': ['source','target','seed','group','n_reps','best_f1','macro_f1','ap','auroc'],
 'target_scores': ['source','target','group','n_seeds','seeds','missing_seeds','best_f1','macro_f1','ap','auroc'],
 'availability': ['source','target','seed','group','expected_reps','observed_reps','missing_reps','complete','nonfinite_rows'],
 'coverage': ['scope','group','n_expected_targets','n_valid_targets','n_expected_cells','n_valid_cells','n_missing_cells','missing_targets','missing_cells'],
 'paired_frozen': ['scope','reference','group','base','metric',*STAT],
 'paired_uu': ['scope','reference','group','base','metric',*STAT],
 'paired': ['scope','reference','group','base','metric',*STAT],
 'contrasts': ['scope','family','contrast','group','base','metric',*STAT],
 'direction_reversal': ['scope','family','contrast','group','base','metric','old_scope','old_delta','old_sign','delta','sign','mean_delta','median_delta','reversed','wins','ties','losses','worst_degradation','worst_source','worst_target','worst_seed','delta_seed_42','delta_seed_1234','delta_seed_2026','seed_42_sign','seed_1234_sign','seed_2026_sign','seed_42_reversed','seed_1234_reversed','seed_2026_reversed','n_seeds_valid','seed_reversed_count','seeds_consistent','all_seeds_reversed','n_valid_units','n_expected_units','n_missing_units','n_valid_targets','n_expected_targets','missing_units','missing_targets','n_leaveout','n_leaveout_determinate','n_leaveout_reversed','leaveout_all_reversed','leaveout_reversed_targets','leaveout_not_reversed_targets'],
 'direction_seed': ['scope','family','contrast','group','base','metric','seed','delta','sign','old_scope','old_delta','old_sign','reversed','n_valid_units','n_expected_units','n_valid_targets','n_expected_targets','missing_units'],
 'route_direction': ['route','source','target','route_group','family','contrast','group','base','metric','delta','sign','old_scope','old_delta','old_sign','reversed','wins','ties','losses','worst_degradation','worst_seed','delta_seed_42','delta_seed_1234','delta_seed_2026','seed_42_sign','seed_1234_sign','seed_2026_sign','seed_42_reversed','seed_1234_reversed','seed_2026_reversed','n_valid_units','n_expected_units','n_missing_units','missing_units','seeds_consistent'],
 'leave_one_out': ['scope','family','contrast','group','base','metric','excluded_route','excluded_source','excluded_target','n_valid_targets_left','n_valid_components_left','delta','sign','old_scope','old_delta','old_sign','reversed'],
 'paired_route_seed': ['route','source','target','route_group','reference','group','base','metric','seed','group_score','base_score','delta','outcome','valid'],
 'paired_route': ['route','source','target','route_group','reference','group','base','metric','n_valid_seeds','seeds','missing_seeds','mean_delta','median_delta','wins','ties','losses','worst_seed','worst_degradation'],
 'paired_leave_one_out': ['scope','reference','group','base','metric','excluded_route','excluded_source','excluded_target','n_valid_targets_left','n_valid_components_left','delta','sign','full_delta','full_sign','sign_flip'],
 'decomposition': ['scope','metric','seed','n_valid_targets','n_expected_targets','n_valid_components','n_expected_components','missing_targets','frozen','nh_uu','nh_g60','delta_frozen_nh_uu','delta_nh_uu_nh_g60','delta_frozen_nh_g60','additivity_error'],
 'decomposition_route_seed': ['route','source','target','route_group','metric','seed','complete','frozen','nh_uu','nh_g60','delta_frozen_nh_uu','delta_nh_uu_nh_g60','delta_frozen_nh_g60'],
 'source_change': ['target','group','metric','old_source','own_source','m1_source','before_source','before_frozen','before_score','before_adaptation_gain','after_source','after_frozen','after_score','after_adaptation_gain','gain_change','m1_frozen','m1_score','m1_adaptation_gain','old_3_1_frozen','old_3_1_score','old_3_1_adaptation_gain','n_seeds_before','n_seeds_after','n_seeds_m1','n_seeds_old_3_1'],
 'dual_source_machine': ['target','own_source','m1_source','group','metric','own_frozen','m1_frozen','frozen_cross_source_change','own_score','m1_score','score_cross_source_change','own_adaptation_gain','m1_adaptation_gain','adaptation_gain_cross_source_change','n_seeds_own','n_seeds_m1'],
 'dual_source_contrasts': ['target','own_source','m1_source','family','contrast','group','base','metric','own_frozen','m1_frozen','frozen_cross_source_change','own_group_score','m1_group_score','group_score_cross_source_change','own_base_score','m1_base_score','base_score_cross_source_change','own_group_adaptation_gain','m1_group_adaptation_gain','group_adaptation_gain_cross_source_change','own_base_adaptation_gain','m1_base_adaptation_gain','base_adaptation_gain_cross_source_change','own_method_diff','m1_method_diff','method_diff_cross_source_change','own_adaptation_diff','m1_adaptation_diff','adaptation_diff_cross_source_change','n_seeds_own_group','n_seeds_own_base','n_seeds_m1_group','n_seeds_m1_base'],
 'runs': ['source','target','seed','group','rep','best_f1','macro_f1','ap','auroc','threshold','error','missing','origin'],
 'counts': ['source','target','negative','positive'],
 'dacadr': ['source','target','protocol','available','best_f1','macro_f1','ap','auroc'],
 'audit_summary': ['check_id','scope','subject','status','detail','path'],
 'audit_files': ['scope','path','expected_sha','actual_sha','status','detail'],
 'audit_weights': ['scope','source','seed','path','sha256','expected_sha','bytes','state_dict_digest','expected_digest','no_bn','bn_keys','status','detail'],
 'audit_seeds': ['scope','source','seed','weight_path','run_json_path','epochs_path','selected_epoch','recomputed_epoch','selection_rule','epochs_count','status','detail'],
 'audit_bn': ['scope','source','seed','path','bn_keys','bn_buffers','expected_bn_free','status','detail'],
 'audit_results': ['scope','source','target','seed','scores_path','keys_ok','n','min','max','finite','hash_ok','done_ok','state_ok','frozen_direction_status','frozen_direction_error','status','detail'],
 'audit_pools': ['scope','source','target','seed','pool','n','size','k','added','overlap_added_TP','distinct_draws','hash','status','detail'],
 'audit_refs': ['scope','source','target','seed','n','ref_present','ref_shape','ref_hash','expected_ref_hash','ref_match','lq_ok','frozen_score_ok','status','detail'],
 'audit_standardization': ['scope','source','target','check','n','detail','status','path'],
}

EXTRA_DESC = {
 'route': '路线 source->target。', 'route_group': '路线分组：within_m1/within_m2/within_m3/within_m3_old_3_1/cross_m1_to_m2/cross_m1_to_m3。',
 'group_score': 'group 在该机该种子的指标值（重复已平均）。', 'base_score': 'base 配对值。', 'delta': 'group_score - base_score 或逐机剔除后 scope 均值差。',
 'outcome': '配对结果 win/tie/loss，1e-12 容差；无效为空。', 'valid': '该配对单元是否有效。',
 'seeds_valid': '有效种子列表。', 'excluded_route': '被剔除的 source->target。', 'excluded_source': '被剔除 source。', 'excluded_target': '被剔除 target。',
 'sign': '差值符号（1e-12 容差）。', 'full_delta': '未剔除时的 scope 加权配对差。', 'full_sign': '未剔除时符号。', 'sign_flip': '剔除后符号相对全量是否翻转（任一为 0 则空）。',
 'frozen': 'Frozen 指标值。', 'nh_uu': 'NH_UU 指标值。', 'nh_g60': 'NH_G60 指标值。',
 'delta_frozen_nh_uu': 'NH_UU - Frozen。', 'delta_nh_uu_nh_g60': 'NH_G60 - NH_UU。', 'delta_frozen_nh_g60': 'NH_G60 - Frozen。',
 'additivity_error': '(NH_UU-Frozen)+(NH_G60-NH_UU)-(NH_G60-Frozen)，应为 0。',
 'complete': '三个节点均在该机该种子有效。',
 'old_source': '换源前组内源（m2 为 machine-2-1；m3 旧为 machine-3-1）。', 'own_source': '换源后本组源（m2 仍 2-1；m3 为新源）。', 'm1_source': '对照源 machine-1-1。',
 'before_source': '换源前源；m2 与 after 相同。', 'before_frozen': '换源前该源 Frozen。', 'before_score': '换源前该源组分数。', 'before_adaptation_gain': '换源前组分数 - 换源前 Frozen。',
 'after_source': '换源后源。', 'after_frozen': '换源后该源 Frozen。', 'after_score': '换源后该源组分数。', 'after_adaptation_gain': '换源后组分数 - 换源后 Frozen。',
 'gain_change': 'after_adaptation_gain - before_adaptation_gain。', 'm1_frozen': '1-1 源 Frozen。', 'm1_score': '1-1 源组分数。', 'm1_adaptation_gain': '1-1 源适应增量。',
 'old_3_1_frozen': '旧 3-1 源 Frozen（无记录，NA）。', 'old_3_1_score': '旧 3-1 源组分数（NA）。', 'old_3_1_adaptation_gain': '旧 3-1 源适应增量（NA）。',
 'n_seeds_before': '换源前有效种子数。', 'n_seeds_after': '换源后有效种子数。', 'n_seeds_m1': '1-1 有效种子数。', 'n_seeds_old_3_1': '旧 3-1 有效种子数（0）。',
 'own_frozen': '本组源 Frozen。', 'm1_frozen': '1-1 源 Frozen。', 'frozen_cross_source_change': 'own_frozen - m1_frozen。', 'own_score': '本组源该组分数。', 'm1_score': '1-1 源该组分数。', 'score_cross_source_change': 'own_score - m1_score。',
 'own_adaptation_gain': '本组源适应增量 own_score-own_frozen。', 'm1_adaptation_gain': '1-1 源适应增量。', 'adaptation_gain_cross_source_change': 'own_adaptation_gain - m1_adaptation_gain。', 'n_seeds_own': '本组源有效种子数。', 'n_seeds_m1': '1-1 有效种子数。',
 'own_group_score': '本组源 group 分数。', 'm1_group_score': '1-1 源 group 分数。', 'group_score_cross_source_change': 'own_group_score - m1_group_score。', 'own_base_score': '本组源 base 分数。', 'm1_base_score': '1-1 源 base 分数。', 'base_score_cross_source_change': 'own_base_score - m1_base_score。',
 'own_group_adaptation_gain': '本组源 group 适应增量。', 'm1_group_adaptation_gain': '1-1 源 group 适应增量。', 'group_adaptation_gain_cross_source_change': '两者之差。', 'own_base_adaptation_gain': '本组源 base 适应增量。', 'm1_base_adaptation_gain': '1-1 源 base 适应增量。', 'base_adaptation_gain_cross_source_change': '两者之差。',
 'own_method_diff': '本组源 group-base 方法差。', 'm1_method_diff': '1-1 源 group-base 方法差。', 'method_diff_cross_source_change': 'own_method_diff - m1_method_diff。', 'own_adaptation_diff': '本组源 group/base 适应增量之差。', 'm1_adaptation_diff': '1-1 源 group/base 适应增量之差。', 'adaptation_diff_cross_source_change': '两者之差。',
 'n_seeds_own_group': '本组源 group 有效种子数。', 'n_seeds_own_base': '本组源 base 有效种子数。', 'n_seeds_m1_group': '1-1 源 group 有效种子数。', 'n_seeds_m1_base': '1-1 源 base 有效种子数。',
 'old_scope': '方向参照 scope：old_m1_six。', 'old_delta': 'old_m1_six 的均差。', 'old_sign': 'old_m1_six 差值符号。', 'reversed': '当前符号与旧符号均非零且相反。', 'sign': '当前差值符号。',
 'seed_42_sign': 'seed42 差值符号。', 'seed_1234_sign': 'seed1234 差值符号。', 'seed_2026_sign': 'seed2026 差值符号。', 'seed_42_reversed': 'seed42 相对 old_sign 是否反向。', 'seed_1234_reversed': 'seed1234 相对 old_sign 是否反向。', 'seed_2026_reversed': 'seed2026 相对 old_sign 是否反向。',
 'n_seeds_valid': '有效种子数。', 'seed_reversed_count': '反向种子计数。', 'seeds_consistent': '三种子同号且与总符号一致。', 'all_seeds_reversed': '三种子均相对旧符号反向且旧符号非零。',
 'n_leaveout': '可剔除路线数。', 'n_leaveout_determinate': '剔除后有确定符号的路线数。', 'n_leaveout_reversed': '剔除后反向的路线数。', 'leaveout_all_reversed': '所有剔除均反向。', 'leaveout_reversed_targets': '剔除后反向的目标机列表。', 'leaveout_not_reversed_targets': '未反向目标机列表。',
 'n_valid_targets_left': '剔除后有效目标机数。', 'n_valid_components_left': '剔除后有效组件数。',
 'route_group': '路线分组。', 'pool': '池名 UU/D60/G60/TP/TPr/G_TP/MatchTP_1..3/MatchTPr_1..3。', 'n': '目标窗总数。', 'size': '池大小。', 'k': 'TP 相对 L 的补入预算。', 'added': '池中不在 L 的窗口数。', 'overlap_added_TP': '新增窗口与 TP 新增窗口交集。', 'distinct_draws': '对齐流中不同窗口数。', 'hash': '池索引 SHA256。',
 'ref_present': 'index.npz 是否含 ref 参照索引。', 'ref_shape': 'ref 形状。', 'ref_hash': 'ref 内容 SHA256。', 'expected_ref_hash': '独立重建的 TS3 参照索引 SHA256。', 'ref_match': 'ref 与独立重建一致。', 'lq_ok': 'L/Q 池大小与 Frozen+seed 排名规则一致。', 'frozen_score_ok': 'index.npz 的 Frozen 与 scores.npz 的 Frozen 一致。',
 'keys_ok': 'scores.npz 17 个组名与长度/范围检查。', 'min': '全部评分最小值。', 'max': '全部评分最大值。', 'finite': '全部评分有限。', 'hash_ok': '权重/结果封存哈希一致。', 'done_ok': 'done.json 文件哈希一致。', 'state_ok': 'state.json 身份/源/计划哈希一致。', 'frozen_direction_status': 'Frozen 分数方向独立重算状态。', 'frozen_direction_error': '重算 Frozen 最大绝对误差。',
 'no_bn': '纯 state_dict 中无 BatchNorm running/buffer/键。', 'bn_keys': '发现的 BN 键。', 'bn_buffers': 'BN buffer 数量（期望 0）。', 'expected_bn_free': '协议预期无 BN。',
 'selected_epoch': 'run.json 记录选中轮。', 'recomputed_epoch': '按 TS18 AUROC→AP→最早轮重算选中轮。', 'selection_rule': 'run.json 选轮规则文本。', 'epochs_count': 'epochs.json 轮数（期望 20）。',
 'check_id': '审计检查标识。', 'subject': '审计对象（源/目标/种子等）。', 'status': 'PASS/FAIL/PENDING/SKIP。', 'detail': '说明/错误详情。', 'path': '相关文件路径。',
 'expected_sha': '期望 SHA256。', 'actual_sha': '实际 SHA256。', 'sha256': '实际权重 SHA256。', 'bytes': '文件字节数。', 'state_dict_digest': '纯 state_dict 摘要。', 'expected_digest': 'run.json 记录摘要。',
 'weight_path': '权重文件。', 'run_json_path': 'run.json。', 'epochs_path': 'epochs.json。', 'min': '最小值。', 'max': '最大值。', 'finite': '是否有限。',
 'scope_name': 'scope 名。', 'seed_val': 'seed。',
}

def _desc(table, col):
    if col in EXTRA_DESC:
        return EXTRA_DESC[col]
    if col in COMMON:
        return COMMON[col]
    if col in STAT:
        return STAT[col]
    return col

def write_columns(out_dir):
    rows = []
    for table, cols in TABLES.items():
        for col in cols:
            rows.append(dict(table=table, column=col, description=_desc(table, col)))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=['table', 'column', 'description']).to_csv(
        out / 'columns.csv', index=False, encoding='utf-8')

if __name__ == '__main__':
    write_columns(Path(__file__).resolve().parent.parent / 'analysis' / 'A')

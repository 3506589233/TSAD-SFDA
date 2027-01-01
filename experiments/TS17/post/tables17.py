"""TS17 汇总与配对比较表。

公开入口为 ``summarize(df, out)``。输入是一行一个观测重复的 pandas 表，
列为 source, target, seed, group, rep, best_f1, macro_f1, ap, auroc, threshold。
source/target 使用 machine-X-Y 格式；seed 为 42/1234/2026。四指标均越大越好，
threshold 仅为协议列，不参与任何统计。

聚合顺序始终为先对重复求均值、再对种子求均值、再对目标机等权。
缺失或重复次数不全的单元格不进入有效集；配对比较只在双方均有效的
(source, target, seed) 共同有效集上进行，并列出缺项和有效数。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "summarize", "METRICS", "SEEDS", "GROUPS", "SCOPES", "CONTRASTS",
    "M1_SIX", "M1_SEVEN", "M2_WITHIN", "M3_WITHIN", "CROSS_M2", "CROSS_M3",
]

METRICS = ("best_f1", "macro_f1", "ap", "auroc")
_METRICS = list(METRICS)
SEEDS = (42, 1234, 2026)
_SEEDS = list(SEEDS)
_TOL = 1e-12
_MACHINE_RE = re.compile(r"^machine-(\d+)-(\d+)$")


def _routes(source: str, targets: list[str]) -> tuple[tuple[str, str], ...]:
    return tuple((source, target) for target in targets)


M1 = "machine-1-1"
M2 = "machine-2-1"
M3 = "machine-3-1"

M1_SIX = _routes(M1, [
    "machine-1-2", "machine-1-3", "machine-1-4",
    "machine-1-5", "machine-1-6", "machine-1-8",
])
M1_SEVEN = _routes(M1, [f"machine-1-{i}" for i in range(2, 9)])
M2_WITHIN = _routes(M2, [f"machine-2-{i}" for i in range(2, 10)])
M3_WITHIN = _routes(M3, [f"machine-3-{i}" for i in range(2, 12)])
CROSS_M2 = _routes(M1, [f"machine-2-{i}" for i in (2, 5, 8)])
CROSS_M3 = _routes(M1, [f"machine-3-{i}" for i in (2, 5, 8)])

ALL_ROUTES = M1_SEVEN + M2_WITHIN + M3_WITHIN + CROSS_M2 + CROSS_M3
_ROUTE_ORDER = {route: i for i, route in enumerate(ALL_ROUTES)}
_ALLOWED_ROUTE_SET = set(ALL_ROUTES)


def _route_group(route: tuple[str, str]) -> str:
    if route in set(M1_SEVEN):
        return "within_m1"
    if route in set(M2_WITHIN):
        return "within_m2"
    if route in set(M3_WITHIN):
        return "within_m3"
    if route in set(CROSS_M2):
        return "cross_m1_to_m2"
    return "cross_m1_to_m3"


def _scope_components(scope: str) -> tuple[dict[str, Any], ...]:
    return SCOPES[scope]["components"]


def _scope_routes(scope: str) -> tuple[tuple[str, str], ...]:
    routes: list[tuple[str, str]] = []
    for component in _scope_components(scope):
        routes.extend(component["routes"])
    return tuple(routes)


SCOPES: dict[str, dict[str, Any]] = {
    "old_m1_six": {
        "description": "旧 m1 六机（排除 1-7）",
        "components": ({
            "name": "old_m1_six", "routes": M1_SIX, "weight": 1.0,
        },),
    },
    "m1_7": {
        "description": "m1 的 1-7 单机",
        "components": ({
            "name": "m1_7", "routes": _routes(M1, ["machine-1-7"]),
            "weight": 1.0,
        },),
    },
    "m1_seven": {
        "description": "m1 七机",
        "components": ({
            "name": "m1_seven", "routes": M1_SEVEN, "weight": 1.0,
        },),
    },
    "m2_within": {
        "description": "m2 组内八目标机",
        "components": ({
            "name": "m2_within", "routes": M2_WITHIN, "weight": 1.0,
        },),
    },
    "m3_within": {
        "description": "m3 组内十目标机",
        "components": ({
            "name": "m3_within", "routes": M3_WITHIN, "weight": 1.0,
        },),
    },
    "cross_m1_m2": {
        "description": "跨组路线 1-1→m2 的 2,5,8",
        "components": ({
            "name": "cross_m1_m2", "routes": CROSS_M2, "weight": 1.0,
        },),
    },
    "cross_m1_m3": {
        "description": "跨组路线 1-1→m3 的 2,5,8",
        "components": ({
            "name": "cross_m1_m3", "routes": CROSS_M3, "weight": 1.0,
        },),
    },
    "new_within": {
        "description": "新增组内合计：m2+m3 十八目标机等权",
        "components": ({
            "name": "m2_m3_within", "routes": M2_WITHIN + M3_WITHIN,
            "weight": 1.0,
        },),
    },
    "cross_all": {
        "description": "跨组合计：两条跨组路线六目标机等权",
        "components": ({
            "name": "cross_all", "routes": CROSS_M2 + CROSS_M3,
            "weight": 1.0,
        },),
    },
    "within_all_machines": {
        "description": "三组组内全机等权：m1+m2+m3 二十五目标机",
        "components": ({
            "name": "within_all_machines",
            "routes": M1_SEVEN + M2_WITHIN + M3_WITHIN,
            "weight": 1.0,
        },),
    },
    "within_group_equal": {
        "description": "三组组内组等权：m1/m2/m3 三组各 1/3",
        "components": (
            {"name": "m1_seven", "routes": M1_SEVEN, "weight": 1.0 / 3.0},
            {"name": "m2_within", "routes": M2_WITHIN, "weight": 1.0 / 3.0},
            {"name": "m3_within", "routes": M3_WITHIN, "weight": 1.0 / 3.0},
        ),
    },
}

_PREFIXES = ("A0", "NH")
_METHODS = ("UU", "D60", "G60", "TP", "TPr", "G_TP")
GROUPS = (
    "Frozen",
    *[f"A0_{method}" for method in _METHODS],
    *[f"NH_{method}" for method in _METHODS],
    "NH_MatchTP", "NH_MatchTPr",
    "B10_D60", "B10_G60",
)
_GROUP_INDEX = {group: i for i, group in enumerate(GROUPS)}
_MATCH_GROUPS = frozenset({"NH_MatchTP", "NH_MatchTPr"})
EXPECTED_REPS = {
    group: ((1, 2, 3) if group in _MATCH_GROUPS else (1,))
    for group in GROUPS
}

# (family, first group, second group); every contrast is first minus second.
CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("G60-D60", "A0_G60", "A0_D60"),
    ("G60-D60", "NH_G60", "NH_D60"),
    ("G60-D60", "B10_G60", "B10_D60"),
    ("TP-G_TP", "A0_TP", "A0_G_TP"),
    ("TP-G_TP", "NH_TP", "NH_G_TP"),
    ("TPr-TP", "A0_TPr", "A0_TP"),
    ("TPr-TP", "NH_TPr", "NH_TP"),
    ("TP-MatchTP", "NH_TP", "NH_MatchTP"),
    ("TPr-MatchTPr", "NH_TPr", "NH_MatchTPr"),
    ("NH_P10-A0", "NH_UU", "A0_UU"),
    ("NH_P10-A0", "NH_D60", "A0_D60"),
    ("NH_P10-A0", "NH_G60", "A0_G60"),
    ("NH_P10-A0", "NH_TP", "A0_TP"),
    ("NH_P10-A0", "NH_TPr", "A0_TPr"),
    ("NH_P10-A0", "NH_G_TP", "A0_G_TP"),
    ("B10-P10", "B10_D60", "NH_D60"),
    ("B10-P10", "B10_G60", "NH_G60"),
)

DUAL_SOURCE_TARGETS = (
    ("machine-2-2", "machine-2-1"),
    ("machine-2-5", "machine-2-1"),
    ("machine-2-8", "machine-2-1"),
    ("machine-3-2", "machine-3-1"),
    ("machine-3-5", "machine-3-1"),
    ("machine-3-8", "machine-3-1"),
)

_REQUIRED = [
    "source", "target", "seed", "group", "rep",
    "best_f1", "macro_f1", "ap", "auroc", "threshold",
]
_KEY_COLUMNS = ["source", "target", "seed", "group", "rep"]

_CELL_COLUMNS = ["source", "target", "seed", "group", "n_reps", *_METRICS]
_TARGET_COLUMNS = [
    "source", "target", "group", "n_seeds", "seeds", "missing_seeds",
    *_METRICS,
]
_AVAIL_COLUMNS = [
    "source", "target", "seed", "group", "expected_reps", "observed_reps",
    "missing_reps", "complete", "nonfinite_rows",
]
_COVERAGE_COLUMNS = [
    "scope", "group", "n_expected_targets", "n_valid_targets",
    "n_expected_cells", "n_valid_cells", "n_missing_cells",
    "missing_targets", "missing_cells",
]
_STAT_COLUMNS = [
    "mean_delta", "median_delta", "median_target_delta",
    "wins", "ties", "losses",
    "target_wins", "target_ties", "target_losses",
    "worst_degradation", "worst_source", "worst_target", "worst_seed",
    "worst_target_degradation", "worst_target_source",
    "worst_target_target",
    "delta_seed_42", "delta_seed_1234", "delta_seed_2026",
    "n_valid_targets_seed_42", "n_valid_targets_seed_1234",
    "n_valid_targets_seed_2026",
    "n_valid_units", "n_expected_units", "n_missing_units",
    "n_valid_targets", "n_expected_targets",
    "n_valid_components", "n_expected_components",
    "missing_units", "missing_targets",
]
_PAIRED_COLUMNS = ["scope", "reference", "group", "base", "metric", *_STAT_COLUMNS]
_CONTRAST_COLUMNS = [
    "scope", "family", "contrast", "group", "base", "metric", *_STAT_COLUMNS,
]
_SUMMARY_COLUMNS = [
    "scope", "group", *_METRICS,
    *[f"{metric}_rank" for metric in METRICS],
    "n_valid_targets", "n_expected_targets",
    "n_valid_cells", "n_expected_cells",
    "n_valid_components", "missing_targets",
]
_RANKING_COLUMNS = [
    "scope", "metric", "rank", "group", "score",
    "n_valid_targets", "n_expected_targets",
]
_DIRECTION_COLUMNS = [
    "scope", "family", "contrast", "group", "base", "metric",
    "old_scope", "old_delta", "old_sign",
    "delta", "sign", "mean_delta", "median_delta", "reversed",
    "wins", "ties", "losses",
    "worst_degradation", "worst_source", "worst_target", "worst_seed",
    "delta_seed_42", "delta_seed_1234", "delta_seed_2026",
    "seed_42_sign", "seed_1234_sign", "seed_2026_sign",
    "seed_42_reversed", "seed_1234_reversed", "seed_2026_reversed",
    "n_seeds_valid", "seed_reversed_count", "seeds_consistent",
    "all_seeds_reversed",
    "n_valid_units", "n_expected_units", "n_missing_units",
    "n_valid_targets", "n_expected_targets",
    "missing_units", "missing_targets",
    "n_leaveout", "n_leaveout_determinate", "n_leaveout_reversed",
    "leaveout_all_reversed", "leaveout_reversed_targets",
    "leaveout_not_reversed_targets",
]
_DIRECTION_SEED_COLUMNS = [
    "scope", "family", "contrast", "group", "base", "metric", "seed",
    "delta", "sign", "old_scope", "old_delta", "old_sign", "reversed",
    "n_valid_units", "n_expected_units", "n_valid_targets",
    "n_expected_targets", "missing_units",
]
_ROUTE_DIRECTION_COLUMNS = [
    "route", "source", "target", "route_group", "family", "contrast",
    "group", "base", "metric", "delta", "sign", "old_scope", "old_delta",
    "old_sign", "reversed", "wins", "ties", "losses",
    "worst_degradation", "worst_seed",
    "delta_seed_42", "delta_seed_1234", "delta_seed_2026",
    "seed_42_sign", "seed_1234_sign", "seed_2026_sign",
    "seed_42_reversed", "seed_1234_reversed", "seed_2026_reversed",
    "n_valid_units", "n_expected_units", "n_missing_units",
    "missing_units", "seeds_consistent",
]
_LEAVEOUT_COLUMNS = [
    "scope", "family", "contrast", "group", "base", "metric",
    "excluded_route", "excluded_source", "excluded_target",
    "n_valid_targets_left", "n_valid_components_left",
    "delta", "sign", "old_scope", "old_delta", "old_sign", "reversed",
]
_DUAL_MACHINE_COLUMNS = [
    "target", "own_source", "m1_source", "group", "metric",
    "own_frozen", "m1_frozen", "frozen_cross_source_change",
    "own_score", "m1_score", "score_cross_source_change",
    "own_adaptation_gain", "m1_adaptation_gain",
    "adaptation_gain_cross_source_change",
    "n_seeds_own", "n_seeds_m1",
]
_DUAL_CONTRAST_COLUMNS = [
    "target", "own_source", "m1_source", "family", "contrast",
    "group", "base", "metric",
    "own_frozen", "m1_frozen", "frozen_cross_source_change",
    "own_group_score", "m1_group_score",
    "group_score_cross_source_change",
    "own_base_score", "m1_base_score", "base_score_cross_source_change",
    "own_group_adaptation_gain", "m1_group_adaptation_gain",
    "group_adaptation_gain_cross_source_change",
    "own_base_adaptation_gain", "m1_base_adaptation_gain",
    "base_adaptation_gain_cross_source_change",
    "own_method_diff", "m1_method_diff", "method_diff_cross_source_change",
    "own_adaptation_diff", "m1_adaptation_diff",
    "adaptation_diff_cross_source_change",
    "n_seeds_own_group", "n_seeds_own_base",
    "n_seeds_m1_group", "n_seeds_m1_base",
]


def _sign(value: float | None) -> int:
    """Sign with the same tie tolerance as the paired comparisons."""
    if value is None:
        return 0
    value = float(value)
    if not np.isfinite(value):
        return 0
    if value > _TOL:
        return 1
    if value < -_TOL:
        return -1
    return 0


def _outcome_counts(values: np.ndarray) -> tuple[int, int, int]:
    values = np.asarray(values, dtype=float)
    wins = int(np.count_nonzero(values > _TOL))
    losses = int(np.count_nonzero(values < -_TOL))
    return wins, int(values.size - wins - losses), losses


def _finite_diff(a: float | None, b: float | None) -> float:
    if a is None or b is None:
        return float("nan")
    a = float(a)
    b = float(b)
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("nan")
    return a - b


def _scope_weighted_value(
    scope: str,
    target_values: dict[tuple[str, str], float],
    exclude: set[tuple[str, str]] | None = None,
) -> tuple[float, int, int]:
    """Average target values with component weights, renormalizing on data."""
    excluded = exclude or set()
    total_weight = 0.0
    weighted_sum = 0.0
    n_targets = 0
    n_components = 0
    for component in _scope_components(scope):
        values: list[float] = []
        for route in component["routes"]:
            if route in excluded:
                continue
            value = target_values.get(route, float("nan"))
            if np.isfinite(value):
                values.append(float(value))
        if not values:
            continue
        weighted_sum += float(component["weight"]) * float(np.mean(values))
        total_weight += float(component["weight"])
        n_targets += len(values)
        n_components += 1
    if total_weight <= 0.0 or n_targets == 0:
        return float("nan"), 0, 0
    return weighted_sum / total_weight, n_targets, n_components


def _validate_and_pool(df: pd.DataFrame) -> tuple[
    pd.DataFrame, dict[tuple[str, str, int, str], dict[str, float]],
    pd.DataFrame, dict[tuple[str, str, str], dict[str, Any]], pd.DataFrame,
]:
    """Validate rows, average complete repeats, seeds and keep missing metadata."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas.DataFrame")
    missing_columns = [column for column in _REQUIRED if column not in df.columns]
    if missing_columns:
        raise ValueError(f"df 缺少必需列: {missing_columns}")
    if df.empty:
        raise ValueError("df 为空")

    data = df.loc[:, _REQUIRED].copy()
    key_columns = ["source", "target", "seed", "group", "rep"]
    if data[key_columns].isna().any().any():
        raise ValueError("source、target、seed、group、rep 不能缺失")
    data["source"] = data["source"].astype(str)
    data["target"] = data["target"].astype(str)
    data["group"] = data["group"].astype(str)

    observed_groups = set(data["group"])
    unknown_groups = sorted(observed_groups - set(GROUPS))
    if unknown_groups:
        raise ValueError(f"group 含有未定义取值: {unknown_groups}")

    bad_routes: list[str] = []
    for source, target in zip(data["source"], data["target"]):
        if (
            not _MACHINE_RE.match(source)
            or not _MACHINE_RE.match(target)
            or (source, target) not in _ALLOWED_ROUTE_SET
        ):
            bad_routes.append(f"{source}->{target}")
    if bad_routes:
        sample = sorted(set(bad_routes))[:10]
        raise ValueError(f"source/target 不在 TS17 预定路线内: {sample}")

    seed_values = pd.to_numeric(data["seed"], errors="coerce").to_numpy(dtype=float)
    if (
        not np.isfinite(seed_values).all()
        or not np.all(seed_values % 1 == 0)
        or not set(seed_values.astype(int)).issubset(set(SEEDS))
    ):
        raise ValueError("seed 必须为整数 42、1234、2026 之一")
    data["seed"] = seed_values.astype(int)

    rep_values = pd.to_numeric(data["rep"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(rep_values).all() or not np.all(rep_values % 1 == 0):
        raise ValueError("rep 必须为整数")
    data["rep"] = rep_values.astype(int)
    expected_sets = {group: set(EXPECTED_REPS[group]) for group in GROUPS}
    for group, rep in zip(data["group"], data["rep"]):
        if int(rep) not in expected_sets[group]:
            raise ValueError(
                f"group={group} 的 rep={int(rep)} 不在预期重复 {sorted(expected_sets[group])}"
            )

    for metric in _METRICS:
        original = data[metric]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & numeric.isna()
        if invalid.any():
            bad = original.loc[invalid].iloc[0]
            raise ValueError(f"指标 {metric!r} 含非数值: {bad!r}")
        values = numeric.to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError(f"指标 {metric!r} 含无穷值")
        data[metric] = values

    if data.duplicated(_KEY_COLUMNS).any():
        duplicated = data.loc[
            data.duplicated(_KEY_COLUMNS, keep=False), _KEY_COLUMNS
        ]
        raise ValueError(
            "同一 source/target/seed/group/rep 存在重复行: "
            f"{duplicated.drop_duplicates().to_dict('records')}"
        )

    observed: dict[tuple[str, str, int, str], pd.DataFrame] = {}
    for key, group_frame in data.groupby(
        ["source", "target", "seed", "group"], sort=False, dropna=False,
    ):
        cell_key = (str(key[0]), str(key[1]), int(key[2]), str(key[3]))
        observed[cell_key] = group_frame

    cell_map: dict[tuple[str, str, int, str], dict[str, float]] = {}
    cell_rows: list[dict[str, Any]] = []
    availability_rows: list[dict[str, Any]] = []
    for source, target in ALL_ROUTES:
        for seed in SEEDS:
            for group in GROUPS:
                key = (source, target, seed, group)
                sub = observed.get(key)
                expected_reps = list(EXPECTED_REPS[group])
                if sub is None:
                    observed_reps: list[int] = []
                    nonfinite_rows = 0
                else:
                    observed_reps = sorted(int(rep) for rep in sub["rep"].unique())
                    nonfinite_rows = int(
                        sub[_METRICS].isna().any(axis=1).sum()
                    )
                missing_reps = [
                    rep for rep in expected_reps if rep not in observed_reps
                ]
                complete = (
                    set(observed_reps) == set(expected_reps)
                    and nonfinite_rows == 0
                )
                availability_rows.append({
                    "source": source,
                    "target": target,
                    "seed": seed,
                    "group": group,
                    "expected_reps": ";".join(str(rep) for rep in expected_reps),
                    "observed_reps": ";".join(str(rep) for rep in observed_reps),
                    "missing_reps": ";".join(str(rep) for rep in missing_reps),
                    "complete": bool(complete),
                    "nonfinite_rows": nonfinite_rows,
                })
                if not complete:
                    continue
                assert sub is not None
                means = {
                    metric: float(sub[metric].mean()) for metric in _METRICS
                }
                cell_map[key] = means
                cell_rows.append({
                    "source": source,
                    "target": target,
                    "seed": seed,
                    "group": group,
                    "n_reps": len(expected_reps),
                    **means,
                })

    cells_df = pd.DataFrame(cell_rows, columns=_CELL_COLUMNS)
    availability_df = pd.DataFrame(availability_rows, columns=_AVAIL_COLUMNS)

    target_rows: list[dict[str, Any]] = []
    target_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for source, target in ALL_ROUTES:
        for group in GROUPS:
            valid_seeds: list[int] = []
            for seed in SEEDS:
                if (source, target, seed, group) in cell_map:
                    valid_seeds.append(seed)
            if not valid_seeds:
                continue
            means = {
                metric: float(np.mean([
                    cell_map[(source, target, seed, group)][metric]
                    for seed in valid_seeds
                ]))
                for metric in _METRICS
            }
            missing_seeds = [seed for seed in SEEDS if seed not in valid_seeds]
            target_map[(source, target, group)] = {
                "n_seeds": len(valid_seeds),
                "seeds": ";".join(str(seed) for seed in valid_seeds),
                "missing_seeds": ";".join(str(seed) for seed in missing_seeds),
                **means,
            }
            target_rows.append({
                "source": source,
                "target": target,
                "group": group,
                "n_seeds": len(valid_seeds),
                "seeds": ";".join(str(seed) for seed in valid_seeds),
                "missing_seeds": ";".join(str(seed) for seed in missing_seeds),
                **means,
            })
    target_df = pd.DataFrame(target_rows, columns=_TARGET_COLUMNS)
    return cells_df, cell_map, target_df, target_map, availability_df


def _build_coverage(
    cell_map: dict[tuple[str, str, int, str], dict[str, float]],
    target_map: dict[tuple[str, str, str], dict[str, Any]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scope in SCOPES:
        routes = _scope_routes(scope)
        for group in GROUPS:
            missing_cells: list[str] = []
            missing_targets: list[str] = []
            valid_targets = 0
            valid_cells = 0
            for source, target in routes:
                target_valid = False
                for seed in SEEDS:
                    if (source, target, seed, group) in cell_map:
                        valid_cells += 1
                        target_valid = True
                    else:
                        missing_cells.append(f"{source}->{target}:{seed}")
                if target_valid:
                    valid_targets += 1
                else:
                    missing_targets.append(f"{source}->{target}")
            rows.append({
                "scope": scope,
                "group": group,
                "n_expected_targets": len(routes),
                "n_valid_targets": valid_targets,
                "n_expected_cells": len(routes) * len(SEEDS),
                "n_valid_cells": valid_cells,
                "n_missing_cells": len(routes) * len(SEEDS) - valid_cells,
                "missing_targets": ";".join(missing_targets),
                "missing_cells": ";".join(missing_cells),
            })
    return pd.DataFrame(rows, columns=_COVERAGE_COLUMNS)


def _paired_stats(
    scope: str,
    first: str,
    second: str,
    metric: str,
    cell_map: dict[tuple[str, str, int, str], dict[str, float]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Paired first-second statistics on the common valid unit set."""
    routes = _scope_routes(scope)
    units: list[tuple[tuple[str, str], int, float]] = []
    missing: list[str] = []
    target_values: dict[tuple[str, str], float] = {}
    seed_target_values: dict[int, dict[tuple[str, str], float]] = {
        seed: {} for seed in SEEDS
    }
    seed_unit_counts: dict[int, int] = {seed: 0 for seed in SEEDS}

    for source, target in routes:
        route = (source, target)
        per_target: list[float] = []
        for seed in SEEDS:
            first_cell = cell_map.get((source, target, seed, first))
            second_cell = cell_map.get((source, target, seed, second))
            if first_cell is None or second_cell is None:
                missing.append(f"{source}->{target}:{seed}")
                continue
            first_value = first_cell.get(metric, float("nan"))
            second_value = second_cell.get(metric, float("nan"))
            if not (np.isfinite(first_value) and np.isfinite(second_value)):
                missing.append(f"{source}->{target}:{seed}")
                continue
            delta = float(first_value - second_value)
            units.append((route, seed, delta))
            per_target.append(delta)
            seed_target_values[seed][route] = delta
            seed_unit_counts[seed] += 1
        if per_target:
            target_values[route] = float(np.mean(per_target))

    unit_values = np.asarray([unit[2] for unit in units], dtype=float)
    if units:
        wins, ties, losses = _outcome_counts(unit_values)
        median_delta = float(np.median(unit_values))
        worst_index = int(np.argmin(unit_values))
        worst_route, worst_seed, worst_delta = units[worst_index]
        worst_source, worst_target = worst_route
    else:
        wins = ties = losses = 0
        median_delta = float("nan")
        worst_source = worst_target = ""
        worst_seed = ""
        worst_delta = float("nan")

    target_routes = [route for route in routes if route in target_values]
    if target_routes:
        target_array = np.asarray(
            [target_values[route] for route in target_routes], dtype=float,
        )
        target_wins, target_ties, target_losses = _outcome_counts(target_array)
        median_target_delta = float(np.median(target_array))
        worst_target_index = int(np.argmin(target_array))
        worst_target_route = target_routes[worst_target_index]
        worst_target_delta = float(target_array[worst_target_index])
        worst_target_source, worst_target_target = worst_target_route
    else:
        target_wins = target_ties = target_losses = 0
        median_target_delta = float("nan")
        worst_target_source = worst_target_target = ""
        worst_target_delta = float("nan")

    mean_delta, n_valid_targets, n_valid_components = _scope_weighted_value(
        scope, target_values,
    )
    expected_units = len(routes) * len(SEEDS)
    seed_deltas: dict[int, float] = {}
    seed_valid_targets: dict[int, int] = {}
    for seed in SEEDS:
        value, n_targets_seed, _ = _scope_weighted_value(
            scope, seed_target_values[seed],
        )
        seed_deltas[seed] = float(value)
        seed_valid_targets[seed] = n_targets_seed

    missing_targets = ";".join(
        f"{source}->{target}"
        for source, target in routes
        if (source, target) not in target_values
    )
    row: dict[str, Any] = {
        "scope": scope,
        "group": first,
        "base": second,
        "metric": metric,
        "mean_delta": float(mean_delta),
        "median_delta": median_delta,
        "median_target_delta": median_target_delta,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "target_wins": target_wins,
        "target_ties": target_ties,
        "target_losses": target_losses,
        "worst_degradation": float(worst_delta),
        "worst_source": worst_source,
        "worst_target": worst_target,
        "worst_seed": worst_seed,
        "worst_target_degradation": worst_target_delta,
        "worst_target_source": worst_target_source,
        "worst_target_target": worst_target_target,
        "delta_seed_42": seed_deltas[42],
        "delta_seed_1234": seed_deltas[1234],
        "delta_seed_2026": seed_deltas[2026],
        "n_valid_targets_seed_42": seed_valid_targets[42],
        "n_valid_targets_seed_1234": seed_valid_targets[1234],
        "n_valid_targets_seed_2026": seed_valid_targets[2026],
        "n_valid_units": len(units),
        "n_expected_units": expected_units,
        "n_missing_units": len(missing),
        "n_valid_targets": n_valid_targets,
        "n_expected_targets": len(routes),
        "n_valid_components": n_valid_components,
        "n_expected_components": len(_scope_components(scope)),
        "missing_units": ";".join(missing),
        "missing_targets": missing_targets,
    }
    extras: dict[str, Any] = {
        "routes": routes,
        "units": units,
        "target_values": target_values,
        "seed_target_values": seed_target_values,
        "seed_unit_counts": seed_unit_counts,
        "seed_valid_targets": seed_valid_targets,
    }
    return row, extras


def _build_summary(
    target_map: dict[tuple[str, str, str], dict[str, Any]],
    coverage_df: pd.DataFrame,
) -> pd.DataFrame:
    coverage = {
        (row["scope"], row["group"]): row
        for row in coverage_df.to_dict("records")
    }
    rows: list[dict[str, Any]] = []
    for scope in SCOPES:
        routes = _scope_routes(scope)
        for group in GROUPS:
            row: dict[str, Any] = {"scope": scope, "group": group}
            n_valid_targets = 0
            n_valid_components = 0
            for metric in METRICS:
                target_values: dict[tuple[str, str], float] = {}
                for route in routes:
                    record = target_map.get((route[0], route[1], group))
                    if record is not None:
                        target_values[route] = float(record[metric])
                value, n_targets, n_components = _scope_weighted_value(
                    scope, target_values,
                )
                row[metric] = float(value)
                n_valid_targets = n_targets
                n_valid_components = n_components
            cov = coverage[(scope, group)]
            row.update({
                "n_valid_targets": n_valid_targets,
                "n_expected_targets": len(routes),
                "n_valid_cells": cov["n_valid_cells"],
                "n_expected_cells": cov["n_expected_cells"],
                "n_valid_components": n_valid_components,
                "missing_targets": cov["missing_targets"],
            })
            rows.append(row)
    summary_df = pd.DataFrame(rows, columns=[
        "scope", "group", *METRICS,
        "n_valid_targets", "n_expected_targets",
        "n_valid_cells", "n_expected_cells",
        "n_valid_components", "missing_targets",
    ])
    for metric in METRICS:
        summary_df[f"{metric}_rank"] = summary_df.groupby(
            "scope", sort=False,
        )[metric].rank(ascending=False, method="average")
    summary_df = summary_df.loc[:, _SUMMARY_COLUMNS]
    return summary_df


def _build_rankings(summary_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scope in SCOPES:
        scoped = summary_df.loc[summary_df["scope"] == scope]
        records = scoped.to_dict("records")
        for metric in METRICS:
            def sort_key(record: dict[str, Any]) -> tuple[int, float, int]:
                score = record[metric]
                rank_value = record[f"{metric}_rank"]
                return (
                    0 if np.isfinite(score) else 1,
                    float(rank_value) if np.isfinite(rank_value) else 0.0,
                    _GROUP_INDEX[record["group"]],
                )
            for record in sorted(records, key=sort_key):
                rows.append({
                    "scope": scope,
                    "metric": metric,
                    "rank": record[f"{metric}_rank"],
                    "group": record["group"],
                    "score": record[metric],
                    "n_valid_targets": record["n_valid_targets"],
                    "n_expected_targets": record["n_expected_targets"],
                })
    return pd.DataFrame(rows, columns=_RANKING_COLUMNS)


def _build_scopes_table() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scope in SCOPES:
        routes = _scope_routes(scope)
        components = _scope_components(scope)
        rows.append({
            "scope": scope,
            "description": SCOPES[scope]["description"],
            "n_targets": len(routes),
            "n_seeds": len(SEEDS),
            "n_expected_units_per_group": len(routes) * len(SEEDS),
            "n_components": len(components),
            "component_weights": ";".join(
                f"{component['name']}={component['weight']:.12g}"
                for component in components
            ),
            "routes": ";".join(f"{source}->{target}" for source, target in routes),
        })
    return pd.DataFrame(rows, columns=[
        "scope", "description", "n_targets", "n_seeds",
        "n_expected_units_per_group", "n_components",
        "component_weights", "routes",
    ])


def _build_direction_tables(
    contrast_rows: list[dict[str, Any]],
    contrast_extras: dict[tuple[str, str, str], dict[str, Any]],
    cell_map: dict[tuple[str, str, int, str], dict[str, float]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    old_scope = "old_m1_six"
    lookup = {
        (row["scope"], row["contrast"], row["metric"]): row
        for row in contrast_rows
    }
    direction_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    leaveout_rows: list[dict[str, Any]] = []

    for scope in SCOPES:
        for family, first, second in CONTRASTS:
            contrast_name = f"{first}-{second}"
            for metric in METRICS:
                row = lookup[(scope, contrast_name, metric)]
                old_row = lookup.get((old_scope, contrast_name, metric))
                old_delta = (
                    float(old_row["mean_delta"])
                    if old_row is not None else float("nan")
                )
                old_sign = _sign(old_delta)
                delta = float(row["mean_delta"])
                sign = _sign(delta)
                reversed_value = (
                    None if (old_sign == 0 or sign == 0)
                    else bool(sign != old_sign)
                )
                extras = contrast_extras[(scope, contrast_name, metric)]
                seed_stats: dict[int, tuple[float, int, bool | None]] = {}
                for seed in SEEDS:
                    seed_delta = float(row[f"delta_seed_{seed}"])
                    seed_sign = _sign(seed_delta)
                    seed_reversed = (
                        None if (old_sign == 0 or seed_sign == 0)
                        else bool(seed_sign != old_sign)
                    )
                    seed_stats[seed] = (
                        seed_delta, seed_sign, seed_reversed,
                    )
                    valid_routes = extras["seed_target_values"][seed]
                    missing_seed_units = ";".join(
                        f"{source}->{target}:{seed}"
                        for source, target in extras["routes"]
                        if (source, target) not in valid_routes
                    )
                    seed_rows.append({
                        "scope": scope,
                        "family": family,
                        "contrast": contrast_name,
                        "group": first,
                        "base": second,
                        "metric": metric,
                        "seed": seed,
                        "delta": seed_delta,
                        "sign": seed_sign,
                        "old_scope": old_scope,
                        "old_delta": old_delta,
                        "old_sign": old_sign,
                        "reversed": seed_reversed,
                        "n_valid_units": extras["seed_unit_counts"][seed],
                        "n_expected_units": len(extras["routes"]),
                        "n_valid_targets": extras["seed_valid_targets"][seed],
                        "n_expected_targets": len(extras["routes"]),
                        "missing_units": missing_seed_units,
                    })
                n_seeds_valid = int(sum(
                    1 for seed in SEEDS
                    if np.isfinite(seed_stats[seed][0])
                ))
                seed_reversed_count = int(sum(
                    1 for seed in SEEDS
                    if seed_stats[seed][2] is True
                ))
                seeds_consistent = bool(
                    sign != 0
                    and n_seeds_valid == len(SEEDS)
                    and all(
                        seed_stats[seed][1] == sign for seed in SEEDS
                    )
                )
                all_seeds_reversed = (
                    None if old_sign == 0 else bool(
                        n_seeds_valid == len(SEEDS)
                        and all(
                            seed_stats[seed][2] is True for seed in SEEDS
                        )
                    )
                )

                loo_flags: list[bool | None] = []
                reversed_targets: list[str] = []
                not_reversed_targets: list[str] = []
                for source, target in extras["routes"]:
                    route = (source, target)
                    value, n_left, n_components_left = _scope_weighted_value(
                        scope, extras["target_values"], exclude={route},
                    )
                    loo_sign = _sign(value)
                    loo_reversed = (
                        None if (old_sign == 0 or loo_sign == 0)
                        else bool(loo_sign != old_sign)
                    )
                    loo_flags.append(loo_reversed)
                    if loo_reversed is True:
                        reversed_targets.append(target)
                    else:
                        not_reversed_targets.append(target)
                    leaveout_rows.append({
                        "scope": scope,
                        "family": family,
                        "contrast": contrast_name,
                        "group": first,
                        "base": second,
                        "metric": metric,
                        "excluded_route": f"{source}->{target}",
                        "excluded_source": source,
                        "excluded_target": target,
                        "n_valid_targets_left": n_left,
                        "n_valid_components_left": n_components_left,
                        "delta": float(value),
                        "sign": loo_sign,
                        "old_scope": old_scope,
                        "old_delta": old_delta,
                        "old_sign": old_sign,
                        "reversed": loo_reversed,
                    })
                n_leaveout = len(extras["routes"])
                n_leaveout_determinate = int(sum(
                    1 for flag in loo_flags if flag is not None
                ))
                n_leaveout_reversed = int(sum(
                    1 for flag in loo_flags if flag is True
                ))
                leaveout_all_reversed = bool(
                    n_leaveout > 0 and all(flag is True for flag in loo_flags)
                )
                direction_rows.append({
                    "scope": scope,
                    "family": family,
                    "contrast": contrast_name,
                    "group": first,
                    "base": second,
                    "metric": metric,
                    "old_scope": old_scope,
                    "old_delta": old_delta,
                    "old_sign": old_sign,
                    "delta": delta,
                    "sign": sign,
                    "mean_delta": float(row["mean_delta"]),
                    "median_delta": float(row["median_delta"]),
                    "reversed": reversed_value,
                    "wins": int(row["wins"]),
                    "ties": int(row["ties"]),
                    "losses": int(row["losses"]),
                    "worst_degradation": float(row["worst_degradation"]),
                    "worst_source": row["worst_source"],
                    "worst_target": row["worst_target"],
                    "worst_seed": row["worst_seed"],
                    "delta_seed_42": seed_stats[42][0],
                    "delta_seed_1234": seed_stats[1234][0],
                    "delta_seed_2026": seed_stats[2026][0],
                    "seed_42_sign": seed_stats[42][1],
                    "seed_1234_sign": seed_stats[1234][1],
                    "seed_2026_sign": seed_stats[2026][1],
                    "seed_42_reversed": seed_stats[42][2],
                    "seed_1234_reversed": seed_stats[1234][2],
                    "seed_2026_reversed": seed_stats[2026][2],
                    "n_seeds_valid": n_seeds_valid,
                    "seed_reversed_count": seed_reversed_count,
                    "seeds_consistent": seeds_consistent,
                    "all_seeds_reversed": all_seeds_reversed,
                    "n_valid_units": int(row["n_valid_units"]),
                    "n_expected_units": int(row["n_expected_units"]),
                    "n_missing_units": int(row["n_missing_units"]),
                    "n_valid_targets": int(row["n_valid_targets"]),
                    "n_expected_targets": int(row["n_expected_targets"]),
                    "missing_units": row["missing_units"],
                    "missing_targets": row["missing_targets"],
                    "n_leaveout": n_leaveout,
                    "n_leaveout_determinate": n_leaveout_determinate,
                    "n_leaveout_reversed": n_leaveout_reversed,
                    "leaveout_all_reversed": leaveout_all_reversed,
                    "leaveout_reversed_targets": ";".join(reversed_targets),
                    "leaveout_not_reversed_targets": ";".join(
                        not_reversed_targets
                    ),
                })

    route_rows: list[dict[str, Any]] = []
    for source, target in ALL_ROUTES:
        route = (source, target)
        for family, first, second in CONTRASTS:
            contrast_name = f"{first}-{second}"
            for metric in METRICS:
                old_row = lookup.get((old_scope, contrast_name, metric))
                old_delta = (
                    float(old_row["mean_delta"])
                    if old_row is not None else float("nan")
                )
                old_sign = _sign(old_delta)
                units: list[tuple[int, float]] = []
                missing_units: list[str] = []
                seed_stats: dict[int, tuple[float, int, bool | None]] = {}
                for seed in SEEDS:
                    first_cell = cell_map.get((source, target, seed, first))
                    second_cell = cell_map.get((source, target, seed, second))
                    if first_cell is None or second_cell is None:
                        missing_units.append(f"{source}->{target}:{seed}")
                        seed_stats[seed] = (
                            float("nan"), 0, None,
                        )
                        continue
                    delta = float(
                        first_cell[metric] - second_cell[metric]
                    )
                    units.append((seed, delta))
                    seed_sign = _sign(delta)
                    seed_reversed = (
                        None if (old_sign == 0 or seed_sign == 0)
                        else bool(seed_sign != old_sign)
                    )
                    seed_stats[seed] = (delta, seed_sign, seed_reversed)
                if units:
                    unit_values = np.asarray(
                        [value for _, value in units], dtype=float,
                    )
                    delta_mean = float(np.mean(unit_values))
                    wins, ties, losses = _outcome_counts(unit_values)
                    worst_index = int(np.argmin(unit_values))
                    worst_seed = units[worst_index][0]
                    worst_delta = float(unit_values[worst_index])
                else:
                    delta_mean = float("nan")
                    wins = ties = losses = 0
                    worst_seed = ""
                    worst_delta = float("nan")
                sign = _sign(delta_mean)
                reversed_value = (
                    None if (old_sign == 0 or sign == 0)
                    else bool(sign != old_sign)
                )
                valid_seed_count = len(units)
                seeds_consistent = bool(
                    sign != 0
                    and valid_seed_count == len(SEEDS)
                    and all(
                        seed_stats[seed][1] == sign for seed in SEEDS
                    )
                )
                route_rows.append({
                    "route": f"{source}->{target}",
                    "source": source,
                    "target": target,
                    "route_group": _route_group(route),
                    "family": family,
                    "contrast": contrast_name,
                    "group": first,
                    "base": second,
                    "metric": metric,
                    "delta": delta_mean,
                    "sign": sign,
                    "old_scope": old_scope,
                    "old_delta": old_delta,
                    "old_sign": old_sign,
                    "reversed": reversed_value,
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "worst_degradation": worst_delta,
                    "worst_seed": worst_seed,
                    "delta_seed_42": seed_stats[42][0],
                    "delta_seed_1234": seed_stats[1234][0],
                    "delta_seed_2026": seed_stats[2026][0],
                    "seed_42_sign": seed_stats[42][1],
                    "seed_1234_sign": seed_stats[1234][1],
                    "seed_2026_sign": seed_stats[2026][1],
                    "seed_42_reversed": seed_stats[42][2],
                    "seed_1234_reversed": seed_stats[1234][2],
                    "seed_2026_reversed": seed_stats[2026][2],
                    "n_valid_units": len(units),
                    "n_expected_units": len(SEEDS),
                    "n_missing_units": len(missing_units),
                    "missing_units": ";".join(missing_units),
                    "seeds_consistent": seeds_consistent,
                })

    return (
        pd.DataFrame(direction_rows, columns=_DIRECTION_COLUMNS),
        pd.DataFrame(seed_rows, columns=_DIRECTION_SEED_COLUMNS),
        pd.DataFrame(route_rows, columns=_ROUTE_DIRECTION_COLUMNS),
        pd.DataFrame(leaveout_rows, columns=_LEAVEOUT_COLUMNS),
    )


def _target_metric(
    target_map: dict[tuple[str, str, str], dict[str, Any]],
    route: tuple[str, str],
    group: str,
    metric: str,
) -> float:
    record = target_map.get((route[0], route[1], group))
    if record is None:
        return float("nan")
    return float(record[metric])


def _target_seed_count(
    target_map: dict[tuple[str, str, str], dict[str, Any]],
    route: tuple[str, str],
    group: str,
) -> int:
    record = target_map.get((route[0], route[1], group))
    return int(record["n_seeds"]) if record is not None else 0


def _build_dual_source(
    target_map: dict[tuple[str, str, str], dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    machine_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    for target, own_source in DUAL_SOURCE_TARGETS:
        m1_source = "machine-1-1"
        own_route = (own_source, target)
        m1_route = (m1_source, target)
        for metric in METRICS:
            own_frozen = _target_metric(
                target_map, own_route, "Frozen", metric,
            )
            m1_frozen = _target_metric(
                target_map, m1_route, "Frozen", metric,
            )
            frozen_change = _finite_diff(own_frozen, m1_frozen)
            for group in GROUPS:
                own_score = _target_metric(
                    target_map, own_route, group, metric,
                )
                m1_score = _target_metric(
                    target_map, m1_route, group, metric,
                )
                own_gain = _finite_diff(own_score, own_frozen)
                m1_gain = _finite_diff(m1_score, m1_frozen)
                machine_rows.append({
                    "target": target,
                    "own_source": own_source,
                    "m1_source": m1_source,
                    "group": group,
                    "metric": metric,
                    "own_frozen": own_frozen,
                    "m1_frozen": m1_frozen,
                    "frozen_cross_source_change": frozen_change,
                    "own_score": own_score,
                    "m1_score": m1_score,
                    "score_cross_source_change": _finite_diff(
                        own_score, m1_score,
                    ),
                    "own_adaptation_gain": own_gain,
                    "m1_adaptation_gain": m1_gain,
                    "adaptation_gain_cross_source_change": _finite_diff(
                        own_gain, m1_gain,
                    ),
                    "n_seeds_own": _target_seed_count(
                        target_map, own_route, group,
                    ),
                    "n_seeds_m1": _target_seed_count(
                        target_map, m1_route, group,
                    ),
                })

            for family, first, second in CONTRASTS:
                contrast_name = f"{first}-{second}"
                own_group_score = _target_metric(
                    target_map, own_route, first, metric,
                )
                own_base_score = _target_metric(
                    target_map, own_route, second, metric,
                )
                m1_group_score = _target_metric(
                    target_map, m1_route, first, metric,
                )
                m1_base_score = _target_metric(
                    target_map, m1_route, second, metric,
                )
                own_group_gain = _finite_diff(
                    own_group_score, own_frozen,
                )
                own_base_gain = _finite_diff(
                    own_base_score, own_frozen,
                )
                m1_group_gain = _finite_diff(
                    m1_group_score, m1_frozen,
                )
                m1_base_gain = _finite_diff(
                    m1_base_score, m1_frozen,
                )
                own_method_diff = _finite_diff(
                    own_group_score, own_base_score,
                )
                m1_method_diff = _finite_diff(
                    m1_group_score, m1_base_score,
                )
                own_adaptation_diff = _finite_diff(
                    own_group_gain, own_base_gain,
                )
                m1_adaptation_diff = _finite_diff(
                    m1_group_gain, m1_base_gain,
                )
                contrast_rows.append({
                    "target": target,
                    "own_source": own_source,
                    "m1_source": m1_source,
                    "family": family,
                    "contrast": contrast_name,
                    "group": first,
                    "base": second,
                    "metric": metric,
                    "own_frozen": own_frozen,
                    "m1_frozen": m1_frozen,
                    "frozen_cross_source_change": frozen_change,
                    "own_group_score": own_group_score,
                    "m1_group_score": m1_group_score,
                    "group_score_cross_source_change": _finite_diff(
                        own_group_score, m1_group_score,
                    ),
                    "own_base_score": own_base_score,
                    "m1_base_score": m1_base_score,
                    "base_score_cross_source_change": _finite_diff(
                        own_base_score, m1_base_score,
                    ),
                    "own_group_adaptation_gain": own_group_gain,
                    "m1_group_adaptation_gain": m1_group_gain,
                    "group_adaptation_gain_cross_source_change": _finite_diff(
                        own_group_gain, m1_group_gain,
                    ),
                    "own_base_adaptation_gain": own_base_gain,
                    "m1_base_adaptation_gain": m1_base_gain,
                    "base_adaptation_gain_cross_source_change": _finite_diff(
                        own_base_gain, m1_base_gain,
                    ),
                    "own_method_diff": own_method_diff,
                    "m1_method_diff": m1_method_diff,
                    "method_diff_cross_source_change": _finite_diff(
                        own_method_diff, m1_method_diff,
                    ),
                    "own_adaptation_diff": own_adaptation_diff,
                    "m1_adaptation_diff": m1_adaptation_diff,
                    "adaptation_diff_cross_source_change": _finite_diff(
                        own_adaptation_diff, m1_adaptation_diff,
                    ),
                    "n_seeds_own_group": _target_seed_count(
                        target_map, own_route, first,
                    ),
                    "n_seeds_own_base": _target_seed_count(
                        target_map, own_route, second,
                    ),
                    "n_seeds_m1_group": _target_seed_count(
                        target_map, m1_route, first,
                    ),
                    "n_seeds_m1_base": _target_seed_count(
                        target_map, m1_route, second,
                    ),
                })
    return (
        pd.DataFrame(machine_rows, columns=_DUAL_MACHINE_COLUMNS),
        pd.DataFrame(contrast_rows, columns=_DUAL_CONTRAST_COLUMNS),
    )


def summarize(df: pd.DataFrame, out: str | Path) -> dict[str, pd.DataFrame]:
    """Write all TS17 summary, paired, direction and dual-source tables."""
    (
        cells_df, cell_map, target_df, target_map, availability_df,
    ) = _validate_and_pool(df)
    coverage_df = _build_coverage(cell_map, target_map)
    summary_df = _build_summary(target_map, coverage_df)
    rankings_df = _build_rankings(summary_df)
    scopes_df = _build_scopes_table()

    paired_frozen_rows: list[dict[str, Any]] = []
    paired_uu_rows: list[dict[str, Any]] = []
    for scope in SCOPES:
        for group in GROUPS:
            if group == "Frozen":
                continue
            for metric in METRICS:
                row, _ = _paired_stats(
                    scope, group, "Frozen", metric, cell_map,
                )
                row["reference"] = "Frozen"
                paired_frozen_rows.append(row)
            prefix = group.split("_", 1)[0]
            if prefix in ("A0", "NH") and not group.endswith("_UU"):
                base = f"{prefix}_UU"
                for metric in METRICS:
                    row, _ = _paired_stats(
                        scope, group, base, metric, cell_map,
                    )
                    row["reference"] = "UU"
                    paired_uu_rows.append(row)
    paired_frozen_df = pd.DataFrame(
        paired_frozen_rows, columns=_PAIRED_COLUMNS,
    )
    paired_uu_df = pd.DataFrame(paired_uu_rows, columns=_PAIRED_COLUMNS)
    paired_df = pd.concat(
        [paired_frozen_df, paired_uu_df], ignore_index=True,
    )

    contrast_rows: list[dict[str, Any]] = []
    contrast_extras: dict[tuple[str, str, str], dict[str, Any]] = {}
    for scope in SCOPES:
        for family, first, second in CONTRASTS:
            contrast_name = f"{first}-{second}"
            for metric in METRICS:
                row, extras = _paired_stats(
                    scope, first, second, metric, cell_map,
                )
                row["family"] = family
                row["contrast"] = contrast_name
                contrast_rows.append(row)
                contrast_extras[(scope, contrast_name, metric)] = extras
    contrasts_df = pd.DataFrame(contrast_rows, columns=_CONTRAST_COLUMNS)

    (
        direction_df, direction_seed_df, route_direction_df, leaveout_df,
    ) = _build_direction_tables(contrast_rows, contrast_extras, cell_map)
    dual_machine_df, dual_contrast_df = _build_dual_source(target_map)

    frames: dict[str, pd.DataFrame] = {
        "summary": summary_df,
        "rankings": rankings_df,
        "scopes": scopes_df,
        "cells": cells_df,
        "target_scores": target_df,
        "availability": availability_df,
        "coverage": coverage_df,
        "paired_frozen": paired_frozen_df,
        "paired_uu": paired_uu_df,
        "paired": paired_df,
        "contrasts": contrasts_df,
        "direction_reversal": direction_df,
        "direction_seed": direction_seed_df,
        "route_direction": route_direction_df,
        "leave_one_out": leaveout_df,
        "dual_source_machine": dual_machine_df,
        "dual_source_contrasts": dual_contrast_df,
    }
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stem, frame in frames.items():
        frame.to_csv(out_dir / f"{stem}.csv", index=False, encoding="utf-8")
    return frames

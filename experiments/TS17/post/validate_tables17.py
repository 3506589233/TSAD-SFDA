"""Independent synthetic validation for TS17 post/tables17.py.

Run: D:/Tools/venvs/ts6/Scripts/python.exe -B -X utf8 validate_tables17.py
Only synthetic frames are created here; no target labels or data files are read.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import tables17 as t

METRICS = list(t.METRICS)
SEEDS = list(t.SEEDS)
STAT_KEYS = [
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


def is_nan(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def same_value(actual: object, expected: object, label: str) -> None:
    if expected is None:
        assert is_nan(actual) or actual == "", f"{label}: {actual!r} vs None"
        return
    if isinstance(expected, str):
        assert str(actual) == expected, f"{label}: {actual!r} vs {expected!r}"
        return
    if isinstance(expected, (bool, np.bool_)):
        assert not is_nan(actual) and bool(actual) is bool(expected), (
            f"{label}: {actual!r} vs {expected!r}"
        )
        return
    if isinstance(expected, (int, np.integer)):
        assert not is_nan(actual) and int(actual) == int(expected), (
            f"{label}: {actual!r} vs {expected!r}"
        )
        return
    if isinstance(expected, (float, np.floating)):
        if np.isnan(expected):
            assert is_nan(actual), f"{label}: {actual!r} vs NaN"
        else:
            assert not is_nan(actual) and np.isclose(
                float(actual), float(expected), atol=1e-10, rtol=0.0,
            ), f"{label}: {actual!r} vs {expected!r}"
        return
    assert actual == expected, f"{label}: {actual!r} vs {expected!r}"


def make_frame() -> pd.DataFrame:
    """Full layout with planted route, seed and machine reversals."""
    rng = np.random.default_rng(20270101)
    prefix_base = {"A0": 0.010, "NH": 0.020, "B10": 0.005}
    method_base = {
        "UU": 0.000, "D60": 0.010, "G60": 0.024, "TP": 0.020,
        "TPr": 0.018, "G_TP": 0.015, "MatchTP": 0.016, "MatchTPr": 0.015,
    }
    metric_scale = {"best_f1": 1.0, "macro_f1": 0.9, "ap": 0.8, "auroc": 0.6}
    metric_base = {"best_f1": 0.35, "macro_f1": 0.50, "ap": 0.30, "auroc": 0.70}
    rows: list[dict[str, object]] = []
    for route_index, (source, target) in enumerate(t.ALL_ROUTES):
        route_group = t._route_group((source, target))
        for seed_index, seed in enumerate(SEEDS):
            base = {
                metric: metric_base[metric] + 0.0015 * route_index
                + 0.002 * seed_index + float(rng.normal(0.0, 0.002))
                for metric in METRICS
            }
            for group in t.GROUPS:
                for rep in t.EXPECTED_REPS[group]:
                    values = {}
                    for metric in METRICS:
                        value = base[metric]
                        if group != "Frozen":
                            prefix, method = group.split("_", 1)
                            offset = prefix_base[prefix] + method_base[method]
                            if route_group == "within_m2":
                                if method == "G60":
                                    offset -= 0.050
                                if method in ("MatchTP", "MatchTPr"):
                                    offset += 0.030
                            if route_group == "within_m3" and method == "TP":
                                offset -= 0.045
                            if route_group == "cross_m1_to_m3":
                                if prefix == "NH":
                                    offset -= 0.050
                                if method == "G60":
                                    offset -= 0.030
                            if route_group == "cross_m1_to_m2":
                                if group == "NH_G60":
                                    offset += 0.050
                            if target == "machine-1-2" and group == "NH_MatchTP":
                                offset += 0.040
                            if seed == 42 and group == "NH_TPr":
                                offset += 0.040
                            if target == "machine-2-2" and group == "NH_G60":
                                offset += 0.080
                            value += offset * metric_scale[metric]
                            value += rep * 0.0004 * (
                                1.0 + list(METRICS).index(metric) * 0.1
                            )
                            value += float(rng.normal(0.0, 0.0003))
                        values[metric] = value
                    rows.append({
                        "source": source,
                        "target": target,
                        "seed": seed,
                        "group": group,
                        "rep": rep,
                        **values,
                        "threshold": 0.5,
                    })
    return pd.DataFrame(rows)


def ref_maps(df: pd.DataFrame):
    """Independent complete-cell and target-seed means."""
    cell_map: dict[tuple[str, str, int, str], dict[str, float]] = {}
    for key, sub in df.groupby(
        ["source", "target", "seed", "group"], sort=False,
    ):
        source, target, seed, group = key
        group = str(group)
        observed = set(int(value) for value in sub["rep"])
        if observed != set(t.EXPECTED_REPS[group]):
            continue
        if not np.isfinite(sub[METRICS].to_numpy(dtype=float)).all():
            continue
        cell_map[(str(source), str(target), int(seed), group)] = {
            metric: float(sub[metric].mean()) for metric in METRICS
        }
    target_map: dict[tuple[str, str, str], dict[str, object]] = {}
    for source, target in t.ALL_ROUTES:
        for group in t.GROUPS:
            seeds = [
                seed for seed in SEEDS
                if (source, target, seed, group) in cell_map
            ]
            if not seeds:
                continue
            entry: dict[str, object] = {
                "n_seeds": len(seeds),
                "seeds": ";".join(str(seed) for seed in seeds),
                "missing_seeds": ";".join(
                    str(seed) for seed in SEEDS if seed not in seeds
                ),
            }
            for metric in METRICS:
                entry[metric] = float(np.mean([
                    cell_map[(source, target, seed, group)][metric]
                    for seed in seeds
                ]))
            target_map[(source, target, group)] = entry
    return cell_map, target_map


def ref_routes(scope: str) -> tuple[tuple[str, str], ...]:
    routes: list[tuple[str, str]] = []
    for component in t.SCOPES[scope]["components"]:
        routes.extend(component["routes"])
    return tuple(routes)


def ref_weighted(scope: str, target_values, exclude=()) -> tuple[float, int, int]:
    excluded = set(exclude)
    total_weight = 0.0
    total = 0.0
    n_targets = 0
    n_components = 0
    for component in t.SCOPES[scope]["components"]:
        values = [
            float(target_values[route])
            for route in component["routes"]
            if route in target_values and route not in excluded
            and np.isfinite(target_values[route])
        ]
        if not values:
            continue
        total += float(component["weight"]) * float(np.mean(values))
        total_weight += float(component["weight"])
        n_targets += len(values)
        n_components += 1
    if total_weight == 0.0:
        return float("nan"), 0, 0
    return total / total_weight, n_targets, n_components


def ref_pair(scope: str, first: str, second: str, metric: str, cell_map, target_map):
    routes = ref_routes(scope)
    units = []
    missing = []
    target_values = {}
    seed_target_values = {seed: {} for seed in SEEDS}
    seed_unit_counts = {seed: 0 for seed in SEEDS}
    for route in routes:
        source, target = route
        per_target = []
        for seed in SEEDS:
            first_cell = cell_map.get((source, target, seed, first))
            second_cell = cell_map.get((source, target, seed, second))
            if first_cell is None or second_cell is None:
                missing.append(f"{source}->{target}:{seed}")
                continue
            delta = float(first_cell[metric] - second_cell[metric])
            units.append((route, seed, delta))
            per_target.append(delta)
            seed_target_values[seed][route] = delta
            seed_unit_counts[seed] += 1
        if per_target:
            target_values[route] = float(np.mean(per_target))
    unit_values = np.array([unit[2] for unit in units], dtype=float)
    if len(unit_values):
        wins = int(np.sum(unit_values > 1e-12))
        losses = int(np.sum(unit_values < -1e-12))
        ties = int(len(unit_values) - wins - losses)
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
        target_values_arr = np.array([
            target_values[route] for route in target_routes
        ])
        target_wins = int(np.sum(target_values_arr > 1e-12))
        target_losses = int(np.sum(target_values_arr < -1e-12))
        target_ties = int(len(target_values_arr) - target_wins - target_losses)
        median_target_delta = float(np.median(target_values_arr))
        worst_ti = int(np.argmin(target_values_arr))
        worst_target_route = target_routes[worst_ti]
        worst_target_delta = float(target_values_arr[worst_ti])
        worst_target_source, worst_target_target = worst_target_route
    else:
        target_wins = target_ties = target_losses = 0
        median_target_delta = float("nan")
        worst_target_source = worst_target_target = ""
        worst_target_delta = float("nan")
    mean_delta, n_valid_targets, n_valid_components = ref_weighted(
        scope, target_values,
    )
    seed_deltas = {}
    seed_valid_targets = {}
    for seed in SEEDS:
        value, n_targets_seed, _ = ref_weighted(scope, seed_target_values[seed])
        seed_deltas[seed] = float(value)
        seed_valid_targets[seed] = n_targets_seed
    missing_targets = ";".join(
        f"{source}->{target}" for source, target in routes
        if (source, target) not in target_values
    )
    expected_units = len(routes) * len(SEEDS)
    row = {
        "mean_delta": float(mean_delta),
        "median_delta": median_delta,
        "median_target_delta": median_target_delta,
        "wins": wins, "ties": ties, "losses": losses,
        "target_wins": target_wins, "target_ties": target_ties,
        "target_losses": target_losses,
        "worst_degradation": float(worst_delta),
        "worst_source": worst_source, "worst_target": worst_target,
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
        "n_expected_components": len(t.SCOPES[scope]["components"]),
        "missing_units": ";".join(missing),
        "missing_targets": missing_targets,
    }
    extras = {
        "routes": routes,
        "units": units,
        "target_values": target_values,
        "seed_target_values": seed_target_values,
        "seed_unit_counts": seed_unit_counts,
        "seed_valid_targets": seed_valid_targets,
    }
    return row, extras


def ref_sign(value: float) -> int:
    if value is None or not np.isfinite(value):
        return 0
    if value > 1e-12:
        return 1
    if value < -1e-12:
        return -1
    return 0


def ref_route_group(route) -> str:
    if route in set(t.M1_SEVEN):
        return "within_m1"
    if route in set(t.M2_WITHIN):
        return "within_m2"
    if route in set(t.M3_WITHIN):
        return "within_m3"
    if route in set(t.CROSS_M2):
        return "cross_m1_to_m2"
    return "cross_m1_to_m3"


def _target_value(target_map, source, target, group, metric) -> float:
    record = target_map.get((source, target, group))
    if record is None:
        return float("nan")
    return float(record[metric])


def _target_seeds(target_map, source, target, group) -> int:
    record = target_map.get((source, target, group))
    return int(record["n_seeds"]) if record is not None else 0


def _diff(a: float, b: float) -> float:
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("nan")
    return float(a - b)


def check_all(frames: dict[str, pd.DataFrame], df: pd.DataFrame, label: str) -> None:
    cell_map, target_map = ref_maps(df)
    cache: dict[tuple[str, str, str, str], tuple[dict, dict]] = {}

    def get_ref(scope: str, first: str, second: str, metric: str):
        key = (scope, first, second, metric)
        if key not in cache:
            cache[key] = ref_pair(
                scope, first, second, metric, cell_map, target_map,
            )
        return cache[key]

    # summary and ranks
    summary_records = frames["summary"].to_dict("records")
    summary_lookup = {
        (row["scope"], row["group"]): row for row in summary_records
    }
    for scope in t.SCOPES:
        routes = ref_routes(scope)
        for group in t.GROUPS:
            row = summary_lookup[(scope, group)]
            n_valid_targets = 0
            n_components = 0
            for metric in METRICS:
                target_values = {}
                for route in routes:
                    record = target_map.get((route[0], route[1], group))
                    if record is not None:
                        target_values[route] = float(record[metric])
                expected, n_targets, n_components_here = ref_weighted(
                    scope, target_values,
                )
                same_value(
                    row[metric], expected,
                    f"{label} summary {scope} {group} {metric}",
                )
                n_valid_targets = n_targets
                n_components = n_components_here
            same_value(row["n_valid_targets"], n_valid_targets, f"{label} summary nt")
            same_value(
                row["n_expected_targets"], len(routes), f"{label} summary net",
            )
            same_value(
                row["n_valid_components"], n_components,
                f"{label} summary nc",
            )
        for metric in METRICS:
            values = [summary_lookup[(scope, group)][metric] for group in t.GROUPS]
            expected_ranks = pd.Series(values).rank(
                ascending=False, method="average",
            )
            for group, expected_rank in zip(t.GROUPS, expected_ranks):
                same_value(
                    summary_lookup[(scope, group)][f"{metric}_rank"],
                    float(expected_rank) if np.isfinite(expected_rank) else float("nan"),
                    f"{label} rank {scope} {group} {metric}",
                )
    for record in frames["rankings"].to_dict("records"):
        summary_row = summary_lookup[(record["scope"], record["group"])]
        same_value(
            record["score"], summary_row[record["metric"]], f"{label} ranking score",
        )
        same_value(
            record["rank"], summary_row[f"{record['metric']}_rank"],
            f"{label} ranking rank",
        )

    # paired Frozen/UU and contrasts
    for frame_name in ("paired_frozen", "paired_uu", "contrasts"):
        for record in frames[frame_name].to_dict("records"):
            ref, _ = get_ref(
                record["scope"], record["group"], record["base"], record["metric"],
            )
            for key in STAT_KEYS:
                same_value(
                    record[key], ref[key],
                    f"{label} {frame_name} {record['scope']} {record['group']} vs {record['base']} {record['metric']} {key}",
                )
            if frame_name == "paired_frozen":
                assert record["reference"] == "Frozen"
                assert record["base"] == "Frozen"
            if frame_name == "paired_uu":
                assert record["reference"] == "UU"
                assert record["group"].split("_", 1)[0] == record["base"].split("_", 1)[0]
            if frame_name == "contrasts":
                assert record["contrast"] == f"{record['group']}-{record['base']}"

    # direction_reversal and leave_one_out
    for record in frames["direction_reversal"].to_dict("records"):
        scope = record["scope"]
        first, second, metric = record["group"], record["base"], record["metric"]
        ref, extras = get_ref(scope, first, second, metric)
        old_ref, _ = get_ref("old_m1_six", first, second, metric)
        old_delta = float(old_ref["mean_delta"])
        old_sign = ref_sign(old_delta)
        delta = float(ref["mean_delta"])
        sign = ref_sign(delta)
        reversed_value = None if (old_sign == 0 or sign == 0) else bool(sign != old_sign)
        seed_stats = {}
        for seed in SEEDS:
            seed_delta = float(ref[f"delta_seed_{seed}"])
            seed_sign = ref_sign(seed_delta)
            seed_reversed = (
                None if (old_sign == 0 or seed_sign == 0)
                else bool(seed_sign != old_sign)
            )
            seed_stats[seed] = (seed_delta, seed_sign, seed_reversed)
        seed_reversed_count = sum(
            1 for seed in SEEDS if seed_stats[seed][2] is True
        )
        n_valid_seeds = sum(
            1 for seed in SEEDS if np.isfinite(seed_stats[seed][0])
        )
        seeds_consistent = (
            sign != 0 and n_valid_seeds == 3
            and all(seed_stats[seed][1] == sign for seed in SEEDS)
        )
        all_seeds_reversed = None if old_sign == 0 else bool(
            n_valid_seeds == 3
            and all(seed_stats[seed][2] is True for seed in SEEDS)
        )
        flags = []
        reversed_targets = []
        not_reversed_targets = []
        for route in extras["routes"]:
            value, _, _ = ref_weighted(
                scope, extras["target_values"], exclude={route},
            )
            loo_sign = ref_sign(value)
            loo_reversed = (
                None if old_sign == 0 or loo_sign == 0
                else bool(loo_sign != old_sign)
            )
            flags.append(loo_reversed)
            if loo_reversed is True:
                reversed_targets.append(route[1])
            else:
                not_reversed_targets.append(route[1])
        expected_direction = {
            "old_scope": "old_m1_six",
            "old_delta": old_delta,
            "old_sign": old_sign,
            "delta": delta,
            "sign": sign,
            "mean_delta": delta,
            "median_delta": ref["median_delta"],
            "reversed": reversed_value,
            "wins": ref["wins"], "ties": ref["ties"], "losses": ref["losses"],
            "worst_degradation": ref["worst_degradation"],
            "worst_source": ref["worst_source"],
            "worst_target": ref["worst_target"],
            "worst_seed": ref["worst_seed"],
            "delta_seed_42": seed_stats[42][0],
            "delta_seed_1234": seed_stats[1234][0],
            "delta_seed_2026": seed_stats[2026][0],
            "seed_42_sign": seed_stats[42][1],
            "seed_1234_sign": seed_stats[1234][1],
            "seed_2026_sign": seed_stats[2026][1],
            "seed_42_reversed": seed_stats[42][2],
            "seed_1234_reversed": seed_stats[1234][2],
            "seed_2026_reversed": seed_stats[2026][2],
            "n_seeds_valid": n_valid_seeds,
            "seed_reversed_count": seed_reversed_count,
            "seeds_consistent": seeds_consistent,
            "all_seeds_reversed": all_seeds_reversed,
            "n_valid_units": ref["n_valid_units"],
            "n_expected_units": ref["n_expected_units"],
            "n_missing_units": ref["n_missing_units"],
            "n_valid_targets": ref["n_valid_targets"],
            "n_expected_targets": ref["n_expected_targets"],
            "missing_units": ref["missing_units"],
            "missing_targets": ref["missing_targets"],
            "n_leaveout": len(extras["routes"]),
            "n_leaveout_determinate": sum(1 for flag in flags if flag is not None),
            "n_leaveout_reversed": sum(1 for flag in flags if flag is True),
            "leaveout_all_reversed": bool(len(flags) > 0 and all(flag is True for flag in flags)),
            "leaveout_reversed_targets": ";".join(reversed_targets),
            "leaveout_not_reversed_targets": ";".join(not_reversed_targets),
        }
        for key, expected in expected_direction.items():
            same_value(
                record[key], expected,
                f"{label} direction {scope} {record['contrast']} {metric} {key}",
            )

    for record in frames["direction_seed"].to_dict("records"):
        scope, first, second = record["scope"], record["group"], record["base"]
        seed, metric = int(record["seed"]), record["metric"]
        ref, extras = get_ref(scope, first, second, metric)
        old_ref, _ = get_ref("old_m1_six", first, second, metric)
        old_sign = ref_sign(float(old_ref["mean_delta"]))
        delta = float(ref[f"delta_seed_{seed}"])
        sign = ref_sign(delta)
        reversed_value = None if (old_sign == 0 or sign == 0) else bool(sign != old_sign)
        missing_units = ";".join(
            f"{source}->{target}:{seed}"
            for source, target in extras["routes"]
            if (source, target) not in extras["seed_target_values"][seed]
        )
        expected = {
            "delta": delta, "sign": sign,
            "old_scope": "old_m1_six",
            "old_delta": float(old_ref["mean_delta"]),
            "old_sign": old_sign, "reversed": reversed_value,
            "n_valid_units": extras["seed_unit_counts"][seed],
            "n_expected_units": len(extras["routes"]),
            "n_valid_targets": extras["seed_valid_targets"][seed],
            "n_expected_targets": len(extras["routes"]),
            "missing_units": missing_units,
        }
        for key, expected_value in expected.items():
            same_value(
                record[key], expected_value,
                f"{label} direction_seed {scope} {record['contrast']} {metric} {seed} {key}",
            )

    for record in frames["leave_one_out"].to_dict("records"):
        scope, first, second = record["scope"], record["group"], record["base"]
        metric = record["metric"]
        ref, extras = get_ref(scope, first, second, metric)
        old_ref, _ = get_ref("old_m1_six", first, second, metric)
        old_sign = ref_sign(float(old_ref["mean_delta"]))
        route = (record["excluded_source"], record["excluded_target"])
        value, n_left, n_components_left = ref_weighted(
            scope, extras["target_values"], exclude={route},
        )
        sign = ref_sign(value)
        reversed_value = None if (old_sign == 0 or sign == 0) else bool(sign != old_sign)
        expected = {
            "excluded_route": f"{route[0]}->{route[1]}",
            "n_valid_targets_left": n_left,
            "n_valid_components_left": n_components_left,
            "delta": float(value), "sign": sign,
            "old_scope": "old_m1_six",
            "old_delta": float(old_ref["mean_delta"]),
            "old_sign": old_sign, "reversed": reversed_value,
        }
        for key, expected_value in expected.items():
            same_value(record[key], expected_value, f"{label} loo {scope} {key}")

    # route_direction
    for record in frames["route_direction"].to_dict("records"):
        source, target = record["source"], record["target"]
        first, second, metric = record["group"], record["base"], record["metric"]
        old_ref, _ = get_ref("old_m1_six", first, second, metric)
        old_delta = float(old_ref["mean_delta"])
        old_sign = ref_sign(old_delta)
        units = []
        missing = []
        seed_stats = {}
        for seed in SEEDS:
            first_cell = cell_map.get((source, target, seed, first))
            second_cell = cell_map.get((source, target, seed, second))
            if first_cell is None or second_cell is None:
                missing.append(f"{source}->{target}:{seed}")
                seed_stats[seed] = (float("nan"), 0, None)
                continue
            delta = float(first_cell[metric] - second_cell[metric])
            units.append((seed, delta))
            seed_sign = ref_sign(delta)
            seed_reversed = None if (old_sign == 0 or seed_sign == 0) else bool(seed_sign != old_sign)
            seed_stats[seed] = (delta, seed_sign, seed_reversed)
        if units:
            values = np.array([value for _, value in units])
            mean_delta = float(np.mean(values))
            wins = int(np.sum(values > 1e-12))
            losses = int(np.sum(values < -1e-12))
            ties = int(len(values) - wins - losses)
            wi = int(np.argmin(values))
            worst_seed = units[wi][0]
            worst_delta = float(values[wi])
        else:
            mean_delta = float("nan")
            wins = ties = losses = 0
            worst_seed = ""
            worst_delta = float("nan")
        sign = ref_sign(mean_delta)
        reversed_value = None if (old_sign == 0 or sign == 0) else bool(sign != old_sign)
        seeds_consistent = (
            sign != 0 and len(units) == 3
            and all(seed_stats[seed][1] == sign for seed in SEEDS)
        )
        expected = {
            "route": f"{source}->{target}",
            "route_group": ref_route_group((source, target)),
            "delta": mean_delta, "sign": sign,
            "old_scope": "old_m1_six", "old_delta": old_delta,
            "old_sign": old_sign, "reversed": reversed_value,
            "wins": wins, "ties": ties, "losses": losses,
            "worst_degradation": worst_delta, "worst_seed": worst_seed,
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
            "n_expected_units": 3,
            "n_missing_units": len(missing),
            "missing_units": ";".join(missing),
            "seeds_consistent": seeds_consistent,
        }
        for key, expected_value in expected.items():
            same_value(
                record[key], expected_value,
                f"{label} route_direction {record['route']} {record['contrast']} {metric} {key}",
            )

    # dual-source tables
    for record in frames["dual_source_machine"].to_dict("records"):
        target = record["target"]
        own_source = record["own_source"]
        m1_source = record["m1_source"]
        group, metric = record["group"], record["metric"]
        own_frozen = _target_value(target_map, own_source, target, "Frozen", metric)
        m1_frozen = _target_value(target_map, m1_source, target, "Frozen", metric)
        own_score = _target_value(target_map, own_source, target, group, metric)
        m1_score = _target_value(target_map, m1_source, target, group, metric)
        own_gain = _diff(own_score, own_frozen)
        m1_gain = _diff(m1_score, m1_frozen)
        expected = {
            "own_frozen": own_frozen, "m1_frozen": m1_frozen,
            "frozen_cross_source_change": _diff(own_frozen, m1_frozen),
            "own_score": own_score, "m1_score": m1_score,
            "score_cross_source_change": _diff(own_score, m1_score),
            "own_adaptation_gain": own_gain,
            "m1_adaptation_gain": m1_gain,
            "adaptation_gain_cross_source_change": _diff(own_gain, m1_gain),
            "n_seeds_own": _target_seeds(target_map, own_source, target, group),
            "n_seeds_m1": _target_seeds(target_map, m1_source, target, group),
        }
        for key, expected_value in expected.items():
            same_value(record[key], expected_value, f"{label} dual_machine {target} {group} {metric} {key}")

    for record in frames["dual_source_contrasts"].to_dict("records"):
        target = record["target"]
        own_source = record["own_source"]
        m1_source = record["m1_source"]
        first, second, metric = record["group"], record["base"], record["metric"]
        own_frozen = _target_value(target_map, own_source, target, "Frozen", metric)
        m1_frozen = _target_value(target_map, m1_source, target, "Frozen", metric)
        own_group = _target_value(target_map, own_source, target, first, metric)
        own_base = _target_value(target_map, own_source, target, second, metric)
        m1_group = _target_value(target_map, m1_source, target, first, metric)
        m1_base = _target_value(target_map, m1_source, target, second, metric)
        own_group_gain = _diff(own_group, own_frozen)
        own_base_gain = _diff(own_base, own_frozen)
        m1_group_gain = _diff(m1_group, m1_frozen)
        m1_base_gain = _diff(m1_base, m1_frozen)
        own_method_diff = _diff(own_group, own_base)
        m1_method_diff = _diff(m1_group, m1_base)
        own_adaptation_diff = _diff(own_group_gain, own_base_gain)
        m1_adaptation_diff = _diff(m1_group_gain, m1_base_gain)
        expected = {
            "own_frozen": own_frozen, "m1_frozen": m1_frozen,
            "frozen_cross_source_change": _diff(own_frozen, m1_frozen),
            "own_group_score": own_group, "m1_group_score": m1_group,
            "group_score_cross_source_change": _diff(own_group, m1_group),
            "own_base_score": own_base, "m1_base_score": m1_base,
            "base_score_cross_source_change": _diff(own_base, m1_base),
            "own_group_adaptation_gain": own_group_gain,
            "m1_group_adaptation_gain": m1_group_gain,
            "group_adaptation_gain_cross_source_change": _diff(own_group_gain, m1_group_gain),
            "own_base_adaptation_gain": own_base_gain,
            "m1_base_adaptation_gain": m1_base_gain,
            "base_adaptation_gain_cross_source_change": _diff(own_base_gain, m1_base_gain),
            "own_method_diff": own_method_diff, "m1_method_diff": m1_method_diff,
            "method_diff_cross_source_change": _diff(own_method_diff, m1_method_diff),
            "own_adaptation_diff": own_adaptation_diff,
            "m1_adaptation_diff": m1_adaptation_diff,
            "adaptation_diff_cross_source_change": _diff(own_adaptation_diff, m1_adaptation_diff),
            "n_seeds_own_group": _target_seeds(target_map, own_source, target, first),
            "n_seeds_own_base": _target_seeds(target_map, own_source, target, second),
            "n_seeds_m1_group": _target_seeds(target_map, m1_source, target, first),
            "n_seeds_m1_base": _target_seeds(target_map, m1_source, target, second),
        }
        for key, expected_value in expected.items():
            same_value(record[key], expected_value, f"{label} dual_contrast {target} {first}-{second} {metric} {key}")
    print(f"[ok] {label}: synchronized independent checks")


def test_complete(df: pd.DataFrame, root: Path) -> dict[str, pd.DataFrame]:
    out = root / "complete"
    frames = t.summarize(df, out)
    for stem, frame in frames.items():
        path = out / f"{stem}.csv"
        assert path.exists(), f"missing output {path}"
        loaded = pd.read_csv(path)
        assert loaded.shape == frame.shape, f"CSV shape mismatch for {stem}"
    check_all(frames, df, "complete")
    direction = frames["direction_reversal"]
    assert direction["reversed"].dropna().any(), "no reversed contrast planted"
    assert (~direction["reversed"].fillna(False)).any(), "no non-reversed contrast"
    assert frames["leave_one_out"]["reversed"].dropna().any(), "no leave-one-out reversal"
    mask = (
        (direction["scope"] == "m2_within")
        & (direction["contrast"] == "A0_G60-A0_D60")
        & (direction["metric"] == "best_f1")
    )
    row = direction.loc[mask].iloc[0]
    assert bool(row["reversed"]) is True
    assert bool(row["leaveout_all_reversed"]) is True
    seed_mask = (
        (direction["scope"] == "old_m1_six")
        & (direction["contrast"] == "NH_TPr-NH_TP")
        & (direction["metric"] == "best_f1")
    )
    seed_row = direction.loc[seed_mask].iloc[0]
    assert bool(seed_row["seeds_consistent"]) is False
    print("[ok] complete: planted reversals, seed disagreement, leave-one-out")
    return frames


def test_m3_nan(df: pd.DataFrame, root: Path, full_frames: dict[str, pd.DataFrame]) -> None:
    df_nan = df.copy()
    mask = df_nan["source"] == "machine-3-1"
    df_nan.loc[mask, [*METRICS, "threshold"]] = np.nan
    out = root / "m3_nan"
    frames = t.summarize(df_nan, out)
    check_all(frames, df_nan, "m3_nan")

    availability = frames["availability"]
    m3_avail = availability[availability["source"] == "machine-3-1"]
    assert len(m3_avail) == 10 * len(SEEDS) * len(t.GROUPS)
    assert (m3_avail["observed_reps"] != "").all()
    assert (m3_avail["missing_reps"] == "").all()
    assert (~m3_avail["complete"]).all()
    assert (m3_avail["nonfinite_rows"] > 0).all()
    match_avail = m3_avail[m3_avail["group"].isin(["NH_MatchTP", "NH_MatchTPr"])]
    assert (match_avail["nonfinite_rows"] == 3).all()

    summary = frames["summary"]
    m3_summary = summary[summary["scope"] == "m3_within"]
    assert len(m3_summary) == len(t.GROUPS)
    assert m3_summary[METRICS].isna().all().all()
    assert m3_summary[[f"{metric}_rank" for metric in METRICS]].isna().all().all()
    assert (m3_summary["n_valid_targets"] == 0).all()
    assert (m3_summary["n_expected_targets"] == 10).all()
    assert (m3_summary["n_valid_cells"] == 0).all()
    assert (m3_summary["n_expected_cells"] == 30).all()
    assert m3_summary["missing_targets"].str.split(";").str.len().eq(10).all()

    rankings = frames["rankings"]
    m3_rankings = rankings[rankings["scope"] == "m3_within"]
    assert len(m3_rankings) == len(t.GROUPS) * len(METRICS)
    assert m3_rankings["rank"].isna().all()
    assert m3_rankings["score"].isna().all()

    full_summary = full_frames["summary"].set_index(["scope", "group"])
    current_summary = summary.set_index(["scope", "group"])
    for group in t.GROUPS:
        for metric in METRICS:
            same_value(
                current_summary.loc[("new_within", group), metric],
                full_summary.loc[("m2_within", group), metric],
                f"new_within equals m2 for {group} {metric}",
            )
            expected = (
                full_summary.loc[("m1_seven", group), metric]
                + full_summary.loc[("m2_within", group), metric]
            ) / 2.0
            same_value(
                current_summary.loc[("within_group_equal", group), metric],
                expected,
                f"group_equal renormalized for {group} {metric}",
            )

    paired_frozen = frames["paired_frozen"]
    m3_pairs = paired_frozen[paired_frozen["scope"] == "m3_within"]
    assert len(m3_pairs) == (len(t.GROUPS) - 1) * len(METRICS)
    assert (m3_pairs["n_valid_units"] == 0).all()
    assert (m3_pairs["n_expected_units"] == 30).all()
    assert (m3_pairs["n_missing_units"] == 30).all()
    assert m3_pairs["mean_delta"].isna().all()
    assert (m3_pairs["wins"] == 0).all()
    assert (m3_pairs["ties"] == 0).all()
    assert (m3_pairs["losses"] == 0).all()
    assert m3_pairs["missing_units"].str.split(";").str.len().eq(30).all()

    new_pair = paired_frozen.loc[
        (paired_frozen["scope"] == "new_within")
        & (paired_frozen["group"] == "A0_G60")
        & (paired_frozen["metric"] == "best_f1")
    ].iloc[0]
    assert int(new_pair["n_valid_units"]) == 24
    assert int(new_pair["n_expected_units"]) == 54
    assert int(new_pair["n_missing_units"]) == 30
    assert int(new_pair["n_valid_targets"]) == 8
    assert int(new_pair["n_expected_targets"]) == 18
    m2_pair = paired_frozen.loc[
        (paired_frozen["scope"] == "m2_within")
        & (paired_frozen["group"] == "A0_G60")
        & (paired_frozen["metric"] == "best_f1")
    ].iloc[0]
    same_value(
        new_pair["mean_delta"], m2_pair["mean_delta"],
        "new_within paired equals m2 when m3 invalid",
    )
    assert all(unit.startswith("machine-3-1->") for unit in new_pair["missing_units"].split(";"))

    contrasts = frames["contrasts"]
    group_equal_contrast = contrasts.loc[
        (contrasts["scope"] == "within_group_equal")
        & (contrasts["group"] == "A0_G60")
        & (contrasts["base"] == "A0_D60")
        & (contrasts["metric"] == "best_f1")
    ].iloc[0]
    assert int(group_equal_contrast["n_valid_components"]) == 2
    assert int(group_equal_contrast["n_expected_components"]) == 3
    assert int(group_equal_contrast["n_valid_units"]) == 45
    assert int(group_equal_contrast["n_missing_units"]) == 30

    direction = frames["direction_reversal"]
    m3_direction = direction[direction["scope"] == "m3_within"]
    assert len(m3_direction) == len(t.CONTRASTS) * len(METRICS)
    assert m3_direction["delta"].isna().all()
    assert (m3_direction["sign"] == 0).all()
    assert m3_direction["reversed"].isna().all()
    assert (m3_direction["n_seeds_valid"] == 0).all()
    assert (m3_direction["n_leaveout_reversed"] == 0).all()
    assert (~m3_direction["leaveout_all_reversed"].astype(bool)).all()

    new_dir = direction.loc[
        (direction["scope"] == "new_within")
        & (direction["contrast"] == "A0_G60-A0_D60")
        & (direction["metric"] == "best_f1")
    ].iloc[0]
    m2_dir = direction.loc[
        (direction["scope"] == "m2_within")
        & (direction["contrast"] == "A0_G60-A0_D60")
        & (direction["metric"] == "best_f1")
    ].iloc[0]
    same_value(new_dir["delta"], m2_dir["delta"], "new_within direction equals m2")
    assert int(new_dir["n_missing_units"]) == 30
    assert new_dir["missing_units"].split(";") and all(
        unit.startswith("machine-3-1->") for unit in new_dir["missing_units"].split(";")
    )

    dual_machine = frames["dual_source_machine"]
    m3_dual = dual_machine[dual_machine["target"].str.startswith("machine-3-")]
    assert len(m3_dual) == 3 * len(t.GROUPS) * len(METRICS)
    assert m3_dual["own_score"].isna().all()
    assert (m3_dual["n_seeds_own"] == 0).all()
    assert m3_dual["m1_score"].notna().all()
    assert m3_dual["m1_frozen"].notna().all()
    assert m3_dual["own_frozen"].isna().all()
    assert m3_dual["score_cross_source_change"].isna().all()
    dual_contrast = frames["dual_source_contrasts"]
    m3_dual_contrast = dual_contrast[dual_contrast["target"].str.startswith("machine-3-")]
    assert len(m3_dual_contrast) == 3 * len(t.CONTRASTS) * len(METRICS)
    assert m3_dual_contrast["own_method_diff"].isna().all()
    assert m3_dual_contrast["m1_method_diff"].notna().all()
    assert (m3_dual_contrast["n_seeds_own_group"] == 0).all()
    assert (m3_dual_contrast["n_seeds_m1_group"] == 3).all()
    print("[ok] m3-1 all-NaN rows retained; empty scope ranks, pairs, directions, dual tables")


def test_missing(df: pd.DataFrame, root: Path) -> None:
    drop_mask = (
        (df["source"] == "machine-1-1")
        & (df["target"] == "machine-1-3")
        & (df["seed"] == 1234)
        & (df["group"] == "A0_G60")
    ) | (
        (df["source"] == "machine-1-1")
        & (df["target"] == "machine-1-4")
        & (df["seed"] == 42)
        & (df["group"] == "A0_D60")
    ) | (
        (df["source"] == "machine-2-1")
        & (df["target"] == "machine-2-2")
        & (df["seed"] == 2026)
        & (df["group"] == "NH_MatchTP")
        & (df["rep"] == 2)
    )
    df_missing = df.loc[~drop_mask].copy()
    out = root / "missing"
    frames = t.summarize(df_missing, out)
    check_all(frames, df_missing, "missing")

    availability = frames["availability"]
    cell = availability.loc[
        (availability["source"] == "machine-1-1")
        & (availability["target"] == "machine-1-3")
        & (availability["seed"] == 1234)
        & (availability["group"] == "A0_G60")
    ].iloc[0]
    assert cell["observed_reps"] == ""
    assert cell["missing_reps"] == "1"
    assert bool(cell["complete"]) is False
    assert int(cell["nonfinite_rows"]) == 0
    partial = availability.loc[
        (availability["source"] == "machine-2-1")
        & (availability["target"] == "machine-2-2")
        & (availability["seed"] == 2026)
        & (availability["group"] == "NH_MatchTP")
    ].iloc[0]
    assert partial["observed_reps"] == "1;3"
    assert partial["missing_reps"] == "2"
    assert bool(partial["complete"]) is False
    assert int(partial["nonfinite_rows"]) == 0
    assert len(availability) == len(t.ALL_ROUTES) * len(SEEDS) * len(t.GROUPS)

    target_scores = frames["target_scores"]
    target_row = target_scores.loc[
        (target_scores["source"] == "machine-1-1")
        & (target_scores["target"] == "machine-1-3")
        & (target_scores["group"] == "A0_G60")
    ].iloc[0]
    assert int(target_row["n_seeds"]) == 2
    assert target_row["missing_seeds"] == "1234"

    summary = frames["summary"].set_index(["scope", "group"])
    same_value(summary.loc[("old_m1_six", "A0_G60"), "n_valid_cells"], 17, "valid cells")
    same_value(summary.loc[("old_m1_six", "A0_G60"), "n_expected_cells"], 18, "expected cells")
    same_value(summary.loc[("old_m1_six", "A0_G60"), "n_valid_targets"], 6, "valid targets")

    paired_frozen = frames["paired_frozen"]
    frozen_row = paired_frozen.loc[
        (paired_frozen["scope"] == "old_m1_six")
        & (paired_frozen["group"] == "A0_G60")
        & (paired_frozen["metric"] == "best_f1")
    ].iloc[0]
    assert int(frozen_row["n_valid_units"]) == 17
    assert int(frozen_row["n_expected_units"]) == 18
    assert int(frozen_row["n_missing_units"]) == 1
    assert "machine-1-1->machine-1-3:1234" in frozen_row["missing_units"]
    assert int(frozen_row["n_valid_targets"]) == 6

    contrasts = frames["contrasts"]
    contrast_row = contrasts.loc[
        (contrasts["scope"] == "old_m1_six")
        & (contrasts["group"] == "A0_G60")
        & (contrasts["base"] == "A0_D60")
        & (contrasts["metric"] == "best_f1")
    ].iloc[0]
    assert int(contrast_row["n_valid_units"]) == 16
    assert int(contrast_row["n_expected_units"]) == 18
    assert int(contrast_row["n_missing_units"]) == 2
    assert "machine-1-1->machine-1-3:1234" in contrast_row["missing_units"]
    assert "machine-1-1->machine-1-4:42" in contrast_row["missing_units"]
    assert int(contrast_row["n_valid_targets"]) == 6

    match_row = contrasts.loc[
        (contrasts["scope"] == "m2_within")
        & (contrasts["group"] == "NH_TP")
        & (contrasts["base"] == "NH_MatchTP")
        & (contrasts["metric"] == "best_f1")
    ].iloc[0]
    assert int(match_row["n_valid_units"]) == 23
    assert int(match_row["n_expected_units"]) == 24
    assert int(match_row["n_missing_units"]) == 1
    assert "machine-2-1->machine-2-2:2026" in match_row["missing_units"]
    assert int(match_row["n_valid_targets"]) == 8

    direction_row = frames["direction_reversal"].loc[
        (frames["direction_reversal"]["scope"] == "old_m1_six")
        & (frames["direction_reversal"]["contrast"] == "A0_G60-A0_D60")
        & (frames["direction_reversal"]["metric"] == "best_f1")
    ].iloc[0]
    assert int(direction_row["n_valid_units"]) == 16
    assert int(direction_row["n_missing_units"]) == 2
    assert int(direction_row["n_expected_units"]) == 18

    # A whole absent group still keeps its rows and marks them unavailable.
    df_absent = df.loc[df["group"] != "NH_MatchTPr"].copy()
    out_absent = root / "absent_group"
    frames_absent = t.summarize(df_absent, out_absent)
    summary_absent = frames_absent["summary"]
    assert len(summary_absent) == len(t.SCOPES) * len(t.GROUPS)
    absent_rows = summary_absent[summary_absent["group"] == "NH_MatchTPr"]
    assert len(absent_rows) == len(t.SCOPES)
    assert absent_rows[METRICS].isna().all().all()
    assert absent_rows[[f"{metric}_rank" for metric in METRICS]].isna().all().all()
    assert (absent_rows["n_valid_cells"] == 0).all()
    absent_rankings = frames_absent["rankings"]
    assert len(absent_rankings) == len(t.SCOPES) * len(METRICS) * len(t.GROUPS)
    assert absent_rankings.loc[absent_rankings["group"] == "NH_MatchTPr", "rank"].isna().all()
    absent_pairs = frames_absent["paired_frozen"]
    absent_pairs = absent_pairs.loc[
        (absent_pairs["group"] == "NH_MatchTPr") & (absent_pairs["metric"] == "best_f1")
    ]
    assert len(absent_pairs) == len(t.SCOPES)
    assert (absent_pairs["n_valid_units"] == 0).all()
    assert (absent_pairs["mean_delta"].isna()).all()
    assert (absent_pairs["missing_units"] != "").all()
    absent_contrasts = frames_absent["contrasts"]
    absent_contrasts = absent_contrasts.loc[
        (absent_contrasts["group"] == "NH_TPr")
        & (absent_contrasts["base"] == "NH_MatchTPr")
        & (absent_contrasts["metric"] == "best_f1")
    ]
    assert len(absent_contrasts) == len(t.SCOPES)
    assert (absent_contrasts["n_valid_units"] == 0).all()
    assert absent_contrasts["mean_delta"].isna().all()
    print("[ok] missing rows/rep/group: common valid sets, missing lists, counts")


def test_all_empty(df: pd.DataFrame, root: Path) -> None:
    df_empty = df.copy()
    df_empty.loc[:, [*METRICS, "threshold"]] = np.nan
    out = root / "all_empty"
    frames = t.summarize(df_empty, out)
    check_all(frames, df_empty, "all_empty")
    summary = frames["summary"]
    assert len(summary) == len(t.SCOPES) * len(t.GROUPS)
    assert summary[METRICS].isna().all().all()
    assert summary[[f"{metric}_rank" for metric in METRICS]].isna().all().all()
    assert (summary["n_valid_targets"] == 0).all()
    assert (summary["n_valid_cells"] == 0).all()
    rankings = frames["rankings"]
    assert len(rankings) == len(t.SCOPES) * len(METRICS) * len(t.GROUPS)
    assert rankings["rank"].isna().all()
    assert rankings["score"].isna().all()
    for name in ("paired_frozen", "paired_uu", "contrasts"):
        frame = frames[name]
        assert frame["mean_delta"].isna().all()
        assert (frame["n_valid_units"] == 0).all()
        assert (frame["missing_units"] != "").all()
        assert (frame["wins"] == 0).all()
        assert (frame["ties"] == 0).all()
        assert (frame["losses"] == 0).all()
    direction = frames["direction_reversal"]
    assert direction["delta"].isna().all()
    assert (direction["sign"] == 0).all()
    assert direction["reversed"].isna().all()
    assert (direction["n_seeds_valid"] == 0).all()
    assert (direction["n_leaveout_reversed"] == 0).all()
    dual = frames["dual_source_machine"]
    assert len(dual) == 6 * len(t.GROUPS) * len(METRICS)
    assert dual["own_score"].isna().all()
    assert dual["m1_score"].isna().all()
    assert (dual["n_seeds_own"] == 0).all()
    print("[ok] all-NaN frame: no crash, empty ranks/scores/pairs retained")


def expect_error(frame, root: Path, label: str) -> None:
    out = root / f"error_{label}"
    try:
        t.summarize(frame, out)
    except (ValueError, TypeError):
        return
    raise AssertionError(f"expected ValueError/TypeError for {label}")


def test_errors(df: pd.DataFrame, root: Path) -> None:
    expect_error(df.drop(columns=["threshold"]), root, "missing_column")
    expect_error(pd.concat([df, df.iloc[[0]]], ignore_index=True), root, "duplicate")
    bad_group = df.copy()
    bad_group.loc[bad_group.index[0], "group"] = "P10"
    expect_error(bad_group, root, "unknown_group")
    bad_route = df.copy()
    bad_route.loc[bad_route.index[0], "source"] = "machine-4-1"
    bad_route.loc[bad_route.index[0], "target"] = "machine-4-2"
    expect_error(bad_route, root, "unknown_route")
    bad_metric = df.copy()
    bad_metric["ap"] = bad_metric["ap"].astype(object)
    bad_metric.loc[bad_metric.index[0], "ap"] = "abc"
    expect_error(bad_metric, root, "non_numeric")
    inf_metric = df.copy()
    inf_metric.loc[inf_metric.index[0], "auroc"] = np.inf
    expect_error(inf_metric, root, "inf")
    bad_seed = df.copy()
    bad_seed.loc[bad_seed.index[0], "seed"] = 7
    expect_error(bad_seed, root, "bad_seed")
    bad_rep = df.copy()
    bad_rep.loc[bad_rep.index[0], "rep"] = 2
    expect_error(bad_rep, root, "bad_rep")
    expect_error(df.iloc[0:0].copy(), root, "empty_frame")
    expect_error(["not", "a", "frame"], root, "not_dataframe")
    print("[ok] validation errors: duplicates, unknown keys, non-finite/invalid inputs")


def main() -> None:
    df = make_frame()
    expected_rows = (
        len(t.ALL_ROUTES) * len(t.SEEDS)
        * sum(len(reps) for reps in t.EXPECTED_REPS.values())
    )
    assert len(df) == expected_rows, f"{len(df)} != {expected_rows}"
    assert df[METRICS].notna().all().all()
    assert (df["group"].isin(["NH_MatchTP", "NH_MatchTPr"])).sum() == (
        len(t.ALL_ROUTES) * len(t.SEEDS) * 3 * 2
    )
    with tempfile.TemporaryDirectory(prefix="ts17_validate_") as tmp:
        root = Path(tmp)
        full_frames = test_complete(df, root)
        test_m3_nan(df, root, full_frames)
        test_missing(df, root)
        test_all_empty(df, root)
        test_errors(df, root)
    print("ALL TS17 SYNTHETIC VALIDATION CHECKS PASSED")


if __name__ == "__main__":
    main()

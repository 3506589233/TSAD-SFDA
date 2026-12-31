"""TS14 post-experiment summary and paired comparison tables.

The input data frame must contain one row per (machine, seed, group) with the
columns ``machine, seed, group, best_f1, macro_f1, ap, auroc``.  Machines are
``machine-1-2`` ... ``machine-1-8`` and seeds are ``42, 1234, 2026``.  Scores
are first averaged over seeds within each machine, then machines are weighted
equally.  All four metrics are oriented so that larger is better.

``pairs`` is an ordered iterable of directed ``(group, base)`` pairs; every
reported delta is ``group - base``.  Scopes are:

* ``six``: all seven machines except ``machine-1-7``;
* ``seven``: all seven machines;
* ``m7``: ``machine-1-7`` only.

Five files are written to ``out``:

``summary.csv``
    One row per scope and group with the four equal-machine-weighted scores.
``machine.csv``
    One row per machine and group with the within-machine seed mean.
``paired.csv``
    One row per scope, directed pair and metric.
``paired_machine.csv``
    Per-machine group/base scores and deltas for each scope, pair and metric.
``paired_seed.csv``
    Per-seed (machine-averaged within scope) group/base scores and deltas.

``paired.csv`` fields:

``delta``
    Equal-machine-weighted difference, i.e. mean of the per-machine deltas.
``machine_wins / machine_ties / machine_losses``
    Counts of machines with positive / zero / negative machine-level delta.
``unit_wins / unit_ties / unit_losses``
    The same counts over all machine x seed cells in the scope (one unit per
    machine x seed cell).
``worst_machine``, ``worst_machine_delta``
    Machine with the smallest machine-level delta and that delta.
``worst_unit_machine``, ``worst_unit_seed``, ``worst_unit_delta``
    Machine x seed cell with the smallest cell delta and that delta.
``seed_delta_mean``, ``seed_delta_std``
    Mean and sample standard deviation (ddof=1) of the three per-seed
    deltas, where a per-seed delta is first averaged over scope machines.
``seed_delta_mean_1234_2026``
    Mean delta using only seeds 1234 and 2026.

Win/tie/loss sign comparisons use an absolute tolerance of 1e-12 to avoid
labeling floating-point roundoff as a real difference; exact ties resolve in
the canonical machine and seed order.  Missing, duplicate or non-finite cells
are rejected rather than silently producing biased means.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ("best_f1", "macro_f1", "ap", "auroc")
_METRIC_COLUMNS = list(METRICS)
MACHINES = tuple(f"machine-1-{i}" for i in range(2, 9))
SEEDS = (42, 1234, 2026)
M7 = "machine-1-7"
SCOPES = {
    "six": tuple(m for m in MACHINES if m != M7),
    "seven": MACHINES,
    "m7": (M7,),
}

_REQUIRED = ["machine", "seed", "group", *_METRIC_COLUMNS]
_TOL = 1e-12
_MACHINE_INDEX = {machine: i for i, machine in enumerate(MACHINES)}
_SEED_INDEX = {seed: i for i, seed in enumerate(SEEDS)}
_TWO_SEED_INDEX = (_SEED_INDEX[1234], _SEED_INDEX[2026])

_SUMMARY_COLUMNS = ["scope", "group", *METRICS]
_MACHINE_COLUMNS = ["machine", "group", *METRICS]
_PAIRED_COLUMNS = [
    "scope", "group", "base", "metric", "delta",
    "machine_wins", "machine_ties", "machine_losses",
    "unit_wins", "unit_ties", "unit_losses",
    "worst_machine", "worst_machine_delta",
    "worst_unit_machine", "worst_unit_seed", "worst_unit_delta",
    "seed_delta_mean", "seed_delta_std", "seed_delta_mean_1234_2026",
]
_PAIRED_MACHINE_COLUMNS = [
    "scope", "group", "base", "metric", "machine",
    "group_score", "base_score", "delta",
]
_PAIRED_SEED_COLUMNS = [
    "scope", "group", "base", "metric", "seed",
    "group_score", "base_score", "delta",
]


def _outcome_counts(values: np.ndarray) -> tuple[int, int, int]:
    """Return wins, ties and losses with a small floating-point tolerance."""
    wins = int(np.count_nonzero(values > _TOL))
    losses = int(np.count_nonzero(values < -_TOL))
    return wins, int(values.size - wins - losses), losses


def tables(df: pd.DataFrame, out: str | Path, pairs) -> None:
    """Write TS14 summary and paired comparison CSV tables to ``out``.

    Parameters
    ----------
    df
        Data frame with the required columns listed in the module docstring.
        It must cover every machine, seed and group cell exactly once.
    out
        Output directory; created when absent.
    pairs
        Directed ``(group, base)`` pairs.  Each group and base must occur in
        ``df``; pair order is preserved in the paired tables.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas.DataFrame")

    missing = [column for column in _REQUIRED if column not in df.columns]
    if missing:
        raise ValueError(f"df 缺少必需列: {missing}")

    data = df.loc[:, _REQUIRED].copy()
    data["machine"] = data["machine"].astype(str)
    if set(data["machine"]) != set(MACHINES):
        raise ValueError("machine 必须恰为 machine-1-2 到 machine-1-8")

    seed_numeric = pd.to_numeric(data["seed"], errors="raise")
    if seed_numeric.isna().any() or not (seed_numeric % 1 == 0).all():
        raise ValueError("seed 必须为整数 42、1234、2026")
    data["seed"] = seed_numeric.astype(int)
    if set(data["seed"]) != set(SEEDS):
        raise ValueError("seed 必须恰为 42、1234、2026")

    if data["group"].isna().any():
        raise ValueError("group 不能缺失")
    groups = sorted(pd.unique(data["group"]), key=str)
    group_index = {group: i for i, group in enumerate(groups)}

    pair_list = [(group, base) for group, base in pairs]
    unknown = [(group, base) for group, base in pair_list
               if group not in group_index or base not in group_index]
    if unknown:
        raise ValueError(f"pairs 引用了 df 中不存在的 group/base: {unknown}")

    metric_values = data.loc[:, _METRIC_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(metric_values).all():
        raise ValueError("四个指标必须全部为有限数值，不能含缺失或无穷值")

    if data.duplicated(["machine", "seed", "group"]).any():
        duplicates = data.loc[
            data.duplicated(["machine", "seed", "group"], keep=False),
            ["machine", "seed", "group"],
        ]
        raise ValueError(f"同一 machine/seed/group 存在重复行: {duplicates.to_dict('records')}")

    full_index = pd.MultiIndex.from_product(
        [MACHINES, SEEDS, groups], names=["machine", "seed", "group"]
    )
    ordered = data.set_index(["machine", "seed", "group"]).reindex(full_index)
    if ordered[_METRIC_COLUMNS].isna().any().any():
        missing_cells = ordered[_METRIC_COLUMNS].isna().any(axis=1)
        first = missing_cells[missing_cells].index[0]
        raise ValueError(
            "数据未完整覆盖 7 台机器 x 3 个种子 x 所有 group；"
            f"例如缺少 machine={first[0]}, seed={first[1]}, group={first[2]}"
        )

    # axes: machine, seed, group, metric
    values = ordered.loc[:, _METRIC_COLUMNS].to_numpy(dtype=float).reshape(
        len(MACHINES), len(SEEDS), len(groups), len(METRICS)
    )
    # First average seeds within a machine; each machine then has equal weight.
    machine_values = values.mean(axis=1)

    summary_rows = []
    for scope, scope_machines in SCOPES.items():
        machine_idx = [_MACHINE_INDEX[m] for m in scope_machines]
        scope_values = machine_values[machine_idx].mean(axis=0)
        for gi, group in enumerate(groups):
            summary_rows.append({
                "scope": scope, "group": group,
                **{metric: float(scope_values[gi, j]) for j, metric in enumerate(METRICS)},
            })

    machine_rows = []
    for mi, machine in enumerate(MACHINES):
        for gi, group in enumerate(groups):
            machine_rows.append({
                "machine": machine, "group": group,
                **{metric: float(machine_values[mi, gi, j]) for j, metric in enumerate(METRICS)},
            })

    paired_rows = []
    paired_machine_rows = []
    paired_seed_rows = []
    for scope, scope_machines in SCOPES.items():
        machine_idx = [_MACHINE_INDEX[m] for m in scope_machines]
        scope_values = values[machine_idx]  # scope machines x seed x group x metric
        seed_group_scores = scope_values.mean(axis=0)
        for group, base in pair_list:
            gi, bi = group_index[group], group_index[base]
            machine_delta = (
                machine_values[machine_idx, gi, :] - machine_values[machine_idx, bi, :]
            )  # scope machines x metric
            unit_delta = (
                scope_values[:, :, gi, :] - scope_values[:, :, bi, :]
            )  # scope machines x seed x metric
            seed_delta = unit_delta.mean(axis=0)  # seed x metric

            for j, metric in enumerate(METRICS):
                md = machine_delta[:, j]
                ud = unit_delta[:, :, j]
                sd = seed_delta[:, j]

                machine_wins, machine_ties, machine_losses = _outcome_counts(md)
                unit_wins, unit_ties, unit_losses = _outcome_counts(ud.reshape(-1))

                worst_machine_idx = int(np.argmin(md))
                worst_unit_flat = int(np.argmin(ud.reshape(-1)))
                worst_unit_machine_idx, worst_unit_seed_idx = divmod(
                    worst_unit_flat, len(SEEDS)
                )

                paired_rows.append({
                    "scope": scope,
                    "group": group,
                    "base": base,
                    "metric": metric,
                    "delta": float(md.mean()),
                    "machine_wins": machine_wins,
                    "machine_ties": machine_ties,
                    "machine_losses": machine_losses,
                    "unit_wins": unit_wins,
                    "unit_ties": unit_ties,
                    "unit_losses": unit_losses,
                    "worst_machine": scope_machines[worst_machine_idx],
                    "worst_machine_delta": float(md[worst_machine_idx]),
                    "worst_unit_machine": scope_machines[worst_unit_machine_idx],
                    "worst_unit_seed": SEEDS[worst_unit_seed_idx],
                    "worst_unit_delta": float(ud[worst_unit_machine_idx, worst_unit_seed_idx]),
                    "seed_delta_mean": float(sd.mean()),
                    "seed_delta_std": float(sd.std(ddof=1)),
                    "seed_delta_mean_1234_2026": float(sd[list(_TWO_SEED_INDEX)].mean()),
                })

                for local_mi, machine in enumerate(scope_machines):
                    mi = _MACHINE_INDEX[machine]
                    paired_machine_rows.append({
                        "scope": scope,
                        "group": group,
                        "base": base,
                        "metric": metric,
                        "machine": machine,
                        "group_score": float(machine_values[mi, gi, j]),
                        "base_score": float(machine_values[mi, bi, j]),
                        "delta": float(md[local_mi]),
                    })

                for si, seed in enumerate(SEEDS):
                    paired_seed_rows.append({
                        "scope": scope,
                        "group": group,
                        "base": base,
                        "metric": metric,
                        "seed": seed,
                        "group_score": float(seed_group_scores[si, gi, j]),
                        "base_score": float(seed_group_scores[si, bi, j]),
                        "delta": float(sd[si]),
                    })

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(summary_rows, columns=_SUMMARY_COLUMNS).to_csv(
        out_dir / "summary.csv", index=False
    )
    pd.DataFrame(machine_rows, columns=_MACHINE_COLUMNS).to_csv(
        out_dir / "machine.csv", index=False
    )
    pd.DataFrame(paired_rows, columns=_PAIRED_COLUMNS).to_csv(
        out_dir / "paired.csv", index=False
    )
    pd.DataFrame(paired_machine_rows, columns=_PAIRED_MACHINE_COLUMNS).to_csv(
        out_dir / "paired_machine.csv", index=False
    )
    pd.DataFrame(paired_seed_rows, columns=_PAIRED_SEED_COLUMNS).to_csv(
        out_dir / "paired_seed.csv", index=False
    )

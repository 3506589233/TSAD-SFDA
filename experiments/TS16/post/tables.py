"""TS16 post-experiment summary and paired comparison tables.

The public entry point is :func:`summarize`.  The input frame contains one row
per observed repeat with columns ``machine, seed, group, rep, best_f1,
macro_f1, ap, auroc, threshold``.  The seven machines are ``machine-1-2`` ...
``machine-1-8`` and the seeds are ``42, 1234, 2026``.  The four metrics are
always oriented so that larger is better; ``threshold`` is accepted as part of
the input protocol but is not used in any table.

Groups
------
``A0_`` and ``NH_`` each have the same thirteen suffixes::

    UU D60 G60 T P Pr TP TPr G_TP Score DynTPr MatchTP MatchTPr

There are also ``B10_D60, B10_TP, B10_TPr, B10_G_TP`` and ``Frozen``.  The four
Match groups (``A0_MatchTP``, ``A0_MatchTPr``, ``NH_MatchTP``,
``NH_MatchTPr``) have three distinct repeats; every other group has one.  All
available repeats are averaged with equal weight within each
``(machine, seed, group)`` cell first.  Seeds are then averaged within each
machine, and machines finally receive equal weight within a scope.  A scope is
one of::

    six    all machines except machine-1-7
    m7     machine-1-7 only
    seven  all seven machines

Outputs
-------
``summary.csv``
    ``scope, group, best_f1, macro_f1, ap, auroc``.
``machine.csv``
    ``machine, group, best_f1, macro_f1, ap, auroc`` after repeat and seed
    averaging.
``paired.csv``
    One row per scope, directed ``(group, base)`` pair and metric.  Every delta
    is ``group - base``.  It contains the mean delta, machine-level and
    machine x seed unit-level win/tie/loss counts, worst machine, worst unit,
    the across-seed delta mean and sample standard deviation, and the mean over
    seeds 1234 and 2026 only.
``paired_machine.csv`` / ``paired_seed.csv``
    Per-machine seed-averaged and per-seed scope-machine-averaged group/base
    scores and deltas.  Each cell uses the repeat-averaged values described
    above.
``interactions.csv``
    Directional difference-in-differences: for each within-prefix contrast
    ``g - b``, ``(NH_g - NH_b) - (A0_g - A0_b)`` is formed at every
    machine x seed cell before aggregation.  It is emitted long by scope,
    effect and metric with the same comparison statistics as ``paired.csv``.

Prespecified ``paired.csv`` comparisons
---------------------------------------
For each prefix (``A0`` and ``NH``): ``TPr-TP, Pr-P, TPr-T, TPr-G_TP,
TP-G_TP, TPr-Score, TP-Score, TPr-D60, TP-D60, TPr-MatchTPr,
TP-MatchTP, DynTPr-TP, TP-T``.  In addition, every shared prefix pool is
compared as ``NH-* - A0-*``, and B10 includes ``TPr-TP`` plus the analogous
comparisons against ``G_TP`` and ``D60``.  The direction of every named
difference is first minus second.  A machine, seed, group or repeat cell must
be complete; missing, duplicate or non-finite metric data raise ``ValueError``.
Ties use an absolute tolerance of 1e-12; canonical order resolves exact ties
when selecting the worst machine or unit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "summarize", "METRICS", "MACHINES", "SEEDS", "GROUPS", "SCOPES",
    "PAIRS", "DID_EFFECTS",
]

METRICS = ("best_f1", "macro_f1", "ap", "auroc")
_METRIC_COLUMNS = list(METRICS)
MACHINES = tuple(f"machine-1-{i}" for i in range(2, 9))
SEEDS = (42, 1234, 2026)
M7 = "machine-1-7"

SCOPES = {
    "six": tuple(machine for machine in MACHINES if machine != M7),
    "m7": (M7,),
    "seven": MACHINES,
}

_PREFIXES = ("A0", "NH")
_METHODS = (
    "UU", "D60", "G60", "T", "P", "Pr", "TP", "TPr", "G_TP",
    "Score", "DynTPr", "MatchTP", "MatchTPr",
)
GROUPS = tuple(
    f"{prefix}_{method}" for prefix in _PREFIXES for method in _METHODS
) + ("B10_D60", "B10_TP", "B10_TPr", "B10_G_TP", "Frozen")
_GROUP_INDEX = {group: i for i, group in enumerate(GROUPS)}
_MACHINE_INDEX = {machine: i for i, machine in enumerate(MACHINES)}
_MATCH_GROUPS = frozenset(
    f"{prefix}_{method}"
    for prefix in _PREFIXES
    for method in ("MatchTP", "MatchTPr")
)

# Sentinels distinguish core-level pair templates from full group names.
_WITHIN_PAIRS = (
    ("TPr", "TP"),
    ("Pr", "P"),
    ("TPr", "T"),
    ("TPr", "G_TP"),
    ("TP", "G_TP"),
    ("TPr", "Score"),
    ("TP", "Score"),
    ("TPr", "D60"),
    ("TP", "D60"),
    ("TPr", "MatchTPr"),
    ("TP", "MatchTP"),
    ("DynTPr", "TP"),
    ("TP", "T"),
)
_B10_PAIRS = (
    ("B10_TPr", "B10_TP"),
    ("B10_TPr", "B10_G_TP"),
    ("B10_TP", "B10_G_TP"),
    ("B10_TPr", "B10_D60"),
    ("B10_TP", "B10_D60"),
)


def _build_pairs() -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for prefix in _PREFIXES:
        pairs.extend(
            (f"{prefix}_{group}", f"{prefix}_{base}")
            for group, base in _WITHIN_PAIRS
        )
    pairs.extend((f"NH_{method}", f"A0_{method}") for method in _METHODS)
    pairs.extend(_B10_PAIRS)
    return tuple(pairs)


PAIRS = _build_pairs()


def _build_did_effects() -> tuple[dict[str, str], ...]:
    effects = []
    for group, base in _WITHIN_PAIRS:
        effects.append({
            "effect": f"did_{group}_minus_{base}",
            "nh_group": f"NH_{group}",
            "nh_base": f"NH_{base}",
            "a0_group": f"A0_{group}",
            "a0_base": f"A0_{base}",
            "contrast": (
                f"(NH_{group}-NH_{base})-(A0_{group}-A0_{base})"
            ),
        })
    return tuple(effects)


DID_EFFECTS = _build_did_effects()

_REQUIRED = [
    "machine", "seed", "group", "rep", *_METRIC_COLUMNS, "threshold",
]
_TOL = 1e-12
_SEED_INDEX = {seed: i for i, seed in enumerate(SEEDS)}
_TWO_SEED_INDEX = (_SEED_INDEX[1234], _SEED_INDEX[2026])

_STAT_COLUMNS = [
    "delta",
    "machine_wins", "machine_ties", "machine_losses",
    "unit_wins", "unit_ties", "unit_losses",
    "worst_machine", "worst_machine_delta",
    "worst_unit_machine", "worst_unit_seed", "worst_unit_delta",
    "seed_delta_mean", "seed_delta_std", "seed_delta_mean_1234_2026",
]
_SUMMARY_COLUMNS = ["scope", "group", *_METRIC_COLUMNS]
_MACHINE_COLUMNS = ["machine", "group", *_METRIC_COLUMNS]
_PAIRED_COLUMNS = ["scope", "group", "base", "metric", *_STAT_COLUMNS]
_PAIRED_MACHINE_COLUMNS = [
    "scope", "group", "base", "metric", "machine",
    "group_score", "base_score", "delta",
]
_PAIRED_SEED_COLUMNS = [
    "scope", "group", "base", "metric", "seed",
    "group_score", "base_score", "delta",
]
_INTERACTION_COLUMNS = [
    "scope", "effect", "nh_group", "nh_base", "a0_group", "a0_base",
    "contrast", "metric", *_STAT_COLUMNS, "n_machines", "n_seeds",
]


def _outcome_counts(values: np.ndarray) -> tuple[int, int, int]:
    """Return win/tie/loss counts with a small floating-point tolerance."""
    wins = int(np.count_nonzero(values > _TOL))
    losses = int(np.count_nonzero(values < -_TOL))
    return wins, int(values.size - wins - losses), losses


def _comparison_stats(
    machine_delta: np.ndarray,
    unit_delta: np.ndarray,
    seed_delta: np.ndarray,
    scope_machines: tuple[str, ...],
) -> dict[str, object]:
    """Summarize per-machine, per-machine-seed and per-seed contrasts."""
    machine_wins, machine_ties, machine_losses = _outcome_counts(machine_delta)
    unit_wins, unit_ties, unit_losses = _outcome_counts(unit_delta.reshape(-1))
    worst_machine_idx = int(np.argmin(machine_delta))
    worst_unit_flat = int(np.argmin(unit_delta.reshape(-1)))
    worst_unit_machine_idx, worst_unit_seed_idx = divmod(
        worst_unit_flat, len(SEEDS)
    )
    return {
        "delta": float(machine_delta.mean()),
        "machine_wins": machine_wins,
        "machine_ties": machine_ties,
        "machine_losses": machine_losses,
        "unit_wins": unit_wins,
        "unit_ties": unit_ties,
        "unit_losses": unit_losses,
        "worst_machine": scope_machines[worst_machine_idx],
        "worst_machine_delta": float(machine_delta[worst_machine_idx]),
        "worst_unit_machine": scope_machines[worst_unit_machine_idx],
        "worst_unit_seed": SEEDS[worst_unit_seed_idx],
        "worst_unit_delta": float(
            unit_delta[worst_unit_machine_idx, worst_unit_seed_idx]
        ),
        "seed_delta_mean": float(seed_delta.mean()),
        "seed_delta_std": float(seed_delta.std(ddof=1)),
        "seed_delta_mean_1234_2026": float(
            seed_delta[list(_TWO_SEED_INDEX)].mean()
        ),
    }


def _validate_and_pool(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Validate the complete repeated-measure layout and average repeats."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas.DataFrame")
    missing = [column for column in _REQUIRED if column not in df.columns]
    if missing:
        raise ValueError(f"df 缺少必需列: {missing}")

    data = df.loc[:, _REQUIRED].copy()
    key_columns = ["machine", "seed", "group", "rep"]
    if data[key_columns].isna().any().any():
        raise ValueError("machine、seed、group、rep 不能缺失")
    data["machine"] = data["machine"].astype(str)
    if set(data["machine"]) != set(MACHINES):
        raise ValueError("machine 必须恰为 machine-1-2 到 machine-1-8")

    try:
        seed_numeric = pd.to_numeric(data["seed"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("seed 必须为整数 42、1234、2026") from exc
    if (
        not np.isfinite(seed_numeric.to_numpy(dtype=float)).all()
        or not (seed_numeric % 1 == 0).all()
    ):
        raise ValueError("seed 必须为整数 42、1234、2026")
    data["seed"] = seed_numeric.astype(int)
    if set(data["seed"]) != set(SEEDS):
        raise ValueError("seed 必须恰为 42、1234、2026")

    data["group"] = data["group"].astype(str)
    observed = set(data["group"])
    expected = set(GROUPS)
    if observed != expected:
        absent = [group for group in GROUPS if group not in observed]
        extra = sorted(observed - expected)
        raise ValueError(f"group 集合不符: 缺少={absent}, 多出={extra}")

    try:
        rep_numeric = pd.to_numeric(data["rep"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("rep 必须为整数") from exc
    if (
        not np.isfinite(rep_numeric.to_numpy(dtype=float)).all()
        or not (rep_numeric % 1 == 0).all()
    ):
        raise ValueError("rep 必须为整数")
    data["rep"] = rep_numeric.astype(int)

    for metric in _METRIC_COLUMNS:
        original = data[metric]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & numeric.isna()
        if invalid.any():
            bad = original.loc[invalid].iloc[0]
            raise ValueError(f"指标 {metric!r} 含非数值: {bad!r}")
        values = numeric.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("四个指标必须全部为有限数值，不能含缺失或无穷值")
        data[metric] = values

    duplicate_keys = ["machine", "seed", "group", "rep"]
    if data.duplicated(duplicate_keys).any():
        rows = data.loc[
            data.duplicated(duplicate_keys, keep=False), duplicate_keys
        ]
        raise ValueError(
            "同一 machine/seed/group/rep 存在重复行: "
            f"{rows.to_dict('records')}"
        )

    group_reps: dict[str, tuple[int, ...]] = {}
    for group in GROUPS:
        expected_repeat_count = 3 if group in _MATCH_GROUPS else 1
        observed_reps = tuple(
            sorted(data.loc[data["group"] == group, "rep"].unique().tolist())
        )
        if len(observed_reps) != expected_repeat_count:
            raise ValueError(
                f"group={group} 应有 {expected_repeat_count} 个不同 rep，"
                f"实际为 {observed_reps}"
            )
        group_reps[group] = observed_reps

    full_index = pd.MultiIndex.from_product(
        [MACHINES, SEEDS, GROUPS], names=["machine", "seed", "group"]
    )
    counts = (
        data.groupby(["machine", "seed", "group"])
        .size()
        .reindex(full_index, fill_value=0)
    )
    for (machine, seed, group), count in counts.items():
        wanted = len(group_reps[group])
        if count != wanted:
            raise ValueError(
                f"machine={machine}, seed={seed}, group={group} 应有 "
                f"{wanted} 个 rep，实际 {count} 行"
            )

    # Average repeats first, then seeds within each machine.  The reshaped
    # arrays make the remaining scope/machine weighting explicit and auditable.
    cell = (
        data.groupby(["machine", "seed", "group"], sort=False)[_METRIC_COLUMNS]
        .mean()
        .reindex(full_index)
    )
    values = cell.to_numpy(dtype=float).reshape(
        len(MACHINES), len(SEEDS), len(GROUPS), len(METRICS)
    )
    machine_values = values.mean(axis=1)
    return values, machine_values


def summarize(df: pd.DataFrame, out: str | Path) -> dict[str, pd.DataFrame]:
    """Write the TS16 summary, machine, paired and interaction CSV tables.

    Parameters
    ----------
    df
        Complete repeated-measure frame described in the module docstring.
    out
        Output directory, created when absent.

    Returns
    -------
    dict
        The six written DataFrames keyed by output stem.
    """
    values, machine_values = _validate_and_pool(df)

    summary_rows: list[dict[str, object]] = []
    for scope, scope_machines in SCOPES.items():
        machine_idx = [_MACHINE_INDEX[machine] for machine in scope_machines]
        scope_values = machine_values[machine_idx].mean(axis=0)
        for gi, group in enumerate(GROUPS):
            summary_rows.append({
                "scope": scope,
                "group": group,
                **{
                    metric: float(scope_values[gi, j])
                    for j, metric in enumerate(METRICS)
                },
            })

    machine_rows: list[dict[str, object]] = []
    for mi, machine in enumerate(MACHINES):
        for gi, group in enumerate(GROUPS):
            machine_rows.append({
                "machine": machine,
                "group": group,
                **{
                    metric: float(machine_values[mi, gi, j])
                    for j, metric in enumerate(METRICS)
                },
            })

    paired_rows: list[dict[str, object]] = []
    paired_machine_rows: list[dict[str, object]] = []
    paired_seed_rows: list[dict[str, object]] = []
    interaction_rows: list[dict[str, object]] = []

    for scope, scope_machines in SCOPES.items():
        machine_idx = [_MACHINE_INDEX[machine] for machine in scope_machines]
        scoped = values[machine_idx]  # machines in scope x seeds x groups x metrics
        seed_group_scores = scoped.mean(axis=0)  # seeds x groups x metrics

        for group, base in PAIRS:
            gi, bi = _GROUP_INDEX[group], _GROUP_INDEX[base]
            machine_delta = (
                machine_values[machine_idx, gi, :]
                - machine_values[machine_idx, bi, :]
            )
            unit_delta = scoped[:, :, gi, :] - scoped[:, :, bi, :]
            seed_delta = unit_delta.mean(axis=0)

            for j, metric in enumerate(METRICS):
                paired_rows.append({
                    "scope": scope,
                    "group": group,
                    "base": base,
                    "metric": metric,
                    **_comparison_stats(
                        machine_delta[:, j],
                        unit_delta[:, :, j],
                        seed_delta[:, j],
                        scope_machines,
                    ),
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
                        "delta": float(machine_delta[local_mi, j]),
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
                        "delta": float(seed_delta[si, j]),
                    })

        for effect in DID_EFFECTS:
            nh_gi = _GROUP_INDEX[effect["nh_group"]]
            nh_bi = _GROUP_INDEX[effect["nh_base"]]
            a0_gi = _GROUP_INDEX[effect["a0_group"]]
            a0_bi = _GROUP_INDEX[effect["a0_base"]]
            unit_did = (
                scoped[:, :, nh_gi, :] - scoped[:, :, nh_bi, :]
                - scoped[:, :, a0_gi, :] + scoped[:, :, a0_bi, :]
            )
            machine_did = unit_did.mean(axis=1)
            seed_did = unit_did.mean(axis=0)
            for j, metric in enumerate(METRICS):
                interaction_rows.append({
                    "scope": scope,
                    **effect,
                    "metric": metric,
                    **_comparison_stats(
                        machine_did[:, j],
                        unit_did[:, :, j],
                        seed_did[:, j],
                        scope_machines,
                    ),
                    "n_machines": len(scope_machines),
                    "n_seeds": len(SEEDS),
                })

    frames = {
        "summary": pd.DataFrame(summary_rows, columns=_SUMMARY_COLUMNS),
        "machine": pd.DataFrame(machine_rows, columns=_MACHINE_COLUMNS),
        "paired": pd.DataFrame(paired_rows, columns=_PAIRED_COLUMNS),
        "paired_machine": pd.DataFrame(
            paired_machine_rows, columns=_PAIRED_MACHINE_COLUMNS
        ),
        "paired_seed": pd.DataFrame(
            paired_seed_rows, columns=_PAIRED_SEED_COLUMNS
        ),
        "interactions": pd.DataFrame(
            interaction_rows, columns=_INTERACTION_COLUMNS
        ),
    }

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stem, frame in frames.items():
        frame.to_csv(out_dir / f"{stem}.csv", index=False)
    return frames

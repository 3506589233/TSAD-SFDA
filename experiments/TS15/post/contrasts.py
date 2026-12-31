"""TS15 post-experiment summaries, paired contrasts and difference-in-differences.

The public entry point is ``summarize(df, out)``.  It accepts the same input as
``TS14/post/tables.py``: one row per (machine, seed, group) with columns
``machine, seed, group, best_f1, macro_f1, ap, auroc``.  Machines are
``machine-1-2`` through ``machine-1-8`` and seeds are ``42, 1234, 2026``.

Group naming
-------------
* ``U``: Fill/Full x P10/B10/B30 (6 base groups).
* ``N`` and ``R``: Fill/Full x P10/B10 (4 base groups each).
* ``E`` and ``F``: Fill x P10/B10 only (2 base groups each).
* Every base group has both alignment-pool suffixes, e.g. ``U_Fill_P10_D``
  and ``U_Fill_P10_U``.  ``Frozen`` and ``D60`` have no pool suffix.
  Thus there are 18 x 2 + 2 = 38 groups.

Paired contrasts are directed as ``group - base`` and always keep the same
alignment pool and all other factors fixed.  The ordered pair families are
P10-B10, B30-B10, Full-Fill, N-U, N-R, E-F, N-E, followed by
``U_Fill_P10_D`` versus ``D60``.  ``tables(df, out, PAIRS)`` from TS14 is
called unchanged, so the five TS14 CSV files have exactly the same schemas
and aggregation rules (seed mean within machine, then equal machine weights;
six = all machines except machine-1-7, seven = all seven, m7 = machine-1-7).

Interaction table
-----------------
``interactions.csv`` is a wide four-metric table.  It is written per alignment
pool (D and U), scope and effect, with one column for each of the four TS14
metrics.  Its two effects are:

1. ``did_nr_full_minus_fill``:
   the average over P10 and B10 of
   ``(N-R)Full - (N-R)Fill``;
2. ``did_nr_full_minus_fill_p10_minus_b10``:
   the P10-minus-B10 difference of that difference-in-differences.

For every effect the machine x seed interaction value is formed first from the
four contributing cells at that same (machine, seed); values are then averaged
over seeds within each machine and over the machines in the scope.  This is
equivalent to an equal-weight mean over all machine x seed cells in the scope.
D and U pools are never mixed.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "summarize", "tables", "GROUPS", "ALIGNED_GROUPS", "BASE_GROUPS",
    "PAIRS", "POOLS", "SCOPES", "METRICS", "INTERACTION_COLUMNS",
]


def _load_ts14_tables():
    """Load the sibling TS14 table module without relying on the cwd."""
    path = (Path(__file__).resolve().parents[2] / "TS14" / "post" / "tables.py")
    spec = importlib.util.spec_from_file_location("_ts15_ts14_tables", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load TS14 table module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_TS14_TABLES = _load_ts14_tables()
tables = _TS14_TABLES.tables
METRICS = tuple(_TS14_TABLES.METRICS)
MACHINES = tuple(_TS14_TABLES.MACHINES)
SEEDS = tuple(_TS14_TABLES.SEEDS)
SCOPES = dict(_TS14_TABLES.SCOPES)
_MACHINE_INDEX = {machine: i for i, machine in enumerate(MACHINES)}
_REQUIRED = ["machine", "seed", "group", *METRICS]

POOLS = ("D", "U")
_FAMILY_MODES = {
    "U": ("Fill", "Full"),
    "N": ("Fill", "Full"),
    "R": ("Fill", "Full"),
    "E": ("Fill",),
    "F": ("Fill",),
}
_FAMILY_RULES = {
    "U": ("P10", "B10", "B30"),
    "N": ("P10", "B10"),
    "R": ("P10", "B10"),
    "E": ("P10", "B10"),
    "F": ("P10", "B10"),
}
BASE_GROUPS = tuple(
    f"{family}_{mode}_{rule}"
    for family in ("U", "N", "R", "E", "F")
    for mode in _FAMILY_MODES[family]
    for rule in _FAMILY_RULES[family]
)
ALIGNED_GROUPS = tuple(
    f"{group}_{pool}" for group in BASE_GROUPS for pool in POOLS
)
GROUPS = ALIGNED_GROUPS + ("Frozen", "D60")
_GROUP_INDEX = {group: i for i, group in enumerate(GROUPS)}


def _build_pairs() -> tuple[tuple[str, str], ...]:
    """Return all prespecified directed (group, base) contrasts."""
    pairs: list[tuple[str, str]] = []

    # P10 - B10, matched on family, Fill/Full and alignment pool.
    for family in ("U", "N", "R", "E", "F"):
        for mode in _FAMILY_MODES[family]:
            for pool in POOLS:
                pairs.append((
                    f"{family}_{mode}_P10_{pool}",
                    f"{family}_{mode}_B10_{pool}",
                ))

    # B30 - B10, only U has a B30 condition.
    for mode in _FAMILY_MODES["U"]:
        for pool in POOLS:
            pairs.append((f"U_{mode}_B30_{pool}", f"U_{mode}_B10_{pool}"))

    # Full - Fill, only U, N and R have both modes.
    for family in ("U", "N", "R"):
        for rule in _FAMILY_RULES[family]:
            for pool in POOLS:
                pairs.append((
                    f"{family}_Full_{rule}_{pool}",
                    f"{family}_Fill_{rule}_{pool}",
                ))

    # N - U, matched on mode, rule and pool.
    for mode in _FAMILY_MODES["N"]:
        for rule in _FAMILY_RULES["N"]:
            for pool in POOLS:
                pairs.append((
                    f"N_{mode}_{rule}_{pool}",
                    f"U_{mode}_{rule}_{pool}",
                ))

    # N - R, matched on mode, rule and pool.
    for mode in _FAMILY_MODES["N"]:
        for rule in _FAMILY_RULES["N"]:
            for pool in POOLS:
                pairs.append((
                    f"N_{mode}_{rule}_{pool}",
                    f"R_{mode}_{rule}_{pool}",
                ))

    # E - F, both only exist for Fill x P10/B10.
    for rule in _FAMILY_RULES["E"]:
        for pool in POOLS:
            pairs.append((
                f"E_Fill_{rule}_{pool}",
                f"F_Fill_{rule}_{pool}",
            ))

    # N - E, E only exists for Fill x P10/B10, so match Fill.
    for rule in _FAMILY_RULES["E"]:
        for pool in POOLS:
            pairs.append((
                f"N_Fill_{rule}_{pool}",
                f"E_Fill_{rule}_{pool}",
            ))

    # Primary aligned-D comparison against the D60 reference.
    pairs.append(("U_Fill_P10_D", "D60"))
    return tuple(pairs)


PAIRS = _build_pairs()

INTERACTION_COLUMNS = [
    "scope", "pool", "effect", "contrast",
    "n_machines", "n_seeds", "cells", *METRICS,
]

_DID_NAME = "did_nr_full_minus_fill"
_DID_RULE_NAME = "did_nr_full_minus_fill_p10_minus_b10"
_DID_CONTRAST = (
    "mean_P[P10,B10](((N_Full_P - R_Full_P) - "
    "(N_Fill_P - R_Fill_P)))"
)
_DID_RULE_CONTRAST = (
    "(((N_Full_P10 - R_Full_P10) - (N_Fill_P10 - R_Fill_P10)) - "
    "((N_Full_B10 - R_Full_B10) - (N_Fill_B10 - R_Fill_B10)))"
)


def _check_groups(df: pd.DataFrame) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas.DataFrame")
    missing_columns = [column for column in _REQUIRED if column not in df.columns]
    if missing_columns:
        raise ValueError(f"df 缺少必需列: {missing_columns}")
    if df["group"].isna().any():
        raise ValueError("group 不能缺失")
    present = set(df["group"])
    missing_groups = [group for group in GROUPS if group not in present]
    if missing_groups:
        raise ValueError(f"df 缺少 TS15 组: {missing_groups}")


def _interaction_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute both interaction effects for every scope and alignment pool."""
    data = df.loc[:, _REQUIRED].copy()
    data["machine"] = data["machine"].astype(str)
    data["seed"] = pd.to_numeric(data["seed"], errors="raise").astype(int)
    data = data[data["group"].isin(GROUPS)]
    full_index = pd.MultiIndex.from_product(
        [MACHINES, SEEDS, GROUPS], names=["machine", "seed", "group"]
    )
    ordered = data.set_index(["machine", "seed", "group"])[list(METRICS)].reindex(
        full_index
    )
    # TS14 tables() already validates completeness; this keeps the calculation
    # self-contained if tables() is replaced by a test spy.
    if ordered.isna().any().any():
        raise ValueError("df 未完整覆盖 7 台机器 x 3 个种子 x 全部 TS15 组")
    values = ordered.to_numpy(dtype=float).reshape(
        len(MACHINES), len(SEEDS), len(GROUPS), len(METRICS)
    )

    rows: list[dict[str, object]] = []
    for pool in POOLS:
        for scope, scope_machines in SCOPES.items():
            machine_idx = [_MACHINE_INDEX[machine] for machine in scope_machines]

            def cells(group: str) -> np.ndarray:
                return values[machine_idx, :, _GROUP_INDEX[group], :]

            did_by_rule: dict[str, np.ndarray] = {}
            for rule in ("P10", "B10"):
                n_full = cells(f"N_Full_{rule}_{pool}")
                r_full = cells(f"R_Full_{rule}_{pool}")
                n_fill = cells(f"N_Fill_{rule}_{pool}")
                r_fill = cells(f"R_Fill_{rule}_{pool}")
                did_by_rule[rule] = (n_full - r_full) - (n_fill - r_fill)

            effects = (("did_P10","(N-R)Full-(N-R)Fill at P10",did_by_rule["P10"]), ("did_B10","(N-R)Full-(N-R)Fill at B10",did_by_rule["B10"]),
                (
                    _DID_NAME,
                    _DID_CONTRAST,
                    (did_by_rule["P10"] + did_by_rule["B10"]) / 2.0,
                ),
                (
                    _DID_RULE_NAME,
                    _DID_RULE_CONTRAST,
                    did_by_rule["P10"] - did_by_rule["B10"],
                ),
            )
            for effect, contrast, cell_values in effects:
                # cell_values: scope machines x seeds x metrics.  Form the
                # interaction at each machine x seed cell before averaging.
                means = cell_values.mean(axis=(0, 1))
                rows.append({
                    "scope": scope,
                    "pool": pool,
                    "effect": effect,
                    "contrast": contrast,
                    "n_machines": len(machine_idx),
                    "n_seeds": len(SEEDS),
                    "cells": len(machine_idx) * len(SEEDS),
                    **{metric: float(means[j]) for j, metric in enumerate(METRICS)},
                })
    return pd.DataFrame(rows, columns=INTERACTION_COLUMNS)


def summarize(df: pd.DataFrame, out: str | Path) -> dict[str, pd.DataFrame]:
    """Write TS14 tables and the four-metric TS15 interaction table to ``out``.

    ``tables(df, out, PAIRS)`` creates ``summary.csv``, ``machine.csv``,
    ``paired.csv``, ``paired_machine.csv`` and ``paired_seed.csv`` exactly as
    TS14.  This wrapper adds ``interactions.csv`` for the two prespecified
    difference-in-differences effects.  The loaded CSV tables are returned in a
    dict keyed by file stem.
    """
    _check_groups(df)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # TS14 owns all validation and the exact paired-table semantics.
    tables(df, out_dir, PAIRS)
    interactions = _interaction_table(df)
    interactions.to_csv(out_dir / "interactions.csv", index=False)

    stems = (
        "summary", "machine", "paired", "paired_machine", "paired_seed",
        "interactions",
    )
    return {stem: pd.read_csv(out_dir / f"{stem}.csv") for stem in stems}


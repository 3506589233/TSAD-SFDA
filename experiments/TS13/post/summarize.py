"""TS13 post-hoc evaluation summaries; input-only, no external data reads.

The public entry point is ``summarize(df, out, pairs=None)``.  It takes a
pandas DataFrame with one row per (machine, seed, group) and the four metrics
``best_f1``, ``macro_f1``, ``ap``, ``auroc``.  All calculations use only that
DataFrame.

Aggregation rules
-----------------
* Protocol machines are machine-1-2 ... machine-1-8.  Scopes:
  ``six`` = all except machine-1-7, ``seven`` = all seven, ``m7`` = machine-1-7.
* Seeds may be only 42 or any subset of 42/1234/2026.  Missing rows are never
  filled.
* A group summary averages available seeds within each machine, then weights
  machines equally.
* A pair (left, right) uses only cells (machine, seed) present for both groups.
  For each machine the paired seed differences are averaged first, then
  machine means are weighted equally.  Pairs without common cells, or with an
  absent group, produce no rows.
  Paired left_mean, right_mean and delta all use that same common-cell set.
* pairs=None compares every unordered pair of groups present; duplicate
  directed pairs are removed in first-seen order.
* delta = left - right; delta_pp = 100 * delta.
* Win/tie/loss uses exact sign; ties are zero differences.
* Seed fluctuation is the sample standard deviation (ddof=1) across per-seed
  scope means; each per-seed scope mean weights available machines equally.
  For pairs, each per-seed delta weights the machines with common cells at
  that seed equally.
  With one seed, std is written as NA and span is zero.
* worst_degradation is max(0, -minimum machine-mean delta).  Worst cell and
  worst seed degradations are also written.

Output files (UTF-8 CSV with headers, written under out):
    summary.csv                 scope x group metric means and counts
    per_machine.csv             machine x group seed-averaged means
    paired_cells.csv            per-pair common (machine, seed) differences
    paired.csv                  per-scope pair statistics (including W/T/L
                                and worst degradation)
    seed_fluctuation.csv        across-seed variation of group metrics
    paired_seed_fluctuation.csv across-seed variation of pair deltas
    win_loss.csv                W/T/L counts only
    worst_degradation.csv       worst machine/cell/seed degradation only

``out`` is treated as an output directory and created when necessary.  The
function returns the same eight DataFrames in a dict keyed by file stem.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["summarize", "METRICS", "HISTORICAL_GROUPS", "SCOPES"]

METRICS: tuple[str, ...] = ("best_f1", "macro_f1", "ap", "auroc")
KEY_COLUMNS: tuple[str, ...] = ("machine", "seed", "group")
REQUIRED_COLUMNS: tuple[str, ...] = KEY_COLUMNS + METRICS
HISTORICAL_GROUPS: tuple[str, ...] = (
    "Frozen", "UU", "D60", "TemSR-R", "EC", "NC", "NL", "AS",
)
PROTOCOL_MACHINES: tuple[str, ...] = tuple(f"machine-1-{i}" for i in range(2, 9))
SCOPES: dict[str, tuple[str, ...]] = {
    "six": tuple(m for m in PROTOCOL_MACHINES if m != "machine-1-7"),
    "seven": PROTOCOL_MACHINES,
    "m7": ("machine-1-7",),
}

SUMMARY_COLUMNS: tuple[str, ...] = (
    "scope", "group", "n_machines", "n_seeds", "n_cells", *METRICS,
)
PER_MACHINE_COLUMNS: tuple[str, ...] = (
    "machine", "group", "n_seeds", "n_cells", *METRICS,
)
PAIRED_CELLS_COLUMNS: tuple[str, ...] = (
    "left", "right", "metric", "machine", "seed",
    "left_value", "right_value", "delta",
)
PAIRED_COLUMNS: tuple[str, ...] = (
    "scope", "left", "right", "metric",
    "n_machines", "n_cells", "n_seeds",
    "left_mean", "right_mean", "delta", "delta_pp",
    "machine_wins", "machine_ties", "machine_losses",
    "cell_wins", "cell_ties", "cell_losses",
    "seed_wins", "seed_ties", "seed_losses",
    "worst_machine", "worst_machine_delta", "worst_degradation",
    "worst_cell_machine", "worst_cell_seed",
    "worst_cell_delta", "worst_cell_degradation",
    "worst_seed", "worst_seed_delta", "worst_seed_degradation",
)
FLUCT_COLUMNS: tuple[str, ...] = (
    "scope", "group", "metric",
    "n_machines", "n_cells", "n_seeds",
    "seed_mean", "seed_std", "seed_min", "seed_max", "seed_span",
)
PAIRED_FLUCT_COLUMNS: tuple[str, ...] = (
    "scope", "left", "right", "metric",
    "n_machines", "n_cells", "n_seeds",
    "seed_mean", "seed_std", "seed_min", "seed_max", "seed_span",
)
WIN_LOSS_COLUMNS: tuple[str, ...] = (
    "scope", "left", "right", "metric",
    "n_machines", "n_cells", "n_seeds",
    "machine_wins", "machine_ties", "machine_losses",
    "cell_wins", "cell_ties", "cell_losses",
    "seed_wins", "seed_ties", "seed_losses",
)
WORST_COLUMNS: tuple[str, ...] = (
    "scope", "left", "right", "metric",
    "n_machines", "n_cells", "n_seeds",
    "worst_machine", "worst_machine_delta", "worst_degradation",
    "worst_cell_machine", "worst_cell_seed",
    "worst_cell_delta", "worst_cell_degradation",
    "worst_seed", "worst_seed_delta", "worst_seed_degradation",
)


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("df is missing required columns: " + ", ".join(missing))
    if df.empty:
        raise ValueError("df must not be empty")
    d = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    for col in ("machine", "group"):
        if d[col].isna().any():
            raise ValueError(f"{col} contains missing values")
        d[col] = d[col].map(str)
        if (d[col] == "").any():
            raise ValueError(f"{col} contains empty names")
    if d["seed"].isna().any():
        raise ValueError("seed contains missing values")
    seed_values = pd.to_numeric(d["seed"], errors="raise").to_numpy(dtype=np.float64)
    if (not np.isfinite(seed_values).all()
            or not np.all(seed_values == np.floor(seed_values))):
        raise ValueError("seed must contain finite integer values")
    d["seed"] = seed_values.astype(np.int64)
    for metric in METRICS:
        try:
            values = pd.to_numeric(d[metric], errors="raise").to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"metric {metric} must be numeric") from exc
        if not np.isfinite(values).all():
            raise ValueError(f"metric {metric} contains non-finite values")
        d[metric] = values
    duplicate = d.duplicated(list(KEY_COLUMNS), keep=False)
    if duplicate.any():
        sample = (d.loc[duplicate, list(KEY_COLUMNS)]
                  .drop_duplicates().head(5).to_dict("records"))
        raise ValueError(f"duplicate (machine, seed, group) rows: {sample}")
    return d.reset_index(drop=True)


def _normalise_pairs(pairs: Iterable[Sequence[str]] | None,
                     groups: Sequence[str]) -> list[tuple[str, str]]:
    if pairs is None:
        return [(groups[i], groups[j])
                for i in range(len(groups))
                for j in range(i + 1, len(groups))]
    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, Iterable):
        raise TypeError("pairs must be an iterable of (left, right)")
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in pairs:
        if isinstance(item, (str, bytes)):
            raise ValueError("each pair must contain exactly two group names")
        try:
            left, right = item
        except (TypeError, ValueError) as exc:
            raise ValueError("each pair must contain exactly two group names") from exc
        left, right = str(left), str(right)
        if not left or not right:
            raise ValueError("pair group names must not be empty")
        key = (left, right)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _machine_sort_key(machine: str) -> tuple[int, int, str]:
    tail = str(machine).rsplit("-", 1)[-1]
    if tail.isdigit():
        return (0, int(tail), str(machine))
    return (1, 0, str(machine))


def _ordered_groups(d: pd.DataFrame) -> list[str]:
    present = set(d["group"])
    historical = [g for g in HISTORICAL_GROUPS if g in present]
    seen = set(historical)
    extras: list[str] = []
    for group in d["group"]:
        if group not in seen:
            seen.add(group)
            extras.append(group)
    return historical + extras


def _seed_stats(values: Iterable[float]) -> tuple[float, float, float, float, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        nan = float("nan")
        return nan, nan, nan, nan, nan
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else float("nan")
    low = float(arr.min())
    high = float(arr.max())
    return mean, std, low, high, high - low


def _sign_counts(values: Iterable[float]) -> tuple[int, int, int]:
    arr = np.asarray(list(values), dtype=np.float64)
    wins = int((arr > 0).sum())
    losses = int((arr < 0).sum())
    return wins, int(arr.size - wins - losses), losses


def summarize(df: pd.DataFrame, out: Path | str,
              pairs: Iterable[Sequence[str]] | None = None) -> dict[str, pd.DataFrame]:
    """Aggregate per-run metrics and write compact CSV tables under ``out``."""
    d0 = _normalise(df)
    machine_order = sorted(d0["machine"].unique().tolist(), key=_machine_sort_key)
    present_machines = set(machine_order)
    group_order = _ordered_groups(d0)
    group_set = set(group_order)
    pair_list = _normalise_pairs(pairs, group_order)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    machine_rank = {m: i for i, m in enumerate(machine_order)}
    group_rank = {g: i for i, g in enumerate(group_order)}
    d = d0.copy()
    d["_machine_order"] = d["machine"].map(machine_rank)
    d["_group_order"] = d["group"].map(group_rank)
    d = d.sort_values(
        ["_machine_order", "seed", "_group_order"], kind="mergesort"
    ).reset_index(drop=True)

    # Group summary: seed mean within machine, then machines equal weight.
    summary_rows: list[dict[str, object]] = []
    for scope, protocol_machines in SCOPES.items():
        scope_machines = [m for m in protocol_machines if m in present_machines]
        if not scope_machines:
            continue
        scope_df = d[d["machine"].isin(scope_machines)]
        for group in group_order:
            sub = scope_df[scope_df["group"] == group]
            if sub.empty:
                continue
            per_machine = sub.groupby("machine", sort=False)[list(METRICS)].mean()
            row: dict[str, object] = {
                "scope": scope,
                "group": group,
                "n_machines": int(len(per_machine)),
                "n_seeds": int(sub["seed"].nunique()),
                "n_cells": int(len(sub)),
            }
            for metric in METRICS:
                row[metric] = float(per_machine[metric].mean())
            summary_rows.append(row)
    summary = pd.DataFrame(summary_rows, columns=list(SUMMARY_COLUMNS))

    # Per-machine summary: mean over seeds.
    per_machine_rows: list[dict[str, object]] = []
    for machine in machine_order:
        machine_df = d[d["machine"] == machine]
        for group in group_order:
            sub = machine_df[machine_df["group"] == group]
            if sub.empty:
                continue
            row = {
                "machine": machine,
                "group": group,
                "n_seeds": int(sub["seed"].nunique()),
                "n_cells": int(len(sub)),
            }
            for metric in METRICS:
                row[metric] = float(sub[metric].mean())
            per_machine_rows.append(row)
    per_machine = pd.DataFrame(per_machine_rows, columns=list(PER_MACHINE_COLUMNS))

    # Inner-join each requested pair on (machine, seed) only.
    cell_frames: list[pd.DataFrame] = []
    merged_pairs: list[tuple[str, str, pd.DataFrame]] = []
    metric_left = {metric: f"{metric}_left" for metric in METRICS}
    metric_right = {metric: f"{metric}_right" for metric in METRICS}
    for left, right in pair_list:
        if left not in group_set or right not in group_set:
            continue
        left_df = d.loc[
            d["group"] == left, ["machine", "seed", *METRICS]
        ].rename(columns=metric_left)
        right_df = d.loc[
            d["group"] == right, ["machine", "seed", *METRICS]
        ].rename(columns=metric_right)
        merged = left_df.merge(
            right_df, on=["machine", "seed"], how="inner", sort=False,
            validate="one_to_one",
        )
        if merged.empty:
            continue
        merged["_machine_order"] = merged["machine"].map(machine_rank)
        merged = merged.sort_values(
            ["_machine_order", "seed"], kind="mergesort"
        ).reset_index(drop=True)
        merged_pairs.append((left, right, merged))
        for metric in METRICS:
            left_values = merged[f"{metric}_left"].to_numpy(dtype=np.float64)
            right_values = merged[f"{metric}_right"].to_numpy(dtype=np.float64)
            cell_frames.append(pd.DataFrame({
                "left": left,
                "right": right,
                "metric": metric,
                "machine": merged["machine"].to_numpy(),
                "seed": merged["seed"].to_numpy(),
                "left_value": left_values,
                "right_value": right_values,
                "delta": left_values - right_values,
            }))
    if cell_frames:
        paired_cells = pd.concat(cell_frames, ignore_index=True)
    else:
        paired_cells = pd.DataFrame(columns=list(PAIRED_CELLS_COLUMNS))
    paired_cells = paired_cells.loc[:, list(PAIRED_CELLS_COLUMNS)]

    # Paired statistics and worst degradation.
    paired_rows: list[dict[str, object]] = []
    pair_fluct_rows: list[dict[str, object]] = []
    for scope, protocol_machines in SCOPES.items():
        scope_machines = [m for m in protocol_machines if m in present_machines]
        if not scope_machines:
            continue
        for left, right, merged in merged_pairs:
            merged_scope = merged[merged["machine"].isin(scope_machines)]
            if merged_scope.empty:
                continue
            for metric in METRICS:
                cells = pd.DataFrame({
                    "machine": merged_scope["machine"].to_numpy(),
                    "seed": merged_scope["seed"].to_numpy(),
                    "left_value": merged_scope[f"{metric}_left"].to_numpy(dtype=np.float64),
                    "right_value": merged_scope[f"{metric}_right"].to_numpy(dtype=np.float64),
                })
                cells["delta"] = cells["left_value"] - cells["right_value"]
                by_machine = cells.groupby("machine", sort=False)[
                    ["left_value", "right_value", "delta"]
                ].mean()
                by_seed = cells.groupby("seed", sort=True)["delta"].mean()
                machine_wins, machine_ties, machine_losses = _sign_counts(
                    by_machine["delta"]
                )
                cell_wins, cell_ties, cell_losses = _sign_counts(cells["delta"])
                seed_wins, seed_ties, seed_losses = _sign_counts(by_seed)
                delta = float(by_machine["delta"].mean())
                worst_machine = str(by_machine["delta"].idxmin())
                worst_machine_delta = float(by_machine["delta"].min())
                worst_cell = cells.iloc[int(cells["delta"].to_numpy().argmin())]
                worst_cell_machine = str(worst_cell["machine"])
                worst_cell_seed = int(worst_cell["seed"])
                worst_cell_delta = float(worst_cell["delta"])
                worst_seed = int(by_seed.idxmin())
                worst_seed_delta = float(by_seed.min())
                paired_rows.append({
                    "scope": scope,
                    "left": left,
                    "right": right,
                    "metric": metric,
                    "n_machines": int(len(by_machine)),
                    "n_cells": int(len(cells)),
                    "n_seeds": int(len(by_seed)),
                    "left_mean": float(by_machine["left_value"].mean()),
                    "right_mean": float(by_machine["right_value"].mean()),
                    "delta": delta,
                    "delta_pp": delta * 100.0,
                    "machine_wins": machine_wins,
                    "machine_ties": machine_ties,
                    "machine_losses": machine_losses,
                    "cell_wins": cell_wins,
                    "cell_ties": cell_ties,
                    "cell_losses": cell_losses,
                    "seed_wins": seed_wins,
                    "seed_ties": seed_ties,
                    "seed_losses": seed_losses,
                    "worst_machine": worst_machine,
                    "worst_machine_delta": worst_machine_delta,
                    "worst_degradation": max(0.0, -worst_machine_delta),
                    "worst_cell_machine": worst_cell_machine,
                    "worst_cell_seed": worst_cell_seed,
                    "worst_cell_delta": worst_cell_delta,
                    "worst_cell_degradation": max(0.0, -worst_cell_delta),
                    "worst_seed": worst_seed,
                    "worst_seed_delta": worst_seed_delta,
                    "worst_seed_degradation": max(0.0, -worst_seed_delta),
                })
                seed_mean, seed_std, seed_min, seed_max, seed_span = _seed_stats(by_seed)
                pair_fluct_rows.append({
                    "scope": scope,
                    "left": left,
                    "right": right,
                    "metric": metric,
                    "n_machines": int(len(by_machine)),
                    "n_cells": int(len(cells)),
                    "n_seeds": int(len(by_seed)),
                    "seed_mean": seed_mean,
                    "seed_std": seed_std,
                    "seed_min": seed_min,
                    "seed_max": seed_max,
                    "seed_span": seed_span,
                })
    paired = pd.DataFrame(paired_rows, columns=list(PAIRED_COLUMNS))
    win_loss = paired.loc[:, list(WIN_LOSS_COLUMNS)].copy()
    worst_degradation = paired.loc[:, list(WORST_COLUMNS)].copy()
    paired_seed_fluctuation = pd.DataFrame(
        pair_fluct_rows, columns=list(PAIRED_FLUCT_COLUMNS)
    )

    # Group seed fluctuation across per-seed scope means.
    fluct_rows: list[dict[str, object]] = []
    for scope, protocol_machines in SCOPES.items():
        scope_machines = [m for m in protocol_machines if m in present_machines]
        if not scope_machines:
            continue
        scope_df = d[d["machine"].isin(scope_machines)]
        for group in group_order:
            sub = scope_df[scope_df["group"] == group]
            if sub.empty:
                continue
            for metric in METRICS:
                seed_means = sub.groupby("seed", sort=True)[metric].mean()
                seed_mean, seed_std, seed_min, seed_max, seed_span = _seed_stats(
                    seed_means
                )
                fluct_rows.append({
                    "scope": scope,
                    "group": group,
                    "metric": metric,
                    "n_machines": int(sub["machine"].nunique()),
                    "n_cells": int(len(sub)),
                    "n_seeds": int(seed_means.size),
                    "seed_mean": seed_mean,
                    "seed_std": seed_std,
                    "seed_min": seed_min,
                    "seed_max": seed_max,
                    "seed_span": seed_span,
                })
    seed_fluctuation = pd.DataFrame(fluct_rows, columns=list(FLUCT_COLUMNS))

    tables: dict[str, pd.DataFrame] = {
        "summary": summary,
        "per_machine": per_machine,
        "paired_cells": paired_cells,
        "paired": paired,
        "seed_fluctuation": seed_fluctuation,
        "paired_seed_fluctuation": paired_seed_fluctuation,
        "win_loss": win_loss,
        "worst_degradation": worst_degradation,
    }
    for name, table in tables.items():
        table.to_csv(
            out / f"{name}.csv", index=False, encoding="utf-8",
            lineterminator="\n", na_rep="NA",
        )
    return tables


def _balanced_toy() -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    machines = list(PROTOCOL_MACHINES)
    seeds = [42, 1234, 2026]
    actual_order = [
        "ExtraA", "EC", "Frozen", "ExtraB", "AS", "TemSR-R",
        "UU", "NL", "D60", "NC",
    ]
    rows = []
    for gi, group in enumerate(actual_order):
        for mi, machine in enumerate(machines):
            for si, seed in enumerate(seeds):
                row: dict[str, object] = {
                    "group": group,
                    "machine": machine,
                    "seed": seed,
                    "extra": "ignored",
                }
                for ki, metric in enumerate(METRICS):
                    row[metric] = (
                        0.25 + 0.025 * gi + 0.015 * mi + 0.005 * si
                        + 0.003 * mi * si + 0.007 * ki * mi + 0.001 * ki * si
                    )
                rows.append(row)
    frame = pd.DataFrame(rows)
    frame = frame[["group", "machine", "seed", "extra", *METRICS]]
    pairs = [
        ("EC", "NC"), ("Frozen", "AS"), ("TemSR-R", "D60"),
        ("ExtraB", "ExtraA"), ("Frozen", "Missing"),
    ]
    return frame, pairs


def _selftest() -> None:
    import tempfile as _tempfile

    df, pairs = _balanced_toy()
    expected_groups = list(HISTORICAL_GROUPS) + ["ExtraA", "ExtraB"]
    valid_pairs = pairs[:4]

    def close(a: object, b: object, atol: float = 1e-12) -> bool:
        return abs(float(a) - float(b)) <= atol

    def pick(frame: pd.DataFrame, **conditions: object):
        mask = pd.Series(True, index=frame.index)
        for key, value in conditions.items():
            mask &= frame[key] == value
        found = frame.loc[mask]
        assert len(found) == 1, (conditions, len(found))
        return found.iloc[0]

    def sign_counts(values: object) -> tuple[int, int, int]:
        arr = np.asarray(values, dtype=np.float64)
        wins = int((arr > 0).sum())
        losses = int((arr < 0).sum())
        return wins, int(arr.size - wins - losses), losses

    with _tempfile.TemporaryDirectory(prefix="ts13_summarize_selftest_") as temp:
        root = Path(temp)
        out = root / "tables"
        tables = summarize(df, out, pairs)

        expected_names = [
            "summary", "per_machine", "paired_cells", "paired",
            "seed_fluctuation", "paired_seed_fluctuation", "win_loss",
            "worst_degradation",
        ]
        assert list(tables) == expected_names
        assert {p.name for p in out.iterdir()} == {
            f"{name}.csv" for name in expected_names
        }
        for name in expected_names:
            disk = pd.read_csv(out / f"{name}.csv")
            assert list(disk.columns) == list(tables[name].columns), name
            assert len(disk) == len(tables[name]), name

        summary = tables["summary"]
        assert len(summary) == 3 * len(expected_groups)
        for scope in SCOPES:
            scope_rows = summary[summary["scope"] == scope]
            assert scope_rows["group"].tolist() == expected_groups
            expected_machines = sum(
                m in set(df["machine"]) for m in SCOPES[scope]
            )
            assert (scope_rows["n_machines"] == expected_machines).all()
            assert (scope_rows["n_seeds"] == 3).all()
            assert (scope_rows["n_cells"] == expected_machines * 3).all()
            for group in expected_groups:
                for metric in METRICS:
                    sub = df[
                        (df["group"] == group)
                        & df["machine"].isin(SCOPES[scope])
                    ]
                    expected = sub.groupby("machine")[metric].mean().mean()
                    row = pick(summary, scope=scope, group=group)
                    assert close(row[metric], expected), (scope, group, metric)

        pm = tables["per_machine"]
        assert len(pm) == len(PROTOCOL_MACHINES) * len(expected_groups)
        assert pm["machine"].drop_duplicates().tolist() == list(PROTOCOL_MACHINES)
        for group in expected_groups:
            for machine in PROTOCOL_MACHINES:
                sub = df[(df["group"] == group) & (df["machine"] == machine)]
                row = pick(pm, group=group, machine=machine)
                assert int(row["n_seeds"]) == 3 and int(row["n_cells"]) == 3
                for metric in METRICS:
                    assert close(row[metric], sub[metric].mean())

        fl = tables["seed_fluctuation"]
        assert len(fl) == 3 * len(expected_groups) * len(METRICS)
        for scope in SCOPES:
            for group in expected_groups:
                for metric in METRICS:
                    sub = df[
                        (df["group"] == group)
                        & df["machine"].isin(SCOPES[scope])
                    ]
                    seed_means = sub.groupby("seed")[metric].mean()
                    row = pick(fl, scope=scope, group=group, metric=metric)
                    assert int(row["n_seeds"]) == len(seed_means)
                    assert int(row["n_machines"]) == sub["machine"].nunique()
                    assert close(row["seed_mean"], seed_means.mean())
                    assert close(row["seed_std"], seed_means.std(ddof=1))
                    assert close(row["seed_min"], seed_means.min())
                    assert close(row["seed_max"], seed_means.max())
                    assert close(row["seed_span"], seed_means.max() - seed_means.min())
                    summary_row = pick(summary, scope=scope, group=group)
                    assert close(row["seed_mean"], summary_row[metric])

        assert len(tables["paired_cells"]) == len(valid_pairs) * len(METRICS) * 3 * 7
        assert len(tables["paired"]) == len(valid_pairs) * 3 * len(METRICS)
        assert len(tables["win_loss"]) == len(tables["paired"])
        assert len(tables["worst_degradation"]) == len(tables["paired"])
        assert len(tables["paired_seed_fluctuation"]) == len(tables["paired"])
        for left, right in valid_pairs:
            l = df[df["group"] == left].set_index(["machine", "seed"])
            r = df[df["group"] == right].set_index(["machine", "seed"])
            common = l.index.intersection(r.index)
            for scope in SCOPES:
                keep = [ix for ix in common if ix[0] in SCOPES[scope]]
                keep.sort(key=lambda ix: (_machine_sort_key(ix[0]), ix[1]))
                for metric in METRICS:
                    vals = pd.DataFrame({
                        "l": l.loc[keep, metric].to_numpy(dtype=np.float64),
                        "r": r.loc[keep, metric].to_numpy(dtype=np.float64),
                    }, index=pd.MultiIndex.from_tuples(
                        keep, names=["machine", "seed"]
                    ))
                    vals["d"] = vals["l"] - vals["r"]
                    by_m = vals.groupby(level="machine", sort=False)[
                        ["l", "r", "d"]
                    ].mean()
                    by_s = vals.groupby(level="seed", sort=True)["d"].mean()
                    row = pick(
                        tables["paired"], scope=scope, left=left,
                        right=right, metric=metric,
                    )
                    assert int(row["n_machines"]) == len(by_m)
                    assert int(row["n_cells"]) == len(vals)
                    assert int(row["n_seeds"]) == len(by_s)
                    assert close(row["left_mean"], by_m["l"].mean())
                    assert close(row["right_mean"], by_m["r"].mean())
                    assert close(row["delta"], by_m["d"].mean())
                    assert close(row["delta_pp"], 100.0 * by_m["d"].mean())
                    mw, mt, ml = sign_counts(by_m["d"])
                    cw, ct, cl = sign_counts(vals["d"])
                    sw, st, sl = sign_counts(by_s)
                    assert (int(row["machine_wins"]), int(row["machine_ties"]),
                            int(row["machine_losses"])) == (mw, mt, ml)
                    assert (int(row["cell_wins"]), int(row["cell_ties"]),
                            int(row["cell_losses"])) == (cw, ct, cl)
                    assert (int(row["seed_wins"]), int(row["seed_ties"]),
                            int(row["seed_losses"])) == (sw, st, sl)
                    wm = str(by_m["d"].idxmin())
                    wmd = float(by_m["d"].min())
                    wc = vals["d"].idxmin()
                    wcd = float(vals["d"].min())
                    ws = int(by_s.idxmin())
                    wsd = float(by_s.min())
                    assert str(row["worst_machine"]) == wm
                    assert close(row["worst_machine_delta"], wmd)
                    assert close(row["worst_degradation"], max(0.0, -wmd))
                    assert str(row["worst_cell_machine"]) == wc[0]
                    assert int(row["worst_cell_seed"]) == int(wc[1])
                    assert close(row["worst_cell_delta"], wcd)
                    assert close(row["worst_cell_degradation"], max(0.0, -wcd))
                    assert int(row["worst_seed"]) == ws
                    assert close(row["worst_seed_delta"], wsd)
                    assert close(row["worst_seed_degradation"], max(0.0, -wsd))
                    wl = pick(
                        tables["win_loss"], scope=scope, left=left,
                        right=right, metric=metric,
                    )
                    for col in (
                        "n_machines", "n_cells", "n_seeds",
                        "machine_wins", "machine_ties", "machine_losses",
                        "cell_wins", "cell_ties", "cell_losses",
                        "seed_wins", "seed_ties", "seed_losses",
                    ):
                        assert int(wl[col]) == int(row[col]), (scope, left, right, metric, col)
                    wr = pick(
                        tables["worst_degradation"], scope=scope, left=left,
                        right=right, metric=metric,
                    )
                    for col in (
                        "worst_machine", "worst_machine_delta", "worst_degradation",
                        "worst_cell_machine", "worst_cell_seed",
                        "worst_cell_delta", "worst_cell_degradation",
                        "worst_seed", "worst_seed_delta", "worst_seed_degradation",
                    ):
                        if col in ("worst_machine", "worst_cell_machine"):
                            assert str(wr[col]) == str(row[col])
                        elif col in ("worst_cell_seed", "worst_seed"):
                            assert int(wr[col]) == int(row[col])
                        else:
                            assert close(wr[col], row[col])
                    pf = pick(
                        tables["paired_seed_fluctuation"], scope=scope,
                        left=left, right=right, metric=metric,
                    )
                    assert int(pf["n_seeds"]) == len(by_s)
                    assert close(pf["seed_mean"], by_s.mean())
                    assert close(pf["seed_std"], by_s.std(ddof=1))
                    assert close(pf["seed_min"], by_s.min())
                    assert close(pf["seed_max"], by_s.max())
                    assert close(pf["seed_span"], by_s.max() - by_s.min())

        assert "Missing" not in set(tables["paired"]["right"])

        default = summarize(df, root / "default")
        n_pairs = len(expected_groups) * (len(expected_groups) - 1) // 2
        assert len(default["paired"]) == n_pairs * 3 * len(METRICS)
        assert len(default["paired_cells"]) == n_pairs * len(METRICS) * 3 * 7
        seen_pairs = default["paired"][["left", "right"]].drop_duplicates()
        assert len(seen_pairs) == n_pairs
        assert not (seen_pairs["left"] == seen_pairs["right"]).any()

        one_seed = df[df["seed"] == 42].copy()
        single = summarize(one_seed, root / "seed42", [("EC", "NC")])
        ss = single["summary"]
        assert (ss["n_seeds"] == 1).all()
        assert (ss["n_cells"] == ss["n_machines"]).all()
        sf = single["seed_fluctuation"]
        assert (sf["n_seeds"] == 1).all()
        assert sf["seed_std"].isna().all()
        assert (sf["seed_span"] == 0).all()
        for row in sf.itertuples(index=False):
            srow = pick(ss, scope=row.scope, group=row.group)
            assert close(row.seed_mean, srow[row.metric])
        sp = single["paired_seed_fluctuation"]
        assert (sp["n_seeds"] == 1).all()
        assert sp["seed_std"].isna().all()
        assert (sp["seed_span"] == 0).all()

        partial_rows: list[dict[str, object]] = []

        def add(group: str, machine: str, seed: int, value: float) -> None:
            row: dict[str, object] = {
                "machine": machine,
                "seed": seed,
                "group": group,
            }
            for ki, metric in enumerate(METRICS):
                row[metric] = value + 0.01 * ki
            partial_rows.append(row)

        add("L", "machine-1-2", 42, 0.90)
        add("L", "machine-1-2", 1234, 0.70)
        add("L", "machine-1-3", 42, 0.60)
        add("L", "machine-1-3", 1234, 0.55)
        add("L", "machine-1-4", 42, 0.50)
        add("L", "machine-1-5", 42, 0.50)
        add("L", "machine-1-6", 42, 0.50)
        add("L", "machine-1-7", 42, 0.60)
        add("L", "machine-1-8", 42, 0.50)
        add("R", "machine-1-2", 42, 0.80)
        add("R", "machine-1-2", 1234, 0.90)
        add("R", "machine-1-3", 42, 0.50)
        add("R", "machine-1-3", 2026, 0.40)
        add("R", "machine-1-4", 42, 0.40)
        add("R", "machine-1-4", 1234, 0.35)
        add("R", "machine-1-5", 42, 0.40)
        add("R", "machine-1-6", 42, 0.40)
        add("R", "machine-1-7", 42, 0.90)
        add("R", "machine-1-8", 42, 0.40)
        add("X", "machine-1-2", 2026, 0.50)
        partial = pd.DataFrame(partial_rows)
        part = summarize(
            partial, root / "partial",
            [
                ("L", "R"), ("L", "R"), ("L", "L"),
                ("L", "X"), ("L", "Missing"),
            ],
        )
        assert len(part["paired"]) == 2 * 3 * len(METRICS)
        assert len(part["paired_cells"]) == (8 + 9) * len(METRICS)
        assert "X" not in set(part["paired"]["right"])
        assert "Missing" not in set(part["paired"]["right"])
        assert part["summary"]["group"].drop_duplicates().tolist() == ["L", "R", "X"]
        assert len(part["summary"]) == 3 + 3 + 2

        seven = pick(
            part["paired"], scope="seven", left="L", right="R", metric="best_f1"
        )
        assert int(seven["n_machines"]) == 7
        assert int(seven["n_cells"]) == 8
        assert int(seven["n_seeds"]) == 2
        assert close(seven["left_mean"], 4.0 / 7.0)
        assert close(seven["right_mean"], 3.85 / 7.0)
        assert close(seven["delta"], 0.15 / 7.0)
        assert close(seven["delta_pp"], 100.0 * 0.15 / 7.0)
        assert (int(seven["machine_wins"]), int(seven["machine_ties"]),
                int(seven["machine_losses"])) == (5, 0, 2)
        assert (int(seven["cell_wins"]), int(seven["cell_ties"]),
                int(seven["cell_losses"])) == (6, 0, 2)
        assert (int(seven["seed_wins"]), int(seven["seed_ties"]),
                int(seven["seed_losses"])) == (1, 0, 1)
        assert str(seven["worst_machine"]) == "machine-1-7"
        assert close(seven["worst_machine_delta"], -0.3)
        assert close(seven["worst_degradation"], 0.3)
        assert str(seven["worst_cell_machine"]) == "machine-1-7"
        assert int(seven["worst_cell_seed"]) == 42
        assert close(seven["worst_cell_delta"], -0.3)
        assert int(seven["worst_seed"]) == 1234
        assert close(seven["worst_seed_delta"], -0.2)

        six = pick(
            part["paired"], scope="six", left="L", right="R", metric="best_f1"
        )
        assert int(six["n_machines"]) == 6 and int(six["n_cells"]) == 7
        assert close(six["delta"], 0.075)
        assert (int(six["machine_wins"]), int(six["machine_ties"]),
                int(six["machine_losses"])) == (5, 0, 1)
        assert (int(six["cell_wins"]), int(six["cell_ties"]),
                int(six["cell_losses"])) == (6, 0, 1)
        assert str(six["worst_machine"]) == "machine-1-2"
        assert close(six["worst_machine_delta"], -0.05)
        assert close(six["worst_degradation"], 0.05)
        assert str(six["worst_cell_machine"]) == "machine-1-2"
        assert int(six["worst_cell_seed"]) == 1234
        assert close(six["worst_cell_delta"], -0.2)
        assert close(six["worst_cell_degradation"], 0.2)

        m7 = pick(
            part["paired"], scope="m7", left="L", right="R", metric="best_f1"
        )
        assert int(m7["n_machines"]) == 1 and int(m7["n_seeds"]) == 1
        assert close(m7["delta"], -0.3)
        assert (int(m7["machine_wins"]), int(m7["machine_losses"])) == (0, 1)

        tie = pick(
            part["paired"], scope="seven", left="L", right="L", metric="best_f1"
        )
        assert int(tie["n_machines"]) == 7
        assert int(tie["n_cells"]) == 9 and int(tie["n_seeds"]) == 2
        assert close(tie["delta"], 0.0)
        assert int(tie["machine_ties"]) == 7
        assert int(tie["cell_ties"]) == 9 and int(tie["seed_ties"]) == 2
        assert close(tie["worst_degradation"], 0.0)
        assert close(tie["worst_cell_degradation"], 0.0)

        try:
            summarize(
                pd.concat([one_seed, one_seed.iloc[[0]]]), root / "duplicate"
            )
        except ValueError as error:
            assert "duplicate" in str(error)
        else:
            raise AssertionError("duplicate (machine, seed, group) rows must be rejected")
        try:
            summarize(one_seed.drop(columns=["ap"]), root / "missing")
        except ValueError as error:
            assert "missing" in str(error)
        else:
            raise AssertionError("missing required columns must be rejected")

        print("summarize.py synthetic self-test: OK")


if __name__ == "__main__":
    _selftest()

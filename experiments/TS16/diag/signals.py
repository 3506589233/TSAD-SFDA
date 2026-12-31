r"""TS16 信号与训练池诊断（仅接受调用方传入的数组，不做任何外部读取）。

公开入口为 ``Diagnostics.add`` 与 ``Diagnostics.save``。诊断口径：
- Q 内以正常（y==0）为正类，对 signals 中每个全窗分数计算 AUROC 与
  sklearn 的 average_precision_score；缺少任一正负类时两者显式写 NaN。
- 饱和诊断覆盖 Q 整体及全窗按冻结分数 rank 等频切分的 50 个 2% 层；
  rank 为零基排列，层号严格为 floor(rank*50/N)，层 s 的 rank 区间为
  [ceil(s*N/50), ceil((s+1)*N/50))（含下不含上）。同时给出层内正负数量、
  总体饱和率及按类饱和率，缺类为 NaN。
- 另输出 Q 与第 30..49 层交集中每个信号的 AUROC/AP（正常为正类，单类 NaN），
  逐 machine、seed、层号列出。
- 池诊断以 L 为基准：新增量/新增集合为 pool \ L，纯度为 y==0 的比例，
  池间 Jaccard 是两池新增集合的交并比（空并集为 NaN，L 不参与成对比较）。
- 除逐 (machine, seed) 外，先对每台机器内种子均值，再对机器等权：
  six 排除 machine-1-7，seven 为全部机器，m7 为 machine-1-7 单列。
  汇总只平均实际有效值（缺类 NaN 不按 0 处理），并记录有效单元数。
- save(out) 在 out 为目录时写五个 CSV；out 以 .csv 结尾时把五表纵向合并
  写入该文件（table 列区分）。所有 NaN 显式写成 NaN。
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

__all__ = ["Diagnostics"]

MACHINES = tuple("machine-1-%d" % i for i in range(2, 9))
M7 = "machine-1-7"
SCOPES = ("six", "seven", "m7")
N_STRATA = 50
LAYERS = (30, 49)  # inclusive Q-layer signal diagnostics
SAT990 = 0.99
SAT999 = 0.999

_SIGNAL_COLS = [
    "scope", "machine", "seed", "signal", "n_cells", "n_machines", "n_valid",
    "n_pos", "n_neg", "auroc", "average_precision",
]
_SAT_COLS = [
    "scope", "machine", "seed", "region", "stratum", "rank_lo", "rank_hi",
    "percent_lo", "percent_hi", "n", "n_cells", "n_machines", "n_valid",
    "n_pos", "n_neg", "sat990", "sat999", "sat990_pos", "sat999_pos",
    "sat990_neg", "sat999_neg",
]
_POOL_COLS = [
    "scope", "machine", "seed", "pool", "n_cells", "n_machines", "n_valid",
    "size", "added", "purity", "added_purity",
]
_JACCARD_COLS = [
    "scope", "machine", "seed", "pool_a", "pool_b", "n_cells", "n_machines",
    "n_valid", "intersection", "union", "jaccard",
]
_LAYER_COLS = [
    "machine", "seed", "stratum", "signal", "n", "n_pos", "n_neg",
    "n_valid", "auroc", "average_precision",
]

_SCOPE_RANK = {"cell": 0, "six": 1, "seven": 2, "m7": 3}
_CANONICAL_RANK = {name: i for i, name in enumerate(MACHINES)}


def _labels(value):
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError("y 必须是一维数组")
    if raw.dtype.kind not in "biuf":
        raise TypeError("y 必须是数值 0/1 标签")
    if raw.dtype.kind == "f":
        if not np.isfinite(raw).all():
            raise ValueError("y 含有 NaN 或 Inf")
        if not ((raw == 0.0) | (raw == 1.0)).all():
            raise ValueError("y 只能包含 0 和 1")
    elif raw.dtype.kind in "iu":
        if not ((raw == 0) | (raw == 1)).all():
            raise ValueError("y 只能包含 0 和 1")
    return raw.astype(np.int8, copy=False)


def _float_vector(value, name):
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("%s 必须是一维数值数组" % name) from exc
    if arr.ndim != 1:
        raise ValueError("%s 必须是一维数组" % name)
    if not np.isfinite(arr).all():
        raise ValueError("%s 含有 NaN 或 Inf" % name)
    return arr


def _integer_vector(value, name):
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError("%s 必须是一维数组" % name)
    if raw.dtype.kind not in "iu":
        raise TypeError("%s 必须是整数数组" % name)
    return raw.astype(np.int64, copy=False)


def _machine_key(machine):
    if not isinstance(machine, str):
        return (1, 0, "")
    return (0, _CANONICAL_RANK.get(machine, len(MACHINES)), machine)


def _num_key(value):
    if value is None:
        return (1, 0.0)
    try:
        if pd.isna(value):
            return (1, 0.0)
    except (TypeError, ValueError):
        pass
    return (0, float(value))


def _scope_key(row):
    return _SCOPE_RANK[row["scope"]]


def _signal_key(row):
    return (_scope_key(row), _machine_key(row["machine"]),
            _num_key(row["seed"]), row["signal"])


def _region_key(row):
    return (0 if row["region"] == "Q" else 1, _num_key(row["stratum"]))


def _saturation_key(row):
    return (_scope_key(row), _machine_key(row["machine"]),
            _num_key(row["seed"]), _region_key(row))


def _pool_key(name):
    if name == "Q":
        return (0, name)
    if name == "L":
        return (1, name)
    return (2, name)


def _pool_sort_key(row):
    return (_scope_key(row), _machine_key(row["machine"]),
            _num_key(row["seed"]), _pool_key(row["pool"]))


def _jaccard_sort_key(row):
    return (_scope_key(row), _machine_key(row["machine"]),
            _num_key(row["seed"]), _pool_key(row["pool_a"]),
            _pool_key(row["pool_b"]))


def _layer_sort_key(row):
    return (_machine_key(row["machine"]), _num_key(row["seed"]),
            _num_key(row["stratum"]), row["signal"])


def _sorted_frame(rows, key, columns):
    if not rows:
        return pd.DataFrame(columns=columns)
    ordered = sorted(rows, key=key)
    return pd.DataFrame(ordered, columns=columns)


def _summarize(cells, dims, metrics, valid_col, columns):
    """Add scope rows: machine seed-mean first, then equal-weight machines."""
    cells = cells.reindex(columns=columns)
    if cells.empty:
        return cells
    machines = sorted(pd.unique(cells["machine"]), key=_machine_key)
    machine_set = set(machines)
    scope_machines = {
        "six": [m for m in machines if m != M7],
        "seven": machines,
        "m7": [M7] if M7 in machine_set else [],
    }
    parts = [cells]
    for scope in SCOPES:
        selected = scope_machines[scope]
        if not selected:
            continue
        sub = cells[cells["machine"].isin(selected)]
        grouped = sub.groupby(["machine", *dims], dropna=False, sort=False)
        machine_means = grouped[metrics].mean()
        summary = machine_means.groupby(dims, dropna=False, sort=False)[metrics].mean()
        counts = sub.groupby(dims, dropna=False, sort=False)
        extra = pd.DataFrame({
            "n_cells": counts.size(),
            "n_machines": counts["machine"].nunique(),
            "n_valid": counts[valid_col].count(),
        })
        out = summary.join(extra).reset_index()
        out.insert(0, "scope", scope)
        out["machine"] = None
        out["seed"] = None
        parts.append(out)
    result = pd.concat(parts, ignore_index=True, sort=False)
    return result.reindex(columns=columns)


def _write_csv(frame, path):
    frame.to_csv(path, index=False, na_rep="NaN")


class Diagnostics:
    """Collect one record per (machine, seed) and write diagnostic CSV tables."""

    def __init__(self):
        self._seen = set()
        self._signals = []
        self._signal_layers = []
        self._saturation = []
        self._pools = []
        self._jaccard = []

    def add(self, machine, seed, y, p, rank, signals, pools):
        if not isinstance(machine, str) or not machine:
            raise TypeError("machine 必须是非空字符串")
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise TypeError("seed 必须是整数")
        seed = int(seed)
        key = (machine, seed)
        if key in self._seen:
            raise ValueError("重复添加 machine=%s, seed=%d" % (machine, seed))

        labels = _labels(y)
        n = int(labels.size)
        prob = _float_vector(p, "p")
        if prob.size != n:
            raise ValueError("p 与 y 长度必须一致")
        if ((prob < 0.0) | (prob > 1.0)).any():
            raise ValueError("p 必须在 [0, 1] 内")
        ranks = _integer_vector(rank, "rank")
        if ranks.size != n:
            raise ValueError("rank 与 y 长度必须一致")
        if not np.array_equal(np.sort(ranks), np.arange(n, dtype=np.int64)):
            raise ValueError("rank 必须是 0..N-1 的零基整数排列")

        if not isinstance(signals, Mapping):
            raise TypeError("signals 必须是名字到一维分数的映射")
        score_map = {}
        for name, value in signals.items():
            if not isinstance(name, str) or not name:
                raise TypeError("signals 的名字必须是非空字符串")
            arr = _float_vector(value, "signals[%r]" % (name,))
            if arr.size != n:
                raise ValueError("signals[%r] 与 y 长度必须一致" % (name,))
            score_map[name] = arr

        if not isinstance(pools, Mapping):
            raise TypeError("pools 必须是名字到一维起点数组的映射")
        if "Q" not in pools or "L" not in pools:
            raise ValueError("pools 必须包含 Q 和 L")
        pool_map = {}
        for name, value in pools.items():
            if not isinstance(name, str) or not name:
                raise TypeError("pools 的名字必须是非空字符串")
            arr = _integer_vector(value, "pools[%r]" % (name,))
            if arr.size:
                if int(arr.min()) < 0 or int(arr.max()) >= n:
                    raise ValueError("pools[%r] 起点越界" % (name,))
                if np.unique(arr).size != arr.size:
                    raise ValueError("pools[%r] 含重复起点" % (name,))
            pool_map[name] = np.sort(arr)

        normal = labels == 0
        positive = labels == 1
        hit990 = prob >= SAT990
        hit999 = prob >= SAT999

        # --- Q 内信号质量：正常为正类 ---
        q_index = pool_map["Q"]
        yq = labels[q_index]
        q_pos = int(np.count_nonzero(yq == 1))
        q_neg = int(np.count_nonzero(yq == 0))
        q_normal = yq == 0
        signal_valid = bool(q_pos and q_neg)
        signal_rows = []
        for name in sorted(score_map):
            values = score_map[name][q_index]
            if signal_valid:
                auroc = float(roc_auc_score(q_normal, values))
                average_precision = float(average_precision_score(q_normal, values))
            else:
                auroc = np.nan
                average_precision = np.nan
            signal_rows.append({
                "scope": "cell", "machine": machine, "seed": seed,
                "signal": name, "n_cells": 1, "n_machines": 1,
                "n_valid": int(signal_valid), "n_pos": q_pos, "n_neg": q_neg,
                "auroc": auroc, "average_precision": average_precision,
            })

        # --- Q 整体与全窗 2% rank 层的饱和诊断 ---
        inverse_rank = np.empty(n, dtype=np.int64)
        inverse_rank[ranks] = np.arange(n, dtype=np.int64)
        window_stratum = ((ranks * N_STRATA) // n if n else
                          np.empty(0, dtype=np.int64))
        saturation_rows = []

        def add_saturation(index, region, stratum, rank_lo, rank_hi, percent_lo, percent_hi):
            size = int(index.size)
            pos_mask = positive[index]
            neg_mask = normal[index]
            n_pos = int(np.count_nonzero(pos_mask))
            n_neg = int(np.count_nonzero(neg_mask))
            pos_index = index[pos_mask]
            neg_index = index[neg_mask]
            sat990 = float(hit990[index].mean()) if size else np.nan
            sat999 = float(hit999[index].mean()) if size else np.nan
            sat990_pos = float(hit990[pos_index].mean()) if n_pos else np.nan
            sat999_pos = float(hit999[pos_index].mean()) if n_pos else np.nan
            sat990_neg = float(hit990[neg_index].mean()) if n_neg else np.nan
            sat999_neg = float(hit999[neg_index].mean()) if n_neg else np.nan
            saturation_rows.append({
                "scope": "cell", "machine": machine, "seed": seed,
                "region": region, "stratum": stratum, "rank_lo": rank_lo,
                "rank_hi": rank_hi, "percent_lo": percent_lo,
                "percent_hi": percent_hi, "n": size, "n_cells": 1,
                "n_machines": 1, "n_valid": int(np.isfinite(sat990)),
                "n_pos": n_pos, "n_neg": n_neg, "sat990": sat990,
                "sat999": sat999, "sat990_pos": sat990_pos,
                "sat999_pos": sat999_pos, "sat990_neg": sat990_neg,
                "sat999_neg": sat999_neg,
            })

        add_saturation(q_index, "Q", None, None, None, None, None)
        for s in range(N_STRATA):
            lo = (s * n + N_STRATA - 1) // N_STRATA
            hi = ((s + 1) * n + N_STRATA - 1) // N_STRATA
            add_saturation(inverse_rank[lo:hi], "rank_2pct", s, lo, hi,
                           2 * s, 2 * (s + 1))

        # --- Q 内第 30..49 层：逐信号 AUROC/AP，正常为正类 ---
        q_stratum = window_stratum[q_index]
        layer_rows = []
        for s in range(LAYERS[0], LAYERS[1] + 1):
            layer_index = q_index[q_stratum == s]
            yl = labels[layer_index]
            layer_pos = int(np.count_nonzero(yl == 1))
            layer_neg = int(np.count_nonzero(yl == 0))
            layer_normal = yl == 0
            layer_valid = bool(layer_pos and layer_neg)
            for name in sorted(score_map):
                values = score_map[name][layer_index]
                if layer_valid:
                    auroc = float(roc_auc_score(layer_normal, values))
                    average_precision = float(average_precision_score(
                        layer_normal, values))
                else:
                    auroc = np.nan
                    average_precision = np.nan
                layer_rows.append({
                    "machine": machine, "seed": seed, "stratum": s,
                    "signal": name, "n": int(layer_index.size),
                    "n_pos": layer_pos, "n_neg": layer_neg,
                    "n_valid": int(layer_valid), "auroc": auroc,
                    "average_precision": average_precision,
                })

        # --- 去 L 新增量、正常纯度与新增集合 ---
        l_index = pool_map["L"]
        in_l = np.zeros(n, dtype=bool)
        in_l[l_index] = True
        increments = {}
        pool_rows = []
        for name in sorted(pool_map):
            members = pool_map[name]
            size = int(members.size)
            purity = float(normal[members].mean()) if size else np.nan
            added_members = members[~in_l[members]]
            added = int(added_members.size)
            added_purity = (float(normal[added_members].mean())
                            if added else np.nan)
            increments[name] = added_members
            pool_rows.append({
                "scope": "cell", "machine": machine, "seed": seed,
                "pool": name, "n_cells": 1, "n_machines": 1, "n_valid": 1,
                "size": size, "added": added, "purity": purity,
                "added_purity": added_purity,
            })

        # --- 池间新增 Jaccard：L 不参与 ---
        pair_names = [name for name in sorted(pool_map, key=_pool_key)
                      if name != "L"]
        jaccard_rows = []
        for i, name_a in enumerate(pair_names):
            inc_a = increments[name_a]
            for name_b in pair_names[i + 1:]:
                inc_b = increments[name_b]
                intersection = int(np.intersect1d(
                    inc_a, inc_b, assume_unique=True).size)
                union = int(inc_a.size + inc_b.size - intersection)
                jaccard = (float(intersection) / float(union)) if union else np.nan
                jaccard_rows.append({
                    "scope": "cell", "machine": machine, "seed": seed,
                    "pool_a": name_a, "pool_b": name_b, "n_cells": 1,
                    "n_machines": 1,
                    "n_valid": int(np.isfinite(jaccard)),
                    "intersection": intersection, "union": union,
                    "jaccard": jaccard,
                })

        # 全部计算成功后再登记，异常时状态不变。
        self._signals.extend(signal_rows)
        self._signal_layers.extend(layer_rows)
        self._saturation.extend(saturation_rows)
        self._pools.extend(pool_rows)
        self._jaccard.extend(jaccard_rows)
        self._seen.add(key)

    def save(self, out):
        path = Path(out)
        is_file = not path.is_dir() and path.suffix.lower() == ".csv"

        signal_cells = pd.DataFrame(self._signals, columns=_SIGNAL_COLS)
        layer_cells = pd.DataFrame(self._signal_layers, columns=_LAYER_COLS)
        saturation_cells = pd.DataFrame(self._saturation, columns=_SAT_COLS)
        pool_cells = pd.DataFrame(self._pools, columns=_POOL_COLS)
        jaccard_cells = pd.DataFrame(self._jaccard, columns=_JACCARD_COLS)

        signals = _summarize(
            signal_cells, ["signal"],
            ["n_pos", "n_neg", "auroc", "average_precision"], "auroc",
            _SIGNAL_COLS,
        )
        saturation = _summarize(
            saturation_cells,
            ["region", "stratum", "rank_lo", "rank_hi", "percent_lo", "percent_hi"],
            ["n", "n_pos", "n_neg", "sat990", "sat999", "sat990_pos",
             "sat999_pos", "sat990_neg", "sat999_neg"], "sat990",
            _SAT_COLS,
        )
        pool_table = _summarize(
            pool_cells, ["pool"],
            ["size", "added", "purity", "added_purity"], "size",
            _POOL_COLS,
        )
        jaccard_table = _summarize(
            jaccard_cells, ["pool_a", "pool_b"],
            ["intersection", "union", "jaccard"], "jaccard",
            _JACCARD_COLS,
        )

        tables = {
            "signals": _sorted_frame(signals.to_dict("records"), _signal_key, _SIGNAL_COLS),
            "signals_layers": _sorted_frame(layer_cells.to_dict("records"),
                                            _layer_sort_key, _LAYER_COLS),
            "saturation": _sorted_frame(saturation.to_dict("records"), _saturation_key, _SAT_COLS),
            "pools": _sorted_frame(pool_table.to_dict("records"), _pool_sort_key, _POOL_COLS),
            "pool_jaccard": _sorted_frame(jaccard_table.to_dict("records"),
                                           _jaccard_sort_key, _JACCARD_COLS),
        }

        if is_file:
            path.parent.mkdir(parents=True, exist_ok=True)
            parts = []
            for label, frame in tables.items():
                part = frame.copy()
                part.insert(0, "table", label)
                parts.append(part)
            combined = pd.concat(parts, ignore_index=True, sort=False)
            _write_csv(combined, path)
        else:
            path.mkdir(parents=True, exist_ok=True)
            for label, frame in tables.items():
                _write_csv(frame, path / (label + ".csv"))

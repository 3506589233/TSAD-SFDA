#!/usr/bin/env python3
"""Synthetic-only regression tests for TS21 evaluator.

No real target labels, real sealed results, or real evaluation files are read.
All fixtures live in temporary directories.
"""
from __future__ import annotations

import csv
import json
import shutil
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import eval21 as E

N = 160
N_WIN = N - 100
CHANNELS = {"SMD": 38, "Boiler": 20, "MSL": 55}
MSL_TARGETS_26 = [
    "A-1", "A-2", "A-3", "A-4", "A-5", "A-6", "A-7", "A-8", "A-9", "B-1",
    "C-1", "C-2", "D-1", "D-11", "D-12", "D-13", "D-14", "D-15", "D-16", "D-2",
    "D-3", "D-4", "D-5", "D-6", "D-7", "D-8",
]
MSL_ENTITIES = ["F-5"] + MSL_TARGETS_26
NEW_MSL_SOURCE = "C-1"


def _crc(*parts):
    return zlib.crc32(("|".join(map(str, parts))).encode("utf-8"))


def make_plan(include_new_msl=True, add_r=False):
    tasks = []
    branch_base = list(E.MAIN_OLD) + list(E.BRANCH_GROUPS)
    for src, tgt in E.SMD_MAIN7:
        tasks.append({"dataset": "SMD", "source": src, "target": tgt,
                      "groups": list(branch_base)})
    for src, tgt in E.SMD_SUPP_M1 + E.SMD_SUPP_M2:
        tasks.append({"dataset": "SMD", "source": src, "target": tgt,
                      "groups": list(branch_base)})
    for src, tgt in E.SMD_M2_8:
        if (src, tgt) in set(E.SMD_SUPP_M2):
            continue
        tasks.append({"dataset": "SMD", "source": src, "target": tgt,
                      "groups": list(E.MAIN_OLD)})
    for src, tgt in E.BOILER_TASKS:
        tasks.append({"dataset": "Boiler", "source": src, "target": tgt,
                      "groups": list(branch_base)})
    for tgt in MSL_ENTITIES:
        if tgt == "F-5":
            continue
        tasks.append({"dataset": "MSL", "source": "F-5", "target": tgt,
                      "groups": list(E.MAIN_OLD)})
    if include_new_msl:
        for tgt in MSL_ENTITIES:
            if tgt == NEW_MSL_SOURCE:
                continue
            tasks.append({"dataset": "MSL", "source": NEW_MSL_SOURCE, "target": tgt,
                          "groups": list(E.MAIN_NEW_MSL)})
    return {"version": "synthetic-ts21", "seeds": list(E.SEEDS), "tasks": tasks}


def make_labels(target, idx):
    y = np.zeros(N, dtype=np.int64)
    start = 144 + (idx % 6)
    y[start:start + 3] = 1
    return y


def _write_labels(label_root, tasks):
    label_root = Path(label_root)
    ys = {}
    for ds in E.DATASETS:
        targets = sorted({t["target"] for t in tasks if t["dataset"] == ds})
        ys[ds] = {t: make_labels(t, i) for i, t in enumerate(targets)}
    smd_dir = label_root / "SMD_label"
    smd_dir.mkdir(parents=True, exist_ok=True)
    for t, y in ys["SMD"].items():
        (smd_dir / f"{t}.txt").write_text("\n".join(str(int(v)) for v in y) + "\n", encoding="utf-8")
    boiler_dir = label_root / "Boiler"
    boiler_dir.mkdir(parents=True, exist_ok=True)
    header = ["boiler_no", "TIME"] + [f"c{i}" for i in range(20)] + ["Abnormal Blow Down"]
    for t, y in ys["Boiler"].items():
        rows = [",".join(header)]
        for v in y:
            rows.append(",".join([t, "10h00m"] + ["0"] * 20 + [str(int(v))]))
        (boiler_dir / f"{t}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    msl_dir = label_root / "MSL_SMAP"
    msl_dir.mkdir(parents=True, exist_ok=True)
    fields = ["chan_id", "spacecraft", "anomaly_sequences", "class", "num_values"]
    with open(msl_dir / "labeled_anomalies.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for t, y in sorted(ys["MSL"].items()):
            seq = [[int(a), int(b - 1)] for a, b in E.label_events(y)]
            w.writerow({"chan_id": t, "spacecraft": "MSL",
                        "anomaly_sequences": json.dumps(seq),
                        "class": "1", "num_values": str(N_WIN)})
    return ys


def _score_for_group(rng, p, yw, group):
    if group == "Frozen":
        return p.copy()
    extra = {
        "F0": 0.004, "00": 0.010, "A0": 0.024, "S0": 0.018,
        "00r": 0.038, "A0r": 0.052, "S0r": 0.044,
        "AR": 0.060, "SR": 0.050, "0R": 0.040, "Ah": 0.030, "Sh": 0.032,
        "AC": 0.036, "SC": 0.034, "0C": 0.028,
    }[group]
    x = p + extra + 0.025 * (yw - 0.5) + rng.normal(0, 0.018, len(p))
    return np.clip(x, 0.0005, 0.9995).astype(np.float64)


def write_seal(root):
    root = Path(root)
    files = {}
    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(root).as_posix()
        if rel == "seal.json":
            continue
        if rel == "plan.json" or rel.startswith("sealed/"):
            files[rel] = E.sha256_file(fp)
    (root / "seal.json").write_text(json.dumps({"files": files}, indent=1), encoding="utf-8")
    return files


def unit_extra_r(src, tgt, seed, add_r):
    if not add_r:
        return False
    if (src, tgt) in set(E.SMD_MAIN7) and seed in (42, 2026):
        return True
    if (src, tgt) == ("machine-1-1", "machine-2-2") and seed == 42:
        return True
    return False


def build_fixture(tmp, include_new_msl=True, add_r=True):
    root = tmp / "TS21"
    label_root = tmp / "labels"
    root.mkdir(parents=True, exist_ok=True)
    plan = make_plan(include_new_msl=include_new_msl, add_r=add_r)
    ys = _write_labels(label_root, plan["tasks"])
    for task in plan["tasks"]:
        ds, src, tgt = task["dataset"], task["source"], task["target"]
        yw = E.window_labels_from_points(ys[ds][tgt])
        assert len(yw) == N_WIN
        for seed in plan["seeds"]:
            unit = root / "sealed" / ds / src / tgt / f"seed{seed}"
            unit.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(_crc(ds, src, tgt, seed, "index"))
            p = np.clip(0.15 + 0.55 * yw + rng.normal(0, 0.07, len(yw)), 0.001, 0.999)
            p = p.astype(np.float64)
            H = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
            Nidx = np.array([2, 3, 58, 59, 10, 11], dtype=np.int64)
            np.savez_compressed(unit / "index.npz", p=p, H=H, N=Nidx)
            scores = {}
            extra_r = unit_extra_r(src, tgt, seed, add_r) if ds == "SMD" else False
            score_groups = list(task["groups"]) + (list(E.R_GROUPS) if extra_r else [])
            for g in score_groups:
                grng = np.random.default_rng(_crc(ds, src, tgt, seed, g))
                scores[g] = _score_for_group(grng, p, yw, g)
            np.savez_compressed(unit / "scores.npz", **scores)
    plan_path = root / "plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    write_seal(root)
    return root, label_root, plan, ys

def reference_metrics(y, x):
    y = np.asarray(y, dtype=np.int64)
    x = np.asarray(x, dtype=float)
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        return [float("nan")] * 5
    ix = np.argsort(-x, kind="stable")
    v = x[ix]
    j = np.flatnonzero(np.r_[v[:-1] != v[1:], True])
    tp = np.cumsum(y[ix])[j]
    fp = (j + 1) - tp
    p = tp / positives
    r = tp / (j + 1)
    f = 2 * p * r / np.maximum(p + r, 1e-30)
    k = len(j) - 1 - f[::-1].argmax()
    h = float(v[j[k]])
    pos = x > h
    macro = sum(
        np.count_nonzero((pos == c) & (y == c)) / ((pos == c).sum() + (y == c).sum())
        for c in (0, 1)
    )
    ap = np.dot(np.diff(np.r_[0, tp]) / positives, tp / (j + 1))
    auc = np.dot(np.diff(np.r_[0, fp]) / negatives, (np.r_[0, tp[:-1]] + tp) / 2 / positives)
    return [float(f[k]), float(macro), float(ap), float(auc), h]


def test_metrics_semantics():
    rng = np.random.default_rng(7)
    for _ in range(40):
        n = int(rng.integers(20, 80))
        y = rng.integers(0, 2, size=n)
        if y.sum() == 0:
            y[0] = 1
        if y.sum() == n:
            y[0] = 0
        x = np.round(rng.uniform(0, 1, size=n), 1)
        m = E.compute_metrics(y, x)
        ref = reference_metrics(y, x)
        got = [m["best_f1"], m["macro_f1"], m["ap"], m["auroc"], m["threshold"]]
        assert max(abs(a - b) for a, b in zip(got, ref)) < 1e-10, (got, ref)
    y = np.array([1, 0, 0])
    x = np.array([0.3, 0.2, 0.1])
    m = E.compute_metrics(y, x)
    assert abs(m["threshold"] - 0.3) < 1e-15
    assert abs(m["best_f1"] - 1.0) < 1e-12
    assert abs(m["macro_f1"] - 0.4) < 1e-12
    # Ascending-threshold first maximum: thresholds 0.3 and 0.9 tie at F1=2/3.
    yt = np.array([1, 0, 0, 1, 0])
    xt = np.array([0.9, 0.7, 0.5, 0.3, 0.1])
    mt = E.compute_metrics(yt, xt)
    assert abs(mt["best_f1"] - 2.0 / 3.0) < 1e-12
    assert abs(mt["threshold"] - 0.3) < 1e-15
    assert abs(mt["macro_f1"] - 0.4) < 1e-12
    # Constant scores: strict-greater macro predicts none.
    mc = E.compute_metrics(np.array([0, 1, 0]), np.array([0.5, 0.5, 0.5]))
    assert abs(mc["best_f1"] - 0.5) < 1e-12
    assert abs(mc["macro_f1"] - 0.4) < 1e-12
    assert abs(mc["ap"] - 1.0 / 3.0) < 1e-12
    assert abs(mc["auroc"] - 0.5) < 1e-12
    for yy in (np.zeros(10, dtype=np.int64), np.ones(10, dtype=np.int64)):
        mm = E.compute_metrics(yy, np.linspace(0.1, 0.9, 10))
        assert mm["missing"] == "single-class target"
        assert all(np.isnan(mm[k]) for k in ("best_f1", "macro_f1", "ap", "auroc", "threshold"))
    nm = E.nan_metrics("missing label")
    assert nm["missing"] == "missing label" and all(np.isnan(nm[k]) for k in E.METRICS)
    print("PASS metrics semantics, ties, strict macro, NA")


def test_label_helpers():
    y = np.zeros(110, dtype=np.int64)
    y[105] = 1
    yw = E.window_labels_from_points(y)
    assert len(yw) == 10
    assert int(yw.sum()) == 4 and np.flatnonzero(yw).tolist() == [6, 7, 8, 9]
    assert E._parse_msl_intervals("[[5350, 6575]]") == [(5350, 6575)]
    assert E._parse_msl_intervals("[[1, 2], [5, 6]]") == [(1, 2), (5, 6)]
    assert E._parse_msl_intervals("[]") == []
    assert E.label_events(np.array([0, 1, 1, 0, 1])) == [(1, 3), (4, 5)]
    print("PASS label/window helpers")


def test_plan_validation():
    p = make_plan(include_new_msl=True)
    spec = E.validate_plan(p)
    assert {k: len(v) for k, v in spec["tasks_by_dataset"].items()} == {
        "SMD": 18, "Boiler": 6, "MSL": 52}
    assert len(spec["tasks"]) == 76
    assert all(not (set(t["groups"]) & set(E.R_GROUPS)) for t in spec["tasks"])
    branch_task = spec["tasks_by_dataset"]["SMD"][0]
    assert set(E.BRANCH_GROUPS) <= set(branch_task["groups"])
    nonbranch = next(t for t in spec["tasks_by_dataset"]["SMD"]
                     if t["source"] == "machine-2-1" and t["target"] == "machine-2-3")
    assert nonbranch["groups"] == list(E.MAIN_OLD)
    new_msl = [t for t in spec["tasks_by_dataset"]["MSL"] if t["source"] == NEW_MSL_SOURCE]
    assert len(new_msl) == 26
    assert all(t["groups"] == list(E.MAIN_NEW_MSL) for t in new_msl)
    assert any(t["target"] == "F-5" for t in new_msl)
    old_spec = E.validate_plan(make_plan(include_new_msl=False))
    assert len(old_spec["tasks_by_dataset"]["MSL"]) == 26
    bad = make_plan()
    bad["seeds"] = [42, 1234]
    try:
        E.validate_plan(bad)
    except E.PlanError:
        pass
    else:
        raise AssertionError("wrong seeds must fail")
    bad = make_plan()
    bad["tasks"][0]["groups"] = list(bad["tasks"][0]["groups"]) + ["00r"]
    try:
        E.validate_plan(bad)
    except E.PlanError as e:
        assert "计划外组" in str(e)
    else:
        raise AssertionError("plan groups must not contain 00r/A0r/S0r")
    bad = make_plan()
    bad["tasks"][0]["groups"] = [g for g in bad["tasks"][0]["groups"] if g != "Sh"]
    try:
        E.validate_plan(bad)
    except E.PlanError as e:
        assert "缺少" in str(e)
    else:
        raise AssertionError("missing branch group must fail")
    bad = make_plan()
    for t in bad["tasks"]:
        if t["dataset"] == "SMD" and t["source"] == "machine-2-1" and t["target"] == "machine-2-3":
            t["groups"] = list(t["groups"]) + ["AR"]
    try:
        E.validate_plan(bad)
    except E.PlanError as e:
        assert "计划外组" in str(e)
    else:
        raise AssertionError("branch group on non-branch task must fail")
    actual = Path(__file__).resolve().parents[1] / "plan.json"
    if actual.is_file():
        obj = json.loads(actual.read_text(encoding="utf-8-sig"))
        aspec = E.validate_plan(obj)
        assert {k: len(v) for k, v in aspec["tasks_by_dataset"].items()} == {
            "SMD": 18, "Boiler": 6, "MSL": 52}
        assert all(not (set(t["groups"]) & set(E.R_GROUPS)) for t in aspec["tasks"])
        print("PASS plan validation including existing parent plan (no labels read)")
    else:
        print("PASS plan validation (parent plan absent)")


def test_direct_diagnostics():
    n = 10
    y = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0, 0], dtype=np.int64)
    x = np.array([0.1, 0.2, 0.3, 0.95, 0.95, 0.5, 0.4, 0.35, 0.75, 0.85])
    p = np.array([0.1, 0.2, 0.3, 1.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.4])
    H = np.array([3, 5, 6], dtype=np.int64)
    Nidx = np.array([3, 5], dtype=np.int64)
    idx = {"n": n, "p": p, "sets": {"H": H, "N": Nidx}}
    idg = E.index_diagnostics(idx, y, True)
    thr = float(np.quantile(p, 0.95))
    assert abs(thr - 0.955) < 1e-12
    assert abs(idg["frozen_q95_threshold"] - thr) < 1e-12
    assert idg["H_unique_count"] == 3 and idg["N_unique_count"] == 2
    assert abs(idg["H_purity"] - 1.0 / 3.0) < 1e-12
    assert abs(idg["N_purity"] - 0.5) < 1e-12
    assert idg["H_anomaly_count"] == 1 and idg["N_anomaly_count"] == 1
    assert abs(idg["H_recall"] - 0.5) < 1e-12 and abs(idg["N_recall"] - 0.5) < 1e-12
    assert idg["H_N_overlap_count"] == 2
    assert abs(idg["H_N_jaccard"] - 2.0 / 3.0) < 1e-12
    assert abs(idg["H_N_overlap_frac_N"] - 1.0) < 1e-12
    n_mask = E.mask_union(Nidx, n)
    best_thr = E.compute_metrics(y, x)["threshold"]
    sd = E.score_diagnostics(x, p, y, thr, n_mask, best_thr, True)
    normal = y == 0
    anomaly = y == 1
    outside = normal & ~n_mask
    assert sd["normal_all_count"] == 8 and sd["normal_outN_count"] == 7
    assert abs(sd["normal_all_mean"] - x[normal].mean()) < 1e-12
    assert abs(sd["normal_all_q95"] - np.quantile(x[normal], 0.95)) < 1e-12
    assert abs(sd["normal_all_q99"] - np.quantile(x[normal], 0.99)) < 1e-12
    assert abs(sd["normal_outN_mean"] - x[outside].mean()) < 1e-12
    assert abs(sd["normal_outN_q95"] - np.quantile(x[outside], 0.95)) < 1e-12
    rx = (rankdata(x, method="average") - 0.5) / n
    assert abs(sd["anomaly_mean_percentile"] - rx[anomaly].mean()) < 1e-12
    # p top-1 and x top-1 are both index 3 (anomaly): retention is 1.
    assert abs(sd["frozen_top10_anomaly_retention"] - 1.0) < 1e-12
    assert abs(sd["frozen_top10_anomaly_precision"] - 1.0) < 1e-12
    # Strict > at q95=0.955 excludes the anomaly tied at 0.955.
    assert sd["frozen_q95_tp_count"] == 0 and sd["frozen_q95_fp_count"] == 0
    assert sd["frozen_q95_fpr"] == 0.0 and sd["frozen_q95_recall"] == 0.0
    # N anomaly at the tied threshold is a solidified miss.
    assert sd["N_anomaly_missed_frozen_q95_count"] == 1
    assert sd["N_anomaly_missed_frozen_q95_rate"] == 1.0
    # Fixed recall criterion >= 0.8: first block reaching both positives.
    assert abs(sd["recall80_min_fpr"] - 0.0) < 1e-12
    assert abs(sd["recall80_recall"] - 1.0) < 1e-12
    assert abs(sd["recall80_cutoff"] - 0.95) < 1e-12
    mfpr, rr, cut = E.recall80_min_fpr(
        np.array([0.9, 0.8, 0.8, 0.7, 0.6]), np.array([1, 1, 0, 0, 0]))
    assert abs(mfpr - 1.0 / 3.0) < 1e-12 and abs(rr - 1.0) < 1e-12 and abs(cut - 0.8) < 1e-12
    sd_missing = E.score_diagnostics(x, p, None, thr, n_mask, best_thr, False)
    assert all(np.isnan(sd_missing[k]) for k in E.SCORE_DIAG_FIELDS)
    idg_missing = E.index_diagnostics(idx, None, False)
    assert idg_missing["H_unique_count"] == 3
    assert np.isnan(idg_missing["H_purity"]) and np.isnan(idg_missing["N_recall"])
    print("PASS diagnostics q95 strict >, recall>=80%, ties, N/H purity overlap")

def test_paired_stats_unit():
    sc = {"scope": "demo", "scope_label": "demo", "is_primary": True,
          "tasks": [("s", "1"), ("s", "2")], "n_tasks": 2}
    defn = {"comparison_id": "c", "family": "f", "contrast_type": "simple",
            "baseline_type": "b", "treatment": "t", "reference": "r",
            "formula": "+1*t -1*r", "uses_branch_controls": False}
    delta = np.array([[0.1, -0.2, 0.0], [np.nan, 0.3, -0.1]], dtype=float)
    seeds = [42, 1234, 2026]
    route_idx = {("s", "1"): 0, ("s", "2"): 1}
    row, pairs, loos = E.paired_stats_scope(delta, sc, defn, "ap", "SMD", seeds, route_idx)
    task1 = np.mean([0.1, -0.2, 0.0])
    task2 = np.mean([0.3, -0.1])
    assert row["n_pairs"] == 5 and row["n_expected_pairs"] == 6
    assert row["n_tasks_valid"] == 2
    assert abs(row["mean_delta"] - np.mean([task1, task2])) < 1e-12
    assert row["wins_tasks"] == 1 and row["losses_tasks"] == 1 and row["ties_tasks"] == 0
    assert row["wins_pairs"] == 2 and row["losses_pairs"] == 2 and row["ties_pairs"] == 1
    assert abs(row["seed_42_mean"] - 0.1) < 1e-12
    assert abs(row["seed_1234_mean"] - 0.05) < 1e-12
    assert abs(row["seed_2026_mean"] - (-0.05)) < 1e-12
    assert bool(row["seed_flip"]) is True
    assert row["seed_positive_count"] == 2 and row["seed_negative_count"] == 1
    assert abs(row["worst_task_delta"] - task1) < 1e-12
    assert abs(row["worst_pair_delta"] - (-0.2)) < 1e-12
    assert row["worst_pair_source"] == "s" and row["worst_pair_target"] == "1"
    assert row["worst_pair_seed"] == 1234
    assert abs(row["loo_min_mean"] - task1) < 1e-12
    assert abs(row["loo_max_mean"] - task2) < 1e-12
    assert len(pairs) == 5 and len(loos) == 2
    ex1 = next(x for x in loos if x["excluded_target"] == "1")
    assert abs(ex1["mean_delta_without"] - task2) < 1e-12
    assert ex1["n_remaining_tasks"] == 1
    print("PASS paired stats seed-first aggregation, ties, flip, worst, leaveout")


def _expect_seal_error(fn, needle):
    try:
        fn()
    except E.SealError as e:
        assert needle in str(e), (needle, str(e))
        return str(e)
    raise AssertionError(f"expected SealError containing {needle!r}")


def _row(frame, ds, src, tgt, seed, group, col=None):
    q = frame[(frame.dataset == ds) & (frame.source == src) &
              (frame.target == tgt) & (frame.seed == int(seed)) &
              (frame.group == group)]
    assert len(q) == 1, (ds, src, tgt, seed, group, len(q))
    return q.iloc[0] if col is None else float(q.iloc[0][col])


def _unit_delta(frame, ds, src, tgt, seed, terms, branch_controls, col):
    total = 0.0
    for coef, method in terms:
        g = method
        if branch_controls and method in E.CONTROL_MAP:
            r = E.CONTROL_MAP[method]
            q = frame[(frame.dataset == ds) & (frame.source == src) &
                      (frame.target == tgt) & (frame.seed == int(seed)) &
                      (frame.group == r)]
            if len(q):
                g = r
        val = _row(frame, ds, src, tgt, seed, g, col)
        if not np.isfinite(val):
            return float("nan")
        total += float(coef) * val
    return total


def _expected_paired(frame, spec, ds, scope_name, terms, branch_controls, col):
    sc = next(x for x in E.build_scopes(spec, ds) if x["scope"] == scope_name)
    task_means = []
    all_deltas = []
    for src, tgt in sc["tasks"]:
        vals = []
        for seed in spec["seeds"]:
            d = _unit_delta(frame, ds, src, tgt, seed, terms, branch_controls, col)
            if np.isfinite(d):
                vals.append(d)
                all_deltas.append(d)
        if vals:
            task_means.append(float(np.mean(vals)))
    return {
        "mean": float(np.mean(task_means)) if task_means else float("nan"),
        "n_pairs": len(all_deltas),
        "task_means": task_means,
        "deltas": all_deltas,
    }


def test_fixture(tmp):
    root, label_root, plan, ys = build_fixture(tmp)
    spec = E.validate_plan(plan)
    original_loader = E.load_dataset_labels
    calls = []
    def failing_loader(*args, **kwargs):
        calls.append(("loaded", args[1] if len(args) > 1 else None))
        raise AssertionError("label loader must not be called before hash verification")

    E.load_dataset_labels = failing_loader
    try:
        res = E.run(root, check_seal_only=True, quiet=True)
        assert res["check_seal_only"] is True and calls == []
        assert not (root / "analysis").exists()
        unit = root / "sealed" / "SMD" / "machine-1-1" / "machine-1-2" / "seed42"
        score_bak = (unit / "scores.npz").read_bytes()
        index_bak = (unit / "index.npz").read_bytes()
        plan_bak = (root / "plan.json").read_bytes()
        seal_bak = (root / "seal.json").read_bytes()
        (unit / "scores.npz").write_bytes(score_bak + b"x")
        _expect_seal_error(lambda: E.run(root, label_root=label_root, quiet=True), "封存哈希不符")
        assert calls == [] and not (root / "analysis").exists()
        (unit / "scores.npz").write_bytes(score_bak)
        (unit / "index.npz").write_bytes(index_bak + b"x")
        _expect_seal_error(lambda: E.run(root, label_root=label_root, quiet=True), "封存哈希不符")
        (unit / "index.npz").write_bytes(index_bak)
        (root / "plan.json").write_bytes(plan_bak + b" ")
        _expect_seal_error(lambda: E.run(root, label_root=label_root, quiet=True), "封存哈希不符")
        (root / "plan.json").write_bytes(plan_bak)
        seal_obj = json.loads(seal_bak.decode("utf-8"))
        rel_unit_score = "sealed/SMD/machine-1-1/machine-1-2/seed42/scores.npz"
        seal_obj["files"].pop(rel_unit_score)
        (root / "seal.json").write_text(json.dumps(seal_obj, indent=1), encoding="utf-8")
        _expect_seal_error(lambda: E.run(root, label_root=label_root, quiet=True), "缺少计划内封存文件")
        (root / "seal.json").write_bytes(seal_bak)
        with np.load(unit / "scores.npz") as z:
            dropped = {k: z[k] for k in z.files if k != "Sh"}
        np.savez_compressed(unit / "scores.npz", **dropped)
        seal_obj = json.loads(seal_bak.decode("utf-8"))
        seal_obj["files"][rel_unit_score] = E.sha256_file(unit / "scores.npz")
        (root / "seal.json").write_text(json.dumps(seal_obj, indent=1), encoding="utf-8")
        _expect_seal_error(lambda: E.run(root, label_root=label_root, quiet=True), "组集合不符")
        (unit / "scores.npz").write_bytes(score_bak)
        (root / "seal.json").write_bytes(seal_bak)
        assert calls == [] and not (root / "analysis").exists()
        print("PASS seal hashes, completeness, structural checks before labels")
    finally:
        E.load_dataset_labels = original_loader
    # Successful full run: labels are opened only after unlock marker.
    per_calls = []
    def wrapped_loader(*args, **kwargs):
        assert (root / "analysis" / "unlock.json").is_file(), "unlock manifest must precede label load"
        ds = args[1] if len(args) > 1 else kwargs.get("dataset")
        per_calls.append(ds)
        return original_loader(*args, **kwargs)
    E.load_dataset_labels = wrapped_loader
    try:
        ctx = E.run(root, label_root=label_root, quiet=True)
    finally:
        E.load_dataset_labels = original_loader
    assert per_calls == ["SMD", "Boiler", "MSL"]
    assert len(ctx["runs"]) == 1440
    assert len(ctx["machines"]) == 480
    assert len(ctx["summary"]) == 150
    assert len(ctx["diagnostics"]) == 1440
    assert len(ctx["diagnostics_summary"]) == 150
    assert len(ctx["runs_full"]) == 1485
    assert len(ctx["diagnostics_full"]) == 1485
    assert len(ctx["index_diagnostics"]) == 228
    counts_by_ds = ctx["runs"].groupby("dataset").size().to_dict()
    assert counts_by_ds == {"SMD": 582, "Boiler": 234, "MSL": 624}
    assert int(ctx["runs"]["group"].isin(E.R_GROUPS).sum()) == 0
    assert int(ctx["machines"]["group"].isin(E.R_GROUPS).sum()) == 0
    assert int(ctx["diagnostics"]["group"].isin(E.R_GROUPS).sum()) == 0
    assert int(ctx["runs_full"]["group"].isin(E.R_GROUPS).sum()) == 45
    assert int(ctx["diagnostics_full"]["group"].isin(E.R_GROUPS).sum()) == 45
    assert not ctx["summary"]["group"].isin(E.R_GROUPS).any()
    assert not ctx["diagnostics_summary"]["group"].isin(E.R_GROUPS).any()
    # Required output files; explicitly no research report.
    out = root / "analysis"
    for name in ["runs.csv", "machines.csv", "summary.csv", "paired.csv",
                 "pairs.csv", "leaveout.csv", "diagnostics.csv",
                 "diagnostics_summary.csv", "diagnostics_paired.csv",
                 "diagnostics_pairs.csv", "diagnostics_leaveout.csv",
                 "index_diagnostics.csv", "counts.csv", "scopes.csv",
                 "unlock.json", "validation.json"]:
        assert (out / name).is_file(), name
    assert not list(out.glob("*.md"))
    valid = json.loads((out / "validation.json").read_text(encoding="utf-8"))
    assert valid["labels_loaded_after_hash_verification"] is True
    assert valid["verified_files"] == len(json.loads((root / "seal.json").read_text(encoding="utf-8"))["files"])
    # Scopes.
    sc = {r.scope: r for r in ctx["scopes"].itertuples()}
    assert sc["smd_main7"].n_tasks == 7 and sc["smd_main6"].n_tasks == 6
    assert sc["smd_1_7"].n_tasks == 1 and sc["smd_cross_m1"].n_tasks == 3
    assert sc["smd_cross_m2"].n_tasks == 3 and sc["smd_m2_8"].n_tasks == 8
    assert sc["boiler_all6"].n_tasks == 6
    for src in ("1", "2", "3"):
        assert sc[f"boiler_source_{src}"].n_tasks == 2
    for src in ("F-5", NEW_MSL_SOURCE):
        assert sc[f"msl_{src}_all26"].n_tasks == 26
        assert sc[f"msl_{src}_common25"].n_tasks == 25
    # Exact averaging order: seeds first, then tasks equal within scope.
    runs = ctx["runs"]
    runs_full = ctx["runs_full"]
    machines = ctx["machines"]
    summary = ctx["summary"]
    mrow = machines[(machines.dataset == "SMD") & (machines.source == "machine-1-1") &
                    (machines.target == "machine-1-2") & (machines.group == "A0")].iloc[0]
    rrows = runs[(runs.dataset == "SMD") & (runs.source == "machine-1-1") &
                 (runs.target == "machine-1-2") & (runs.group == "A0")]
    assert int(mrow["n_valid_seeds"]) == 3
    for metric in E.METRICS:
        assert abs(float(mrow[metric]) - float(rrows[metric].mean())) < 1e-12
    srow = summary[(summary.dataset == "SMD") & (summary.scope == "smd_main7") &
                   (summary.group == "A0")].iloc[0]
    mvals = []
    for src, tgt in E.SMD_MAIN7:
        q = machines[(machines.dataset == "SMD") & (machines.source == src) &
                     (machines.target == tgt) & (machines.group == "A0")]
        mvals.append(float(q.iloc[0]["ap"]))
    assert abs(float(srow["ap"]) - float(np.mean(mvals))) < 1e-12
    rseed_vals = runs_full[(runs_full.dataset == "SMD") & (runs_full.source == "machine-1-1") &
                           (runs_full.target == "machine-1-2") & (runs_full.group == "00r")]
    assert len(rseed_vals) == 2
    assert len(runs[(runs.dataset == "SMD") & (runs.source == "machine-1-1") &
                    (runs.target == "machine-1-2") & (runs.group == "00r")]) == 0
    print("PASS full synthetic run counts, scopes, output files, averaging order")
    # Paired contrasts, per-unit optional control substitution, interactions.
    paired = ctx["paired"]
    cases = [
        ("main::00-Frozen", "smd_main7", [(1, "00"), (-1, "Frozen")], False, "ap"),
        ("branch::0R-00", "smd_main7", [(1, "0R"), (-1, "00")], True, "ap"),
        ("branch::AR-A0", "smd_main7", [(1, "AR"), (-1, "A0")], True, "ap"),
        ("branch::SR-S0", "smd_main7", [(1, "SR"), (-1, "S0")], True, "ap"),
        ("interaction::(AR-A0)-(0R-00)", "smd_main7",
         [(1, "AR"), (-1, "A0"), (-1, "0R"), (1, "00")], True, "ap"),
        ("branch::0R-00", "smd_cross_m1", [(1, "0R"), (-1, "00")], True, "ap"),
        ("branch::AR-Ah", "smd_main7", [(1, "AR"), (-1, "Ah")], False, "best_f1"),
    ]
    for cid, scope_name, terms, controls, metric in cases:
        prow = paired[(paired.dataset == "SMD") & (paired.scope == scope_name) &
                      (paired.comparison_id == cid) & (paired.metric == metric)]
        assert len(prow) == 1, (cid, scope_name, len(prow))
        prow = prow.iloc[0]
        exp = _expected_paired(runs_full, spec, "SMD", scope_name, terms, controls, metric)
        assert int(prow["n_pairs"]) == exp["n_pairs"], (cid, prow["n_pairs"], exp["n_pairs"])
        assert abs(float(prow["mean_delta"]) - exp["mean"]) < 1e-12, (cid, prow["mean_delta"], exp["mean"])
        assert bool(prow["uses_branch_controls"]) == bool(controls)
        assert int(prow["wins_tasks"]) + int(prow["ties_tasks"]) + int(prow["losses_tasks"]) == int(prow["n_tasks_valid"])
        task_means = exp["task_means"]
        assert abs(float(prow["worst_task_delta"]) - min(task_means)) < 1e-12
        all_d = exp["deltas"]
        assert abs(float(prow["worst_pair_delta"]) - min(all_d)) < 1e-12
        for seed in spec["seeds"]:
            svals = []
            sc = next(x for x in E.build_scopes(spec, "SMD") if x["scope"] == scope_name)
            for src, tgt in sc["tasks"]:
                d = _unit_delta(runs_full, "SMD", src, tgt, seed, terms, controls, metric)
                if np.isfinite(d):
                    svals.append(d)
            assert int(prow[f"seed_{seed}_n"]) == len(svals)
            assert abs(float(prow[f"seed_{seed}_mean"]) - float(np.mean(svals))) < 1e-12
        pair_df = ctx["pairs"]
        pcnt = len(pair_df[(pair_df.dataset == "SMD") & (pair_df.scope == scope_name) &
                           (pair_df.comparison_id == cid) & (pair_df.metric == metric)])
        assert pcnt == exp["n_pairs"]
    # Leave-one-out check.
    loo = ctx["leaveout"]
    lq = loo[(loo.dataset == "SMD") & (loo.scope == "smd_main7") &
             (loo.comparison_id == "branch::0R-00") & (loo.metric == "ap")]
    assert len(lq) == 7
    exp = _expected_paired(runs_full, spec, "SMD", "smd_main7", [(1, "0R"), (-1, "00")], True, "ap")
    sc7 = next(x for x in E.build_scopes(spec, "SMD") if x["scope"] == "smd_main7")
    for ex_route, tm in zip(sc7["tasks"], exp["task_means"]):
        ex = lq[(lq.excluded_source == ex_route[0]) & (lq.excluded_target == ex_route[1])].iloc[0]
        others = [v for r, v in zip(sc7["tasks"], exp["task_means"]) if r != ex_route]
        assert abs(float(ex["mean_delta_without"]) - float(np.mean(others))) < 1e-12
        assert int(ex["n_remaining_tasks"]) == 6
    # Diagnostics manual check on one non-branch unit.
    diag = ctx["diagnostics"]
    src, tgt = "machine-2-1", "machine-2-3"
    seed = 42
    drow = diag[(diag.dataset == "SMD") & (diag.source == src) & (diag.target == tgt) &
                (diag.seed == seed) & (diag.group == "A0")].iloc[0]
    unit = root / "sealed" / "SMD" / src / tgt / f"seed{seed}"
    with np.load(unit / "scores.npz") as z:
        x = np.asarray(z["A0"], dtype=float)
    with np.load(unit / "index.npz") as z:
        p = np.asarray(z["p"], dtype=float)
        H = np.unique(np.asarray(z["H"], dtype=np.int64))
        Nidx = np.unique(np.asarray(z["N"], dtype=np.int64))
    yw = E.window_labels_from_points(ys["SMD"][tgt])
    normal = yw == 0
    anomaly = yw == 1
    nmask = E.mask_union(Nidx, len(yw))
    hnorm = int((yw[H] == 0).sum()) if len(H) else 0
    nnorm = int((yw[Nidx] == 0).sum()) if len(Nidx) else 0
    assert abs(float(drow["normal_all_mean"]) - float(x[normal].mean())) < 1e-12
    assert abs(float(drow["normal_all_q95"]) - float(np.quantile(x[normal], 0.95))) < 1e-12
    assert abs(float(drow["normal_all_q99"]) - float(np.quantile(x[normal], 0.99))) < 1e-12
    outside = normal & ~nmask
    assert abs(float(drow["normal_outN_mean"]) - float(x[outside].mean())) < 1e-12
    assert abs(float(drow["normal_outN_q95"]) - float(np.quantile(x[outside], 0.95))) < 1e-12
    rx = (rankdata(x, method="average") - 0.5) / len(x)
    assert abs(float(drow["anomaly_mean_percentile"]) - float(rx[anomaly].mean())) < 1e-12
    k = max(1, len(x) // 10)
    frozen_top = np.zeros(len(x), dtype=bool)
    frozen_top[np.argsort(-p, kind="stable")[:k]] = True
    x_top = np.zeros(len(x), dtype=bool)
    x_top[np.argsort(-x, kind="stable")[:k]] = True
    det = anomaly & frozen_top
    exp_ret = float(x_top[det].mean()) if det.any() else float("nan")
    assert (np.isnan(exp_ret) and np.isnan(float(drow["frozen_top10_anomaly_retention"]))) or abs(float(drow["frozen_top10_anomaly_retention"]) - exp_ret) < 1e-12
    thr = float(np.quantile(p, 0.95))
    pred = x > thr
    assert abs(float(drow["frozen_q95_fpr"]) - float((pred & normal).sum() / normal.sum())) < 1e-12
    assert abs(float(drow["frozen_q95_recall"]) - float((pred & anomaly).sum() / anomaly.sum())) < 1e-12
    mfpr, rr, cutoff = E.recall80_min_fpr(x, yw)
    assert abs(float(drow["recall80_min_fpr"]) - mfpr) < 1e-12
    assert abs(float(drow["recall80_recall"]) - rr) < 1e-12
    assert int(drow["H_unique_count"]) == len(H) and int(drow["N_unique_count"]) == len(Nidx)
    assert abs(float(drow["H_purity"]) - (len(H) - hnorm) / len(H)) < 1e-12
    assert abs(float(drow["N_purity"]) - nnorm / len(Nidx)) < 1e-12
    inter = len(np.intersect1d(H, Nidx))
    union = len(np.union1d(H, Nidx))
    assert int(drow["H_N_overlap_count"]) == inter
    assert abs(float(drow["H_N_jaccard"]) - inter / union) < 1e-12
    n_anom = anomaly & nmask
    assert int(drow["N_anomaly_missed_frozen_q95_count"]) == int((n_anom & ~pred).sum())
    best_thr = float(E.compute_metrics(yw, x)["threshold"])
    assert int(drow["N_anomaly_missed_best_f1_count"]) == int((n_anom & ~(x > best_thr)).sum())
    # Diagnostics summary and paired diagnostics.
    dsum = ctx["diagnostics_summary"]
    dsrow = dsum[(dsum.dataset == "SMD") & (dsum.scope == "smd_main7") &
                 (dsum.group == "A0")].iloc[0]
    vals = []
    for src2, tgt2 in E.SMD_MAIN7:
        q = diag[(diag.dataset == "SMD") & (diag.source == src2) &
                 (diag.target == tgt2) & (diag.group == "A0")]
        vals.append(float(q["normal_all_mean"].mean()))
    assert abs(float(dsrow["normal_all_mean"]) - float(np.mean(vals))) < 1e-12
    dp = ctx["diagnostics_paired"]
    diag_full = ctx["diagnostics_full"]
    dprow = dp[(dp.dataset == "SMD") & (dp.scope == "smd_main7") &
               (dp.comparison_id == "main::00-Frozen") &
               (dp.metric == "normal_all_mean")].iloc[0]
    expd = _expected_paired(diag_full, spec, "SMD", "smd_main7",
                            [(1, "00"), (-1, "Frozen")], False, "normal_all_mean")
    assert abs(float(dprow["mean_delta"]) - expd["mean"]) < 1e-12
    assert int(dprow["n_pairs"]) == expd["n_pairs"]
    print("PASS paired contrasts, per-unit 00r/A0r/S0r replacement, interactions, diagnostics")
    # Missing labels and single-class targets -> NA and valid counts.
    labels_na = tmp / "labels_na"
    shutil.copytree(label_root, labels_na)
    (labels_na / "SMD_label" / "machine-1-2.txt").write_text(
        "\n".join(["0"] * N) + "\n", encoding="utf-8")
    (labels_na / "SMD_label" / "machine-1-7.txt").unlink()
    bpath = labels_na / "Boiler" / "2.csv"
    with open(bpath, "r", encoding="utf-8-sig", newline="") as f:
        brows = list(csv.reader(f))
    for row in brows[1:]:
        row[-1] = "0"
    with open(bpath, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(brows)
    ctx_na = E.run(root, out=tmp / "out_na", label_root=labels_na, quiet=True)
    rna = ctx_na["runs"]
    assert rna[rna.target == "machine-1-2"]["missing"].eq("single-class target").all()
    assert rna[rna.target == "machine-1-7"]["missing"].eq("missing label").all()
    assert rna[(rna.target == "machine-1-2") & rna.group.eq("Frozen")]["ap"].isna().all()
    assert rna[(rna.target == "machine-1-7") & rna.group.eq("Frozen")]["auroc"].isna().all()
    sna = ctx_na["summary"]
    for scope, nv in [("smd_main7", 5), ("smd_main6", 5), ("smd_1_7", 0)]:
        rr = sna[(sna.dataset == "SMD") & (sna.scope == scope) & (sna.group == "Frozen")].iloc[0]
        assert int(rr["n_valid_tasks"]) == nv, (scope, rr["n_valid_tasks"])
    bb = sna[(sna.dataset == "Boiler") & (sna.scope == "boiler_all6") &
             (sna.group == "Frozen")].iloc[0]
    assert int(bb["n_valid_tasks"]) == 4 and int(bb["n_expected_tasks"]) == 6
    dna = ctx_na["diagnostics"]
    row_na = dna[(dna.dataset == "SMD") & (dna.target == "machine-1-7") &
                 (dna.seed == 42) & (dna.group == "A0")].iloc[0]
    assert np.isnan(float(row_na["normal_all_mean"]))
    assert int(row_na["H_unique_count"]) == 6
    assert "NA" in (tmp / "out_na" / "runs.csv").read_text(encoding="utf-8")
    print("PASS missing and single-class NA handling, valid task counts")
    # CLI entry writes only CSVs and JSON; no report markdown.
    cli_out = tmp / "cli_out"
    rc = E.main(["--root", str(root), "--label-root", str(label_root),
                 "--out", str(cli_out), "--dataset", "SMD", "--quiet"])
    assert rc == 0
    assert set(pd.read_csv(cli_out / "runs.csv").dataset) == {"SMD"}
    assert not list(cli_out.glob("*.md"))
    rc2 = E.main(["--root", str(root), "--label-root", str(tmp / "nope"),
                  "--out", str(tmp / "cli_check"), "--check-seal", "--quiet"])
    assert rc2 == 0
    assert not (tmp / "cli_check").exists() and not (tmp / "nope").exists()
    print("PASS CLI entry, check-seal without labels, no markdown report")


def main():
    test_metrics_semantics()
    test_label_helpers()
    test_plan_validation()
    test_direct_diagnostics()
    test_paired_stats_unit()
    with tempfile.TemporaryDirectory(prefix="ts21_syn_") as td:
        test_fixture(Path(td))
    print("ALL TS21 SYNTHETIC TESTS PASSED")


if __name__ == "__main__":
    main()

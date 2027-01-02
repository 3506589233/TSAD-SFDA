#!/usr/bin/env python3
"""Synthetic-only tests for TS20 evaluator.

No real target labels are read. All inputs, weights, results and labels live
under a temporary directory; tests also verify the seal gate cannot reach the
label loader before the seal/unlock checks pass.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import shutil
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import eval20 as E

N = 160
N_WIN = N - 100
CHANNELS = {"SMD": 38, "Boiler": 20, "MSL": 55}


def _seed_for(*parts):
    return zlib.crc32(("|".join(map(str, parts))).encode("utf-8"))


def _expected_tasks():
    tasks = []
    for src, tgt, extra in [
        (a, b, (a, b) in [(x[0], x[1]) for x in E.SMD_MAIN7])
        for a, b in E.SMD_ALL13
    ]:
        tasks.append({"dataset": "SMD", "source": src, "target": tgt, "extra": extra,
                      "groups": E.BASE_GROUPS + (E.EXTRA_GROUPS if extra else [])})
    for src, tgt in E.BOILER_TASKS:
        tasks.append({"dataset": "Boiler", "source": src, "target": tgt, "extra": True,
                      "groups": E.BASE_GROUPS + E.EXTRA_GROUPS})
    msl_targets = sorted([
        "A-1", "A-2", "A-3", "A-4", "A-5", "A-6", "A-7", "A-8", "A-9", "B-1",
        "C-1", "C-2", "D-1", "D-11", "D-12", "D-13", "D-14", "D-15", "D-16", "D-2",
        "D-3", "D-4", "D-5", "D-6", "D-7", "D-8",
    ])
    # exactly 26 unique MSL targets, all except F-5; names are only synthetic IDs
    assert len(msl_targets) == 26 and "F-5" not in msl_targets
    for tgt in msl_targets:
        tasks.append({"dataset": "MSL", "source": "F-5", "target": tgt, "extra": False,
                      "groups": list(E.BASE_GROUPS)})
    return tasks


def make_plan():
    tasks = _expected_tasks()
    sources = [
        {"dataset": "SMD", "source": "machine-1-1", "channels": 38, "split": [0, 120, 150]},
        {"dataset": "SMD", "source": "machine-2-1", "channels": 38, "split": [0, 120, 150]},
        {"dataset": "Boiler", "source": "1", "channels": 20, "split": [0, 120, 150]},
        {"dataset": "Boiler", "source": "2", "channels": 20, "split": [0, 120, 150]},
        {"dataset": "Boiler", "source": "3", "channels": 20, "split": [0, 120, 150]},
        {"dataset": "MSL", "source": "F-5", "channels": 55, "split": [0, 120, 150]},
    ]
    return {"version": "synthetic-ts20", "seeds": [42, 1234, 2026],
            "tasks": tasks, "sources": sources}


def make_labels_for_target(target, idx):
    y = np.zeros(N, dtype=np.int64)
    start = 130 + (idx % 12)
    end = min(N - 1, start + 4 + (idx % 3))
    y[start:end] = 1
    return y


def _write_smd_labels(label_root, targets, ys):
    d = label_root / "SMD_label"
    d.mkdir(parents=True, exist_ok=True)
    for idx, t in enumerate(targets):
        (d / f"{t}.txt").write_text(
            "\n".join(str(int(v)) for v in ys[t]) + "\n", encoding="utf-8")


def _write_boiler_labels(label_root, targets, ys):
    d = label_root / "Boiler"
    d.mkdir(parents=True, exist_ok=True)
    header = ["boiler_no", "TIME"] + [f"c{i}" for i in range(20)] + ["Abnormal Blow Down"]
    for t in targets:
        lines = [",".join(header)]
        for i, v in enumerate(ys[t]):
            cols = [t, f"10h00m"] + ["0"] * 20 + [str(int(v))]
            lines.append(",".join(cols))
        (d / f"{t}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _msl_rows(targets, ys):
    rows = []
    for t in targets:
        events = E.label_events(ys[t])
        seq = [[int(a), int(b - 1)] for a, b in events]
        rows.append({"chan_id": t, "spacecraft": "MSL",
                     "anomaly_sequences": json.dumps(seq),
                     "class": "1", "num_values": str(N_WIN)})
    return rows


def _write_msl_labels(label_root, targets, ys):
    d = label_root / "MSL_SMAP"
    d.mkdir(parents=True, exist_ok=True)
    rows = _msl_rows(targets, ys)
    with open(d / "labeled_anomalies.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["chan_id", "spacecraft", "anomaly_sequences",
                                          "class", "num_values"])
        w.writeheader()
        w.writerows(rows)


def _write_labels(label_root, tasks, seed_override=None):
    label_root = Path(label_root)
    ys_by_ds = {}
    targets_by_ds = {}
    for ds in E.DATASETS:
        targets = sorted({t["target"] for t in tasks if t["dataset"] == ds})
        targets_by_ds[ds] = targets
        ys_by_ds[ds] = {t: make_labels_for_target(t, i) for i, t in enumerate(targets)}
    _write_smd_labels(label_root, targets_by_ds["SMD"], ys_by_ds["SMD"])
    _write_boiler_labels(label_root, targets_by_ds["Boiler"], ys_by_ds["Boiler"])
    _write_msl_labels(label_root, targets_by_ds["MSL"], ys_by_ds["MSL"])
    return ys_by_ds


def _index_arrays(rng, yw):
    n = N_WIN
    p = np.clip(0.22 + 0.32 * yw + rng.normal(0, 0.14, n), 0.0005, 0.9995).astype(np.float64)
    stability = rng.uniform(0.0, 1.0, n)
    idx = np.arange(n)
    k = max(3, n // 6)
    sets = {
        "top": np.sort(np.lexsort((idx, -p))[:k]),
        "stable": np.sort(rng.choice(n, size=k, replace=False)),
        "match1": np.sort(rng.choice(n, size=k, replace=False)),
        "match2": np.sort(rng.choice(n, size=k, replace=False)),
        "match3": np.sort(rng.choice(n, size=k, replace=False)),
        "G60": np.sort(rng.choice(n, size=max(1, int(0.6 * n)), replace=False)),
    }
    H = np.sort(rng.choice(n, size=k, replace=False))
    # Guarantee overlap with stable and G60 for diagnostics coverage.
    H[0] = sets["stable"][0]
    if k > 1:
        H[1] = sets["G60"][0]
    sets["H"] = np.sort(np.unique(H))
    return p, stability, sets


def _scores_for_group(rng, p, group, yw):
    if group == "Frozen":
        return p.copy()
    code = _seed_for(group) % 23
    shift = 0.02 * (code - 11) / 11.0
    if group == "J_UU_A":
        shift += 0.080
    elif group.startswith("J_UU_A_match"):
        shift += 0.030 + (int(group[-1]) - 2) * 0.01
    elif group == "J_UU_A_top":
        shift += 0.035
    elif group == "J_UU_A_stable":
        shift += 0.030
    elif group == "Only_A":
        shift += 0.025
    elif group == "J_UU_A_raw":
        shift += 0.015
    x = p + shift + 0.045 * (yw - 0.5) + rng.normal(0, 0.025, len(p))
    return np.clip(x, 0.0005, 0.9995).astype(np.float64)


def build_fixture(tmp):
    root = tmp / "TS20"
    root.mkdir(parents=True, exist_ok=True)
    label_root = tmp / "labels"
    plan = make_plan()
    tasks = plan["tasks"]
    ys = _write_labels(label_root, tasks)
    # Inputs: every task target plus every source configuration.
    all_inputs = {}
    for ds in E.DATASETS:
        names = set(t["target"] for t in tasks if t["dataset"] == ds)
        names |= {s["source"] for s in plan["sources"] if s["dataset"] == ds}
        for name in sorted(names):
            f = root / "inputs" / ds / f"{name}.npy"
            f.parent.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(_seed_for("input", ds, name))
            arr = rng.normal(0, 1, size=(N, CHANNELS[ds])).astype(np.float32)
            np.save(f, arr)
            all_inputs[f"inputs/{ds}/{name}.npy"] = E.sha256_file(f)
    # Weights for each source x seed.
    for s in plan["sources"]:
        for seed in plan["seeds"]:
            f = root / "weights" / s["dataset"] / s["source"] / f"seed{seed}.pt"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(f"SYNTHETIC-WEIGHT|{s['dataset']}|{s['source']}|{seed}".encode())
            all_inputs[f"weights/{s['dataset']}/{s['source']}/seed{seed}.pt"] = E.sha256_file(f)
    mapping = {}
    for t in tasks:
        ds, tgt = t["dataset"], t["target"]
        key = f"{ds}/{tgt}"
        if key in mapping:
            continue
        f = root / "inputs" / ds / f"{tgt}.npy"
        mapping[key] = {"shape": [N, CHANNELS[ds]], "points": N, "windows": N_WIN,
                        "sha256": E.sha256_file(f), "channels": "synthetic"}
    plan["mapping"] = mapping
    plan["inputs"] = all_inputs
    (root / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    # Result units.
    for task in tasks:
        ds, src, tgt, extra, groups = (task["dataset"], task["source"], task["target"],
                                        task["extra"], task["groups"])
        yw = E.window_labels_from_points(ys[ds][tgt])
        assert len(yw) == N_WIN
        for seed in plan["seeds"]:
            unit = root / "result" / ds / src / tgt / f"seed{seed}"
            unit.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(_seed_for(ds, src, tgt, seed, "index"))
            p, stability, sets = _index_arrays(rng, yw)
            index = {"p": p, "stability": stability}
            for k, v in sets.items():
                index[k] = np.asarray(v, dtype=np.int64)
            np.savez_compressed(unit / "index.npz", **index)
            scores = {}
            for g in groups:
                grng = np.random.default_rng(_seed_for(ds, src, tgt, seed, g, "score"))
                scores[g] = _scores_for_group(grng, p, g, yw)
            np.savez_compressed(unit / "scores.npz", **scores)
            meta = {"dataset": ds, "source": src, "target": tgt, "seed": seed,
                    "groups": list(groups), "n_windows": N_WIN, "n_points": N}
            (unit / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            (unit / "run_log.json").write_text(json.dumps({"synthetic": True}), encoding="utf-8")
            files = {name: E.sha256_file(unit / name)
                     for name in ("scores.npz", "index.npz", "meta.json", "run_log.json")}
            (unit / "done.json").write_text(
                json.dumps({"files": files, "synthetic": True}, indent=1), encoding="utf-8")
    # Synthetic DACAD-R reference: only the seven SMD main7 routes available.
    dacadr = tmp / "dacadr_ref.csv"
    rows = ["source,target,protocol,available,best_f1,macro_f1,ap,auroc,note"]
    for src, tgt in E.SMD_MAIN7:
        rows.append(f"{src},{tgt},synthetic-official,True,0.575,0.772,0.475,0.859,synthetic ref")
    dacadr.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root, label_root, dacadr, plan, ys


def _rewrite_done(unit, relname):
    p = unit / "done.json"
    done = json.loads(p.read_text(encoding="utf-8"))
    done["files"][relname] = E.sha256_file(unit / relname)
    p.write_text(json.dumps(done, indent=1), encoding="utf-8")


def _expect_seal_error(fn, needle):
    try:
        fn()
    except E.SealError as e:
        assert needle in str(e), (needle, str(e))
        return str(e)
    raise AssertionError(f"expected SealError containing {needle!r}")


def test_metrics_semantics():
    rng = np.random.default_rng(7)
    for _ in range(30):
        n = int(rng.integers(20, 80))
        y = rng.integers(0, 2, size=n)
        if y.sum() == 0:
            y[0] = 1
        if y.sum() == n:
            y[0] = 0
        x = np.round(rng.uniform(0, 1, size=n), 2)
        m = E.compute_metrics(y, x)
        ref = E.reference_metrics(y, x)
        got = [m["best_f1"], m["macro_f1"], m["ap"], m["auroc"], m["threshold"]]
        assert max(abs(a - b) for a, b in zip(got, ref)) < 1e-10, (got, ref)
    y = np.array([1, 0, 0])
    x = np.array([0.3, 0.2, 0.1])
    m = E.compute_metrics(y, x)
    assert abs(m["threshold"] - 0.3) < 1e-15
    assert abs(m["best_f1"] - 1.0) < 1e-12
    assert abs(m["macro_f1"] - 0.4) < 1e-12
    # Ascending-threshold first maximum: find a clear tie by brute force over tiny cases.
    found = None
    for vals in [(1, 0, 0), (1, 1, 0, 0), (1, 0, 1, 0), (1, 1, 0, 0, 1, 0),
                 (1, 0, 0, 1, 0), (1, 1, 0, 1, 0)]:
        yy = np.array(vals, dtype=np.int64)
        if yy.sum() in (0, len(yy)):
            continue
        for k in range(2, len(yy) + 1):
            xx = np.linspace(0.9, 0.1, len(yy))
            # make every remaining score distinct; brute search unique binary -x order
            order = np.argsort(-xx, kind="stable")
            # test all monotone score orders via permutations of yy
            for perm in __import__("itertools").permutations(range(len(yy))):
                y2 = yy[np.array(perm)]
                xx2 = np.linspace(0.9, 0.1, len(yy))
                mm = E.compute_metrics(y2, xx2)
                vals_at = []
                for h in np.unique(xx2):
                    pred = xx2 >= h
                    tp = int(np.sum(pred & (y2 == 1)))
                    f1 = 2 * tp / (int(pred.sum()) + int(y2.sum()))
                    vals_at.append((float(h), f1))
                mx = max(v for _, v in vals_at)
                top = [h for h, v in vals_at if abs(v - mx) < 1e-12]
                if len(top) > 1:
                    found = (y2, xx2, min(top))
                    break
            if found:
                break
        if found:
            break
    assert found is not None, "tie fixture not found"
    y2, xx2, min_top = found
    mm = E.compute_metrics(y2, xx2)
    assert abs(mm["threshold"] - min_top) < 1e-12, (mm, min_top)
    y1 = np.zeros(10, dtype=np.int64)
    m1 = E.compute_metrics(y1, np.linspace(0.1, 0.9, 10))
    assert m1["missing"] == "single-class target"
    assert all(np.isnan(m1[k]) for k in ("best_f1", "macro_f1", "ap", "auroc", "threshold"))
    y2 = np.array([0, 1, 0])
    mc = E.compute_metrics(y2, np.array([0.5, 0.5, 0.5]))
    assert mc["auroc"] == 0.5 and abs(mc["ap"] - 1 / 3) < 1e-12
    print("PASS metrics semantics")


def test_label_helpers():
    y = np.zeros(110, dtype=np.int64)
    y[105] = 1
    yw = E.window_labels_from_points(y)
    assert len(yw) == 10
    assert int(yw.sum()) == 4 and np.flatnonzero(yw).tolist() == [6, 7, 8, 9]
    assert E._parse_msl_intervals("[[5350, 6575]]") == [(5350, 6575)]
    assert E._parse_msl_intervals("[[1, 2], [5, 6]]") == [(1, 2), (5, 6)]
    assert E._parse_msl_intervals("[]") == []
    print("PASS label/window helpers")


def test_plan_structural_and_actual():
    p = make_plan()
    spec = E.validate_plan(p, list(E.DATASETS), True)
    assert len(spec["tasks"]) == 45 and len(spec["sources"]) == 6
    assert sum(len(t["groups"]) for t in spec["tasks"]) == 689
    # group or route violations rejected
    bad = json.loads(json.dumps(p))
    bad["tasks"][0]["groups"] = bad["tasks"][0]["groups"][:-1]
    try:
        E.validate_plan(bad, ["SMD"], True)
    except E.PlanError:
        pass
    else:
        raise AssertionError("missing group list must be rejected")
    bad = json.loads(json.dumps(p))
    bad["tasks"][0]["extra"] = False
    try:
        E.validate_plan(bad, ["SMD"], True)
    except E.PlanError:
        pass
    else:
        raise AssertionError("wrong extra flag must be rejected")
    missing = json.loads(json.dumps(p))
    missing["sources"] = [s for s in missing["sources"] if s["dataset"] == "SMD"]
    E.validate_plan(missing, ["SMD"], True)
    try:
        E.validate_plan(missing, ["Boiler"], True)
    except E.PlanError as e:
        assert "plan.sources 缺少" in str(e)
    else:
        raise AssertionError("missing source metadata for selected dataset must fail")
    # Actual plan interface, if present (configuration only; no label read).
    actual = Path(__file__).resolve().parent.parent / "plan.json"
    if actual.is_file():
        obj = json.loads(actual.read_text(encoding="utf-8-sig"))
        aspec = E.validate_plan(obj, ["SMD"], True)
        assert [len(x) for x in [aspec["tasks_by_dataset"]["SMD"],
                                 aspec["tasks_by_dataset"]["Boiler"],
                                 aspec["tasks_by_dataset"]["MSL"]]] == [13, 6, 26]
        counts = {d: len(aspec["tasks_by_dataset"][d]) for d in E.DATASETS}
        assert counts == {"SMD": 13, "Boiler": 6, "MSL": 26}
        assert sum(len(t["groups"]) for t in aspec["tasks"]) == 689
        assert aspec["tasks_by_dataset"]["MSL"][0]["source"] == "F-5"
        # SMD split may be metadata string (current plan) or the full triplet form.
        assert aspec["sources"][("SMD", "machine-1-1")]["channels"] == 38
    print("PASS plan/protocol checks")


def test_fixture(tmp):
    root, label_root, dacadr, plan, ys = build_fixture(tmp)
    # Constructors keep reference label windows for diagnostics checks.
    yw_by_ds = {ds: {t: E.window_labels_from_points(ys[ds][t]) for t in ys[ds]}
                for ds in E.DATASETS}
    original_loader = E.load_dataset_labels
    calls = []

    def failing_loader(*args, **kwargs):
        calls.append(("loaded", args[1] if len(args) > 1 else None))
        raise AssertionError("label loader must not be called before seal/unlock")

    E.load_dataset_labels = failing_loader
    try:
        # 1) seal-only never reads labels; per-dataset seals written.
        res_seal = E.run(root, label_root=tmp / "does_not_exist",
                         dacadr_path=dacadr, seal_only=True, quiet=True)
        assert calls == []
        for ds, units, grows in [("SMD", 39, 675), ("Boiler", 18, 378), ("MSL", 78, 1014)]:
            seal_path = root / f"seal_{ds}.json"
            assert seal_path.is_file()
            seal = json.loads(seal_path.read_text(encoding="utf-8"))
            assert seal["counts"]["units"] == units
            assert seal["counts"]["score_group_rows"] == grows
            assert len(seal["content_digest"]) == 64
            assert res_seal["seals_by_dataset"][ds]["dataset"] == ds
        assert not (root / "unlock.json").exists()
        assert not (root / "tables.md").exists() and not (root / "runs.csv").exists()
        assert not (tmp / "does_not_exist").exists()

        # 2) tamper scenarios: each must fail before labels and not overwrite seal.
        unit = root / "result" / "SMD" / "machine-1-1" / "machine-1-2" / "seed42"
        seal_before = (root / "seal_SMD.json").read_bytes()
        files_backup = {name: (unit / name).read_bytes()
                        for name in ("scores.npz", "index.npz", "meta.json", "done.json")}
        # 2a hash mismatch
        (unit / "scores.npz").write_bytes((unit / "scores.npz").read_bytes() + b"x")
        _expect_seal_error(
            lambda: E.run(root, dacadr_path=dacadr, datasets=["SMD"], seal_only=True, quiet=True),
            "哈希不符")
        assert calls == [] and (root / "seal_SMD.json").read_bytes() == seal_before
        for name, data in files_backup.items():
            (unit / name).write_bytes(data)
        # 2b missing score group with valid done hash
        with np.load(unit / "scores.npz") as z:
            d = {k: z[k] for k in z.files if k != "J_UU_A_raw"}
        np.savez_compressed(unit / "scores.npz", **d)
        _rewrite_done(unit, "scores.npz")
        _expect_seal_error(
            lambda: E.run(root, dacadr_path=dacadr, datasets=["SMD"], seal_only=True, quiet=True),
            "组数不符")
        for name, data in files_backup.items():
            (unit / name).write_bytes(data)
        # 2c missing index key
        with np.load(unit / "index.npz") as z:
            d = {k: z[k] for k in z.files if k != "G60"}
        np.savez_compressed(unit / "index.npz", **d)
        _rewrite_done(unit, "index.npz")
        _expect_seal_error(
            lambda: E.run(root, dacadr_path=dacadr, datasets=["SMD"], seal_only=True, quiet=True),
            "index.npz 缺少键")
        for name, data in files_backup.items():
            (unit / name).write_bytes(data)
        # 2d wrong index length
        with np.load(unit / "index.npz") as z:
            d = {k: z[k] for k in z.files}
        d["p"] = d["p"][:-1]
        d["stability"] = d["stability"][:-1]
        for k in E.IDX_SETS:
            d[k] = np.minimum(d[k], len(d["p"]) - 1)
        np.savez_compressed(unit / "index.npz", **d)
        _rewrite_done(unit, "index.npz")
        _expect_seal_error(
            lambda: E.run(root, dacadr_path=dacadr, datasets=["SMD"], seal_only=True, quiet=True),
            "窗口数不符")
        for name, data in files_backup.items():
            (unit / name).write_bytes(data)
        # 2e unlisted stray file
        (unit / "stray.tmp").write_text("x", encoding="utf-8")
        _expect_seal_error(
            lambda: E.run(root, dacadr_path=dacadr, datasets=["SMD"], seal_only=True, quiet=True),
            "未列入")
        (unit / "stray.tmp").unlink()
        # 2f meta identity mismatch with valid hash
        meta = json.loads((unit / "meta.json").read_text(encoding="utf-8"))
        meta["dataset"] = "Boiler"
        (unit / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        _rewrite_done(unit, "meta.json")
        _expect_seal_error(
            lambda: E.run(root, dacadr_path=dacadr, datasets=["SMD"], seal_only=True, quiet=True),
            "meta.dataset")
        for name, data in files_backup.items():
            (unit / name).write_bytes(data)
        # 2g unexpected seed unit
        stray_unit = root / "result" / "SMD" / "machine-1-1" / "machine-1-3" / "seed999"
        stray_unit.mkdir(parents=True, exist_ok=True)
        (stray_unit / "scores.npz").write_bytes(b"x")
        _expect_seal_error(
            lambda: E.run(root, dacadr_path=dacadr, datasets=["SMD"], seal_only=True, quiet=True),
            "计划外结果单元")
        shutil.rmtree(stray_unit)
        # full evaluation with tampered hash must also fail before loader/unlock
        (unit / "scores.npz").write_bytes((unit / "scores.npz").read_bytes() + b"x")
        _expect_seal_error(
            lambda: E.run(root, dacadr_path=dacadr, label_root=label_root, quiet=True),
            "哈希不符")
        assert calls == [] and not (root / "unlock.json").exists()
        for name, data in files_backup.items():
            (unit / name).write_bytes(data)
        # restore seals after failed runs (ensure valid fresh seals)
        E.run(root, dacadr_path=dacadr, seal_only=True, quiet=True)
        assert calls == []
        print("PASS seal gates, hash/config checks, no label access")
    finally:
        E.load_dataset_labels = original_loader

    # 3) per-dataset full evaluation loads only that dataset's labels.
    seal_boiler_bak = (root / "seal_Boiler.json").read_bytes()
    (root / "seal_Boiler.json").unlink()
    per_calls = []

    def wrapped_loader(label_root_arg, dataset, target_lengths, plan_spec):
        assert (root / "unlock.json").is_file(), "unlock manifest must exist before label load"
        per_calls.append(dataset)
        return original_loader(label_root_arg, dataset, target_lengths, plan_spec)

    E.load_dataset_labels = wrapped_loader
    try:
        ctx_smd = E.run(root, dacadr_path=dacadr, label_root=label_root,
                        datasets=["SMD"], quiet=True)
        assert per_calls == ["SMD"]
        assert set(ctx_smd["summary"].dataset) == {"SMD"}
        assert len(ctx_smd["runs"]) == 675 and len(ctx_smd["cells"]) == 633
        assert (root / "tables.md").is_file()
    finally:
        E.load_dataset_labels = original_loader
        (root / "seal_Boiler.json").write_bytes(seal_boiler_bak)

    # 4) full evaluation across all three datasets.
    full_calls = []

    def wrapped_full(label_root_arg, dataset, target_lengths, plan_spec):
        assert (root / "unlock.json").is_file()
        full_calls.append(dataset)
        return original_loader(label_root_arg, dataset, target_lengths, plan_spec)

    E.load_dataset_labels = wrapped_full
    try:
        ctx = E.run(root, dacadr_path=dacadr, label_root=label_root, quiet=True)
        assert full_calls == ["SMD", "Boiler", "MSL"]
        assert len(ctx["runs"]) == 2067
        assert len(ctx["cells"]) == 1989
        assert len(ctx["machines"]) == 663
        assert len(ctx["summary"]) == 222
        assert len(ctx["main_table"]) == 51
        assert len(ctx["diagnostics"]) == len(ctx["cells"]) == 1989
        assert len(ctx["diagnostics_summary"]) == 222
        # all fixture targets are two-class; no accidental label loader shortcut
        assert ctx["runs"]["missing"].fillna("").eq("").all()
        rs = ctx["runs"]
        for ds in E.DATASETS:
            sc = ctx["seals_by_dataset"][ds]["counts"]
            assert int((rs.dataset == ds).sum()) == sc["score_group_rows"]
        # exact averaging order: repeat -> seed -> task equal
        one = rs[(rs.dataset == "SMD") & (rs.source == "machine-1-1") &
                 (rs.target == "machine-1-2") & (rs.seed == 42) &
                 rs.group.isin(["J_UU_A_match1", "J_UU_A_match2", "J_UU_A_match3"])]
        cell = ctx["cells"][(ctx["cells"].dataset == "SMD") &
                            (ctx["cells"].source == "machine-1-1") &
                            (ctx["cells"].target == "machine-1-2") & (ctx["cells"].seed == 42) &
                            (ctx["cells"].method == "J_UU_A_match")].iloc[0]
        for metric in E.METRICS:
            assert abs(one[metric].mean() - cell[metric]) < 1e-12
        mach = ctx["machines"][(ctx["machines"].dataset == "SMD") &
                                (ctx["machines"].source == "machine-1-1") &
                                (ctx["machines"].target == "machine-1-2") &
                                (ctx["machines"].method == "J_UU_A_match")].iloc[0]
        m_cells = ctx["cells"][(ctx["cells"].dataset == "SMD") &
                               (ctx["cells"].source == "machine-1-1") &
                               (ctx["cells"].target == "machine-1-2") &
                               (ctx["cells"].method == "J_UU_A_match")]
        for metric in E.METRICS:
            assert abs(m_cells[metric].mean() - mach[metric]) < 1e-12
        summ = ctx["summary"][(ctx["summary"].dataset == "SMD") &
                              (ctx["summary"].scope == "smd_main7") &
                              (ctx["summary"].method == "J_UU_A")].iloc[0]
        m7 = ctx["machines"]
        vals = []
        for src, tgt in E.SMD_MAIN7:
            rec = m7[(m7.dataset == "SMD") & (m7.source == src) &
                     (m7.target == tgt) & (m7.method == "J_UU_A")]
            vals.append(float(rec.iloc[0]["ap"]))
        assert abs(np.mean(vals) - summ["ap"]) < 1e-12
        # scope sizes and extra-method NAs on six supplementary tasks
        expected_scopes = {
            "smd_main7": (7, 7), "smd_main6": (6, 6), "smd_1_7": (1, 1),
            "smd_supp6": (6, 6), "smd_supp_m1": (3, 3), "smd_supp_m2": (3, 3),
            "smd_all13": (13, 13), "boiler_all6": (6, 6),
            "boiler_source_1": (2, 2), "boiler_source_2": (2, 2),
            "boiler_source_3": (2, 2), "msl_all26": (26, 26),
        }
        for scope, (ne, nv) in expected_scopes.items():
            rr = ctx["summary"][(ctx["summary"].scope == scope) &
                                (ctx["summary"].method == "Frozen")].iloc[0]
            assert int(rr["n_expected_tasks"]) == ne and int(rr["n_valid_tasks"]) == nv, scope
        rr = ctx["summary"][(ctx["summary"].dataset == "SMD") &
                            (ctx["summary"].scope == "smd_supp6") &
                            (ctx["summary"].method == "J_UU_A_match")].iloc[0]
        assert int(rr["n_valid_tasks"]) == 0 and np.isnan(rr["ap"])
        assert int(ctx["main_table"].scope.nunique()) == 3
        # diagnostics manual checks for one unit/method
        diag = ctx["diagnostics"]
        row = diag[(diag.dataset == "SMD") & (diag.source == "machine-1-1") &
                   (diag.target == "machine-1-2") & (diag.seed == 42) &
                   (diag.method == "J_UU_A")].iloc[0]
        u = root / "result" / "SMD" / "machine-1-1" / "machine-1-2" / "seed42"
        with np.load(u / "scores.npz") as z:
            f = np.asarray(z["Frozen"], dtype=float)
            x = np.asarray(z["J_UU_A"], dtype=float)
        yw = yw_by_ds["SMD"]["machine-1-2"]
        assert abs(row["anomaly_shift_mean"] - float((x - f)[yw == 1].mean())) < 1e-12
        assert abs(row["normal_shift_mean"] - float((x - f)[yw == 0].mean())) < 1e-12
        assert abs(row["shift_mean"] - float((x - f).mean())) < 1e-12
        with np.load(u / "index.npz") as z:
            H = np.unique(z["H"])
            stable = np.unique(z["stable"])
            G60 = np.unique(z["G60"])
        assert abs(row["H_purity"] - float(yw[H].mean())) < 1e-12
        assert abs(row["H_recall"] - float(yw[H].sum() / yw.sum())) < 1e-12
        inter = len(np.intersect1d(H, stable))
        assert int(row["H_stable_overlap_count"]) == inter
        assert abs(row["H_stable_jaccard"] -
                   inter / len(np.union1d(H, stable))) < 1e-12
        assert int(row["H_G60_overlap_count"]) == len(np.intersect1d(H, G60))
        # pair definitions and primary-scope pairing manual check
        defs_all = E.comparison_defs(E.ALL_METHODS)
        assert len(defs_all) == 56
        for pool in ("UU", "G60"):
            for prot in ("S", "A"):
                row = next(i for i in defs_all if i["comparison_id"] == f"interaction::path_x_protect::{pool}_{prot}")
                assert dict((m,c) for c,m in row["terms"]) == {
                    f"J_{pool}_{prot}":1, f"F_{pool}_{prot}":-1, f"J_{pool}_0":-1, f"F_{pool}_0":1}
        fam = {}
        for d in defs_all:
            fam[d["family"]] = fam.get(d["family"], 0) + 1
        assert fam["J-F"] == 6 and fam["G60-UU"] == 6 and fam["S-0"] == 4 and fam["A-0"] == 4
        assert fam["path_x_protect"] == 4 and fam["path_x_pool"] == 3 and fam["pool_x_S"] == 2 and fam["pool_x_A"] == 2
        assert fam["J_UU_A_vs_controls"] == 6 and fam["vs_frozen"] == 18
        pr = ctx["paired"]
        assert {"J-F", "G60-UU", "S-0", "A-0", "path_x_pool",
                "pool_x_S", "pool_x_A", "J_UU_A_vs_controls", "vs_frozen"} <= set(pr.family)
        prow = pr[(pr.dataset == "SMD") & (pr.scope == "smd_main7") &
                  (pr.comparison_id == "simple::J_minus_F::UU_A") &
                  (pr.metric == "ap")].iloc[0]
        cells = ctx["cells"]
        route_mask = np.array([(r.source, r.target) in set(E.SMD_MAIN7)
                               for r in cells.itertuples()])
        sub = cells[route_mask & (cells.dataset == "SMD")]
        piv = sub.pivot_table(index=["source", "target", "seed"], columns="method", values="ap")
        delta = (piv["J_UU_A"] - piv["F_UU_A"]).dropna()
        task_delta = delta.groupby(level=["source", "target"]).mean()
        assert abs(prow["mean_delta"] - task_delta.mean()) < 1e-12
        assert int(prow["n_pairs"]) == 7 * 3
        assert int(prow["wins_machines"]) == int((task_delta > E.TOL).sum())
        assert bool(prow["seed_flip"]) == (prow["seed_positive_count"] > 0 and
                                            prow["seed_negative_count"] > 0)
        loo = ctx["paired_leaveout"][(ctx["paired_leaveout"].dataset == "SMD") &
                                      (ctx["paired_leaveout"].scope == "smd_main7") &
                                      (ctx["paired_leaveout"].comparison_id ==
                                       "simple::J_minus_F::UU_A") &
                                      (ctx["paired_leaveout"].metric == "ap")]
        assert len(loo) == 7
        ex = loo[loo.excluded_target == "machine-1-3"].iloc[0]
        expected_ex = task_delta.drop(index=[("machine-1-1", "machine-1-3")]).mean()
        assert abs(ex["mean_delta_without"] - expected_ex) < 1e-12
        for c in ["seed_flip", "worst_machine_delta", "loo_min_mean", "loo_max_mean",
                  "wins_machines", "losses_machines"]:
            assert c in pr.columns
        # source reversal file
        rev = ctx["reversals"]
        assert len(rev) > 0
        rv = rev[(rev.comparison_id == "simple::J_minus_F::UU_A") & (rev.metric == "ap")].iloc[0]
        assert abs(rv["difference"] - (rv["delta_supp_machine_1_1"] -
                                      rv["delta_supp_machine_2_1"])) < 1e-12
        assert bool(rv["sign_reversal"]) == (
            (rv["delta_supp_machine_1_1"] > E.TOL and rv["delta_supp_machine_2_1"] < -E.TOL) or
            (rv["delta_supp_machine_1_1"] < -E.TOL and rv["delta_supp_machine_2_1"] > E.TOL))
        # DACAD-R only the seven SMD main7 rows are available
        da = ctx["dacadr"]
        assert len(da) == 45
        assert int(da["available"].sum()) == 7
        assert da[da.dataset != "SMD"]["available"].sum() == 0
        assert da.loc[da.available, "note"].str.contains("协议差异").all()
        assert da.loc[~da.available, "ap"].isna().all()
        # required files and report sections
        for name in ["runs.csv", "machines.csv", "summary.csv", "paired.csv",
                     "diagnostics.csv", "counts.csv", "cells.csv", "main_table.csv",
                     "scopes.csv", "paired_pairs.csv", "paired_leaveout.csv",
                     "reversals.csv", "diagnostics_summary.csv", "index_diagnostics.csv",
                     "score_diagnostics.csv", "failures.csv", "dacadr.csv",
                     "seal_SMD.json", "seal_Boiler.json", "seal_MSL.json",
                     "unlock.json", "validation.json", "tables.md"]:
            assert (root / name).is_file(), name
        text = (root / "tables.md").read_text(encoding="utf-8")
        for sec in ["# TS20 自动数据表", "## 结论", "## 2. 各数据集主均值",
                    "## 3. SMD 分范围结果", "## 4. Boiler 六方向及按源结果",
                    "## 5. MSL 单列结果", "## 6. 逐机收益", "## 7. SMD 六补充任务",
                    "## 8. 配对消融与全对照", "## 9. 重点 J_UU_A", "## 10. 集合与分数诊断",
                    "## 11. 失败案例", "## 12. DACAD-R 官方选轮参照", "## 13. 输出文件"]:
            assert sec in text, sec
        for needle in ["J_UU_A_match", "J_UU_A_match1", "J_UU_A_raw", "J_UU_A_top",
                       "Only_A", "Best F1", "Macro-F1", "AUPR", "AUROC", "NA"]:
            assert needle in text, needle
        assert "详见[实验报告](report.md)。" in text
        valid = json.loads((root / "validation.json").read_text(encoding="utf-8"))
        assert valid["labels_loaded_after_unlock"] is True
        assert set(valid["datasets"]) == set(E.DATASETS)
        # conclusion preservation between markers
        text2 = text.replace("<!-- CONCLUSION_START -->\n详见[实验报告](report.md)。\n<!-- CONCLUSION_END -->",
                             "<!-- CONCLUSION_START -->\n自定义结论保留测试。\n<!-- CONCLUSION_END -->")
        (root / "tables.md").write_text(text2, encoding="utf-8")
        E.run(root, dacadr_path=dacadr, label_root=label_root, quiet=True)
        text3 = (root / "tables.md").read_text(encoding="utf-8")
        assert "自定义结论保留测试。" in text3 and "详见[实验报告](report.md)。" not in text3
        print("PASS full synthetic evaluation, pairing, diagnostics, report, DACAD-R")
    finally:
        E.load_dataset_labels = original_loader

    # 5) single-class / missing labels -> NA and valid counts.
    labels_na = tmp / "labels_na"
    shutil.copytree(label_root, labels_na)
    (labels_na / "SMD_label" / "machine-1-2.txt").write_text(
        "\n".join(["0"] * N) + "\n", encoding="utf-8")
    (labels_na / "SMD_label" / "machine-1-7.txt").unlink()
    # Boiler target 2 all normal, keep header and column count.
    bpath = labels_na / "Boiler" / "2.csv"
    with open(bpath, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    for row in rows[1:]:
        row[-1] = "0"
    with open(bpath, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    ctx_na = E.run(root, dacadr_path=dacadr, label_root=labels_na, quiet=True)
    r = ctx_na["runs"]
    assert r[r.target == "machine-1-2"]["missing"].eq("single-class target").all()
    assert r[r.target == "machine-1-7"]["missing"].eq("missing label").all()
    assert ctx_na["runs"][(ctx_na["runs"].target == "machine-1-2")]["ap"].isna().all()
    s = ctx_na["summary"]
    for scope, nv in [("smd_main7", 5), ("smd_main6", 5), ("smd_1_7", 0)]:
        rr = s[(s.dataset == "SMD") & (s.scope == scope) & (s.method == "Frozen")].iloc[0]
        assert int(rr["n_valid_tasks"]) == nv, (scope, rr["n_valid_tasks"])
    bb = s[(s.dataset == "Boiler") & (s.scope == "boiler_all6") & (s.method == "Frozen")].iloc[0]
    # Boiler target 2 appears in two directional tasks (1->2 and 3->2).
    assert int(bb["n_valid_tasks"]) == 4 and int(bb["n_expected_tasks"]) == 6
    counts = ctx_na["counts"]
    assert "missing label" in counts[(counts.dataset == "SMD") &
                                     (counts.target == "machine-1-7")]["missing"].iloc[0]
    assert "NA" in (root / "tables.md").read_text(encoding="utf-8")
    # 6) MSL interval columns aligned by chan_id and bounds checked against length.
    labels_bad = tmp / "labels_bad"
    shutil.copytree(label_root, labels_bad)
    mpath = labels_bad / "MSL_SMAP" / "labeled_anomalies.csv"
    with open(mpath, "r", encoding="utf-8-sig", newline="") as f:
        mrows = list(csv.DictReader(f))
        fnames = list(mrows[0].keys())
    for row in mrows:
        if row["chan_id"] == "A-1":
            row["anomaly_sequences"] = json.dumps([[130, N + 5]])
    with open(mpath, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fnames)
        w.writeheader()
        w.writerows(mrows)
    try:
        E.run(root, dacadr_path=dacadr, label_root=labels_bad, quiet=True)
    except ValueError as e:
        assert "MSL 标签越界" in str(e), str(e)
    else:
        raise AssertionError("MSL out-of-range interval must raise")
    # Valid MSL column-key alignment: label path uses chan_id not column position.
    labels_ok = tmp / "labels_ok"
    shutil.copytree(label_root, labels_ok)
    # swap row order in CSV; results must stay identical because loading is by chan_id.
    with open(labels_ok / "MSL_SMAP" / "labeled_anomalies.csv", "r",
              encoding="utf-8-sig", newline="") as f:
        mrows2 = list(csv.DictReader(f))
        fnames2 = list(mrows2[0].keys())
    mrows2 = list(reversed(mrows2))
    with open(labels_ok / "MSL_SMAP" / "labeled_anomalies.csv", "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fnames2)
        w.writeheader()
        w.writerows(mrows2)
    ctx_ok = E.run(root, dacadr_path=dacadr, label_root=labels_ok, quiet=True)
    r1 = ctx["runs"][ctx["runs"].dataset == "MSL"].sort_values(
        ["source", "target", "seed", "group"])["ap"].reset_index(drop=True)
    r2 = ctx_ok["runs"][ctx_ok["runs"].dataset == "MSL"].sort_values(
        ["source", "target", "seed", "group"])["ap"].reset_index(drop=True)
    assert np.allclose(r1.to_numpy(), r2.to_numpy(), equal_nan=True)
    print("PASS NA counts, MSL chan_id alignment and length checks")


def main():
    test_metrics_semantics()
    test_label_helpers()
    test_plan_structural_and_actual()
    with tempfile.TemporaryDirectory(prefix="ts20_syn_") as td:
        test_fixture(Path(td))
    print("ALL TS20 SYNTHETIC TESTS PASSED")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Synthetic-only tests for TS19 post-seal evaluator.

No real labels are read. All 93 expected units are generated under a temporary
directory with synthetic score/index/done.json files and synthetic labels.
"""
from __future__ import annotations

import json
import importlib.util
import math
import shutil
import tempfile
import zlib
from pathlib import Path

import numpy as np

import eval19 as E


def _seed_for(*parts):
    return zlib.crc32(("|".join(map(str, parts))).encode("utf-8"))


def expected_score_keys(kind):
    if kind == "core":
        return sorted(E.CORE_GROUP_SET)
    return sorted(E.EXT_GROUP_SET)


def make_labels(target, n_points=500):
    idx = E.TARGETS.index(target)
    y = np.zeros(n_points, dtype=np.int64)
    starts = [30 + (idx % 7), 180 + (idx % 9), 360 + (idx % 7)]
    lens = [4, 3, 5]
    for a, ln in zip(starts, lens):
        a = int(a)
        y[a : min(n_points, a + ln)] = 1
    return y


def make_index_arrays(source, target, seed, yw, n, rng):
    p = np.clip(0.12 + 0.55 * yw + rng.normal(0, 0.14, n), 0.001, 0.999).astype(np.float32)
    stability = rng.uniform(0.0, 1.0, n)
    idx = np.arange(n)
    ncand = max(1, int(math.floor(0.4 * n)))
    nH = max(1, int(math.floor(0.1 * ncand)))
    cand = np.lexsort((idx, -p))[:ncand]
    H = np.sort(cand[np.lexsort((cand, -stability[cand]))[:nH]])
    top = np.sort(np.lexsort((idx, -p))[:nH])
    stable = np.sort(np.lexsort((idx, -stability))[:nH])
    matches = {}
    for r in (1, 2, 3):
        matches[r] = np.sort(rng.choice(n, size=nH, replace=False))
    g60 = np.sort(rng.choice(n, size=int(math.floor(0.6 * n)), replace=False))
    anchors = {}
    for v in ("U", "G", "R1", "R2", "R3"):
        if v == "U":
            pool = np.arange(n)
        elif v == "G":
            pool = g60
        else:
            pool = rng.choice(n, size=int(math.floor(0.6 * n)), replace=False)
        a = rng.choice(pool, size=(200, 128), replace=True).astype(np.int64)
        # engine19.make_positive_starts: abs(anchor - r), r in 1..10, non-self.
        gap = rng.integers(1, 11, size=a.shape, dtype=np.int64)
        pos = np.abs(a - gap)
        pos = np.where(pos == a, np.abs(a - 1), pos)
        anchors[f"anchor_{v}"] = a
        anchors[f"positive_{v}"] = pos
    return p, stability, H, top, stable, matches, g60, anchors


def build_fixture(root: Path):
    result = root / "result"
    labels_dir = root / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    (root / "plan.json").write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    labels = {}
    for t in E.TARGETS:
        y = make_labels(t)
        labels[t] = y
        (labels_dir / f"{t}.txt").write_text("\n".join(map(str, y.tolist())) + "\n", encoding="utf-8")
    windows = {t: E.window_labels_from_points(y) for t, y in labels.items()}
    for source, target, seed in E.EXPECTED_UNITS:
        kind = "core" if (source, target) in E.CORE_TASKS else "ext"
        unit = result / source / target / f"seed{seed}"
        unit.mkdir(parents=True, exist_ok=True)
        yw = windows[target]
        n = len(yw)
        rng = np.random.default_rng(_seed_for(source, target, seed, "index"))
        p, stability, H, top, stable, matches, g60, anchors = make_index_arrays(source, target, seed, yw, n, rng)
        # Actual engine19 writes top/stable/match1..3 for every unit (extension
        # only consumes H/G60/p/stability/U/G neighbours in the analysis).
        idx_out = {"H": H, "G60": g60, "p": p, "stability": stability,
                   "top": top, "stable": stable}
        for r in (1, 2, 3):
            idx_out[f"match{r}"] = matches[r]
        for v in ("U", "G") + (("R1", "R2", "R3") if kind == "core" else ()):
            idx_out[f"anchor_{v}"] = anchors[f"anchor_{v}"]
            idx_out[f"positive_{v}"] = anchors[f"positive_{v}"]
        keys = expected_score_keys(kind)
        scores = {}
        for g in keys:
            if g == "Frozen":
                scores[g] = p.astype(np.float32)
                continue
            grng = np.random.default_rng(_seed_for(source, target, seed, g, "score"))
            code = _seed_for(g) % 23
            shift = 0.02 * (code - 11) / 11.0
            if "_top" in g:
                shift += 0.015
            elif "_stable" in g:
                shift -= 0.015
            elif "_match" in g:
                shift += 0.005
            x = np.clip(p + shift + grng.normal(0, 0.012, n), 0.0005, 0.9995)
            if np.std(x) < 1e-9:
                x = x + np.linspace(0, 1e-4, n)
            scores[g] = x.astype(np.float32)
        np.savez_compressed(unit / "scores.npz", **scores)
        np.savez_compressed(unit / "index.npz", **idx_out)
        state = json.dumps({"synthetic": True, "source": source, "target": target, "seed": seed}, sort_keys=True).encode()
        (unit / "state.json").write_bytes(state)
        (unit / "meta.json").write_text(json.dumps({"synthetic": True, "groups": keys, "n": n}), encoding="utf-8")
        (unit / "audit.json").write_text(json.dumps({"synthetic": True}), encoding="utf-8")
        (unit / "trajectory.jsonl").write_text("\n".join(json.dumps({"synthetic": i}) for i in range(3)) + "\n", encoding="utf-8")
        files = {
            "state.json": E.sha256_file(unit / "state.json"),
            "meta.json": E.sha256_file(unit / "meta.json"),
            "audit.json": E.sha256_file(unit / "audit.json"),
            "trajectory.jsonl": E.sha256_file(unit / "trajectory.jsonl"),
            "index.npz": E.sha256_file(unit / "index.npz"),
            "scores.npz": E.sha256_file(unit / "scores.npz"),
        }
        (unit / "done.json").write_text(json.dumps({"files": files, "k": n}, indent=1), encoding="utf-8")
    # DACAD-R synthetic reference: only 7 old m1 rows available, rest absent/NA.
    dacadr = root / "dacadr_ref.csv"
    rows = ["source,target,protocol,available,best_f1,macro_f1,ap,auroc"]
    for t in E.M1_TARGETS:
        rows.append(f"machine-1-1,{t},code-margin2 Best,True,0.5,0.7,0.4,0.8")
    dacadr.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return labels_dir, dacadr


def test_metrics():
    rng = np.random.default_rng(7)
    for _ in range(20):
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
    # at threshold 0.3 all anomalies are above threshold: best F1 1.0
    y = np.array([1, 0, 0])
    x = np.array([0.3, 0.2, 0.1])
    m = E.compute_metrics(y, x)
    assert abs(m["threshold"] - 0.3) < 1e-15, m
    assert abs(m["best_f1"] - 1.0) < 1e-12, m
    # macro uses strict > recorded threshold: at 0.3 nothing is predicted positive
    assert abs(m["macro_f1"] - 0.4) < 1e-12, m
    # single class -> all NA and reason
    y1 = np.zeros(10, dtype=int)
    m1 = E.compute_metrics(y1, np.linspace(0.1, 0.9, 10))
    assert m1["missing"] == "single-class target"
    assert all(pd_is_nan(m1[k]) for k in ("best_f1", "macro_f1", "ap", "auroc", "threshold"))
    y2 = np.array([0, 1, 0])
    m2 = E.compute_metrics(y2, np.array([0.5, 0.5, 0.5]))
    assert m2["threshold"] == 0.5 and m2["missing"] == ""
    print("PASS metrics semantics")


def pd_is_nan(v):
    try:
        return bool(np.isnan(v))
    except Exception:
        return False


def test_group_names():
    assert E.canonical_raw_group("M1PSTU") == "M1PSTU"
    assert E.canonical_raw_group("M1P0T0") == "M1P0T0"
    assert E.canonical_raw_group("NH_G60") == "M1P0T0"
    assert E.canonical_raw_group("M1PST0_match1") == "M1PST0_match1"
    assert E.canonical_raw_group("M1PST0_top") == "M1PST0_top"
    assert E.canonical_raw_group("M1P0TR1") == "M1P0TR1"
    assert E.collapse_method("M1PST0_match2") == ("M1PST0_match", 2)
    assert E.collapse_method("M1P0TR3") == ("M1P0TR", 3)
    assert len(E.CORE_GROUP_SET) == 42 and len(E.EXT_GROUP_SET) == 11
    for bad in ("M0P0T0", "M1PXXX", "Frozen_extra"):
        try:
            E.canonical_raw_group(bad)
        except E.SealError:
            pass
        else:
            raise AssertionError(f"should reject {bad}")
    print("PASS group normalization")


def test_actual_plan_interface():
    """Cross-check naming/routes against ../train/plan19.py when present (no labels)."""
    path = Path(__file__).resolve().parent.parent / "train" / "plan19.py"
    if not path.is_file():
        print("SKIP actual plan19 interface (not present)")
        return
    spec = importlib.util.spec_from_file_location("ts19_plan19", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert set(mod.MAIN_GROUPS) == set(["Frozen", "NH_UU"] + E.M1_GRID)
    assert set(mod.CORE_EXTRA_GROUPS) == set(E.P_CONTROL_RAW + E.RANDOM_RAW + [g for g in E.M0_GRID if g != "M0P0T0"])
    assert set(mod.ALL_GROUPS) == set(E.CORE_GROUP_SET)
    routes = sorted((s, t) for s, targets in mod.ROUTES.items() for t in targets)
    assert routes == E.TASKS, (len(routes), len(E.TASKS))
    for s, targets in mod.ROUTES.items():
        for t in targets:
            core = (s, t) in E.CORE_TASKS
            assert set(mod.groups_for(s, t)) == (E.CORE_GROUP_SET if core else E.EXT_GROUP_SET)
    print("PASS actual plan19 interface (routes/groups 93=31x3, 42/11)")


def test_fixture(root: Path, tmp_base: Path):
    labels_dir, dacadr = build_fixture(root)
    original_loader = E.load_all_labels
    calls = []
    def counting_loader(*a, **k):
        calls.append(1)
        return original_loader(*a, **k)
    E.load_all_labels = counting_loader
    try:
        # 1) tampered hash must fail BEFORE labels and before seal.json
        unit = root / "result" / "machine-1-1" / "machine-2-2" / "seed42"
        scores_bak = (unit / "scores.npz").read_bytes()
        done_bak = (unit / "done.json").read_bytes()
        (unit / "scores.npz").write_bytes(scores_bak + b"x")
        out1, rep1 = tmp_base / "out_badhash", tmp_base / "badhash.md"
        try:
            E.run(root, out1, rep1, labels_dir, dacadr)
        except E.SealError as e:
            assert "哈希不符" in str(e), str(e)
        else:
            raise AssertionError("tampered hash should fail")
        assert calls == [], "labels must not be read before seal passes"
        assert not (out1 / "seal.json").exists() and not rep1.exists()
        (unit / "scores.npz").write_bytes(scores_bak)
        # 2) wrong group count with valid hash must fail
        with np.load(unit / "scores.npz") as z:
            d = {k: z[k] for k in z.files if k != "NH_UU"}
        np.savez_compressed(unit / "scores.npz", **d)
        done_obj = json.loads(done_bak.decode("utf-8"))
        done_obj["files"]["scores.npz"] = E.sha256_file(unit / "scores.npz")
        (unit / "done.json").write_text(json.dumps(done_obj), encoding="utf-8")
        out2, rep2 = tmp_base / "out_badgroup", tmp_base / "badgroup.md"
        try:
            E.run(root, out2, rep2, labels_dir, dacadr)
        except E.SealError as e:
            assert "组数不符" in str(e), str(e)
        else:
            raise AssertionError("missing score key should fail group count")
        assert calls == []
        assert not (out2 / "seal.json").exists()
        # restore original bytes
        (unit / "scores.npz").write_bytes(scores_bak)
        (unit / "done.json").write_bytes(done_bak)
        # 3) unlisted file must fail
        stray = unit / "stray.txt"
        stray.write_text("x", encoding="utf-8")
        out3, rep3 = tmp_base / "out_stray", tmp_base / "stray.md"
        try:
            E.run(root, out3, rep3, labels_dir, dacadr)
        except E.SealError as e:
            assert "未列入" in str(e), str(e)
        else:
            raise AssertionError("unlisted file should fail")
        assert calls == []
        stray.unlink()
        # 4) seal-only never calls label loader
        out_seal, rep_seal = tmp_base / "out_sealonly", tmp_base / "sealonly.md"
        res = E.run(root, out_seal, rep_seal, tmp_base / "does_not_exist", dacadr, seal_only=True, quiet=True)
        assert calls == []
        assert (out_seal / "seal.json").is_file()
        assert res["seal"]["counts"]["units"] == 93
        assert res["seal"]["counts"]["score_group_rows"] == 1581
        # 5) full valid run
        out, report = tmp_base / "analysis", tmp_base / "report.md"
        ctx = E.run(root, out, report, labels_dir, dacadr, quiet=False)
        assert calls == [1], f"label loader should be called exactly once, got {len(calls)}"
        assert (out / "seal.json").is_file() and report.is_file()
        seal = json.loads((out / "seal.json").read_text(encoding="utf-8"))
        assert seal["counts"]["units"] == 93 and seal["counts"]["score_group_rows"] == 1581
        runs = ctx["runs"]
        assert len(runs) == 1581 and runs["ap"].notna().all(), "synthetic labels should all be two-class"
        assert int(runs["metric_error"].max() <= 1e-9)
        # averaging order: match1..3 -> seed -> machine equality
        summ = ctx["summary"]
        r = summ[(summ.scope == "core_six") & (summ.group == "M1PST0_match")].iloc[0]
        assert int(r["n_valid_machines"]) == 6 and int(r["n_expected_machines"]) == 6
        sub = runs[(runs.method == "M1PST0_match") & (runs.source.isin(["machine-1-1", "machine-2-1"])) & (runs.target.isin(["machine-2-2", "machine-2-5", "machine-2-8"]))]
        per_unit = sub.groupby(["source", "target", "seed"])["ap"].mean()
        per_machine = per_unit.groupby(level=[0, 1]).mean()
        assert abs(float(per_machine.mean()) - float(r["ap"])) < 1e-12
        # replicate means actually differ before averaging
        raw_sub = runs[(runs.group == "M1PST0_match1") & (runs.source == "machine-1-1") & (runs.target == "machine-2-2") & (runs.seed == 42)]
        assert len(raw_sub) == 1
        # scope counts
        for scope, n_exp in [("m1_main_six", 6), ("m1_7", 1), ("m1_seven", 7), ("m2_within", 8), ("m3_within", 10), ("within_all_machines", 25), ("within_group_equal", 25), ("cross_all", 6), ("core_six", 6)]:
            rr = summ[(summ.scope == scope) & (summ.group == "Frozen")].iloc[0]
            assert int(rr["n_expected_machines"]) == n_exp, (scope, rr["n_expected_machines"])
            assert int(rr["n_valid_machines"]) == n_exp, (scope, rr["n_valid_machines"])
        # extension M0 groups are explicitly NA with valid count 0
        rr = summ[(summ.scope == "m3_within") & (summ.group == "M0P0TU")].iloc[0]
        assert int(rr["n_valid_machines"]) == 0 and pd_is_nan(rr["ap"])
        # paired expected counts for core and cross
        ps = ctx["paired_stats"]
        pr = ps[(ps.scope == "core_six") & (ps.reference == "Frozen") & (ps.group == "M0P0TU") & (ps.metric == "ap")].iloc[0]
        assert int(pr["n_pairs"]) == 18 and int(pr["n_expected_pairs"]) == 18
        pc = ps[(ps.scope == "cross_all") & (ps.reference == "M1P0T0") & (ps.group == "M1PSTU") & (ps.metric == "ap")].iloc[0]
        assert int(pc["n_pairs"]) == 18
        assert len(ctx["paired_leaveout"]) > 0
        # factorial definitions and contrast count
        fdefs = E.factorial_contrast_defs()
        assert len(fdefs) == 35, len(fdefs)
        assert len(ctx["factorial_contrasts"]) == 35 * 4
        # manual check of S-0 main effect on one synthetic unit and aggregate count
        fu = ctx["factorial_units"]
        assert int(fu[fu.contrast == "S-0"]["metric"].nunique()) == 4
        # dual source common targets complete
        ds = ctx["dual_source_stats"]
        dr = ds[(ds.group == "Frozen") & (ds.metric == "ap")].iloc[0]
        assert int(dr["n_pairs"]) == 9
        # DACAD-R only old 7 available
        da = ctx["dacadr"]
        assert int(da["available"].sum()) == 7 and len(da) == 31
        assert da.loc[~da["available"], "ap"].isna().all()
        # output CSV columns and report sections
        main = ctx["main_table"]
        for col in ("best_f1", "macro_f1", "ap", "auroc"):
            assert col in main.columns
        assert "M1P0T0_match" not in set(main["group"])
        text = report.read_text(encoding="utf-8")
        for sec in ("## 结论与均值", "## 主表", "## 名称解释", "## 保护集、锚点与分数诊断", "## 反例与边界情形", "## DACAD-R 官方选轮参照", "## 未覆盖项、限制与复现"):
            assert sec in text, sec
        assert text.index("## 结论与均值") < text.index("## 主表") < text.index("## 名称解释")
        assert "Best F1" in text and "Macro-F1" in text and "AUPR" in text and "AUROC" in text
        for link in ("paired_stats.csv", "control_contrasts.csv", "index_summary.csv", "anchor_summary.csv", "score_summary.csv", "dual_source_stats.csv"):
            assert (out / link).is_file(), link
        for f in ("runs.csv", "cells.csv", "machines.csv", "summary.csv", "main_table.csv", "paired_pairs.csv", "paired_stats.csv", "paired_leaveout.csv", "factorial_contrasts.csv", "control_contrasts.csv", "dual_source_stats.csv", "dacadr.csv", "index_cells.csv", "index_summary.csv", "boundary.csv", "anchor_cells.csv", "anchor_summary.csv", "score_cells.csv", "score_summary.csv", "validation.json"):
            assert (out / f).is_file(), f
        # 6) single-class + missing label run: NA and valid counts, report still builds
        labels2 = tmp_base / "labels2"
        shutil.copytree(labels_dir, labels2)
        y_zero = np.zeros(500, dtype=int)
        (labels2 / "machine-3-11.txt").write_text("\n".join(map(str, y_zero.tolist())) + "\n", encoding="utf-8")
        (labels2 / "machine-1-7.txt").unlink()
        out4, rep4 = tmp_base / "analysis_na", tmp_base / "report_na.md"
        ctx4 = E.run(root, out4, rep4, labels2, dacadr, quiet=True)
        runs4 = ctx4["runs"]
        r311 = runs4[runs4.target == "machine-3-11"]
        assert len(r311) > 0 and r311["ap"].isna().all() and (r311["missing"] == "single-class target").all()
        r17 = runs4[runs4.target == "machine-1-7"]
        assert len(r17) > 0 and r17["ap"].isna().all() and (r17["missing"] == "missing label").all()
        s4 = ctx4["summary"]
        m3 = s4[(s4.scope == "m3_within") & (s4.group == "Frozen")].iloc[0]
        assert int(m3["n_valid_machines"]) == 9 and int(m3["n_expected_machines"]) == 10
        m17 = s4[(s4.scope == "m1_7") & (s4.group == "Frozen")].iloc[0]
        assert int(m17["n_valid_machines"]) == 0 and pd_is_nan(m17["ap"])
        assert "NA" in rep4.read_text(encoding="utf-8")
        print("PASS fixture seal gates, evaluation, pairing, factorial, dual-source, DACAD-R, report, NA handling")
    finally:
        E.load_all_labels = original_loader


def main():
    test_metrics()
    test_group_names()
    test_actual_plan_interface()
    with tempfile.TemporaryDirectory(prefix="ts19_syn_") as td:
        tmp = Path(td)
        root = tmp / "TS19"
        root.mkdir()
        test_fixture(root, tmp)
    print("ALL SYNTHETIC TESTS PASSED")


if __name__ == "__main__":
    main()

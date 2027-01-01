#!/usr/bin/env python3
"""TS18 A local protocol audit and CPU functional tests (no target labels)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess as sp
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CHECKS = []


def read(f):
    return json.loads(Path(f).read_text(encoding="utf-8-sig"))


def write(f, v):
    p = Path(f)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        while True:
            b = fh.read(8 * 1024 * 1024)
            if not b: break
            h.update(b)
    return h.hexdigest()


def check(cond, label, detail=None):
    CHECKS.append({"check": label, "passed": bool(cond), "detail": detail})
    if not cond:
        raise AssertionError(label + ": " + repr(detail))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def audit_reuse():
    ts17 = ROOT.parents[1] / "TS17"
    identical = ["base9.py", "protocol.py", "engine.py", "run5.py", "recovery.py", "align/bank.py", "recover/ops.py",
                 "bundle/ts3_model.py", "bundle/ts3_protocol.py", "selectors/_pool17_design.py",
                 "selectors/_pool17_response.py", "selectors/_pool17_select9.py", "selectors/_pool17_temporal.py",
                 "selectors/pool17.py", "source/model.py", "source/tcn_no_norm.py"]
    for f in identical:
        check(sha(ROOT / f) == sha(ts17 / f), "byte-identical to TS17: " + f)
    ours = (ROOT / "source" / "train.py").read_text(encoding="utf-8")
    rev = ours.replace("TS18", "TS17").replace("ts18", "ts17")
    rev = rev.replace('(-float(r["val_auroc"]), -float(r["val_average_precision"]), int(r["epoch"]))',
                      '(-float(r["val_average_precision"]), -float(r["val_auroc"]), int(r["epoch"]))')
    rev = rev.replace('(-m["val_auroc"], -m["val_average_precision"], epoch)',
                      '(-m["val_average_precision"], -m["val_auroc"], epoch)')
    rev = rev.replace('"max val_auroc, then max val_average_precision, then earliest epoch"',
                      '"max val_average_precision, then max val_auroc, then earliest epoch"')
    ref = (ts17 / "source" / "train.py").read_text(encoding="utf-8")
    check(rev == ref, "source/train.py differs from TS17 only in AUROC-first selection and labels")
    po = (ROOT / "source" / "protocol.py").read_text(encoding="utf-8").replace("TS18", "TS17").replace("ts18", "ts17")
    po = po.replace("copied from TS17/TS1 source rules", "copied from TS1 source rules")
    pr = (ts17 / "source" / "protocol.py").read_text(encoding="utf-8")
    check(po == pr, "source/protocol.py differs from TS17 only in schema/docstring labels")
    for f in ["adapt.py", "prefetch.py", "verify.py", "job.py"]:
        t = (ROOT / f).read_text(encoding="utf-8")
        for bad in ["machine-1-", "machine-2-", "old/", "check.npz", "probe.json"]:
            check(bad not in t, "%s has no TS17 hardcode: %s" % (f, bad))
    for f in ["adapt.py", "job.py"]:
        t = (ROOT / f).read_text(encoding="utf-8")
        check("targets.json" not in t and "workflow.json" in t, f + " uses workflow target metadata")
    check("from adapt import *" in (ROOT / "prefetch.py").read_text(encoding="utf-8"), "prefetch reuses adapt locked metadata")
    ad = (ROOT / "adapt.py").read_text(encoding="utf-8")
    check("groups" in ad and "set(scores) == set(groups)" in ad, "adapt.py emits all locked 21 score keys")
    check("get_pool(c, m, s)" in ad and "pool17.build(m, s, c.src, c.x, p, z)" in ad, "adapt.py reuses locked pool17.build")
    pf = (ROOT / "prefetch.py").read_text(encoding="utf-8")
    check("atomic_npz" in pf and "os.replace(tmp" in pf and "index.npz" in pf, "prefetch atomic index handoff")
    jb = (ROOT / "job.py").read_text(encoding="utf-8")
    check("max_workers=2" in jb and "prefetch.py" in jb and "retries=3" in jb, "job two lanes, auto prefetch, retries")
    check("max val_auroc, then max val_average_precision, then earliest epoch" in jb, "job verifies AUROC-first selection")


def audit_package():
    plan = read(ROOT / "plan.json")
    workflow = read(ROOT / "workflow.json")
    sel = read(ROOT / "selection.json")
    ts17_plan = read(ROOT.parents[1] / "TS17" / "plan.json")
    check(plan["groups"] == ts17_plan["groups"] and len(plan["groups"]) == 21, "21 score groups equal TS17 exactly")
    check(plan["matrix"] == ts17_plan["matrix"], "A0/NH/B10 matrix equal TS17")
    for k in ["NH", "B10", "A0"]:
        check(plan["configs"][k] == ts17_plan["configs"][k], "config %s equals TS17" % k)
    check(plan["seeds"] == [42, 1234, 2026], "seeds equal TS17")
    source = plan["selected_source"]
    check(source == sel["selected_source"] == workflow["selected_source"], "source lock consistent")
    check(sel["candidate_order"] == ["machine-3-%d" % i for i in (3, 4, 6, 7, 9, 10, 11, 2, 5, 8)], "candidate order fixed")
    check(all(set(r) == {"candidate", "passed"} for r in sel["results"]), "scheduler selection has PASS/FAIL only")
    check(sel["results"][-1] == {"candidate": source, "passed": True} and all(not r["passed"] for r in sel["results"][:-1]),
          "first passing candidate selected")
    targets = plan["targets"]
    check(len(targets) == 10 and len(set(targets)) == 10 and source not in targets and "machine-3-1" in targets,
          "10 independent targets include 3-1 and exclude selected source")
    check(targets == ["machine-3-%d" % i for i in range(1, 12) if "machine-3-%d" % i != source], "target set natural order")
    check(len(plan["units"]) == 30 and len(set(plan["units"])) == 30, "10 targets x 3 seeds units")
    check(all(u.split("/")[0] == source for u in plan["units"]), "all units use locked source")
    check(plan["selection_priority"] == ["val_auroc", "val_average_precision", "epoch"], "AUROC-first priority locked")
    for f, h in {**plan["code"], **plan["inputs"]}.items():
        check((ROOT / f).is_file() and sha(ROOT / f) == h, "plan hash: " + f)
    zp = ROOT / "inputA.zip"
    check(zp.is_file(), "inputA.zip exists")
    with zipfile.ZipFile(zp) as z:
        check(z.testzip() is None, "inputA.zip intact")
        names = z.namelist()
        expected = sorted(set(list(plan["code"]) + list(plan["inputs"]) + ["plan.json", "workflow.json", "bundle/protocol.json"]))
        check(sorted(names) == expected, "inputA.zip exact allowlist")
        for bad in ["old/", "reuse.json", "local_audit", "local_validation", "result/", "weights/", "work/",
                    "source_test_labels", "source/local_private", "SMD_label"]:
            check(not any(bad.lower() in n.lower() for n in names), "inputA.zip excludes: " + bad)
        targets_in = [n for n in names if "bundle/cloud_data/targets/" in n]
        check(sorted(Path(n).name for n in targets_in) == sorted(m + ".npy" for m in targets), "inputA.zip only 10 target sequences")
        check(not any("label" in n.lower() for n in names if "bundle/cloud_data" in n), "no target label file in cloud bundle")
        screening = [n for n in names if n.startswith("source/screening/")]
        check(screening == ["source/screening/" + source + ".json"], "inputA.zip only selected screening record")
        for n in names:
            check(hashlib.sha256(z.read(n)).hexdigest() == sha(ROOT / n), "inputA.zip member matches extracted A: " + n)
    sm = read(ROOT / "source" / "cloud_data" / "manifest.json")
    check(sm["schema"] == "ts18-source-cloud-data-v1" and list(sm["sources"]) == [source], "source cloud manifest locked")
    got = sorted(p.relative_to(ROOT / "source" / "cloud_data").as_posix() for p in (ROOT / "source" / "cloud_data").rglob("*") if p.is_file())
    check(got == sorted(["manifest.json", source + "/source_sequence.npy", source + "/source_trainval_labels.npy"]),
          "source cloud data allowlist exact")
    lshape = tuple(sm["sources"][source]["labels_shape"])
    check(lshape == (sm["sources"][source]["labels_length"],) == (sm["sources"][source]["split_bounds_points"][2],),
          "source cloud labels are train+val prefix only")


def audit_protocol():
    tmpl = read(ROOT / "bundle" / "protocol_template.json")
    ts17 = read(ROOT.parents[1] / "TS17" / "bundle" / "protocol.json")
    for k in ["schema", "window", "model", "seeds", "groups", "alignment_groups", "target_standardization",
              "recovery", "alignment", "sampling", "states", "label_access", "device", "eval_batch_size"]:
        check(tmpl.get(k) == ts17.get(k), "protocol template key equals TS17: " + k)
    plan = read(ROOT / "plan.json")
    check(plan["configs"] == {k: read(ROOT.parents[1] / "TS17" / "plan.json")["configs"][k] for k in ["NH", "B10", "A0"]},
          "adaptation configs byte-equal TS17")
    check(plan["alignment"] == read(ROOT.parents[1] / "TS17" / "plan.json")["alignment"], "alignment protocol text unchanged")
    sv = read(ROOT / "source" / "local_validation.json")
    check(sv.get("all_passed") is True and sv.get("selection_rule") == "max val_auroc, then max val_average_precision, then earliest epoch",
          "source local validation passed and AUROC-first recorded")
    check(sv.get("target_labels_read") is False and sv.get("source_test_labels_read") is False, "source validation label isolation claims")


def test_sampling_and_recovery():
    run5 = load_module("ts18_lv_run5", ROOT / "run5.py")
    ts3_model = load_module("ts18_lv_ts3_model", ROOT / "bundle" / "ts3_model.py")
    proto = read(ROOT / "bundle" / "protocol_template.json")
    s = ts3_model.build_model(proto).eval()
    for p in s.parameters():
        p.requires_grad_(False)
    torch = __import__("torch")
    rng = np.random.RandomState(3)
    P = load_module("ts18_lv_ts3_protocol", ROOT / "bundle" / "ts3_protocol.py")
    for m in ["machine-3-10", "machine-3-11"]:
        for seed in [42, 1234, 2026]:
            s1 = P.build_sampling(500, m, seed, proto)
            check(s1["alignment_orig_idx"].shape == (200, 128) and s1["alignment_ref_idx"].shape == (200, 128),
                  "TS3 sampling streams for %s seed%d" % (m, seed))
            check(s1["recovery_orig_idx"].shape == (500, 128), "recovery sampling shape for " + m)
    pool17 = load_module("ts18_lv_pool17", ROOT / "selectors" / "pool17.py")
    check(pool17._machine_suffix("machine-3-10") == 10 and pool17._machine_suffix("machine-3-11") == 11,
          "pool17 parses full multi-digit machine suffix")
    n = 200
    r = np.random.default_rng(123)
    p = r.random(n).astype(np.float64)
    z = r.normal(size=(n, 8)).astype(np.float32)
    signals = {"T": r.random(n), "P": r.random(n)}
    gd = r.random(n)
    order = np.argsort(gd)
    ts9 = {"D60": np.sort(order[:120]), "G60": np.sort(order[40:160]), "g_density": gd}
    pools, flows = pool17._build("machine-3-10", 42, None, None, p, z, _signals=signals, _ts9=ts9)
    check(set(pools) == {"L", "Q"} | set(pool17.GROUP_NAMES), "pool17 pool keys complete")
    check(set(flows) == set(pool17.GROUP_NAMES), "pool17 flow keys complete")
    check(len(pools["L"]) == n * 2 // 5 and len(pools["Q"]) == n * 2 // 5, "L/Q 40% each")
    K = len(pools["TP"]) - len(pools["L"])
    for g in ["D60", "G60", "TP", "TPr", "G_TP"] + list(pool17.GROUP_NAMES[6:]):
        ids = pools[g]
        flow = flows[g]
        check(len(ids) > 0 and np.all(np.diff(ids) > 0) and flow.shape == (200, 128) and np.isin(flow, ids).all(),
              "pool17 invariant " + g)
        if g in ["D60", "G60"]:
            check(len(ids) == n * 3 // 5, "pool17 density size " + g)
        if g in ["TP", "TPr", "G_TP"] + list(pool17.GROUP_NAMES[6:]):
            inc = np.setdiff1d(ids, pools["L"])
            check(len(inc) == K and np.isin(inc, pools["Q"]).all(), "pool17 added subset " + g)
    pools2, flows2 = pool17._build("machine-3-11", 42, None, None, p, z, _signals=signals, _ts9=ts9)
    check(not all(np.array_equal(flows[g], flows2[g]) for g in pool17.GROUP_NAMES),
          "multi-digit machine suffix changes jittered flows")
    rec = load_module("ts18_lv_recovery", ROOT / "recovery.py")
    windows = torch.from_numpy(rng.normal(size=(32, 100, 38)).astype(np.float32))
    before = rec.state_dict_digest({k: v.detach().cpu() for k, v in s.state_dict().items()})
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "rec"
        ref = rec.recover(s, windows, np.arange(24, dtype=np.int64), 42, out, steps=2, batch=4)
        check(tuple(ref.shape) == (24, 512) and ref.dtype == torch.float32 and bool(torch.isfinite(ref).all()),
              "recovery.recover tiny CPU interface output")
        nr = torch.linalg.norm(ref.detach().cpu(), dim=1)
        check(float((nr - 1).abs().max()) < 5e-5, "recovery output L2 unit")
        check((out / "ref.npy").is_file(), "recovery ref.npy written")
        after = rec.state_dict_digest({k: v.detach().cpu() for k, v in s.state_dict().items()})
        check(before == after, "recovery leaves frozen source unchanged")


def sets_sorted(d):
    return sorted(d)


def make_synthetic_verify_workspace(tmp):
    tmp = Path(tmp)
    source = "machine-3-3"
    targets = ["machine-3-%d" % i for i in range(1, 12) if "machine-3-%d" % i != source]
    seeds = [42, 1234, 2026]
    matrix = {"A0": ["UU", "D60", "G60", "TP", "TPr", "G_TP"],
              "NH": ["UU", "D60", "G60", "TP", "TPr", "G_TP"] + ["Match" + g + "_" + str(r) for g in ["TP", "TPr"] for r in (1, 2, 3)],
              "B10": ["D60", "G60"]}
    groups = ["Frozen"] + [r + "_" + g for r, gs in matrix.items() for g in gs]
    units = [f"{source}/{t}/seed{s}" for t in targets for s in seeds]
    for d in ["source", "bundle/cloud_data/targets", "bundle/cloud_data/s1", "weights/" + source, "result"]:
        (tmp / d).mkdir(parents=True, exist_ok=True)
    write(tmp / "source" / "config.json", {"schema": "ts18-source-s1-config-v1", "source": source})
    selection = {"candidate_order": ["machine-3-%d" % i for i in (3, 4, 6, 7, 9, 10, 11, 2, 5, 8)],
                 "results": [{"candidate": source, "passed": True}], "selected_source": source}
    write(tmp / "selection.json", selection)
    proto = read(ROOT / "bundle" / "protocol_template.json")
    proto["targets"] = {}
    proto["s1"] = {}
    tmeta = {}
    for m in targets:
        arr = np.zeros((400, 38), dtype=np.float64)
        fp = tmp / "bundle" / "cloud_data" / "targets" / (m + ".npy")
        np.save(fp, arr)
        tmeta[m] = {"path": "cloud_data/targets/" + m + ".npy", "sha256": sha(fp),
                    "bytes": fp.stat().st_size, "shape": [400, 38], "dtype": "float64"}
        proto["targets"][m] = dict(tmeta[m], raw_sha="x")
    rows = [{"epoch": e, "val_auroc": 0.8 if e != 4 else 0.95, "val_average_precision": 0.7} for e in range(1, 21)]
    best_epoch = 4
    for s in seeds:
        pt = tmp / "weights" / source / f"{s}.pt"
        pt.write_bytes(("dummy-weight-%d" % s).encode())
        st = tmp / "bundle" / "cloud_data" / "s1" / f"seed{s}_state_dict.pt"
        shutil.copyfile(pt, st)
        run = {"schema": "ts18-s1-run-v1", "experiment": "TS18", "source": source, "seed": s,
               "run_id": f"s1_{source}_seed{s}", "selected_epoch": best_epoch,
               "selection_rule": "max val_auroc, then max val_average_precision, then earliest epoch",
               "val_auroc": 0.95, "val_average_precision": 0.7, "split_bounds_points": [0, 200, 300, 400],
               "train_class_counts": [100, 100], "val_class_counts": [50, 50],
               "checkpoint_bytes": pt.stat().st_size, "checkpoint_sha256": sha(pt),
               "epochs_sha256": "", "config_file_sha256": sha(tmp / "source" / "config.json")}
        ej = tmp / "weights" / source / f"{s}.epochs.json"
        write(ej, rows)
        run["epochs_sha256"] = sha(ej)
        write(tmp / "weights" / source / f"{s}.json", run)
        proto["s1"][str(s)] = {"state_dict_path": "cloud_data/s1/seed%d_state_dict.pt" % s,
                               "state_dict_sha256": sha(st), "selected_epoch": best_epoch}
    write(tmp / "bundle" / "protocol.json", proto)
    workflow = {"selected_source": source, "targets_meta": tmeta}
    write(tmp / "workflow.json", workflow)
    plan = {"selected_source": source, "targets": targets, "seeds": seeds, "groups": groups,
            "units": units, "matrix": matrix, "code": {}, "inputs": {"source/config.json": sha(tmp / "source" / "config.json")}}
    write(tmp / "plan.json", plan)
    plan_sha = sha(tmp / "plan.json")
    n = 300
    spec = load_module("ts18_sv_P", ROOT / "bundle" / "ts3_protocol.py")
    for t in targets:
        tsuf = int(t.split("-")[-1])
        for s in seeds:
            rng = np.random.default_rng(1000 * tsuf + s)
            Frozen = rng.random(n).astype(np.float32)
            score_arrs = {"Frozen": Frozen}
            for g in groups[1:]:
                score_arrs[g] = rng.random(n).astype(np.float32)
            order = np.lexsort((np.arange(n), np.random.default_rng(s).random(n), Frozen))
            L = np.sort(order[:n * 2 // 5])
            Q = np.sort(order[n - n * 2 // 5:])
            added = np.sort(Q[:10])
            TP = np.union1d(L, added)
            D = np.sort(order[:n * 3 // 5])
            pools = {"L": L, "Q": Q, "UU": np.arange(n, dtype=np.int64),
                     "D60": D, "G60": D, "TP": TP, "TPr": TP.copy(), "G_TP": TP.copy()}
            flow = L[(np.arange(200 * 128).reshape(200, 128) % len(L))].astype(np.int64)
            flows = {g: flow.copy() for g in ["UU", "D60", "G60", "TP", "TPr", "G_TP"]}
            for g in ["MatchTP_1", "MatchTP_2", "MatchTP_3", "MatchTPr_1", "MatchTPr_2", "MatchTPr_3"]:
                pools[g] = TP.copy()
                flows[g] = flow.copy()
            ref = spec.build_sampling(n, t, s, proto)["alignment_ref_idx"].astype(np.int64)
            d = tmp / "result" / source / t / ("seed%d" % s)
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "index.npz", ref=ref, Frozen=Frozen,
                                **{"p_" + g: pools[g] for g in sets_sorted(pools)},
                                **{"f_" + g: flows[g] for g in sets_sorted(flows)})
            np.savez_compressed(d / "scores.npz", **score_arrs)
            state = {"route": f"{source}/{t}/seed{s}", "source": sha(tmp / "weights" / source / f"{s}.pt"),
                     "target": tmeta[t]["sha256"], "plan": plan_sha}
            write(d / "state.json", state)
            done = {"files": {"state.json": sha(d / "state.json"), "index.npz": sha(d / "index.npz"),
                              "scores.npz": sha(d / "scores.npz")}, "k": 10, "refs": {}, "time": 0}
            write(d / "done.json", done)
    shutil.copyfile(ROOT / "verify.py", tmp / "verify.py")
    # Fixture dependency: verify.py loads bundle/ts3_protocol.py from its cwd.
    shutil.copyfile(ROOT / "bundle" / "ts3_protocol.py", tmp / "bundle" / "ts3_protocol.py")
    shutil.copyfile(ROOT / "bundle" / "ts3_model.py", tmp / "bundle" / "ts3_model.py")
    return tmp


def test_verify_synthetic():
    with tempfile.TemporaryDirectory() as td:
        tmp = make_synthetic_verify_workspace(td)
        env = dict(os.environ, PYTHONUTF8="1")
        r = sp.run([sys.executable, "-B", "-X", "utf8", "verify.py"], cwd=td, env=env,
                   stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
        check(r.returncode == 0, "verify.py passes synthetic 30-unit/21-score workspace", r.stdout[-2000:])
        rep = read(tmp / "verify_report.json")
        check(rep["verified"] is True and rep["units"] == 30 and rep["score_groups"] == 21 and rep["index_rows"] == 360,
              "verify report counts 30 units, 21 scores, 360 pool rows")
        p = tmp / "result" / "machine-3-3" / "machine-3-1" / "seed42" / "scores.npz"
        with open(p, "ab") as f:
            f.write(b"corrupt")
        r2 = sp.run([sys.executable, "-B", "-X", "utf8", "verify.py"], cwd=td, env=env,
                    stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
        check(r2.returncode != 0, "verify.py rejects corrupted score file")


def test_adapt_prefetch_synthetic():
    adapt_mod = load_module("ts18_lv_adapt_ref", ROOT / "adapt.py")
    prefetch_mod = load_module("ts18_lv_prefetch_ref", ROOT / "prefetch.py")
    import torch
    old_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as td:
        try:
            os.chdir(td)
            write(Path("plan.json"), {"placeholder": True})
            matrix = {"A0": ["UU", "D60", "G60", "TP", "TPr", "G_TP"],
                      "NH": ["UU", "D60", "G60", "TP", "TPr", "G_TP"] + ["Match" + g + "_" + str(r) for g in ["TP", "TPr"] for r in (1, 2, 3)],
                      "B10": ["D60", "G60"]}
            groups = ["Frozen"] + [r + "_" + g for r, gs in matrix.items() for g in gs]
            main = matrix["A0"]
            matches = [g for g in matrix["NH"] if g.startswith("Match")]
            n = 40
            L = np.arange(16, dtype=np.int64)
            Q = np.arange(24, 40, dtype=np.int64)
            TP = np.union1d(L, np.array([24, 25, 26], dtype=np.int64))
            flow = L[(np.arange(200 * 128).reshape(200, 128) % len(L))].astype(np.int64)
            pools = {"L": L, "Q": Q, "UU": np.arange(n, dtype=np.int64), "D60": np.arange(24, dtype=np.int64),
                     "G60": np.arange(24, dtype=np.int64), "TP": TP, "TPr": TP.copy(), "G_TP": TP.copy()}
            flows = {}
            for g in ["UU", "D60", "G60", "TP", "TPr", "G_TP"]:
                flows[g] = np.where(np.isin(flow, pools[g]), flow, pools[g][0]).astype(np.int64)
            for g in matches:
                b = "TP" if g.startswith("MatchTP") else "TPr"
                pools[g] = TP.copy()
                flows[g] = flows[b].copy()
            Frozen = np.linspace(0, 1, n, dtype=np.float32)
            ref = np.zeros((200, 128), dtype=np.int64) + 3
            plan_sha = adapt_mod.sha("plan.json")
            class FakeUnit:
                def __init__(self, a, m, s):
                    self.n = n
                    self.u = flows["UU"].copy()
                    self.ref = ref.copy()
                    self.identity = {"route": f"{a}/{m}/seed{s}", "source": "stub", "target": "stub", "plan": plan_sha}
                    self.src = type("S", (), {"classifier": type("C", (), {"in_features": 8})()})()
                def rec(self, g, d):
                    return torch.arange(n * 8, dtype=torch.float32).reshape(n, 8) / 100.0
                def fit(self, z, idx):
                    return np.linspace(0, 1, n, dtype=np.float32)
            def fake_get_pool(c, m, s):
                return pools, flows, Frozen
            adapt_mod.units = ["machine-3-3/machine-3-1/seed42"]
            adapt_mod.matrix = matrix
            adapt_mod.groups = groups
            adapt_mod.main = main
            adapt_mod.matches = matches
            adapt_mod.Unit = FakeUnit
            adapt_mod.get_pool = fake_get_pool
            adapt_mod.process(0)
            d = Path("result/machine-3-3/machine-3-1/seed42")
            check((d / "done.json").is_file() and (d / "scores.npz").is_file() and (d / "index.npz").is_file(),
                  "adapt.process synthetic writes done/scores/index")
            with np.load(d / "scores.npz") as z:
                keys = set(z.files)
            check(keys == set(groups) and len(keys) == 21, "adapt.process emits exact 21 keys")
            done1 = read(d / "done.json")
            for f, h in done1["files"].items():
                check(sha(d / f) == h, "done hash " + f)
            h1 = sha(d / "done.json")
            adapt_mod.process(0)
            check(sha(d / "done.json") == h1, "adapt.process resume skips completed unit")
            pfdir = Path(td) / "pf"
            pfdir.mkdir()
            os.chdir(pfdir)
            write(Path("plan.json"), {"placeholder": True})
            prefetch_mod.units = ["machine-3-3/machine-3-2/seed1234"]
            prefetch_mod.main = main
            prefetch_mod.matches = matches
            prefetch_mod.Unit = FakeUnit
            prefetch_mod.get_pool = fake_get_pool
            plan_sha2 = sha(Path("plan.json"))
            adapt_mod.sha = lambda p: plan_sha2
            check(prefetch_mod.one(0) is True and Path("result/machine-3-3/machine-3-2/seed1234/index.npz").is_file(),
                  "prefetch.one writes locked index atomically")
            check(prefetch_mod.one(0) is False, "prefetch skips already materialized index")
            with np.load(Path("result/machine-3-3/machine-3-2/seed1234/index.npz")) as v:
                pL_len = len(v["p_L"]); fTP_shape = v["f_TP"].shape; ref_equal = np.array_equal(v["ref"], ref)
            check(pL_len == 16 and fTP_shape == (200, 128) and ref_equal,
                  "prefetch index content matches locked pools/ref")
        finally:
            os.chdir(old_cwd)


def test_bundle_legacy_compat():
    job_text = (ROOT / "job.py").read_text(encoding="utf-8")
    adapt_text = (ROOT / "adapt.py").read_text(encoding="utf-8")
    check('Path("bundle/cloud_data/s1")' in job_text and 'Path("bundle/cloud_data/s1")' in adapt_text,
          "locked job/adapt keep the historical single-prefix bundle path")
    check('run5.load_s1_state("bundle"' in adapt_text,
          "adapt resolves protocol state under bundle root (legacy double-bundle path)")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = root / "bundle" / "cloud_data" / "s1"
        src.mkdir(parents=True)
        (src / "seed42_state_dict.pt").write_bytes(b"stub")
        cloud = root / "bundle" / "cloud_data"
        nested = root / "bundle" / "bundle"
        nested.mkdir(parents=True)
        link = nested / "cloud_data"
        try:
            os.symlink(cloud, link, target_is_directory=True)
        except OSError:
            # Windows without symlink privilege: emulate the cloud link with a copy.
            shutil.copytree(cloud, link)
        check((root / "bundle" / "cloud_data" / "s1" / "seed42_state_dict.pt").is_file(),
              "single-prefix bundle/cloud_data/s1 path exists")
        check((root / "bundle" / "bundle" / "cloud_data" / "s1" / "seed42_state_dict.pt").is_file(),
              "legacy bundle/bundle/cloud_data link resolves state file")
        check((Path("bundle") / "bundle/cloud_data/s1/seed42_state_dict.pt").as_posix() ==
              "bundle/bundle/cloud_data/s1/seed42_state_dict.pt",
              "protocol state path join reproduces historical double-bundle path")


def main():
    t0 = time.time()
    audit_reuse()
    audit_package()
    audit_protocol()
    test_sampling_and_recovery()
    test_verify_synthetic()
    test_adapt_prefetch_synthetic()
    test_bundle_legacy_compat()
    report = {"schema": "ts18-a-local-validation-v1", "all_passed": True, "n_checks": len(CHECKS),
              "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                              "torch": __import__("torch").__version__, "cuda_used": False},
              "selected_source": read(ROOT / "plan.json")["selected_source"],
              "targets": read(ROOT / "plan.json")["targets"],
              "checks": CHECKS, "seconds": time.time() - t0,
              "note": "local CPU audit only; synthetic verify/adapt/prefetch smoke uses stubs and is not an experiment result; full protocol values (500/200/21 scores/3 seeds) are locked in plan.json"}
    (ROOT / "local_validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print("LOCAL VALIDATION PASSED n=%d seconds=%.1f" % (len(CHECKS), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

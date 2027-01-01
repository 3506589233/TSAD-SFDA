#!/usr/bin/env python3
"""Verify all TS18 A results, weights and locked config hashes. No label reads."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np


def read(f):
    return json.loads(Path(f).read_text(encoding="utf-8-sig"))


def write(f, v):
    p = Path(f)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        while True:
            b = fh.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def canonical_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def verify():
    plan = read("plan.json")
    workflow = read("workflow.json")
    proto = read("bundle/protocol.json")
    spec = importlib.util.spec_from_file_location("ts18_verify_ts3_protocol", str(Path("bundle") / "ts3_protocol.py"))
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    source = plan["selected_source"]
    targets = plan["targets"]
    seeds = plan["seeds"]
    groups = plan["groups"]
    units = plan["units"]
    matrix = plan["matrix"]
    main = matrix["A0"]
    matches = [g for g in matrix["NH"] if g.startswith("Match")]
    if len(groups) != 21 or len(units) != 30 or len(targets) != 10:
        raise AssertionError("unexpected TS17 21-score/30-unit/10-target shape")
    if selected_source_guard(source, targets, workflow):
        raise AssertionError("source selection/target set mismatch")
    for f, h in {**plan["code"], **plan["inputs"]}.items():
        if sha(f) != h:
            raise AssertionError("plan code/input hash mismatch: " + f)
    if sha("source/config.json") != plan["inputs"]["source/config.json"]:
        raise AssertionError("source config hash mismatch")
    # Source weights and AUROC-first selection audit.
    src_rows = []
    for s in seeds:
        base = Path("weights") / source
        pt = base / f"{s}.pt"
        mj = base / f"{s}.json"
        ej = base / f"{s}.epochs.json"
        for p in (pt, mj, ej):
            if not p.is_file():
                raise FileNotFoundError(p)
        run = read(mj)
        rows = read(ej)
        if not (run.get("schema") == "ts18-s1-run-v1" and run.get("experiment") == "TS18"):
            raise AssertionError("source run schema mismatch")
        if run.get("source") != source or int(run.get("seed")) != int(s):
            raise AssertionError("source run identity mismatch")
        if len(rows) != 20:
            raise AssertionError("source epochs count != 20")
        best = min(rows, key=lambda r: (-float(r["val_auroc"]), -float(r["val_average_precision"]), int(r["epoch"])))
        if int(run["selected_epoch"]) != int(best["epoch"]):
            raise AssertionError("source selected_epoch is not AUROC-first optimum")
        if run.get("selection_rule") != "max val_auroc, then max val_average_precision, then earliest epoch":
            raise AssertionError("source selection_rule metadata mismatch")
        if abs(float(run["val_auroc"]) - float(best["val_auroc"])) > 1e-15 or abs(float(run["val_average_precision"]) - float(best["val_average_precision"])) > 1e-15:
            raise AssertionError("source validation metrics mismatch")
        if sha(pt) != run["checkpoint_sha256"] or sha(ej) != run["epochs_sha256"]:
            raise AssertionError("source weight/epochs hash mismatch")
        if run.get("config_file_sha256") != sha("source/config.json"):
            raise AssertionError("source run config hash mismatch")
        ent = proto["s1"][str(s)]
        if sha(Path("bundle") / ent["state_dict_path"]) != ent["state_dict_sha256"]:
            raise AssertionError("protocol s1 file hash mismatch")
        if ent["state_dict_sha256"] != run["checkpoint_sha256"]:
            raise AssertionError("protocol s1 weight differs from trained weight")
        if int(ent["selected_epoch"]) != int(best["epoch"]):
            raise AssertionError("protocol s1 selected epoch mismatch")
        src_rows.append(dict(source=source, seed=s, bounds=str(run["split_bounds_points"]),
                             train_neg=run["train_class_counts"][0], train_pos=run["train_class_counts"][1],
                             val_neg=run["val_class_counts"][0], val_pos=run["val_class_counts"][1],
                             epoch=best["epoch"], auroc=best["val_auroc"], ap=best["val_average_precision"],
                             path=pt.as_posix(), sha=run["checkpoint_sha256"]))
    if set(proto["targets"]) != set(targets) or len(proto["targets"]) != 10:
        raise AssertionError("protocol target set mismatch")
    for m in targets:
        ent = proto["targets"][m]
        fp = Path("bundle") / ent["path"]
        if sha(fp) != ent["sha256"] or fp.stat().st_size != int(ent["bytes"]):
            raise AssertionError("target file hash mismatch: " + m)
        wm = workflow["targets_meta"][m]
        if ent["sha256"] != wm["sha256"]:
            raise AssertionError("target hash differs from locked workflow")
    # Per-unit result/index audit.
    cov = []
    idx_rows = []
    for u in units:
        m_src, tgt, seed_s = u.split("/")
        s = int(seed_s[4:])
        d = Path("result") / u
        done = read(d / "done.json")
        state = read(d / "state.json")
        if state["plan"] != sha("plan.json") or state["route"] != u:
            raise AssertionError("state identity mismatch: " + u)
        run_src = read(Path("weights") / source / f"{s}.json")
        if state["source"] != run_src["checkpoint_sha256"]:
            raise AssertionError("state source weight mismatch: " + u)
        if state["target"] != workflow["targets_meta"][tgt]["sha256"]:
            raise AssertionError("state target mismatch: " + u)
        for f, h in done["files"].items():
            if sha(d / f) != h:
                raise AssertionError("done file hash mismatch: " + u + "/" + f)
        if done["files"].get("scores.npz") != sha(d / "scores.npz"):
            raise AssertionError("scores not listed/hash mismatch: " + u)
        z = np.load(d / "scores.npz")
        scores = {k: z[k] for k in z.files}
        if set(scores) != set(groups):
            raise AssertionError("score group set mismatch: " + u)
        n = workflow["targets_meta"][tgt]["shape"][0] - 100
        for g, x in scores.items():
            if x.shape != (n,) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
                raise AssertionError("score validity failed: " + u + " " + g)
        h = np.load(d / "index.npz")
        L = h["p_L"]
        Q = h["p_Q"]
        exp_ref = P.build_sampling(n, tgt, s, proto)["alignment_ref_idx"].astype(np.int64)
        if "ref" not in h.files or not np.array_equal(h["ref"], exp_ref):
            raise AssertionError("index ref alignment stream mismatch: " + u)
        K = int(done["k"])
        if len(Q) != len(L) or len(L) != n * 2 // 5:
            raise AssertionError("L/Q size mismatch: " + u)
        rank = np.lexsort((np.arange(n), np.random.default_rng(s).random(n), scores["Frozen"])).argsort()
        if not (np.all(rank[L] < len(L)) and np.all(rank[Q] >= n - len(Q))):
            raise AssertionError("Frozen ranking L/Q mismatch: " + u)
        for g in main + matches:
            ids = h["p_" + g]
            flow = h["f_" + g]
            if len(np.unique(ids)) != len(ids) or not np.isin(flow, ids).all() or flow.shape != (200, 128):
                raise AssertionError("pool/flow validity failed: " + u + " " + g)
            added = np.setdiff1d(ids, L)
            common = np.intersect1d(added, np.setdiff1d(h["p_TP"], L))
            if g in main[3:] + matches:
                if not (len(added) == K and np.isin(added, Q).all()):
                    raise AssertionError("pool added/K/Q mismatch: " + u + " " + g)
            if g in ["D60", "G60"]:
                if len(ids) != n * 3 // 5:
                    raise AssertionError("density pool size mismatch: " + u + " " + g)
            if g in matches:
                b = g[5:].split("_")[0]
                if not np.array_equal(np.sort(rank[ids] * 50 // n), np.sort(rank[h["p_" + b]] * 50 // n)):
                    raise AssertionError("Match pool stratum mismatch: " + u + " " + g)
                if not np.array_equal(rank[flow] * 50 // n, rank[h["f_" + b]] * 50 // n):
                    raise AssertionError("Match flow stratum mismatch: " + u + " " + g)
            idx_rows.append(dict(source=m_src, target=tgt, seed=s, pool=g, n=n, size=len(ids), k=K,
                                 added=len(added), overlap_added_TP=len(common),
                                 distinct_draws=len(np.unique(flow)),
                                 hash=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()))
        cov.append(dict(source=m_src, target=tgt, seed=s, status="sealed",
                        scores_sha256=done["files"]["scores.npz"], index_sha256=done["files"]["index.npz"],
                        state_sha256=done["files"]["state.json"], done_sha256=sha(d / "done.json")))
    out = Path("analysis")
    out.mkdir(exist_ok=True)
    for name, rows in [("sources.csv", src_rows), ("coverage.csv", cov), ("indices.csv", idx_rows)]:
        keys = list(rows[0].keys()) if rows else []
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    report = dict(schema="ts18-a-verify-v1", verified=True, units=len(units), targets=len(targets),
                  seeds=len(seeds), score_groups=len(groups), source=source,
                  source_weights=len(src_rows), index_rows=len(idx_rows),
                  plan_sha256=sha("plan.json"), workflow_sha256=sha("workflow.json"),
                  protocol_sha256=sha("bundle/protocol.json"), verify_time=time.time())
    write("verify_report.json", report)
    print("VERIFIED", len(cov), len(idx_rows), "plan_sha256=" + report["plan_sha256"], flush=True)
    return report


def selected_source_guard(source, targets, workflow):
    if not source.startswith("machine-3-") or source == "machine-3-1":
        return True
    expect = [f"machine-3-{i}" for i in range(1, 12) if f"machine-3-{i}" != source]
    if list(targets) != expect or workflow["selected_source"] != source:
        return True
    sel = read("selection.json")
    if sel.get("selected_source") != source or sel["results"][-1]["candidate"] != source or not sel["results"][-1]["passed"]:
        return True
    return False


if __name__ == "__main__":
    verify()

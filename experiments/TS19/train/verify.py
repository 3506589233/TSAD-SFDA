#!/usr/bin/env python3
"""TS19 result verification and sealing checks (no labels)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from plan19 import parse_group
from protocol19 import array_sha256, file_sha256, read_json, write_json, atomic_npz
from engine19 import branch_u, map_u, random60_pool

INDEX_POOL_KEYS = ["H", "top", "stable", "match1", "match2", "match3", "G60"]


def _unit_dirs(root, plan):
    out = []
    for u in plan["units"]:
        d = Path(root) / "result" / u
        if (d / "done.json").is_file():
            out.append((u, d))
    return out


def verify_unit(root, plan, unit, deep=True):
    root = Path(root)
    source, target, seed_s = unit.split("/")
    seed = int(seed_s[4:])
    d = root / "result" / unit
    done = read_json(d / "done.json")
    if done.get("schema") != "ts19-unit-done-v1" or done.get("unit") != unit:
        raise AssertionError("done schema/unit mismatch: " + unit)
    files = done.get("files", {})
    required = {"scores.npz", "index.npz", "trajectory.jsonl", "state.json", "audit.json", "meta.json"}
    if not required.issubset(files):
        raise AssertionError("done files missing: " + unit)
    for name, h in files.items():
        p = d / name
        if not p.is_file() or file_sha256(p) != h:
            raise AssertionError("done hash mismatch: %s/%s" % (unit, name))
    # no unsealed extra files (except done.json itself)
    cur = {p.name for p in d.iterdir() if p.is_file() and p.name != "done.json"}
    if cur != set(files):
        raise AssertionError("result extra/missing files: " + unit)
    meta = read_json(d / "meta.json")
    if plan.get("_sha256") and meta.get("plan_sha256") != plan.get("_sha256"):
        raise AssertionError("unit meta plan_sha256 mismatch: " + unit)
    raw = np.load(root / "targets" / (target + ".npy"), allow_pickle=False)
    n = int(raw.shape[0]) - int(plan["window"])
    route_meta = plan["route_meta"][source][target]
    groups = route_meta["groups"]
    steps, batch = int(plan["train"]["steps"]), int(plan["train"]["batch"])
    with np.load(d / "scores.npz", allow_pickle=False) as z:
        got_groups = list(z.files)
        if set(got_groups) != set(groups):
            raise AssertionError("scores group set mismatch: %s %r vs %r" % (unit, got_groups, groups))
        scores = {k: np.asarray(z[k]) for k in got_groups}
    for k, a in scores.items():
        if a.shape != (n,) or a.dtype != np.float32 or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
            raise AssertionError("bad score array: %s/%s" % (unit, k))
    with np.load(d / "index.npz", allow_pickle=False) as z:
        idx = {k: np.asarray(z[k]) for k in z.files}
    route_core = bool(route_meta.get("core"))
    old = np.load(_old_path(root, source, target, seed), allow_pickle=False)
    old_g60 = np.sort(np.asarray(old["p_g60"], dtype=np.int64))
    pnames = ("H", "top", "stable", "match1", "match2", "match3")
    need_idx = (INDEX_POOL_KEYS + ["p", "stability", "M_flow", "M_ref", "T_u", "P_u"]
                + ["P_" + p for p in pnames]
                + ["anchor_U", "positive_U", "anchor_G", "positive_G"])
    if route_core:
        for r in range(1, int(plan.get("random60_repeats", 3)) + 1):
            need_idx += ["R%d" % r, "anchor_R%d" % r, "positive_R%d" % r]
    for k in need_idx:
        if k not in idx:
            raise AssertionError("index missing %s: %s" % (k, unit))
    if set(idx) != set(need_idx):
        raise AssertionError("index extra keys: %s %r" % (unit, sorted(set(idx) - set(need_idx))))
    if idx["p"].shape != (n,) or idx["stability"].shape != (n,):
        raise AssertionError("p/stability shape mismatch: " + unit)
    if not np.isfinite(idx["p"]).all() or idx["p"].min() < 0 or idx["p"].max() > 1:
        raise AssertionError("bad p")
    if not np.isfinite(idx["stability"]).all():
        raise AssertionError("bad stability")
    for k in INDEX_POOL_KEYS:
        a = idx[k]
        if a.ndim != 1 or a.dtype != np.int64 or len(a) == 0 or np.any(np.diff(a) <= 0) or a.min() < 0 or a.max() >= n:
            raise AssertionError("bad index pool: %s/%s" % (unit, k))
    k_h = len(idx["H"])
    for k in ("top", "stable", "match1", "match2", "match3"):
        if len(idx[k]) != k_h:
            raise AssertionError("control pool size mismatch: %s/%s" % (unit, k))
    if len(idx["G60"]) != len(old_g60):
        raise AssertionError("G60 size mismatch versus sealed old p_g60: " + unit)
    # pool rule recheck
    p64 = idx["p"].astype(np.float64)
    s64 = idx["stability"].astype(np.float64)
    k_q = (n * int(plan["selector"]["top_frac_num"])) // int(plan["selector"]["top_frac_den"])
    ids = np.arange(n)
    q = np.lexsort((ids, -p64))[:k_q]
    k_expected = max(1, (len(q) * int(plan["selector"]["h_frac_num"])) // int(plan["selector"]["h_frac_den"]))
    if k_h != k_expected:
        raise AssertionError("H size mismatch: " + unit)
    h_exp = np.sort(q[np.lexsort((q, -s64[q]))[:k_h]])
    top_exp = np.sort(ids[np.lexsort((ids, -p64))[:k_h]])
    stable_exp = np.sort(ids[np.lexsort((ids, -s64))[:k_h]])
    if not (np.array_equal(h_exp, idx["H"]) and np.array_equal(top_exp, idx["top"]) and np.array_equal(stable_exp, idx["stable"])):
        raise AssertionError("H/top/stable rule mismatch: " + unit)
    order_asc = np.lexsort((ids, p64))
    rank = np.empty(n, dtype=np.int64); rank[order_asc] = ids
    bins = (rank * int(plan["selector"]["rank_bins"])) // n
    h_mask = np.zeros(n, dtype=bool); h_mask[idx["H"]] = True
    for r in range(1, int(plan["selector"]["match_repeats"]) + 1):
        arr = idx["match%d" % r]
        hb = np.bincount(bins[idx["H"]], minlength=int(plan["selector"]["rank_bins"]))
        mb = np.bincount(bins[arr], minlength=int(plan["selector"]["rank_bins"]))
        if not np.array_equal(hb, mb):
            raise AssertionError("match strata mismatch: %s/match%d" % (unit, r))
    # M streams: actual sealed M target/reference streams.
    if not np.array_equal(idx["M_flow"], np.asarray(old["f_g60"], dtype=np.int64)):
        raise AssertionError("M_flow != old f_g60: " + unit)
    if not np.array_equal(idx["M_ref"], np.asarray(old["ref"], dtype=np.int64)):
        raise AssertionError("M_ref != old ref: " + unit)
    if not np.array_equal(idx["G60"], old_g60):
        raise AssertionError("G60 != old p_g60: " + unit)
    if idx["M_flow"].min() < 0 or idx["M_flow"].max() >= n:
        raise AssertionError("bad M_flow: " + unit)
    if not np.isin(idx["M_flow"], idx["G60"]).all():
        raise AssertionError("M_flow outside G60: " + unit)
    # T/P independent uniform u streams
    for key in ("T_u", "P_u"):
        u = idx[key]
        if u.shape != (steps, batch) or u.dtype != np.float64 or not np.isfinite(u).all() or u.min() < 0.0 or u.max() >= 1.0:
            raise AssertionError("bad %s: %s" % (key, unit))
    if np.array_equal(idx["T_u"], idx["P_u"]):
        raise AssertionError("T_u and P_u are not independent: " + unit)
    t_exp = branch_u(target, seed, steps, batch, "T")
    p_exp = branch_u(target, seed, steps, batch, "P")
    if not np.array_equal(idx["T_u"], t_exp) or not np.array_equal(idx["P_u"], p_exp):
        raise AssertionError("branch u stream rule mismatch: " + unit)
    for pname in pnames:
        exp = map_u(idx[pname], idx["P_u"])
        if idx["P_" + pname].dtype != np.int64 or idx["P_" + pname].shape != (steps, batch) or not np.array_equal(idx["P_" + pname], exp):
            raise AssertionError("P_%s flow rule mismatch: %s" % (pname, unit))
        if not np.isin(idx["P_" + pname], idx[pname]).all():
            raise AssertionError("P_%s flow outside pool: %s" % (pname, unit))
    ids = np.arange(n, dtype=np.int64)
    if not np.array_equal(idx["anchor_U"], map_u(ids, idx["T_u"])):
        raise AssertionError("anchor_U T-u rule mismatch: " + unit)
    if not np.array_equal(idx["anchor_G"], map_u(idx["G60"], idx["T_u"])):
        raise AssertionError("anchor_G T-u rule mismatch: " + unit)
    if route_core:
        for r in range(1, int(plan.get("random60_repeats", 3)) + 1):
            rp_exp = random60_pool(n, target, seed, r, len(idx["G60"]))
            rr = idx["R%d" % r]
            if rr.ndim != 1 or rr.dtype != np.int64 or not np.array_equal(rr, rp_exp):
                raise AssertionError("R%d random pool mismatch: %s" % (r, unit))
            if not np.array_equal(idx["anchor_R%d" % r], map_u(rr, idx["T_u"])):
                raise AssertionError("anchor_R%d T-u rule mismatch: %s" % (r, unit))
    for k in need_idx:
        if k.startswith("anchor_") or k.startswith("positive_"):
            a = idx[k]
            if a.shape != (steps, batch) or a.dtype != np.int64:
                raise AssertionError("bad stream shape %s: %s" % (k, unit))
            if k.startswith("anchor_"):
                if a.min() < 0 or a.max() >= n:
                    raise AssertionError("bad anchor stream %s: %s" % (k, unit))
            else:
                # positive_* are the actual trip19.build pos starts; -1 marks invalid rows.
                if a.min() < -1 or a.max() >= n:
                    raise AssertionError("bad positive stream %s: %s" % (k, unit))
    # trajectory
    rows = [json.loads(x) for x in (d / "trajectory.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    train_groups = [g for g in groups if g not in ("Frozen", "NH_UU", "M1P0T0")]
    if len(rows) != len(train_groups) * steps:
        raise AssertionError("trajectory row count mismatch: %s %d vs %d" % (unit, len(rows), len(train_groups) * steps))
    by_group = {}
    for row in rows:
        g = row["group"]
        by_group.setdefault(g, []).append(row)
        for key in ("loss_total", "grad_norm_total"):
            if not np.isfinite(row[key]):
                raise AssertionError("non-finite " + key)
        sp = parse_group(g)
        if sp["M"] == 1 and row.get("loss_M") is None:
            raise AssertionError("M active but loss_M missing")
        if sp["P"] != "0" and row.get("loss_P") is None:
            raise AssertionError("P active but loss_P missing")
        if sp["T"] != "0":
            if row.get("loss_T") is None or row.get("t_active_fraction") is None:
                raise AssertionError("T active but diagnostics missing")
            if not (0.0 <= row["t_active_fraction"] <= 1.0):
                raise AssertionError("bad t_active_fraction")
            if row.get("t_valid_fraction") is not None and not (0.0 <= row["t_valid_fraction"] <= 1.0):
                raise AssertionError("bad t_valid_fraction")
            if row.get("effective_triplet_fraction") is not None and not (0.0 <= row["effective_triplet_fraction"] <= 1.0):
                raise AssertionError("bad effective_triplet_fraction")
        for k, v in row.items():
            if k.startswith("cos_") and v is not None and not np.isfinite(v):
                raise AssertionError("non-finite cosine")
    for g in train_groups:
        rs = by_group.get(g, [])
        if len(rs) != steps or [int(r["step"]) for r in rs] != list(range(1, steps + 1)):
            raise AssertionError("trajectory group steps mismatch: %s/%s" % (unit, g))
    if deep:
        auc = read_json(d / "audit.json")
        if auc.get("batch_norm_modules"):
            raise AssertionError("BatchNorm present in audit: " + unit)
        if not auc.get("all_dropout_eval", True):
            raise AssertionError("Dropout training mode found: " + unit)
        if auc.get("recoverer_batch_norm_modules"):
            raise AssertionError("recoverer BatchNorm present: " + unit)
        for pool, tm in auc.get("trip", {}).items():
            pos = idx.get("positive_" + pool)
            if pos is not None and tm.get("pos_sha256") and array_sha256(pos) != tm["pos_sha256"]:
                raise AssertionError("index positive_%s is not trip19 pos: %s" % (pool, unit))
        for row in rows:
            if row.get("step") == 1 and row.get("t_three_way_grad_ok") is not None and not row["t_three_way_grad_ok"]:
                raise AssertionError("T three-way gradient path failed: %s/%s" % (unit, row.get("group")))
    return {"unit": unit, "n": n, "groups": len(groups), "trained_groups": len(train_groups),
            "scores_sha256": files["scores.npz"], "index_sha256": files["index.npz"]}


def _old_path(root, source, target, seed):
    return Path(root) / "old" / source / target / ("seed%d.npz" % int(seed))


def verify_all(root, plan, deep=True):
    root = Path(root)
    plan = dict(plan)
    plan["_sha256"] = file_sha256(root / "plan.json")
    results = []
    errors = []
    for u in plan["units"]:
        try:
            results.append(verify_unit(root, plan, u, deep=deep))
        except Exception as exc:
            errors.append({"unit": u, "error": repr(exc)})
    report = {"schema": "ts19-verify-report-v1", "verified": len(errors) == 0,
              "units_total": len(plan["units"]), "units_verified": len(results),
              "errors": errors, "results": results}
    return report


def build_seal(root, plan):
    root = Path(root)
    files = {}
    for p in sorted((root / "result").rglob("*")):
        if p.is_file():
            files[p.relative_to(root).as_posix()] = file_sha256(p)
    for rel in ("plan.json", "input_manifest.json", "precheck/old_example.json", "verify_report.json"):
        p = root / rel
        if p.is_file():
            files[rel] = file_sha256(p)
    seal = {"schema": "ts19-seal-v1", "files": files, "units": list(plan["units"]),
            "plan_sha256": file_sha256(root / "plan.json")}
    write_json(root / "seal.json", seal)
    return seal


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--json-out", default="verify_report.json")
    ap.add_argument("--no-deep", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    plan = read_json(root / "plan.json")
    report = verify_all(root, plan, deep=not args.no_deep)
    out = Path(args.json_out)
    if not out.is_absolute():
        out = root / out
    write_json(out, report)
    print(json.dumps({"verified": report["verified"], "units": report["units_verified"],
                      "errors": report["errors"][:5]}, ensure_ascii=False))
    if not report["verified"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

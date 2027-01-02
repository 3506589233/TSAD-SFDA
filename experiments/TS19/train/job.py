#!/usr/bin/env python3
"""TS19 blind training entry.

Usage (Linux cloud, standalone train directory):
    python job.py --lanes 2

Inputs: targets/*.npy (raw target sequences, no labels), weights/<source>/seed<N>.pt,
old/<source>/<target>/seed<N>.npz (sealed TS17/TS18A Frozen/NH_UU/NH_G60 + cached indices),
code and plan. trip19.py is external at ../trip/trip19.py (or TS19_TRIP19).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess as sp
import sys
import time
from pathlib import Path

from protocol19 import file_sha256, read_json, write_json

ROOT = Path(__file__).resolve().parent
HERE = Path(__file__).resolve().parent
ENV = None


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def make_env():
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", "2"),
                "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    return env


def run_cmd(cmd, logfile, env, root, retries=1):
    logfile = Path(logfile)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(1, int(retries) + 1):
        with open(logfile, "a", encoding="utf-8") as f:
            f.write("\n===== attempt %d %s cmd=%r =====\n" % (attempt, time.strftime("%Y-%m-%d %H:%M:%S"), cmd))
            f.flush()
            rc = sp.call([sys.executable, "-u", *cmd], stdout=f, stderr=sp.STDOUT, env=env, cwd=str(root))
        if rc == 0:
            return
        last = rc
        log("command failed", cmd, "attempt", attempt, "rc", rc)
        time.sleep(min(15, 2 * attempt))
    raise RuntimeError("command failed: %r rc=%s" % (cmd, last))


def verify_inputs(root, plan):
    mpath = root / "input_manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError("input_manifest.json missing")
    man = read_json(mpath)
    for rel, h in man.get("files", {}).items():
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError("input missing: " + rel)
        if file_sha256(p) != h:
            raise AssertionError("input hash mismatch: " + rel)
    return man


def unit_weight(plan, unit):
    s, t, seed_s = unit.split("/")
    rm = plan["route_meta"][s][t]
    return 1 + len([g for g in rm["groups"] if g not in ("Frozen", "NH_UU", "M1P0T0")])


def pending_units(root, plan):
    out = []
    for u in plan["units"]:
        d = root / "result" / u
        if not (d / "done.json").is_file():
            out.append(u)
            continue
        try:
            done = read_json(d / "done.json")
            ok = True
            for f, h in done.get("files", {}).items():
                if not (d / f).is_file() or file_sha256(d / f) != h:
                    ok = False; break
            if not ok:
                out.append(u)
        except Exception:
            out.append(u)
    return out


def partition(plan, units, lanes):
    loads = [0] * lanes
    alloc = {str(i): [] for i in range(lanes)}
    for u in sorted(units, key=lambda x: (-unit_weight(plan, x), x)):
        i = min(range(lanes), key=lambda k: (loads[k], k))
        alloc[str(i)].append(u)
        loads[i] += unit_weight(plan, u) + 2
    return alloc


def main(argv=None):
    ap = argparse.ArgumentParser(description="TS19 blind training entry")
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--skip-precheck", action="store_true")
    ap.add_argument("--no-pack", action="store_true")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--unit", action="append", default=None)
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    os.chdir(root)
    env = make_env()
    plan = read_json(root / "plan.json")
    log("TS19 job start", "root=" + str(root), "lanes", args.lanes,
        "units", len(plan["units"]), "seeds", plan["seeds"])
    verify_inputs(root, plan)
    log("inputs verified; plan", plan["schema"])
    # check external trip19 exists before doing work
    from protocol19 import load_trip19
    trip_mod, trip_path, trip_sha = load_trip19(plan, root)
    log("trip19", trip_path, "sha256", trip_sha)
    if not args.skip_precheck and plan.get("precheck", {}).get("enabled", True):
        pc = root / "precheck" / "old_example.json"
        need = True
        if pc.is_file():
            try:
                old = read_json(pc)
                need = not (old.get("passed") and old.get("plan_sha256") == file_sha256(root / "plan.json"))
            except Exception:
                need = True
        if need:
            run_cmd(["worker.py", "--root", str(root), "--precheck"], "logs/precheck.log", env, root, retries=1)
        old = read_json(pc)
        if not old.get("passed"):
            raise AssertionError("old-example precheck failed")
        log("precheck passed", {k: old.get(k) for k in ("frozen_mae", "nh_g60_mae", "nh_uu_mae")})
    else:
        log("precheck skipped")
    units = plan["units"] if not args.unit else args.unit
    failures = []
    for rnd in range(1, int(args.retries) + 1):
        pend = [u for u in units if u in pending_units(root, plan)]
        if not pend:
            break
        log("round", rnd, "pending", len(pend), "of", len(units))
        alloc = partition(plan, pend, max(1, int(args.lanes)))
        alloc_path = root / "work" / ("alloc_round%d.json" % rnd)
        write_json(alloc_path, alloc)
        procs = []
        for i in range(max(1, int(args.lanes))):
            if not alloc[str(i)]:
                continue
            logfile = f"logs/lane{i}.log"
            Path(logfile).parent.mkdir(parents=True, exist_ok=True)
            f = open(logfile, "a", encoding="utf-8")
            f.write("\n===== lane %d round %d =====\n" % (i, rnd)); f.flush()
            p = sp.Popen([sys.executable, "-u", "worker.py", "--root", str(root), "--lane", str(i),
                          "--alloc", str(alloc_path)], stdout=f, stderr=sp.STDOUT, env=env, cwd=str(root))
            procs.append((i, p, f))
        for i, p, f in procs:
            rc = p.wait()
            f.close()
            log("lane", i, "exit", rc)
            if rc != 0:
                failures.append({"lane": i, "rc": rc, "round": rnd})
        left = pending_units(root, plan)
        if not left:
            break
    left = pending_units(root, plan)
    if left:
        raise RuntimeError("units still incomplete: %r" % (left[:20],))
    log("all units complete", len(units))
    run_cmd(["verify.py", "--root", str(root)], "logs/verify.log", env, root, retries=1)
    report = read_json(root / "verify_report.json")
    if not report.get("verified"):
        raise AssertionError("verify failed: %r" % (report.get("errors", [])[:5],))
    log("verify passed", report["units_verified"], "units")
    if not args.no_pack:
        from verify import build_seal
        from pack import pack_segments
        seal = build_seal(root, plan)
        man = pack_segments(root, plan)
        verified_parts = []
        for rec in man["parts"]:
            if file_sha256(root / "return" / rec["part"]) != rec["sha256"]:
                raise AssertionError("segment hash mismatch: " + rec["part"])
            verified_parts.append(rec["part"])
        write_json(root / "return_report.json", {"schema": "ts19-return-report-v1", "parts": man["parts"],
                                                  "seal_sha256": man["seal_sha256"],
                                                  "seal_files": len(seal["files"])})
        log("sealed", len(seal["files"]), "files; segments", len(man["parts"]), verified_parts)
    return 0


if __name__ == "__main__":
    sys.exit(main())

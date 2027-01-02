#!/usr/bin/env python3
"""TS19 worker: one unit at a time / lane loop / precheck."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from protocol19 import file_sha256, load_trip19, read_json
from engine19 import process_unit, run_precheck


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--precheck", action="store_true")
    ap.add_argument("--lane", type=int, default=None)
    ap.add_argument("--alloc", default=None)
    ap.add_argument("--unit", default=None)
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    plan = read_json(root / "plan.json")
    manifest_path = root / "input_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {"files": {}}
    plan_sha = file_sha256(root / "plan.json")
    trip_mod, trip_path, trip_sha = load_trip19(plan, root)
    dev = os.environ.get("TS19_DEVICE", "").strip()
    if dev:
        device = torch.device(dev)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    threads = int(os.environ.get("OMP_NUM_THREADS", "2"))
    try:
        torch.set_num_threads(threads)
    except Exception:
        pass
    if args.precheck:
        res = run_precheck(root, plan, device, plan_sha)
        log("precheck", json.dumps({k: res.get(k) for k in ("unit", "passed", "frozen_mae", "nh_g60_mae", "nh_uu_mae")}))
        return 0
    units = []
    if args.unit:
        units = [args.unit]
    elif args.lane is not None and args.alloc:
        alloc = read_json(args.alloc)
        units = alloc.get(str(args.lane), alloc.get(str(args.lane), []))
    else:
        raise SystemExit("worker needs --precheck/--unit/--lane")
    failures = []
    for unit in units:
        try:
            log("start", unit)
            res = process_unit(root, plan, unit, device, trip_mod, trip_path, trip_sha,
                               plan_sha, manifest_sha=file_sha256(manifest_path) if manifest_path.is_file() else None)
            log("done", unit, res)
        except Exception as exc:
            log("FAILED", unit, repr(exc))
            traceback.print_exc()
            failures.append({"unit": unit, "error": repr(exc)})
    if failures:
        out = root / "work" / ("failures_lane%s.json" % (args.lane if args.lane is not None else "single"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(failures, ensure_ascii=False, indent=1), encoding="utf-8")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

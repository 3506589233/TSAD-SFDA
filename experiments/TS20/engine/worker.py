#!/usr/bin/env python3
"""One TS20 unit worker process (called by job.py)."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import proto20 as P20
import engine20 as E20
from plan20 import normalize_plan, units_for

def choose_device(name):
    if name in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA device but CUDA is unavailable")
    return torch.device(name)

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--unit", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    plan_path = Path(args.plan) if args.plan else root / "plan.json"
    if not plan_path.is_absolute():
        plan_path = (root / plan_path).resolve()
    torch.set_num_threads(max(1, int(os.environ.get("TS20_TORCH_THREADS", "2"))))
    norm, _ = normalize_plan(root, plan_path)
    units = units_for(norm, unit_filter=args.unit)
    exact = [u for u in units if u["id"] == args.unit]
    if len(exact) != 1:
        raise ValueError("unit not uniquely found: " + args.unit)
    dev = choose_device(args.device)
    t0 = time.time()
    res = E20.process_unit(root, norm, exact[0], device=dev, progress=None)
    print("[job-worker] %s finished in %.1fs: %r" % (args.unit, time.time() - t0, res), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

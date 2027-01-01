#!/usr/bin/env python3
"""TS18-B cloud entry: python job.py formal | python job.py oracle.

Both modes are resumable per unit, retry failed units up to three times and
write deterministic per-unit records followed by a sealed archive.  Oracle
requires a sealed formal.zip (after formal seal) and oracle_pools/<target>.npy.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import torch

import engine_b as E

ROOT = Path(__file__).resolve().parent


def _device():
    name = os.environ.get("TS18B_DEVICE", "").strip()
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _log(msg):
    print(time.strftime("[%H:%M:%S]") + " " + str(msg), flush=True)


def _run_one(mode, unit, device, cfg, side, oracle_dir=None, attempts=3):
    for trial in range(1, int(attempts) + 1):
        try:
            if E.unit_is_done(ROOT, mode, unit, cfg, side):
                return {"unit": unit, "skipped": True}
            t0 = time.time()
            torch.set_num_threads(2)
            _log(f"{mode} {unit} start trial={trial} device={device}")
            if mode == "formal":
                out = E.process_formal_unit(ROOT, cfg, side, unit, device, progress=_log)
            else:
                out = E.process_oracle_unit(ROOT, cfg, side, unit, device, oracle_dir, progress=_log)
            _log(f"{mode} {unit} done in {time.time() - t0:.1f}s")
            return out
        except Exception as exc:
            _log(f"{mode} {unit} trial={trial} FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            d = E._unit_paths(ROOT, mode, unit)
            if d.exists() and not E.unit_is_done(ROOT, mode, unit, cfg, side):
                shutil.rmtree(d, ignore_errors=True)
            if trial < int(attempts):
                time.sleep(min(8.0, 1.5 * trial))
            else:
                raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["formal", "oracle"])
    ap.add_argument("--lanes", type=int, default=int(os.environ.get("TS18B_LANES", "2")))
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--only-unit", default=os.environ.get("TS18B_ONLY_UNIT", ""))
    args = ap.parse_args()
    mode = args.mode
    lanes = max(1, int(args.lanes))
    t_start = time.time()
    cfg, side = E.load_config(ROOT)
    E.verify_input_files(ROOT, cfg)
    _log(f"TS18-B {mode}: config={side['config_sha256']} lanes={lanes}")
    _log("precheck_core start")
    pre = E.precheck_core(ROOT)
    E.write_json(ROOT / mode / "precheck_core.json", pre)
    _log(f"precheck_core ok units={pre['n_units']}")

    extra = {}
    oracle_dir = None
    if mode == "oracle":
        if os.environ.get("TS18B_ALLOW_ORACLE_TEST") != "1":
            extra["formal_seal"] = E.verify_formal_seal(ROOT, cfg, side)
            _log("formal seal verified")
        oracle_dir = ROOT / cfg["oracle"]["pool_dir"]
        for tgt in E.TARGETS:
            n = int(cfg["inputs"]["targets"][tgt]["n_windows"])
            a, meta = E.load_oracle_pool(oracle_dir / (tgt + ".npy"), n)
            _log(f"oracle pool {tgt}: {a.size} starts sha={meta['sha256'][:12]}")

    units = list(E.UNIT_ORDER)
    if args.only_unit:
        if args.only_unit not in units:
            raise ValueError("unknown unit " + args.only_unit)
        units = [args.only_unit]
    pending = [u for u in units if not E.unit_is_done(ROOT, mode, u, cfg, side)]
    _log(f"{mode}: total={len(units)} done={len(units) - len(pending)} pending={len(pending)}")
    failures = []
    if pending:
        with cf.ThreadPoolExecutor(max_workers=min(lanes, len(pending))) as ex:
            futures = {
                ex.submit(_run_one, mode, u, _device(), cfg, side, oracle_dir, args.attempts): u
                for u in pending
            }
            for fut in cf.as_completed(futures):
                u = futures[fut]
                try:
                    fut.result()
                except Exception as exc:
                    failures.append({"unit": u, "error": f"{type(exc).__name__}: {exc}"})
                    _log(f"{mode} {u} permanently failed: {exc}")
    if failures:
        E.write_json(ROOT / mode / "failures.json", {"mode": mode, "failures": failures, "time": time.time()})
        _log(f"{mode} completed with {len(failures)} failed units; rerun to resume")
        sys.exit(1)
    if args.only_unit and len(pending) == 1:
        _log("single-unit mode done; skipping archive finalization")
        return
    if not all(E.unit_is_done(ROOT, mode, u, cfg, side) for u in E.UNIT_ORDER):
        _log(f"{mode} has units outside --only-unit not yet complete; skipping archive")
        return
    extra["elapsed_seconds"] = round(time.time() - t_start, 3)
    extra["device"] = str(_device())
    if mode == "oracle":
        extra["oracle_pool_dir"] = str(oracle_dir)
    sealed = E.finalize_mode(ROOT, mode, cfg, side, extra_summary=extra)
    _log(f"SEALED {mode}.zip sha256={sealed['sha256']} bytes={sealed['bytes']} elapsed={extra['elapsed_seconds']}s")


if __name__ == "__main__":
    main()

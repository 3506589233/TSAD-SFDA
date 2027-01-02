#!/usr/bin/env python3
"""TS20 adaptation entry: python engine/job.py --lanes 3 (from TS20 root)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import proto20 as P20
import engine20 as E20
from plan20 import normalize_plan, units_for, task_sha256

def preflight(root, norm, units):
    missing = []
    errors = []
    for u in units:
        task = u["task"]
        raw = E20.raw_path(root, task)
        w = E20.weight_path(root, task, u["seed"])
        if not raw.is_file():
            missing.append(str(raw.relative_to(root)))
            continue
        if not w.is_file():
            missing.append(str(w.relative_to(root)))
            continue
        try:
            arr = __import__("numpy").load(raw, mmap_mode="r", allow_pickle=False)
            if arr.ndim != 2:
                errors.append("input not 2D: " + str(raw))
            ch = int(task["channels"]) if task.get("channels") is not None else int(arr.shape[1])
            if int(arr.shape[1]) != ch:
                errors.append("input channels %d != %d: %s" % (arr.shape[1], ch, raw))
            if ch not in (38, 20, 55):
                errors.append("unsupported channels %d: %s" % (ch, raw))
            if int(arr.shape[0]) <= P20.WINDOW:
                errors.append("target too short: " + str(raw))
            mapping = norm.get("mapping", {}).get(task["dataset"] + "/" + task["target"])
            if isinstance(mapping, dict):
                if "shape" in mapping and list(mapping["shape"]) != [int(x) for x in arr.shape]:
                    errors.append("mapping shape mismatch: " + task["dataset"] + "/" + task["target"])
                if "windows" in mapping and int(mapping["windows"]) != int(arr.shape[0]) - P20.WINDOW:
                    errors.append("mapping windows mismatch: " + task["dataset"] + "/" + task["target"])
        except Exception as exc:
            errors.append("input check failed %s: %r" % (raw, exc))
        if u["seed"] < 0:
            errors.append("negative seed")
    return {"ok": not missing and not errors, "missing": sorted(set(missing)), "errors": errors}

def run_unit(root, plan_path, unit_id, device):
    cmd = [sys.executable, "-B", "-X", "utf8", str(HERE / "worker.py"),
           "--root", str(root), "--plan", str(plan_path), "--unit", unit_id, "--device", device]
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    return subprocess.Popen(cmd, cwd=str(root), env=env)

def main(argv=None):
    ap = argparse.ArgumentParser(description="TS20 blind adaptation runner")
    ap.add_argument("--lanes", type=int, default=1, help="parallel unit worker processes (cloud 24GB: 2-3)")
    ap.add_argument("--dataset", default=None, help="comma-separated dataset filter, e.g. SMD or Boiler,MSL")
    ap.add_argument("--unit", default=None, help="unit id substring or exact dataset/source/target/seedN")
    ap.add_argument("--plan", default=None, help="plan path (default ROOT/plan.json)")
    ap.add_argument("--root", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--device", default=os.environ.get("TS20_DEVICE", "auto"))
    ap.add_argument("--verify-only", action="store_true", help="verify existing done units without training")
    ap.add_argument("--selftest", action="store_true", help="run local no-label synthetic/unit tests and exit")
    ap.add_argument("--retries", type=int, default=1, help="retries for failed unit worker")
    ap.add_argument("--allow-missing", action="store_true", help="skip units whose input/weight file is missing")
    args = ap.parse_args(argv)
    if args.selftest:
        import selftest
        return selftest.main()
    root = Path(args.root).resolve() if args.root else ROOT.resolve()
    plan_path = Path(args.plan) if args.plan else root / "plan.json"
    if not plan_path.is_absolute():
        plan_path = (root / plan_path).resolve()
    norm, _ = normalize_plan(root, plan_path)
    units = units_for(norm, dataset_filter=args.dataset, unit_filter=args.unit)
    if not units:
        print("[job] no units selected", flush=True)
        return 2
    if args.verify_only:
        bad = []
        for u in units:
            res = E20.verify_unit_result(root, norm, u["task"], u["seed"], require_done=True, deep=True)
            print("[verify] %s %s %s" % ("OK" if res["ok"] else "FAIL", u["id"], "" if res["ok"] else res["errors"]), flush=True)
            if not res["ok"]:
                bad.append(u["id"])
        print("[verify] total=%d bad=%d" % (len(units), len(bad)), flush=True)
        return 0 if not bad else 1
    pre = preflight(root, norm, units)
    if not pre["ok"]:
        print("[job] preflight failed missing=%d errors=%d" % (len(pre["missing"]), len(pre["errors"])), flush=True)
        for m in pre["missing"][:40]:
            print("[job] missing:", m, flush=True)
        for e in pre["errors"][:40]:
            print("[job] error:", e, flush=True)
        if not args.allow_missing:
            return 2
    missing_set = set(pre["missing"])
    if missing_set:
        kept = []
        for u in units:
            t = u["task"]
            if str(E20.raw_path(root, t).relative_to(root)) in missing_set or str(E20.weight_path(root, t, u["seed"]).relative_to(root)) in missing_set:
                continue
            kept.append(u)
        units = kept
    pending = []
    skipped = 0
    for u in units:
        d = E20.result_dir(root, u["id"])
        if (d / "done.json").is_file():
            res = E20.verify_unit_result(root, norm, u["task"], u["seed"], require_done=True, deep=True)
            if not res["ok"]:
                print("[job] existing done invalid for %s: %r" % (u["id"], res["errors"]), flush=True)
                return 1
            skipped += 1
        else:
            pending.append(u["id"])
    print("[job] root=%s dataset=%s selected=%d skip_done=%d pending=%d lanes=%d device=%s" % (
        root, args.dataset or "all", len(units), skipped, len(pending), max(1, args.lanes), args.device), flush=True)
    if not pending:
        print("[job] all selected units already done and verified", flush=True)
        return 0
    lanes = max(1, int(args.lanes))
    retries_left = {uid: max(0, int(args.retries)) for uid in pending}
    active = {}
    done_count = 0
    failed = []
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    def launch(uid):
        logp = log_dir / (uid.replace("/", "__") + ".log")
        f = open(logp, "ab", buffering=0)
        cmd = [sys.executable, "-B", "-X", "utf8", str(HERE / "worker.py"),
               "--root", str(root), "--plan", str(plan_path), "--unit", uid, "--device", args.device]
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        proc = subprocess.Popen(cmd, cwd=str(root), env=env, stdout=f, stderr=subprocess.STDOUT)
        active[uid] = (proc, f, logp)
        print("[job] start %s -> %s" % (uid, logp.relative_to(root).as_posix()), flush=True)
    queue = list(pending)
    while queue or active:
        while queue and len(active) < lanes:
            launch(queue.pop(0))
        finished = []
        for uid, (proc, f, logp) in list(active.items()):
            rc = proc.poll()
            if rc is not None:
                finished.append((uid, rc, f, logp))
        for uid, rc, f, logp in finished:
            f.close()
            active.pop(uid, None)
            u = next(x for x in units if x["id"] == uid)
            if rc == 0:
                res = E20.verify_unit_result(root, norm, u["task"], u["seed"], require_done=True, deep=True)
                if res["ok"]:
                    done_count += 1
                    print("[job] done %s (verified, %d/%d)" % (uid, done_count, len(pending)), flush=True)
                else:
                    print("[job] worker exited 0 but verification failed for %s: %r" % (uid, res["errors"]), flush=True)
                    rc = 1
            if rc != 0:
                tail = ""
                try:
                    lines = logp.read_text(encoding="utf-8", errors="replace").splitlines()
                    tail = " | ".join(lines[-6:])
                except Exception:
                    pass
                if retries_left.get(uid, 0) > 0:
                    retries_left[uid] -= 1
                    print("[job] retry %s rc=%s log=%s tail=%s" % (uid, rc, logp.name, tail), flush=True)
                    queue.append(uid)
                else:
                    failed.append(uid)
                    print("[job] FAILED %s rc=%s log=%s tail=%s" % (uid, rc, logp.name, tail), flush=True)
        if active:
            time.sleep(0.5)
    ok = done_count == len(pending) and not failed
    print("[job] summary selected=%d skipped_done=%d completed=%d failed=%d" % (
        len(units), skipped, done_count, len(failed)), flush=True)
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())

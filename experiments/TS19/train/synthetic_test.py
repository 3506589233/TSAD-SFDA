#!/usr/bin/env python3
"""CPU synthetic end-to-end test for TS19 (temporary tiny model, stub trip19)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import plan19
from protocol19 import (
    array_sha256, atomic_npy, atomic_npz, build_model_from_cfg, file_sha256, infer_full,
    load_pure_state_dict, np_rng, anomaly_prob, read_json, target_windows_from_raw,
    write_json,
)
from engine19 import fit_m_only, sample_flow, random60_pool
from nh19 import recover_nh_p10


STUB = '''import numpy as np
def _window(z):
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(z, 100, axis=0)[:-1].swapaxes(1, 2), dtype=np.float32)
def build(x, anchors, seed):
    x = np.asarray(x, dtype=np.float32)
    a = x.astype(np.float64)
    n = a.shape[0] - 100
    lo = np.quantile(a, 0.01, axis=0); hi = np.quantile(a, 0.99, axis=0)
    c = np.clip(a, lo, hi)
    wm = c.mean(0); ws = c.std(0); rm = a.mean(0); rs = a.std(0)
    l1 = ws > 1e-8; l2 = (~l1) & (rs > 1e-8)
    mu = np.where(l1, wm, rm); sd = np.where(l1, ws, np.where(l2, rs, 0.0))
    z = np.divide(a - mu, sd, out=np.zeros_like(a), where=sd > 0).astype(np.float32)
    pos = _window(z)
    anchors = np.asarray(anchors, dtype=np.int64)
    s, b = anchors.shape
    neg = np.empty((s, b, 100, 38), dtype=np.float32)
    rng = np.random.RandomState((int(seed) * 1000003 + 17) % (2**31 - 1))
    for i in range(s):
        for j in range(b):
            idx = int(anchors[i, j])
            ch = int(rng.randint(0, 38))
            lo_t = int(rng.randint(0, 80))
            w = a[idx:idx+100].copy()
            w[lo_t:lo_t+10, ch] += 2.5 + 0.1 * (i + j)
            neg[i, j] = np.divide(w - mu, sd, out=np.zeros_like(w), where=sd > 0).astype(np.float32)
    valid = np.ones((s, b), dtype=bool)
    return {"pos": pos, "neg": neg, "stats": {"valid": valid, "kind": 1}}
'''


def make_old_cache(root, plan, source, target, seed, sd):
    n = 80
    rs = np.random.RandomState(1000 + seed)
    raw = rs.normal(size=(n + 100, 38)).astype(np.float64)
    atomic_npy(root / "targets" / (target + ".npy"), raw)
    x_np = target_windows_from_raw(raw)
    x_t = torch.from_numpy(x_np)
    model = build_model_from_cfg(plan["model"], sd)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    logits, z0 = infer_full(model, x_t, torch.device("cpu"), 16)
    p0 = anomaly_prob(logits)
    _, z_nh_t, _ = recover_nh_p10(model, x_t, seed, torch.device("cpu"), plan["nh"])
    z_nh = np.ascontiguousarray(z_nh_t.detach().cpu().numpy(), dtype=np.float32)
    steps, batch = plan["train"]["steps"], plan["train"]["batch"]
    ids = np.arange(n, dtype=np.int64)
    gpool = np.sort(np_rng("synth-g60|%d" % seed).choice(ids, size=(n * 60) // 100, replace=False).astype(np.int64))
    ref = sample_flow(ids, n, steps, batch, "synth-ref|%d" % seed)
    f_uu = sample_flow(ids, n, steps, batch, "synth-uu|%d" % seed)
    f_g = sample_flow(gpool, n, steps, batch, "synth-g|%d" % seed)
    z_nh_t = torch.from_numpy(z_nh)
    nh_g60, _, _ = fit_m_only(plan, sd, x_t, z_nh_t, ref, f_g, torch.device("cpu"), trace=True)
    nh_uu, _, _ = fit_m_only(plan, sd, x_t, z_nh_t, ref, f_uu, torch.device("cpu"), trace=True)
    op = root / "old" / source / target / ("seed%d.npz" % seed)
    op.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(op, frozen=p0.astype(np.float32), nh_uu=nh_uu.astype(np.float32),
                        nh_g60=nh_g60.astype(np.float32), ref=ref, f_uu=f_uu, f_g60=f_g,
                        p_g60=gpool)


def main():
    torch.manual_seed(7)
    tmp = Path(tempfile.mkdtemp(prefix="ts19_synth_"))
    try:
        train = tmp / "train"
        train.mkdir(parents=True)
        for name in ("job.py", "worker.py", "engine19.py", "nh19.py", "protocol19.py",
                     "plan19.py", "verify.py", "pack.py"):
            shutil.copyfile(HERE / name, train / name)
        shutil.copytree(HERE / "lib", train / "lib")
        (tmp / "trip").mkdir()
        shutil.copyfile(HERE.parent / "trip" / "trip19.py", tmp / "trip" / "trip19.py")
        plan = plan19.real_plan()
        routes = {"machine-1-1": ["machine-2-2", "machine-1-2"]}
        plan["routes"] = routes
        plan["sources"] = list(routes)
        plan["seeds"] = [42]
        plan["units"] = plan19.units_for(routes, plan["seeds"])
        plan["route_meta"] = {}
        for s, ts in routes.items():
            plan["route_meta"][s] = {}
            for t in ts:
                core = plan19.is_core(s, t)
                groups = plan19.groups_for(s, t)
                plan["route_meta"][s][t] = {"core": core, "groups": groups,
                                            "units": ["%s/%s/seed42" % (s, t)]}
        plan["all_groups"] = sorted({g for m in plan["route_meta"].values() for r in m.values() for g in r["groups"]})
        plan["model"] = {"num_inputs": 38, "num_classes": 2, "channels": [4, 8],
                         "kernel_size": 2, "dilation_factor": 2, "stride": 1, "dropout": 0.1}
        plan["train"]["steps"] = 2
        plan["train"]["batch"] = 2
        plan["train"]["eval_batch"] = 16
        plan["nh"]["steps"] = 2
        plan["nh"]["batch"] = 2
        plan["precheck"]["unit"] = "machine-1-1/machine-2-2/seed42"
        plan["precheck"]["tolerance_mae"] = 0.001
        plan["pack"]["segment_bytes"] = 4096
        write_json(train / "plan.json", plan)
        # tiny deterministic source weights
        sd = build_model_from_cfg(plan["model"], None).state_dict()
        wp = train / "weights" / "machine-1-1" / "seed42.pt"
        wp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sd, wp)
        for target in routes["machine-1-1"]:
            make_old_cache(train, plan, "machine-1-1", target, 42, sd)
        # manifest of all files in train except manifest itself
        files = {}
        for p in sorted(train.rglob("*")):
            if p.is_file() and p.name != "input_manifest.json":
                files[p.relative_to(train).as_posix()] = file_sha256(p)
        write_json(train / "input_manifest.json", {"schema": "ts19-input-manifest-v1", "files": files})
        env = os.environ.copy()
        env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "2"})
        print("SYNTH_ROOT", train, flush=True)
        r = subprocess.run([sys.executable, "-u", "job.py", "--lanes", "2"], cwd=str(train),
                           env=env, capture_output=True, text=True, timeout=1200)
        print(r.stdout[-6000:])
        print(r.stderr[-4000:])
        if r.returncode != 0:
            for lf in sorted((train / "logs").glob("*.log")):
                print("---", lf.name); print(lf.read_text(encoding="utf-8")[-6000:])
            for tp in sorted((train / "result").rglob("trajectory.jsonl")):
                for line in tp.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    if row.get("step") == 1 and row.get("t_three_way_grad_ok") is False:
                        print("BAD_ROW", row); break
            raise SystemExit("job failed rc=%d" % r.returncode)
        rep = read_json(train / "verify_report.json")
        assert rep["verified"] and rep["units_verified"] == 2
        man = read_json(train / "return" / "manifest.json")
        assert len(man["parts"]) >= 2, man
        # resume test: second run should skip completed units and still succeed
        r2 = subprocess.run([sys.executable, "-u", "job.py", "--lanes", "2"], cwd=str(train),
                            env=env, capture_output=True, text=True, timeout=600)
        print(r2.stdout[-1500:])
        if r2.returncode != 0:
            print(r2.stderr[-3000:])
            raise SystemExit("resume failed")
        # check key outputs
        units = plan["units"]
        for u in units:
            d = train / "result" / u
            done = read_json(d / "done.json")
            assert set(done["files"]) >= {"scores.npz", "index.npz", "trajectory.jsonl"}
            with np.load(d / "scores.npz") as z:
                assert list(z.files) == plan["route_meta"][u.split("/")[0]][u.split("/")[1]]["groups"]
            with np.load(d / "index.npz") as z:
                assert all(k in z.files for k in ("H", "G60", "p", "stability", "anchor_U", "positive_U"))
        audit = read_json(train / "result" / "machine-1-1" / "machine-2-2" / "seed42" / "audit.json")
        assert audit["zero_drift_verified_groups"] == ["M0PST0"] or audit["zero_drift_verified_groups"] == []
        print("SYNTHETIC_OK units", len(units), "parts", len(man["parts"]), "zero_drift", audit["zero_drift_verified_groups"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

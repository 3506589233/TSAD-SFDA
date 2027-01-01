#!/usr/bin/env python3
"""TS18 A cloud job entry.

Run from A after inputA.zip has been extracted here:  python job.py
Flow: verify input hashes/source lock -> train selected source 3 seeds with
2 parallel lanes (AUROC-first) -> build bundle protocol/config hashes ->
auto prefetch indexes + adapt 10 targets x 3 seeds (2 parallel lanes, retry
and resume) -> verify -> seal -> outputA.zip.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path

from pack import build_zip, sha

ROOT = Path(__file__).resolve().parent


def read(f):
    return json.loads(Path(f).read_text(encoding="utf-8-sig"))


def write(f, v):
    p = Path(f)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, flush=True)


ENV = os.environ.copy()
ENV.update({"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})


def run_cmd(cmd, logfile, retries=3):
    logfile = Path(logfile)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(1, int(retries) + 1):
        with open(logfile, "a", encoding="utf-8") as f:
            f.write("\n===== attempt %d %s cmd=%r =====\n" % (attempt, time.strftime("%Y-%m-%d %H:%M:%S"), cmd))
            f.flush()
            rc = sp.call([sys.executable, "-u", *cmd], stdout=f, stderr=sp.STDOUT, env=ENV, cwd=str(ROOT))
        if rc == 0:
            return
        last = rc
        log("retry", cmd, "attempt", attempt, "rc", rc)
        time.sleep(min(20, 2 * attempt))
    raise RuntimeError("command failed after retries: %r rc=%s" % (cmd, last))


def check_cuda():
    probe = ("import torch; assert torch.cuda.is_available(), 'CUDA required'; "
             "p=torch.cuda.get_device_properties(0); "
             "print(torch.__version__, p.name, round(p.total_memory/1024**3,2))")
    out = sp.check_output([sys.executable, "-c", probe], env=ENV, text=True).strip()
    log("CUDA", out, "(target GPU 12GB)")
    return out


def verify_inputs(plan, workflow):
    for f, h in {**plan["code"], **plan["inputs"]}.items():
        if not Path(f).is_file() or sha(f) != h:
            raise AssertionError("input/code hash mismatch: " + f)
    source = plan["selected_source"]
    if source != workflow["selected_source"]:
        raise AssertionError("source lock mismatch")
    sm = read("source/cloud_data/manifest.json")
    if set(sm["sources"]) != {source}:
        raise AssertionError("source cloud manifest exposes other candidates")
    got = sorted(p.relative_to("source/cloud_data").as_posix() for p in Path("source/cloud_data").rglob("*") if p.is_file())
    want = sorted(["manifest.json", source + "/source_sequence.npy", source + "/source_trainval_labels.npy"])
    if got != want:
        raise AssertionError("unexpected source/cloud_data allowlist: %r" % (got,))
    tgot = sorted(p.name for p in Path("bundle/cloud_data/targets").glob("*") if p.is_file())
    twant = sorted(m + ".npy" for m in plan["targets"])
    if tgot != twant:
        raise AssertionError("unexpected target cloud files: %r" % (tgot,))
    sgot = sorted(p.name for p in Path("source/screening").glob("*.json")) if Path("source/screening").exists() else []
    if sgot != [source + ".json"]:
        raise AssertionError("failed-candidate screening reports present in cloud input: %r" % (sgot,))
    for bad in ("source/local_private", "old", "reuse.json"):
        if Path(bad).exists():
            raise AssertionError("unexpected pre-existing tree in input: " + bad)
    sel = read("selection.json")
    if sel["selected_source"] != source or not sel["results"][-1]["passed"]:
        raise AssertionError("selection lock mismatch")
    log("inputs verified", len(plan["code"]), len(plan["inputs"]), "source", source)


def validate_source_run(rd, source, seed):
    rd = Path(rd)
    run = read(rd / "run.json")
    rows = read(rd / "epochs.json")
    if not (run.get("schema") == "ts18-s1-run-v1" and run.get("experiment") == "TS18"):
        raise AssertionError("source run schema mismatch")
    if run.get("source") != source or int(run.get("seed")) != int(seed) or len(rows) != 20:
        raise AssertionError("source run identity/rows mismatch")
    best = min(rows, key=lambda r: (-float(r["val_auroc"]), -float(r["val_average_precision"]), int(r["epoch"])))
    if int(run["selected_epoch"]) != int(best["epoch"]):
        raise AssertionError("selected epoch is not AUROC-first optimum")
    if run.get("selection_rule") != "max val_auroc, then max val_average_precision, then earliest epoch":
        raise AssertionError("selection_rule metadata mismatch")
    if sha(rd / "model.pt") != run["checkpoint_sha256"] or sha(rd / "epochs.json") != run["epochs_sha256"]:
        raise AssertionError("source trained file hash mismatch")
    if run.get("config_file_sha256") != sha("source/config.json"):
        raise AssertionError("source config hash mismatch")
    return run, rows


def ensure_weight(source, seed, logprefix="train"):
    d = Path("source/outputs/s1") / source / f"seed{seed}"
    wd = Path("weights") / source
    pt, mj, ej = wd / f"{seed}.pt", wd / f"{seed}.json", wd / f"{seed}.epochs.json"
    state = Path("bundle/cloud_data/s1") / f"seed{seed}_state_dict.pt"
    if pt.is_file() and mj.is_file() and ej.is_file() and state.is_file():
        run = read(mj)
        if sha(pt) == run.get("checkpoint_sha256") and sha(ej) == run.get("epochs_sha256") and sha(state) == run.get("checkpoint_sha256"):
            return run
    if (d / "run.json").exists():
        try:
            run, _ = validate_source_run(d, source, seed)
        except Exception as exc:
            log("invalid existing source run, moving aside:", exc)
            bad = d.with_name(d.name + ".failed" + str(time.time_ns()))
            d.rename(bad)
            run = None
    else:
        if d.exists():
            bad = d.with_name(d.name + ".failed" + str(time.time_ns()))
            d.rename(bad)
        run = None
    if run is None:
        run_cmd(["source/train.py", "s1", "--source", source, "--seed", str(seed)],
                f"logs/{logprefix}_{seed}.log", retries=3)
        run, _ = validate_source_run(d, source, seed)
    wd.mkdir(parents=True, exist_ok=True)
    state.parent.mkdir(parents=True, exist_ok=True)
    for srcname, dst in [("model.pt", pt), ("run.json", mj), ("epochs.json", ej)]:
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copyfile(d / srcname, tmp)
        os.replace(tmp, dst)
    tmp = state.with_name(state.name + ".tmp")
    shutil.copyfile(d / "model.pt", tmp)
    os.replace(tmp, state)
    if sha(pt) != run["checkpoint_sha256"] or sha(state) != run["checkpoint_sha256"]:
        raise AssertionError("copied source weight hash mismatch")
    log("trained/copied", source, "seed", seed, "selected_epoch", run["selected_epoch"], "AUROC", run["val_auroc"])
    return run


def train_sources(plan):
    source = plan["selected_source"]
    seeds = plan["seeds"]
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(lambda s: ensure_weight(source, s), seeds))
    models = {}
    for p in sorted((Path("weights") / source).glob("*")):
        if p.is_file():
            models[p.as_posix()] = sha(p)
    write("models.json", models)
    log("models.json", len(models), "files")


def state_dict_digest(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        a = t.numpy()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(a.shape)).encode("ascii"))
        h.update(str(a.dtype).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def build_protocol(plan, workflow):
    import torch
    base = read("bundle/protocol_template.json")
    source = plan["selected_source"]
    targets = plan["targets"]
    tmeta = workflow["targets_meta"]
    base["experiment"] = "TS18-A"
    base["title"] = "TS18 A: locked machine-3 source to 10 independent targets (TS17 21 scores)"
    base["seeds"] = plan["seeds"]
    base["targets_order"] = targets
    base["targets"] = {m: {k: tmeta[m][k] for k in ["path", "sha256", "bytes", "shape", "dtype", "raw_sha"]} for m in targets}
    s1 = {}
    for s in plan["seeds"]:
        run = read(Path("weights") / source / f"{s}.json")
        rows = read(Path("weights") / source / f"{s}.epochs.json")
        best = min(rows, key=lambda r: (-float(r["val_auroc"]), -float(r["val_average_precision"]), int(r["epoch"])))
        if int(run["selected_epoch"]) != int(best["epoch"]) or len(rows) != 20:
            raise AssertionError("weight metadata is not AUROC-first 20-epoch run")
        if sha(Path("weights") / source / f"{s}.pt") != run["checkpoint_sha256"]:
            raise AssertionError("weight file hash mismatch")
        path = Path("bundle/cloud_data/s1") / f"seed{s}_state_dict.pt"
        sd = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(sd, dict) or not sd or any(not torch.is_tensor(v) for v in sd.values()):
            raise ValueError("source checkpoint is not a pure tensor state_dict")
        s1[str(s)] = {
            "run_id": run["run_id"],
            "selected_epoch": int(run["selected_epoch"]),
            "state_dict_path": path.as_posix(),
            "state_dict_sha256": sha(path),
            "state_dict_bytes": path.stat().st_size,
            "state_dict_digest": state_dict_digest(sd),
            "source_checkpoint_sha256": run["checkpoint_sha256"],
            "source_checkpoint_bytes": int(run["checkpoint_bytes"]),
            "selection_rule": run["selection_rule"],
            "training": "trained from scratch by TS18/source S1 protocol; validation AUROC first, then AP, then earliest epoch",
        }
    base["s1"] = s1
    base["source_provenance"] = {
        "selected_source": source,
        "plan_sha256": sha("plan.json"),
        "workflow_sha256": sha("workflow.json"),
        "source_config_sha256": sha("source/config.json"),
        "selection_sha256": sha("selection.json"),
        "selection_rule": "max val_auroc, then max val_average_precision, then earliest epoch",
        "note": "targets contain raw sequences only; no target labels in cloud data",
    }
    write("bundle/protocol.json", base)
    models = read("models.json")
    config_hashes = {
        "schema": "ts18-a-config-hashes-v1",
        "plan_sha256": sha("plan.json"),
        "workflow_sha256": sha("workflow.json"),
        "source_config_sha256": sha("source/config.json"),
        "selection_sha256": sha("selection.json"),
        "selected_screening_sha256": sha("source/screening/" + source + ".json"),
        "protocol_sha256": sha("bundle/protocol.json"),
        "models_json_sha256": sha("models.json"),
        "models": models,
        "source_state": {str(s): s1[str(s)]["state_dict_sha256"] for s in plan["seeds"]},
        "targets": {m: workflow["targets_meta"][m]["sha256"] for m in plan["targets"]},
    }
    write("config_hashes.json", config_hashes)
    log("protocol built", len(targets), "targets", len(s1), "seeds", "sha", sha("bundle/protocol.json"))


def verify_done(d):
    d = Path(d)
    done = read(d / "done.json")
    for f, h in done["files"].items():
        if sha(d / f) != h:
            raise AssertionError("done file hash mismatch: " + str(d / f))
    z = np_load_keys(d / "scores.npz")
    plan = read("plan.json")
    if set(z) != set(plan["groups"]):
        raise AssertionError("scores keys mismatch: " + str(d))
    if not (d / "index.npz").is_file() or not (d / "state.json").is_file():
        raise AssertionError("result files missing: " + str(d))
    return done


def np_load_keys(path):
    import numpy as np
    with np.load(path) as z:
        return list(z.files)


def run_adaptation(plan):
    units = plan["units"]
    todo = []
    for i, u in enumerate(units):
        d = Path("result") / u
        if (d / "done.json").exists():
            try:
                verify_done(d)
                continue
            except Exception as exc:
                log("invalid done, will resume", u, exc)
                bad = d / ("done.json.bad" + str(time.time_ns()))
                (d / "done.json").rename(bad)
        todo.append(i)
    log("adapt todo", len(todo), "of", len(units))
    if not todo:
        return
    Path("logs").mkdir(exist_ok=True)
    pf_log = open("logs/prefetch.log", "a", encoding="utf-8")
    pf = sp.Popen([sys.executable, "-u", "prefetch.py"], stdout=pf_log, stderr=sp.STDOUT, env=ENV, cwd=str(ROOT))
    log("auto prefetch started pid", pf.pid)

    def wait_index(i):
        u = units[i]
        d = Path("result") / u
        waited = 0
        while True:
            if (d / "index.npz").exists() or (d / "done.json").exists():
                return
            if pf.poll() is not None:
                break
            time.sleep(2)
            waited += 2
            if waited % 120 == 0:
                log("waiting prefetch index", i, u, "waited", waited)
        log("prefetch not available for", i, "fallback", "pf_rc", pf.poll())
        run_cmd(["prefetch.py", str(i)], f"logs/prefetch_{i}.log", retries=3)
        if not ((d / "index.npz").exists() or (d / "done.json").exists()):
            raise AssertionError("index missing after prefetch fallback: " + u)

    def worker(i):
        wait_index(i)
        d = Path("result") / units[i]
        if (d / "done.json").exists():
            try:
                verify_done(d)
                return
            except Exception:
                bad = d / ("done.json.bad" + str(time.time_ns()))
                (d / "done.json").rename(bad)
        run_cmd(["adapt.py", str(i)], f"logs/lane{i}.log", retries=3)
        verify_done(d)
        log("finished unit", i, units[i])

    failures = []
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(worker, i): i for i in todo}
        for fut in cf.as_completed(futs):
            i = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                failures.append((i, units[i], str(exc)))
                log("FAILED unit", i, units[i], exc)
    try:
        pf.wait(timeout=30)
    except sp.TimeoutExpired:
        pf.terminate()
        pf.wait()
    pf_log.close()
    if failures:
        raise RuntimeError("failed units (resume by rerunning python job.py): %r" % (failures,))
    for u in units:
        verify_done(Path("result") / u)
    log("all units done", len(units))


def seal_and_pack(plan, workflow):
    run_cmd(["verify.py"], "logs/verify.log", retries=2)
    report = read("verify_report.json")
    if not report.get("verified"):
        raise AssertionError("verify report not verified")
    source = plan["selected_source"]
    files = {}
    meta_files = ["plan.json", "workflow.json", "selection.json", "source/config.json",
                  "source/cloud_data/manifest.json",
                  "source/screening/" + source + ".json", "bundle/protocol_template.json",
                  "bundle/protocol.json", "config_hashes.json", "models.json",
                  "verify_report.json", "inputA_manifest.json", "source/local_validation.json"]
    for f in meta_files:
        if Path(f).is_file():
            files[f] = sha(f)
    for f in plan["code"]:
        if Path(f).is_file():
            files[f] = sha(f)
    for p in sorted(Path("weights").rglob("*")):
        if p.is_file():
            files[p.as_posix()] = sha(p)
    for u in plan["units"]:
        d = Path("result") / u
        for p in sorted(d.iterdir()):
            if p.is_file():
                files[p.as_posix()] = sha(p)
    for p in sorted(Path("analysis").glob("*.csv")) if Path("analysis").exists() else []:
        files[p.as_posix()] = sha(p)
    for p in sorted(Path("local_audit").rglob("*")) if Path("local_audit").exists() else []:
        if p.is_file():
            files[p.as_posix()] = sha(p)
    seal = {"schema": "ts18-a-seal-v1", "files": files, "utc": time.time(),
            "selected_source": source, "targets": plan["targets"], "groups": plan["groups"],
            "plan_sha256": sha("plan.json"), "workflow_sha256": sha("workflow.json"),
            "protocol_sha256": sha("bundle/protocol.json"), "models_json_sha256": sha("models.json")}
    write("seal.json", seal)
    members = list(files) + ["seal.json"]
    h = build_zip(ROOT, Path("outputA.zip"), members)
    log("SEALED outputA.zip sha256=" + h, "bytes", Path("outputA.zip").stat().st_size, "members", len(members))
    return h


def main():
    os.chdir(ROOT)
    plan = read("plan.json")
    workflow = read("workflow.json")
    log("TS18 A job start", "source", plan["selected_source"], "targets", len(plan["targets"]),
        "units", len(plan["units"]))
    verify_inputs(plan, workflow)
    check_cuda()
    train_sources(plan)
    build_protocol(plan, workflow)
    run_adaptation(plan)
    seal_and_pack(plan, workflow)
    return 0


if __name__ == "__main__":
    sys.exit(main())

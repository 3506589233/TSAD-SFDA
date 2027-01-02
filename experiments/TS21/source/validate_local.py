#!/usr/bin/env python3
"""Local interface validation for the TS21 source package.

This script NEVER trains a real source, never opens target files, and never
uses the network.  It checks the prepared audit/tensors, exercises the TS20
boundary rules on synthetic labels, and exercises train.py on a tiny synthetic
CPU fixture in a temporary directory (including a parent-plan binding smoke
test and an interrupt/resume interface test).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import prepare21 as P  # noqa: E402
import train as T  # noqa: E402
import torch  # noqa: E402


def sha(path):
    return T.file_sha256(path)


def check_prepared():
    audit = T.read_json(ROOT / "audit.json")
    assert audit["schema"] == "ts21-source-audit-v1"
    assert "selected" in audit
    sel = audit["msl_candidate_selection"]
    assert sel["selected"] == audit["selected"]
    assert audit["known_source_audit_all_ok"] is True
    assert audit["channel_consistency"]["all_consistent"] is True
    assert sel["natural_order"] == sorted([x for x in sel["natural_order"] if x != "F-5"], key=P.natural_key)
    assert "F-5" not in sel["natural_order"]
    for k, meta in audit.get("scripts", {}).items():
        assert sha(ROOT / k) == meta["sha256"], ("script hash changed since audit", k)
    entries = T.read_json(ROOT / "data" / "sources.json")
    assert isinstance(entries, list) and len(entries) == (1 if audit["selected"] is not None else 0)
    if audit["selected"] is not None:
        checked = sel["checked"]
        assert [c["source"] for c in checked] == sel["checked_ids"]
        assert checked[-1]["selected"] is True
        assert all(not c["selected"] for c in checked[:-1])
        assert sel["checked_ids"][-1] == audit["selected"]
        assert len(checked) == audit["selected_rank"] == sel["selected_rank"]
        assert sel["stopped_after_selection"] is True
        assert audit["selected"] not in sel["remaining_after_selection"]
        e = entries[0]
        assert e["dataset"] == "MSL" and str(e["source"]) == audit["selected"]
        assert e["eligible"] is True and e["boundary"]["event_disjoint"] is True
        assert e["boundary"]["shared_event_train_val"] is False
        data = T.load_source_data(ROOT, e)
        assert data["train_windows"].shape[1:] == (100, 55)
        assert data["train_class_counts"][0] > 0 and data["train_class_counts"][1] > 0
        assert data["val_class_counts"][0] > 0 and data["val_class_counts"][1] > 0
        for key, meta in e["tensors"].items():
            p = ROOT / meta["path"]
            assert p.is_file() and sha(p) == meta["sha256"]
            assert p.stat().st_size == meta["bytes"]
        assert audit["outputs"]["sources_json"]["sha256"] == sha(ROOT / "data" / "sources.json")
        assert audit["outputs"]["plan_json"]["sha256"] == sha(ROOT / "plan.json")
    return audit


def check_boundary_rules():
    y = np.zeros(401, dtype=np.int64)
    y[20:81] = 1
    y[370:391] = 1
    b = P.choose_boundary(y, window=100, fraction=(1, 2))
    assert b["chosen_point"] == 200, b
    y2 = np.zeros(401, dtype=np.int64)
    y2[20:81] = 1
    y2[190:211] = 1
    y2[370:391] = 1
    b2 = P.choose_boundary(y2, window=100, fraction=(1, 2))
    assert b2["chosen_point"] == 190, b2
    assert b2["splits_event"] is False and b2["event_disjoint"] is True
    for c in (191, 200, 210):
        assert y2[c - 1] == 1 and y2[c] == 1
    for c in (190, 211):
        assert not (y2[c - 1] == 1 and y2[c] == 1)
    failed = False
    try:
        P.choose_boundary(np.zeros(401, dtype=np.int64), window=100, fraction=(1, 2))
    except ValueError:
        failed = True
    assert failed
    # Closed interval + any-positive window semantics.
    yc = P.build_labels(7, [[1, 3]])
    assert yc.tolist() == [0, 1, 1, 1, 0, 0, 0]
    assert P.positive_intervals(yc) == [[1, 3]]
    yw = np.zeros(120, dtype=np.int64)
    yw[10] = 1
    wl = P.window_labels(yw)
    assert wl.shape == (20,) and int(wl.sum()) == 11  # starts 0..10 contain point 10
    return {"tie_cut": int(b["chosen_point"]), "event_center_cut": int(b2["chosen_point"])}


def check_model():
    assert sha(ROOT / "ts3_model.py") == "a6cbca00cb79175e1d5bb3757c3a8039b8eaacb85752d3031ffcef95e2874db0"
    plan = T.read_json(ROOT / "plan.json")
    proto = T.model_protocol(plan, 55, "MSL")
    model = T.build_ts3_model(proto).eval()
    x = torch.randn(2, 100, 55, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        y = model(x)
    assert tuple(y.shape) == (2, 2) and torch.isfinite(y).all()
    return {"channels": 55, "logit_shape": [2, 2]}


def _fixture_entry(root, x, y, split, source="SYN"):
    sdir = root / "data" / "blind_src" / "MSL" / source
    sdir.mkdir(parents=True, exist_ok=True)
    train_end, val_end = split[1], split[2]
    arrays = {
        "train_x": np.ascontiguousarray(x[:train_end], dtype=np.float64),
        "train_y": np.ascontiguousarray(y[:train_end], dtype=np.int64),
        "val_x": np.ascontiguousarray(x[train_end:val_end], dtype=np.float64),
        "val_y": np.ascontiguousarray(y[train_end:val_end], dtype=np.int64),
    }
    tensors = {}
    for k, arr in arrays.items():
        p = sdir / (k + ".npy")
        np.save(p, arr, allow_pickle=False)
        tensors[k] = {"path": "data/blind_src/MSL/%s/%s.npy" % (source, k),
                      "sha256": sha(p), "bytes": p.stat().st_size,
                      "shape": list(arr.shape), "dtype": str(arr.dtype)}
    elig = P.eligibility_from_segments(arrays["train_y"], arrays["val_y"], 100)
    pc = {"train": P.point_counts(arrays["train_y"]), "val": P.point_counts(arrays["val_y"])}
    boundary = {
        "split": list(split), "chosen_point": split[1], "splits_event": False,
        "inside_event": False, "event_disjoint": True, "shared_event_train_val": False,
        "shared_events_train_val": [], "time_point_disjoint": True,
        "point_overlap_train_val": 0, "window_overlap_train_val": 0,
        "train_window_counts": elig["window_counts"]["train"],
        "val_window_counts": elig["window_counts"]["val"],
    }
    entry = {
        "dataset": "MSL", "source": source, "channels": 55, "split": list(split),
        "window": 100, "stride": 1, "source_points": int(len(x)),
        "point_counts": pc, "window_counts": elig["window_counts"],
        "eligible": True,
        "eligibility": {"eligible": True, "reasons": [], "train_both_classes": True,
                        "val_both_classes": True, "window_counts": elig["window_counts"]},
        "boundary": boundary, "tensors": tensors,
        "source_files": [{"role": "synthetic_fixture", "path": "synthetic", "sha256": "0" * 64}],
    }
    return entry


def _fixture_plan(seeds, source="SYN", split=None):
    return {
        "schema": "ts21-source-plan-selftest-v1", "experiment": "TS21", "stage": "source",
        "parent_plan": "../plan.json", "seeds": list(seeds),
        "sources": [{"dataset": "MSL", "source": source, "channels": 55,
                     "split": list(split or [0, 125, 250]), "eligible": True}],
        "model": {"num_inputs": {"MSL": 55}, "num_classes": 2,
                  "channels": [128, 256, 512], "kernel_size": 7,
                  "dilation_factor": 3, "stride": 1, "dropout": 0.1},
        "training": {"epochs": 20, "batch_size": 128, "eval_batch_size": 256,
                     "optimizer": "Adam", "learning_rate": 1e-4, "weight_decay": 1e-4,
                     "adam_betas": [0.5, 0.99], "seeds": list(seeds)},
    }


def check_synthetic_interface():
    tmp = Path(tempfile.mkdtemp(prefix="ts21_joint_selftest_"))
    try:
        sroot = tmp / "source"
        sroot.mkdir()
        shutil.copyfile(ROOT / "train.py", sroot / "train.py")
        shutil.copyfile(ROOT / "ts3_model.py", sroot / "ts3_model.py")
        rng = np.random.RandomState(2027)
        # Minimal eligible fixture: 2 train windows and 2 validation windows
        # (one normal + one anomaly window on each side).
        x = rng.standard_normal((204, 55)).astype(np.float64)
        y = np.zeros(204, dtype=np.int64)
        y[100] = 1
        y[102] = 1
        split = [0, 102, 204]
        entry = _fixture_entry(sroot, x, y, split)
        (sroot / "data").mkdir(parents=True, exist_ok=True)
        (sroot / "data" / "sources.json").write_text(json.dumps([entry], indent=1), encoding="utf-8")
        (sroot / "plan.json").write_text(json.dumps(_fixture_plan([7], split=split), indent=1), encoding="utf-8")
        # Standalone local plan dry-run via CLI: no training and no weights.
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        r = subprocess.run([sys.executable, "-B", "-X", "utf8", "train.py", "--lanes", "3", "--device", "cpu", "--dry-run"],
                           cwd=str(sroot), capture_output=True, text=True, env=env)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "PLAN BINDING mode=local" in r.stdout and "DRY RUN OK" in r.stdout
        assert not (sroot / "weights").exists()
        # Direct tiny synthetic CPU training through the same run path.
        plan = T.resolve_plan(sroot)
        T.validate_protocol(plan)
        entry_live = T.read_json(sroot / "data" / "sources.json")[0]
        data = T.load_source_data(sroot, entry_live)
        meta = T.train_one_run(sroot, plan, entry_live, data, 7, torch.device("cpu"), epochs=2)
        for k in ("pt", "json", "epochs", "log"):
            assert (sroot / "weights" / "MSL" / "SYN" / ("seed7" + {"pt": ".pt", "json": ".json", "epochs": ".epochs.json", "log": ".log"}[k])).is_file()
        assert meta["checkpoint_path"] == "weights/MSL/SYN/seed7.pt"
        assert meta["plan_binding"]["mode"] == "local"
        assert meta["log_sha256"] == sha(sroot / "weights" / "MSL" / "SYN" / "seed7.log")
        sd = T.load_pure_state_dict(sroot / "weights" / "MSL" / "SYN" / "seed7.pt")
        assert set(sd.keys()) == set(T.build_ts3_model(T.model_protocol(plan, 55, "MSL")).state_dict().keys())
        log_before = sha(sroot / "weights" / "MSL" / "SYN" / "seed7.log")
        meta2 = T.train_one_run(sroot, plan, entry_live, data, 7, torch.device("cpu"), epochs=2)
        assert meta2["checkpoint_sha256"] == meta["checkpoint_sha256"]
        assert sha(sroot / "weights" / "MSL" / "SYN" / "seed7.log") == log_before
        # Interrupt/resume interface on a second seed (synthetic only).
        interrupted = False
        try:
            T.train_one_run(sroot, plan, entry_live, data, 8, torch.device("cpu"), epochs=2, stop_after_epoch=1)
        except T.SimulatedInterrupt:
            interrupted = True
        assert interrupted
        assert (sroot / "weights" / "MSL" / "SYN" / "seed8.resume.pt").is_file()
        meta8 = T.train_one_run(sroot, plan, entry_live, data, 8, torch.device("cpu"), epochs=2)
        assert meta8["completed"] is True and not (sroot / "weights" / "MSL" / "SYN" / "seed8.resume.pt").exists()
        # Parent plan binding smoke test: ../plan.json becomes authoritative.
        parent_plan = _fixture_plan([123], source="SYN", split=split)
        (tmp / "plan.json").write_text(json.dumps(parent_plan, indent=1), encoding="utf-8")
        r2 = subprocess.run([sys.executable, "-B", "-X", "utf8", "train.py", "--lanes", "3", "--device", "cpu", "--dry-run"],
                            cwd=str(sroot), capture_output=True, text=True, env=env)
        assert r2.returncode == 0, (r2.returncode, r2.stdout, r2.stderr)
        assert "PLAN BINDING mode=parent" in r2.stdout and "DRY RUN OK" in r2.stdout
        assert "runs=1" in r2.stdout and "seed123.pt" in r2.stdout
        plan_parent, entries_parent, seeds_parent, binding_parent = T.load_plan_bundle(sroot)
        assert binding_parent["mode"] == "parent" and seeds_parent == [123]
        assert binding_parent["sha256"] == sha(tmp / "plan.json")
        return {"synthetic_source": "SYN", "epochs_tested": 2, "skipped_completed": True,
                "interrupt_resume": True, "parent_plan_binding": True,
                "standalone_local_binding": True}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_synthetic_cli_lanes():
    """Cloud-command shape smoke test: parent plan binding + --lanes 2 spawn on a tiny synthetic CPU fixture."""
    tmp = Path(tempfile.mkdtemp(prefix="ts21_lanes_selftest_"))
    try:
        sroot = tmp / "source"
        sroot.mkdir()
        shutil.copyfile(ROOT / "train.py", sroot / "train.py")
        shutil.copyfile(ROOT / "ts3_model.py", sroot / "ts3_model.py")
        rng = np.random.RandomState(4242)
        # Minimal eligible fixture for the 20-epoch spawn/lanes smoke test.
        x = rng.standard_normal((204, 55)).astype(np.float64)
        y = np.zeros(204, dtype=np.int64)
        y[100] = 1
        y[102] = 1
        split = [0, 102, 204]
        entry = _fixture_entry(sroot, x, y, split, source="SYN2")
        (sroot / "data").mkdir(parents=True, exist_ok=True)
        (sroot / "data" / "sources.json").write_text(json.dumps([entry], indent=1), encoding="utf-8")
        (sroot / "plan.json").write_text(json.dumps(_fixture_plan([7], source="SYN2", split=split), indent=1), encoding="utf-8")
        parent = _fixture_plan([42, 1234], source="SYN2", split=split)
        (tmp / "plan.json").write_text(json.dumps(parent, indent=1), encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        cmd = [sys.executable, "-B", "-X", "utf8", "train.py", "--lanes", "2", "--device", "cpu"]
        for attempt in range(3):
            r = subprocess.run(cmd, cwd=str(sroot), capture_output=True, text=True, env=env, timeout=600)
            if r.returncode == 0:
                break
            transient = ("WinError 5" in r.stderr or "WinError 5" in r.stdout
                         or "PermissionError" in r.stderr)
            if not transient or attempt == 2:
                break
        assert r.returncode == 0, (r.returncode, r.stdout[-3000:], r.stderr[-3000:])
        assert "PLAN BINDING mode=parent" in r.stdout
        assert (sroot / "weights" / "manifest.json").is_file()
        manifest = T.read_json(sroot / "weights" / "manifest.json")
        assert manifest["schema"] == T.SCHEMA_MANIFEST and manifest["completed"] is True
        assert len(manifest["runs"]) == 2 and manifest["plan_binding"]["mode"] == "parent"
        assert manifest["plan_binding"]["sha256"] == sha(tmp / "plan.json")
        for seed in (42, 1234):
            paths = T.run_paths(sroot, "MSL", "SYN2", seed)
            assert paths["pt"].is_file() and paths["json"].is_file() and paths["epochs"].is_file() and paths["log"].is_file()
            assert not paths["resume"].exists()
            meta = T.read_json(paths["json"])
            assert meta["schema"] == T.SCHEMA_RUN and meta["completed"] is True and meta["epochs"] == 20
            assert meta["plan_binding"]["mode"] == "parent"
            assert meta["checkpoint_sha256"] == sha(paths["pt"]) and meta["log_sha256"] == sha(paths["log"])
            assert len(T.read_json(paths["epochs"])) == 20
        before = sha(sroot / "weights" / "manifest.json")
        r2 = subprocess.run([sys.executable, "-B", "-X", "utf8", "train.py", "--lanes", "2", "--device", "cpu"],
                            cwd=str(sroot), capture_output=True, text=True, env=env, timeout=600)
        assert r2.returncode == 0, (r2.returncode, r2.stdout[-3000:], r2.stderr[-3000:])
        assert r2.stdout.count("SKIP ") >= 2
        return {"synthetic_source": "SYN2", "lanes": 2, "epochs": 20, "runs": 2,
                "parent_plan_bound_in_cli": True, "manifest_written": True,
                "completed_runs_skipped_on_rerun": True, "manifest_sha_before_rerun": before}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_cli_dry_run_real():
    # Dry-run only: verifies the actual prepared source and prints expected paths; no weights written.
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([sys.executable, "-B", "-X", "utf8", "train.py", "--lanes", "3", "--device", "cpu", "--dry-run"],
                       cwd=str(ROOT), capture_output=True, text=True, env=env)
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
    assert "SOURCE READY MSL/" in r.stdout and "DRY RUN OK" in r.stdout
    assert not (ROOT / "weights").exists(), "dry-run must not create weights"
    return {"dry_run_exit": 0, "weights_created": False}


def main():
    out = {"schema": "ts21-local-validation-v1", "experiment": "TS21", "stage": "source",
           "real_training_performed": False, "checks": {}}
    audit = check_prepared()
    out["checks"]["prepared"] = {"ok": True, "selected": audit["selected"],
                                 "checked_ids": audit["msl_candidate_selection"]["checked_ids"]}
    out["checks"]["boundary_rules"] = {"ok": True, **check_boundary_rules()}
    out["checks"]["model"] = {"ok": True, **check_model()}
    out["checks"]["synthetic_interface"] = {"ok": True, **check_synthetic_interface()}
    out["checks"]["synthetic_cli_lanes_parent"] = {"ok": True, **check_synthetic_cli_lanes()}
    out["checks"]["real_cli_dry_run"] = {"ok": True, **check_cli_dry_run_real()}
    out["files"] = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p)
                    for p in [ROOT / "prepare21.py", ROOT / "train.py", ROOT / "ts3_model.py",
                              ROOT / "plan.json", ROOT / "audit.json", ROOT / "data" / "sources.json"]}
    out_path = ROOT / "local_validation.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

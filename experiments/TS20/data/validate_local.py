#!/usr/bin/env python3
"""Local validation for TS20 new-domain source preparation and S1 training.

Uses only allowed prepared source tensors/metadata plus synthetic fixtures;
never opens target sequences or target labels, never uses the network.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path(__file__).resolve().parent
TS20_ROOT = DATA_DIR.parent
EXPERIMENTS_DIR = TS20_ROOT.parent
TS19_MODEL_FILE = EXPERIMENTS_DIR / "TS19" / "train" / "lib" / "ts3_model.py"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

import prepare as P  # noqa: E402
import train as T  # noqa: E402


def sha(path):
    return T.file_sha256(path)


def check_real_sources(checks):
    entries = T.read_json(DATA_DIR / "sources.json")
    expected = [("Boiler", "1"), ("Boiler", "2"), ("Boiler", "3"), ("MSL", "F-5")]
    actual = [(e["dataset"], str(e["source"])) for e in entries]
    assert actual == expected, actual
    expected_splits = {
        ("Boiler", "1"): [0, 52210, 72096],
        ("Boiler", "2"): [0, 56570, 70712],
        ("Boiler", "3"): [0, 8179, 17926],
        ("MSL", "F-5"): [0, 3625, 3922],
    }
    summary = []
    for e in entries:
        key = (e["dataset"], str(e["source"]))
        assert e["split"] == expected_splits[key], (key, e["split"])
        assert e["eligible"] is True
        assert e["channels"] == (20 if key[0] == "Boiler" else 55)
        data = T.load_source_data(TS20_ROOT, e)
        full_y = np.concatenate((data["train_labels"], data["val_labels"]))
        split = e["split"]
        # Reconstruct exported point labels and check window counts/metadata again.
        train_x = np.load(TS20_ROOT / e["tensors"]["train_x"]["path"], allow_pickle=False)
        val_x = np.load(TS20_ROOT / e["tensors"]["val_x"]["path"], allow_pickle=False)
        train_y = np.load(TS20_ROOT / e["tensors"]["train_y"]["path"], allow_pickle=False)
        val_y = np.load(TS20_ROOT / e["tensors"]["val_y"]["path"], allow_pickle=False)
        assert train_x.shape == (split[1], e["channels"])
        assert val_x.shape == (split[2] - split[1], e["channels"])
        assert train_y.shape == (split[1],) and val_y.shape == (split[2] - split[1],)
        full = np.concatenate((train_y, val_y))
        intervals = P.positive_intervals(full)
        if key[0] == "Boiler":
            assert e["boundary"]["event_disjoint"] is True and e["boundary"]["splits_event"] is False
            assert not (full[split[1] - 1] == 1 and full[split[1]] == 1)
            assert not [iv for iv in intervals if iv[0] < split[1] <= iv[1]]
        else:
            assert e["boundary"]["event_disjoint"] is False and e["boundary"]["shared_event_train_val"] is True
            assert full[split[1] - 1] == 1 and full[split[1]] == 1
            assert intervals == [[3550, 3700]]
            assert split[1] == 3625
            assert e["source_format"]["anomaly_intervals_closed"] == [[3550, 3700]]
        summary.append({
            "dataset": key[0], "source": key[1], "channels": e["channels"],
            "split": split, "train_windows": e["window_counts"]["train"]["windows"],
            "val_windows": e["window_counts"]["val"]["windows"],
            "train_anomaly_windows": e["window_counts"]["train"]["anomaly"],
            "val_anomaly_windows": e["window_counts"]["val"]["anomaly"],
            "event_disjoint": bool(e["boundary"]["event_disjoint"]),
            "shared_event_train_val": bool(e["boundary"]["shared_event_train_val"]),
        })
    checks["real_sources"] = {"ok": True, "entries": summary}
    return summary


def check_boundary_rules(checks):
    # Tie test: target = 200.5 on N=401; cuts 200 and 201 are both eligible and
    # equally distant, so the earlier one must win.
    y = np.zeros(401, dtype=np.int64)
    y[20:81] = 1
    y[370:391] = 1
    b = P.choose_boiler_boundary(y, window=100, fraction=(1, 2))
    assert b["chosen_point"] == 200, b
    # Event [190,210] contains the center; its interior cuts must be rejected;
    # cuts at event boundaries/outside are allowed.  The closest valid cuts
    # around the target are symmetric (190 and 211), so the earlier wins.
    y2 = np.zeros(401, dtype=np.int64)
    y2[20:81] = 1
    y2[190:211] = 1
    y2[370:391] = 1
    b2 = P.choose_boiler_boundary(y2, window=100, fraction=(1, 2))
    assert b2["chosen_point"] == 190, b2
    assert b2["splits_event"] is False and b2["event_disjoint"] is True
    # Direct event-split condition: c=191..210 inside [190,210] must be disallowed.
    for c in (191, 200, 210):
        assert y2[c - 1] == 1 and y2[c] == 1
    for c in (190, 211):
        assert not (y2[c - 1] == 1 and y2[c] == 1)
    # All-zero labels have no positive validation window and must raise.
    failed = False
    try:
        P.choose_boiler_boundary(np.zeros(401, dtype=np.int64), window=100, fraction=(1, 2))
    except ValueError:
        failed = True
    assert failed
    checks["boundary_rules"] = {
        "ok": True,
        "tie_selected_cut": int(b["chosen_point"]),
        "event_center_selected_cut": int(b2["chosen_point"]),
        "zero_positive_rejected": True,
    }


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_model_compatibility(checks):
    assert TS19_MODEL_FILE.is_file(), TS19_MODEL_FILE
    h_ours = sha(DATA_DIR / "ts3_model.py")
    h_ts19 = sha(TS19_MODEL_FILE)
    assert h_ours == h_ts19, (h_ours, h_ts19)
    ts19_model = _load_module(TS19_MODEL_FILE, "ts19_ts3_model_check")
    ts19_protocol = _load_module(EXPERIMENTS_DIR / "TS19" / "train" / "protocol19.py", "ts19_protocol_check")
    plan = T.read_json(TS20_ROOT / "plan.json")
    out = {}
    for dataset, channels in (("Boiler", 20), ("MSL", 55)):
        proto = T.model_protocol(plan, channels, dataset)
        ours = T.build_ts3_model(proto)
        theirs = ts19_model.build_model(proto)
        theirs.load_state_dict(ours.state_dict(), strict=True)
        ours.eval()
        theirs.eval()
        cfg = {"num_inputs": channels, "num_classes": 2, "channels": [128, 256, 512],
               "kernel_size": 7, "dilation_factor": 3, "stride": 1, "dropout": 0.1}
        via_protocol = ts19_protocol.build_model_from_cfg(cfg, ours.state_dict()).eval()
        x = torch.randn(3, 100, channels, generator=torch.Generator().manual_seed(17))
        with torch.no_grad():
            a = ours(x)
            b = theirs(x)
            c = via_protocol(x)
        diff = float((a - b).abs().max().item()) if a.shape == b.shape else float("inf")
        diff_protocol = float((a - c).abs().max().item()) if a.shape == c.shape else float("inf")
        assert a.shape == (3, 2) and torch.allclose(a, b, atol=1e-6, rtol=1e-6)
        assert torch.allclose(a, c, atol=1e-6, rtol=1e-6)
        out[dataset] = {"channels": channels, "max_abs_logit_diff": diff,
                        "protocol19_load_max_abs_logit_diff": diff_protocol,
                        "state_dict_strict_load": True}
    checks["model_compatibility"] = {
        "ok": True,
        "ts3_model_copy_sha256": h_ours,
        "global_ckpt_load_method": "TS19 protocol19.build_model_from_cfg + strict pure state_dict load (verified)",
        "checks": out,
    }


def _file_meta(root, rel, path):
    arr = np.load(path, allow_pickle=False)
    return {
        "path": rel,
        "sha256": sha(path),
        "bytes": int(path.stat().st_size),
        "shape": [int(v) for v in arr.shape],
        "dtype": str(arr.dtype),
    }


def create_synthetic_root(root, plan_model, seeds=(7,)):
    root = Path(root)
    sdir = root / "data" / "blind_src" / "Boiler" / "1"
    sdir.mkdir(parents=True, exist_ok=True)
    # Minimal eligible source: 2 train windows (1 normal, 1 anomaly) and
    # 2 validation windows (1 normal, 1 anomaly), 20 channels, split first.
    n = 204
    cut = 102
    x = np.random.default_rng(17).normal(size=(n, 20)).astype(np.float64)
    y = np.zeros(n, dtype=np.int64)
    y[100] = 1
    y[102] = 1
    train_x, val_x = x[:cut], x[cut:]
    train_y, val_y = y[:cut], y[cut:]
    for name, arr in (("train_x", train_x), ("train_y", train_y), ("val_x", val_x), ("val_y", val_y)):
        np.save(sdir / (name + ".npy"), arr, allow_pickle=False)
    tensors = {}
    for name in ("train_x", "train_y", "val_x", "val_y"):
        rel = "data/blind_src/Boiler/1/%s.npy" % name
        tensors[name] = _file_meta(root, rel, sdir / (name + ".npy"))
    wc = {"train": P.window_counts(train_y), "val": P.window_counts(val_y)}
    pc = {"train": P.point_counts(train_y), "val": P.point_counts(val_y)}
    entry = {
        "dataset": "Boiler", "source": "1", "channels": 20, "split": [0, cut, n],
        "split_bounds_points": [0, cut, n], "window": 100, "stride": 1,
        "source_points": n, "point_counts": pc, "window_counts": wc,
        "eligible": True,
        "eligibility": {
            "eligible": True, "reasons": [], "train_both_classes": True, "val_both_classes": True,
            "requirements": ["synthetic fixture mirrors exported metadata"],
            "selection_requirement": "AP then AUROC require both classes",
        },
        "boundary": {
            "kind": "synthetic_fixture_boundary", "chosen_point": cut,
            "split": [0, cut, n], "splits_event": False, "inside_event": False,
            "event_disjoint": True, "shared_event_train_val": False,
            "train_window_counts": wc["train"], "val_window_counts": wc["val"],
        },
        "standardization": {"fit": "source train segment only", "zero_std_replacement": 1.0},
        "tensors": tensors,
        "source_files": [{"role": "synthetic_fixture_only", "path": "synthetic", "sha256": "0" * 64, "bytes": 0}],
        "source_format": {"note": "synthetic local validation fixture; no target data"},
        "permissions": {"target_truth_read": False, "synthetic": True},
        "notes": "Synthetic local validation fixture only.",
    }
    (root / "data" / "sources.json").write_text(json.dumps([entry], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    plan = {
        "version": "TS20.1-synthetic-validation", "seeds": [int(s) for s in seeds],
        "tasks": [], "sources": [entry], "model": plan_model,
    }
    (root / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return root


def check_synthetic_training(plan_model, checks, tmp, keep_cli_output=False):
    # 1) Full CLI with --lanes 2 on two synthetic seeds (20 epochs, tiny arrays).
    cli_root = create_synthetic_root(tmp / "cli", plan_model, seeds=(42, 1234))
    (cli_root / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(DATA_DIR / "train.py", cli_root / "data" / "train.py")
    shutil.copy2(DATA_DIR / "ts3_model.py", cli_root / "data" / "ts3_model.py")
    r = subprocess.run([sys.executable, "-B", "-X", "utf8", "data/train.py", "--lanes", "2", "--device", "cpu"],
                       cwd=str(cli_root), capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert r.returncode == 0, "CLI failed\nSTDOUT:\n%s\nSTDERR:\n%s" % (r.stdout[-4000:], r.stderr[-4000:])
    cli_meta = {}
    for seed in (42, 1234):
        paths = T.run_paths(cli_root, "Boiler", "1", seed)
        assert paths["pt"].is_file() and paths["json"].is_file() and paths["epochs"].is_file()
        assert not paths["resume"].exists()
        sd = T.load_pure_state_dict(paths["pt"])
        assert all(torch.is_tensor(v) for v in sd.values())
        meta = T.read_json(paths["json"])
        rows = T.read_json(paths["epochs"])
        assert meta["schema"] == T.SCHEMA_RUN and meta["completed"] is True
        assert meta["epochs"] == 20 and len(rows) == 20
        assert meta["dataset"] == "Boiler" and meta["source"] == "1" and meta["seed"] == seed
        assert meta["checkpoint_sha256"] == sha(paths["pt"])
        assert meta["epochs_sha256"] == sha(paths["epochs"])
        assert meta["state_dict_digest"] == T.state_dict_digest(sd)
        assert int(T.select_best_epoch(rows)["epoch"]) == int(meta["selected_epoch"])
        assert meta["val_auroc"] >= 0.0 and meta["val_auroc"] <= 1.0
        cli_meta[str(seed)] = {"checkpoint_sha256": meta["checkpoint_sha256"],
                               "state_dict_digest": meta["state_dict_digest"],
                               "selected_epoch": meta["selected_epoch"],
                               "val_average_precision": meta["val_average_precision"],
                               "val_auroc": meta["val_auroc"]}
    checks["synthetic_cli_lanes2"] = {
        "ok": True, "runs": cli_meta,
        "stdout_tail": r.stdout.splitlines()[-6:],
    }

    # 2) Resume/acceptance: interrupted after epoch 1 must equal uninterrupted
    # training bit-for-bit in state_dict_digest and metrics for the same seed.
    a_root = create_synthetic_root(tmp / "resume_a", plan_model, seeds=(7,))
    b_root = create_synthetic_root(tmp / "resume_b", plan_model, seeds=(7,))
    plan_a, entries_a, _ = T.load_plan_and_sources(a_root)
    data_a = T.load_source_data(a_root, entries_a[0])
    interrupted = False
    try:
        T.train_one_run(a_root, plan_a, entries_a[0], data_a, 7, torch.device("cpu"), epochs=3, stop_after_epoch=1)
    except T.SimulatedInterrupt:
        interrupted = True
    assert interrupted
    pa = T.run_paths(a_root, "Boiler", "1", 7)
    assert pa["resume"].is_file() and pa["epochs"].is_file()
    assert not pa["pt"].exists() and not pa["json"].exists()
    rows_half = T.read_json(pa["epochs"])
    assert len(rows_half) == 1
    # Reload from disk and resume to completion.
    plan_a, entries_a, _ = T.load_plan_and_sources(a_root)
    data_a = T.load_source_data(a_root, entries_a[0])
    meta_resumed = T.train_one_run(a_root, plan_a, entries_a[0], data_a, 7, torch.device("cpu"), epochs=3)
    assert meta_resumed["resumed_from_epoch"] == 1
    assert len(T.read_json(pa["epochs"])) == 3
    assert not pa["resume"].exists()
    # Uninterrupted reference with identical seed/fixture.
    plan_b, entries_b, _ = T.load_plan_and_sources(b_root)
    data_b = T.load_source_data(b_root, entries_b[0])
    meta_ref = T.train_one_run(b_root, plan_b, entries_b[0], data_b, 7, torch.device("cpu"), epochs=3)
    assert meta_resumed["state_dict_digest"] == meta_ref["state_dict_digest"]
    sd_a = T.load_pure_state_dict(pa["pt"])
    sd_b = T.load_pure_state_dict(T.run_paths(b_root, "Boiler", "1", 7)["pt"])
    assert T.sd_equal(sd_a, sd_b)
    rows_a = T.read_json(pa["epochs"])
    rows_b = T.read_json(T.run_paths(b_root, "Boiler", "1", 7)["epochs"])
    assert len(rows_a) == len(rows_b) == 3
    for ra, rb in zip(rows_a, rows_b):
        for k in ("epoch", "train_loss", "val_average_precision", "val_auroc", "val_loss"):
            assert (ra[k] == rb[k]) if k == "epoch" else math.isclose(float(ra[k]), float(rb[k]), rel_tol=1e-12, abs_tol=1e-14), (k, ra[k], rb[k])
    # 3) Completed run is verified and skipped without rewriting its artifacts.
    before = {k: sha(pa[k]) for k in ("pt", "json", "epochs")}
    meta_again = T.train_one_run(a_root, plan_a, entries_a[0], data_a, 7, torch.device("cpu"), epochs=3)
    after = {k: sha(pa[k]) for k in ("pt", "json", "epochs")}
    assert before == after and meta_again["state_dict_digest"] == meta_resumed["state_dict_digest"]
    # 4) Ineligible source refused before creating any weight/output directory.
    bad_root = create_synthetic_root(tmp / "ineligible", plan_model, seeds=(7,))
    bad_plan, bad_entries, _ = T.load_plan_and_sources(bad_root)
    bad_entries[0]["eligible"] = False
    bad_entries[0]["eligibility"]["eligible"] = False
    bad_entries[0]["eligibility"]["reasons"] = ["val has 0 positive windows"]
    refused = False
    try:
        T.load_source_data(bad_root, bad_entries[0])
    except T.SourceIneligibleError as exc:
        refused = "SOURCE INELIGIBLE" in str(exc)
    assert refused
    assert not (bad_root / "weights").exists()
    checks["synthetic_resume_acceptance"] = {
        "ok": True,
        "interrupted_after_epoch": 1,
        "resumed_state_dict_digest": meta_resumed["state_dict_digest"],
        "uninterrupted_state_dict_digest": meta_ref["state_dict_digest"],
        "resume_exactly_matches_uninterrupted": True,
        "completed_skip_hashes_unchanged": True,
        "ineligible_refused_before_weights": True,
        "epochs_in_synthetic_tests": {"cli": 20, "resume": 3},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="TS20 source-side local validation")
    ap.add_argument("--report", default=str(DATA_DIR / "local_validation.json"))
    ap.add_argument("--keep-temp", action="store_true")
    args = ap.parse_args(argv)
    checks = {
        "schema": "ts20-source-local-validation-v1",
        "python": sys.executable,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    real = check_real_sources(checks)
    print("REAL SOURCES OK", json.dumps([{k: r[k] for k in ("dataset", "source", "channels", "split")} for r in real]), flush=True)
    check_boundary_rules(checks)
    print("BOUNDARY RULES OK", flush=True)
    check_model_compatibility(checks)
    print("TS19 MODEL COMPATIBILITY OK", flush=True)
    plan = T.read_json(TS20_ROOT / "plan.json")
    plan_model = plan["model"]
    if args.keep_temp:
        tmp = Path(tempfile.mkdtemp(prefix="ts20_source_validate_"))
        cleanup = None
    else:
        cleanup = tempfile.TemporaryDirectory(prefix="ts20_source_validate_")
        tmp = Path(cleanup.name)
    try:
        check_synthetic_training(plan_model, checks, tmp)
    finally:
        if cleanup is not None:
            cleanup.cleanup()
        elif args.keep_temp:
            print("kept temp fixture: " + str(tmp), flush=True)
    print("SYNTHETIC CLI/RESUME/ACCEPTANCE OK", flush=True)
    T.write_json_atomic(args.report, checks)
    print("LOCAL VALIDATION PASSED -> " + str(args.report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

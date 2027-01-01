#!/usr/bin/env python3
"""Local preparation for TS18 A (no cloud, no target labels).

- reads only the scheduler PASS/FAIL selection, then the selected source train+val labels;
- materializes selected source train+val cloud data and the 10 target sequences (no labels);
- writes source/config.json, workflow.json, plan.json;
- builds inputA.zip with strict allowlist and verifies extraction under A.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_SMD = Path("D:/Datasets/DACAD/SMD")
DEFAULT_LABEL = Path("D:/Datasets/DACAD/SMD_label")
SEEDS = [42, 1234, 2026]
MAIN = ["UU", "D60", "G60", "TP", "TPr", "G_TP"]
MATCHES = ["Match" + g + "_" + str(r) for g in ["TP", "TPr"] for r in (1, 2, 3)]
MATRIX = {"A0": MAIN, "NH": MAIN + MATCHES, "B10": ["D60", "G60"]}
GROUPS = ["Frozen"] + [r + "_" + g for r, gs in MATRIX.items() for g in gs]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read(f):
    return json.loads(Path(f).read_text(encoding="utf-8-sig"))


def write(f, v):
    p = Path(f)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def load_screen_module():
    spec = importlib.util.spec_from_file_location("ts18_screen_mod", str(ROOT / "source" / "screen.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def file_meta(path, rel):
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    return {"path": rel, "sha256": sha(path), "bytes": Path(path).stat().st_size,
            "shape": list(a.shape), "dtype": str(a.dtype)}


def build_source_config(selected, bounds, targets):
    tcn_sha = sha(ROOT / "source" / "tcn_no_norm.py")
    ts1_tcn = "05db7a4c7004ad4ced610430b561b9325187ae248b0e2bd2965b58b4a826c092"
    if tcn_sha != ts1_tcn:
        raise AssertionError("tcn_no_norm.py is not byte-identical to TS1")
    return {
        "schema": "ts18-source-s1-config-v1",
        "experiment": "TS18-A",
        "version": "1.0",
        "selected_source": selected,
        "sources": {
            selected: {
                "sequence_file": selected + ".txt",
                "label_file": selected + ".txt",
                "split_bounds_points": [int(x) for x in bounds],
            }
        },
        "source_order": [selected],
        "candidate_order": ["machine-3-%d" % i for i in (3, 4, 6, 7, 9, 10, 11, 2, 5, 8)],
        "source_split": {
            "segments": ["train", "val", "test"],
            "fractions": [0.70, 0.15, 0.15],
            "bounds_rule": "[0, int(0.70*N), int(0.85*N), N]; chronological, no segment overlap",
            "reference": "TS1 config.json source.split_bounds_points [0,19935,24207,28479] for machine-1-1",
        },
        "data": {
            "window": 100, "stride": 1,
            "window_builder": "numpy.lib.stride_tricks.sliding_window_view(segment,100,axis=0)[:-1].swapaxes(1,2)",
            "window_count": "len(segment)-100; starts 0..len(segment)-101",
            "window_label": "1 iff any point label in [start,start+100) equals 1",
            "source_standardization": {
                "fit": "source train raw points [bounds[0]:bounds[1]] only",
                "mean_std": "float64; population std ddof=0; std == 0 becomes 1",
                "transform": "(raw - mean) / std -> float32; raw values are not clipped",
                "statistics_shared_by": ["source_train", "source_val", "source_test"],
            },
            "cloud_upload_allowlist": ["selected source full sequence", "selected source point labels for train+val only [0,bounds[2])"],
            "cloud_forbidden": ["source test point labels", "all target sequences labels", "failed-candidate screening reports"],
        },
        "model": {
            "implementation": "model.TS1TemporalClassifier",
            "tcn_file": "tcn_no_norm.py", "tcn_sha256": tcn_sha,
            "tcn_channels": [128, 256, 512], "kernel_size": 7, "dilation_factor": 3, "stride": 1,
            "dropout": 0.1, "input_channels": 38, "num_classes": 2, "normal_class_count": 1, "anomaly_index": 1,
            "readout": "encoder(x.transpose(1,2))[:, :, -1]; F.normalize(features, p=2, dim=1)",
            "classifier": "single torch.nn.Linear(512, 2, bias=True)",
            "removed_components": ["projector", "predictor", "CEC center/radius", "contrastive loss", "feature injection", "MLP hidden layer"],
        },
        "optimization": {
            "optimizer": "Adam", "learning_rate": 0.0001, "weight_decay": 0.0001,
            "adam_betas": [0.5, 0.99], "batch_size": 128, "eval_batch_size": 256,
            "epochs_per_config": 20,
            "loss": "torch.nn.functional.cross_entropy with mean reduction; natural all-window class frequencies; no class weights",
            "shuffle_each_epoch": True, "drop_last": False, "keep_last_short_batch": True,
            "scheduler": None, "gradient_clip": None,
            "batch_order": "for each (source,seed,epoch): torch.Generator(device='cpu').manual_seed(seed*1000+epoch); torch.randperm(n_train_windows, generator=g, dtype=torch.int64)",
            "order_hash": "SHA256 of little-endian int64 permutation bytes per epoch; aggregate is canonical JSON SHA256 of the per-epoch hashes",
        },
        "seeds": SEEDS,
        "targets": targets,
        "source_eligibility": {
            "train_val_requirements": [
                "sequence is 2-D with 38 channels, matches split end, finite",
                "point labels are binary and match train+val length",
                "train and val each contain at least one normal and one anomaly window",
            ],
            "policy": "isolated source/screen.py checks candidates in fixed order; first pass locked; scheduler receives PASS/FAIL only",
        },
        "selection": {
            "fields": ["val_auroc", "val_average_precision", "epoch"],
            "within_run": "maximum source-validation AUROC, then maximum AP, then earliest epoch",
            "explicit_change_from_TS17": "TS17 selected AP first then AUROC then earliest; TS18 A requires AUROC first per task",
            "val_metrics": "binary AP/AUROC from softmax anomaly probability; val_loss is binary CE of logit(anomaly)-logsumexp(normal logits), recorded but not used for selection",
        },
        "outputs": {
            "root": "outputs/s1", "run_dir": "outputs/s1/<source>/seed<seed>",
            "files": ["model.pt", "run.json", "epochs.json"],
            "checkpoint_format": "torch.save(state_dict): pure tensor mapping only; no wrapper dict, metadata, optimizer state, or order arrays",
        },
    }


def build():
    smd, lab = DEFAULT_SMD, DEFAULT_LABEL
    sel = read(ROOT / "selection.json")
    selected = str(sel["selected_source"])
    if not selected.startswith("machine-3-") or selected == "machine-3-1":
        raise ValueError("unexpected selected source: " + selected)
    if sel["results"][-1] != {"candidate": selected, "passed": True} or any(r["passed"] for r in sel["results"][:-1]):
        raise ValueError("selection.json is not first-pass screening")
    smod = load_screen_module()
    # Selected source sequence and train+val label prefix only.
    seq_raw = np.asarray(np.loadtxt(smd / (selected + ".txt"), delimiter=","), dtype=np.float64)
    if seq_raw.ndim != 2 or seq_raw.shape[1] != 38 or not np.isfinite(seq_raw).all():
        raise ValueError("bad selected source sequence")
    bounds = smod.split_bounds(len(seq_raw))
    labels = smod.read_label_prefix(lab / (selected + ".txt"), bounds[2])
    train = smod.segment_stats(labels[:bounds[1]])
    val = smod.segment_stats(labels[bounds[1]:bounds[2]])
    screen_path = ROOT / "source" / "screening" / (selected + ".json")
    screen_rec = read(screen_path)
    if screen_rec["candidate"] != selected or screen_rec["split_bounds_points"] != bounds:
        raise AssertionError("selected screening record disagrees")
    for key, val2 in (("train", train), ("val", val)):
        if screen_rec[key] != val2:
            raise AssertionError("screening counts disagree for " + key)
    if not (train["window_normal"] > 0 and train["window_anomaly"] > 0 and val["window_normal"] > 0 and val["window_anomaly"] > 0):
        raise AssertionError("selected source does not have both classes in train and val")
    # Targets: all other machine-3 machines in natural numeric order (includes 3-1).
    targets = [f"machine-3-{i}" for i in range(1, 12) if f"machine-3-{i}" != selected]
    assert len(targets) == 10 and "machine-3-1" in targets and selected not in targets
    # Source cloud data
    src_cloud = ROOT / "source" / "cloud_data"
    src_cloud.mkdir(parents=True, exist_ok=True)
    # Clean stale generated data under cloud dirs only (never raw data).
    for d in [src_cloud / selected, ROOT / "bundle" / "cloud_data" / "targets"]:
        if d.exists():
            for p in d.iterdir():
                if p.is_file():
                    p.unlink()
    sdir = src_cloud / selected
    sdir.mkdir(parents=True, exist_ok=True)
    seq_path = sdir / "source_sequence.npy"
    lab_path = sdir / "source_trainval_labels.npy"
    np.save(seq_path, seq_raw)
    np.save(lab_path, labels.astype(np.int64, copy=True))
    smeta = file_meta(seq_path, selected + "/source_sequence.npy")
    lmeta = file_meta(lab_path, selected + "/source_trainval_labels.npy")
    entry = {
        "sequence_path": smeta["path"], "sequence_sha256": smeta["sha256"], "sequence_bytes": smeta["bytes"],
        "sequence_shape": smeta["shape"], "sequence_dtype": smeta["dtype"],
        "labels_path": lmeta["path"], "labels_sha256": lmeta["sha256"], "labels_bytes": lmeta["bytes"],
        "labels_shape": lmeta["shape"], "labels_dtype": lmeta["dtype"], "labels_length": int(bounds[2]),
        "split_bounds_points": bounds, "eligible": True, "ineligible_reason": None,
        "train_window_counts": {"windows": train["windows"], "normal": train["window_normal"], "anomaly": train["window_anomaly"]},
        "val_window_counts": {"windows": val["windows"], "normal": val["window_normal"], "anomaly": val["window_anomaly"]},
        "train_point_counts": {"points": train["points"], "normal": train["point_normal"], "anomaly": train["point_anomaly"]},
        "val_point_counts": {"points": val["points"], "normal": val["point_normal"], "anomaly": val["point_anomaly"]},
        "train_anomaly_events": train["anomaly_events"], "val_anomaly_events": val["anomaly_events"],
    }
    manifest = {
        "schema": "ts18-source-cloud-data-v1",
        "allowlist": ["selected source full sequence", "selected source point labels for train+val only [0,bounds[2]))"],
        "forbidden_not_present": ["source test point labels", "all target labels", "failed-candidate screening reports"],
        "sources": {selected: entry},
        "files": [smeta, lmeta],
    }
    write(src_cloud / "manifest.json", manifest)
    write(ROOT / "source" / "config.json", build_source_config(selected, bounds, targets))
    # Target raw sequences only (no target labels are opened).
    tdir = ROOT / "bundle" / "cloud_data" / "targets"
    tdir.mkdir(parents=True, exist_ok=True)
    targets_meta = {}
    for m in targets:
        x = np.asarray(np.loadtxt(smd / (m + ".txt"), delimiter=","), dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 38 or not np.isfinite(x).all():
            raise ValueError("bad target sequence: " + m)
        out = tdir / (m + ".npy")
        np.save(out, x)
        meta = file_meta(out, "cloud_data/targets/" + m + ".npy")
        meta["raw_path"] = str(smd / (m + ".txt"))
        meta["raw_sha"] = sha(smd / (m + ".txt"))
        meta["machine"] = m
        targets_meta[m] = meta
    # Workflow and plan: carries hashes for the locked runtime.
    ts17 = (ROOT.parents[1] / "TS17").resolve()
    ts17_plan = read(ts17 / "plan.json")
    workflow = {
        "schema": "ts18-a-workflow-v1",
        "experiment": "TS18-A",
        "selected_source": selected,
        "targets": targets,
        "targets_meta": targets_meta,
        "seeds": SEEDS,
        "matrix": MATRIX,
        "groups": GROUPS,
        "units": [f"{selected}/{t}/seed{s}" for t in targets for s in SEEDS],
        "source_config": "source/config.json",
        "source_cloud_manifest": "source/cloud_data/manifest.json",
        "bundle_protocol_template": "bundle/protocol_template.json",
        "selection_rule": "max val_auroc, then max val_average_precision, then earliest epoch",
        "selection_json": "selection.json",
        "selected_screening_record": "source/screening/" + selected + ".json",
        "target_labels_included": False,
        "source_test_labels_included": False,
    }
    write(ROOT / "workflow.json", workflow)
    # Placeholder protocol so local audit imports work before cloud weights exist.
    # job.py overwrites it with locked S1 entries after training; it is not a plan input.
    placeholder = read(ROOT / "bundle" / "protocol_template.json")
    placeholder["experiment"] = "TS18-A"
    placeholder["title"] = "TS18 A placeholder (filled after source training by job.py)"
    placeholder["seeds"] = SEEDS
    placeholder["targets_order"] = targets
    placeholder["targets"] = {m: {k: targets_meta[m][k] for k in ["path", "sha256", "bytes", "shape", "dtype", "raw_sha"]} for m in targets}
    placeholder["s1"] = {}
    write(ROOT / "bundle" / "protocol.json", placeholder)
    code_files = [
        "job.py", "adapt.py", "prefetch.py", "verify.py", "pack.py", "prepare.py", "local_validate.py", "finalize.py",
        "base9.py", "protocol.py", "engine.py", "run5.py", "recovery.py", "source/train.py", "source/model.py",
        "source/protocol.py", "source/tcn_no_norm.py", "source/screen.py", "source/select_source.py",
        "source/config.json", "source/requirements-cloud.txt", "bundle/ts3_model.py", "bundle/ts3_protocol.py",
        "bundle/protocol_template.json", "selection.json", "source/screening/" + selected + ".json",
    ] + [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "align").glob("*.py"))] \
      + [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "recover").glob("*.py"))] \
      + [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "selectors").glob("*.py"))]
    # Optional runtime/docs files if present.
    for f in ["README.md", "README_CLOUD.md"]:
        if (ROOT / f).is_file():
            code_files.append(f)
    data_files = ["workflow.json", "source/config.json", "source/cloud_data/manifest.json",
                  "source/cloud_data/" + selected + "/source_sequence.npy",
                  "source/cloud_data/" + selected + "/source_trainval_labels.npy"] \
                 + ["bundle/cloud_data/targets/" + m + ".npy" for m in targets]
    missing = [f for f in code_files + data_files if not (ROOT / f).is_file()]
    if missing:
        raise FileNotFoundError("missing files before plan: " + repr(missing))
    # Exclude workflow.json from code, include in inputs; plan itself excluded.
    code_files = [f for f in code_files if f not in ("plan.json", "workflow.json")]
    plan = {
        "version": "TS18.A.1",
        "experiment": "TS18-A",
        "parent": "a64bec920ed06b90fe992348af0ddcb0e9b1727c",
        "selected_source": selected,
        "targets": targets,
        "seeds": SEEDS,
        "matrix": MATRIX,
        "groups": GROUPS,
        "units": workflow["units"],
        "configs": {k: ts17_plan["configs"][k] for k in ["NH", "B10", "A0"]},
        "source_training": {
            "protocol": "TS17/source S1 protocol (TS1 split/window/standardization/TCN/Adam/20 epochs/batch128)",
            "only_change": "validation selection AUROC first, then AP, then earliest epoch",
            "selection_rule": "max val_auroc, then max val_average_precision, then earliest epoch",
            "seeds": SEEDS,
        },
        "selection_priority": ["val_auroc", "val_average_precision", "epoch"],
        "source_selection": {
            "candidate_order": sel["candidate_order"],
            "results": sel["results"],
            "selected_source": selected,
            "scheduler_received": "PASS/FAIL only",
        },
        "alignment": "fixed MMD, Adam 1e-5, 200 x 128; frozen head, no entropy",
        "primary": "TS17 21 scores per (source,target,seed): Frozen + A0 6 + NH 12 + B10 2; AUROC-first source selection per TS18 A explicit change.",
        "code": {f: sha(ROOT / f) for f in code_files},
        "inputs": {f: sha(ROOT / f) for f in data_files},
        "parents": {
            "../TS1/config.json": sha(ROOT.parents[1] / "TS1" / "config.json"),
            "../TS17/plan.json": sha(ts17 / "plan.json"),
            "../TS17/source/train.py": sha(ts17 / "source" / "train.py"),
            "../TS17/prepare.py": sha(ts17 / "prepare.py"),
            "../TS17/adapt.py": sha(ts17 / "adapt.py"),
            "../TS17/job.py": sha(ts17 / "job.py"),
            "../design.json": sha(ROOT.parent / "design.json"),
        },
        "local_prep": {
            "selected_screening_record": "source/screening/" + selected + ".json",
            "split_bounds": bounds,
            "train_window_counts": [train["window_normal"], train["window_anomaly"]],
            "val_window_counts": [val["window_normal"], val["window_anomaly"]],
            "train_anomaly_events": train["anomaly_events"],
            "val_anomaly_events": val["anomaly_events"],
        },
    }
    write(ROOT / "plan.json", plan)
    # Build deterministic inputA.zip allowlist (paths relative to A).
    members = sorted(set(code_files + data_files + ["plan.json", "workflow.json", "bundle/protocol.json"]))
    forbidden = ("local_audit", "local_validation", "output", "result/", "weights/", "work/", "prefetch/",
                 "old/", "reuse", "source_test_labels", "test_labels", "outputs/")
    for m in members:
        low = m.lower()
        if any(tok in low for tok in forbidden):
            raise ValueError("forbidden input member: " + m)
        if m.startswith("source/screening/") and m != "source/screening/" + selected + ".json":
            raise ValueError("failed-candidate screening report in input: " + m)
        if "targets/" in m and not m.startswith("bundle/cloud_data/targets/"):
            raise ValueError("unexpected targets path: " + m)
    outzip = ROOT / "inputA.zip"
    tmp = ROOT / "inputA.zip.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for m in members:
            p = ROOT / m
            zi = zipfile.ZipInfo(m, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, p.read_bytes())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("corrupt inputA.zip")
        if sorted(z.namelist()) != members:
            raise AssertionError("inputA.zip member mismatch")
        for m in members:
            if hashlib.sha256(z.read(m)).hexdigest() != sha(ROOT / m):
                raise AssertionError("inputA.zip member hash mismatch: " + m)
    tmp.replace(outzip)
    # Extract into A and verify byte identity (satisfies "unzip under A").
    with zipfile.ZipFile(outzip) as z:
        for m in z.namelist():
            dst = ROOT / m
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = z.read(m)
            if dst.exists():
                if dst.read_bytes() != data:
                    raise AssertionError("existing file differs during extraction: " + m)
            else:
                dst.write_bytes(data)
    manifest_in = {
        "schema": "ts18-a-input-manifest-v1",
        "archive": outzip.name,
        "archive_bytes": outzip.stat().st_size,
        "archive_sha256": sha(outzip),
        "member_count": len(members),
        "members": [{"path": m, "sha256": sha(ROOT / m), "bytes": (ROOT / m).stat().st_size} for m in members],
        "selected_source": selected,
        "targets": targets,
        "forbidden_absent": ["target labels", "source test labels", "failed-candidate screening reports", "historical old/reuse data", "result/weights/work trees"],
        "extracted_under": str(ROOT),
        "plan_sha256": sha(ROOT / "plan.json"),
        "workflow_sha256": sha(ROOT / "workflow.json"),
        "source_config_sha256": sha(ROOT / "source" / "config.json"),
    }
    write(ROOT / "inputA_manifest.json", manifest_in)
    # Local audit copies (not in inputA.zip).
    audit = ROOT / "local_audit"
    (audit / "screening").mkdir(parents=True, exist_ok=True)
    for p in sorted((ROOT / "source" / "screening").glob("*.json")):
        shutil.copyfile(p, audit / "screening" / p.name)
    print("SELECTED SOURCE", selected, flush=True)
    print("SPLIT", bounds, "TRAIN_WINDOWS", [train["window_normal"], train["window_anomaly"]],
          "VAL_WINDOWS", [val["window_normal"], val["window_anomaly"]],
          "EVENTS", [train["anomaly_events"], val["anomaly_events"]], flush=True)
    print("TARGETS", targets, flush=True)
    print("INPUT", outzip.name, "bytes", outzip.stat().st_size, "members", len(members), "sha256", sha(outzip), flush=True)


if __name__ == "__main__":
    build()

#!/usr/bin/env python3
"""TS21 isolated source-only supervised S1 training (selected new MSL source).

Run from this source directory (standalone upload or inside TS21/source):
  python train.py --lanes 3 --device cuda

Protocol is unchanged from TS20/TS17 ordinary S1 supervision: train-only
standardization, 20 epochs, Adam lr=1e-4 betas=(0.5,0.99) wd=1e-4, batch 128,
CE mean with natural window frequencies, CPU randperm order seed*1000+epoch,
selection max val_average_precision then max val_auroc then earliest epoch.
Each source/seed is trained once; completed runs are verified and skipped, and
interrupted runs resume from the last epoch's validated checkpoint.  Only
data/sources.json and data/blind_src are read for source labels/features; no
target data, target labels or target performance are accessed.

Plan binding: a local plan.json is the standalone fallback; if ../plan.json is
present it is bound as the authoritative parent plan (seeds/model/sources are
cross-checked) and its SHA-256 is recorded in every run's metadata and identity.
An explicit --plan PATH may also bind a plan file.

Interface outputs (relative to this source directory):
  weights/<dataset>/<source>/seed<seed>.pt          pure tensor state_dict
  weights/<dataset>/<source>/seed<seed>.json        run metadata + hashes
  weights/<dataset>/<source>/seed<seed>.epochs.json per-epoch records
  weights/<dataset>/<source>/seed<seed>.log         readable per-run log
  weights/manifest.json                             aggregate artifact hashes
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from ts3_model import build_model as build_ts3_model

ROOT = Path(__file__).resolve().parent  # experiments/TS21/source
WINDOW = 100
STRIDE = 1
EPOCHS = 20
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
ADAM_BETAS = (0.5, 0.99)
NUM_CLASSES = 2
DEFAULT_MODEL = {
    "channels": [128, 256, 512],
    "kernel_size": 7,
    "dilation_factor": 3,
    "stride": 1,
    "dropout": 0.1,
    "num_classes": 2,
}
EXPECTED_CHANNELS = {"Boiler": 20, "MSL": 55}
SELECTION_RULE = "max val_average_precision, then max val_auroc, then earliest epoch"
ORDER_SCHEDULE = "torch.Generator(device='cpu').manual_seed(seed*1000+epoch); torch.randperm(n, dtype=int64)"
SCHEMA_RUN = "ts21-source-s1-run-v1"
SCHEMA_RESUME = "ts21-source-s1-resume-v1"
SCHEMA_IDENTITY = "ts21-source-s1-identity-v1"
SCHEMA_MANIFEST = "ts21-source-s1-manifest-v1"


class SourceIneligibleError(RuntimeError):
    pass


class SimulatedInterrupt(RuntimeError):
    """Local verification hook: stop after a saved epoch checkpoint."""


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def file_sha256(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def canonical_sha256(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def clean_stale_temps(paths):
    """Remove only our own leftover atomic-write temp files for this seed."""
    stem = paths["name_pt"][:-3]
    for suffix in (".pt.tmp.*", ".json.tmp.*", ".epochs.json.tmp.*", ".resume.pt.tmp.*", ".log.tmp.*"):
        for p in paths["dir"].glob(stem + suffix):
            p.unlink(missing_ok=True)


def append_log(paths, line):
    """Write a readable per-run log line and mirror it to stdout."""
    p = paths.get("log")
    if p is not None:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8", newline="\n") as f:
            f.write(str(line) + "\n")
            f.flush()
    print(line, flush=True)


def load_pure_state_dict(path):
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        sd = torch.load(path, map_location="cpu")
    if not isinstance(sd, dict) or not sd or any(not torch.is_tensor(v) for v in sd.values()):
        raise ValueError("checkpoint is not a pure tensor state_dict: " + str(path))
    return sd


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


def sd_equal(a, b):
    return set(a) == set(b) and all(torch.equal(a[k].detach().cpu(), b[k].detach().cpu()) for k in a)


def window_view(segment):
    x = np.asarray(segment)
    v = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0)[:-1].swapaxes(1, 2)
    if v.shape[0] != len(x) - WINDOW:
        raise AssertionError("unexpected window count")
    return v


def window_labels(point_labels):
    y = np.asarray(point_labels, dtype=np.int64).reshape(-1)
    if y.size <= WINDOW:
        return np.zeros((0,), dtype=np.int64)
    v = np.lib.stride_tricks.sliding_window_view(y, WINDOW)[:-1].max(axis=1)
    if v.shape[0] != y.size - WINDOW:
        raise AssertionError("unexpected window-label count")
    return v.astype(np.int64, copy=False)


def source_standardizer(source_sequence, bounds):
    raw = np.asarray(source_sequence, dtype=np.float64)
    train_end = int(bounds[1])
    mean = np.mean(raw[:train_end], axis=0).astype(np.float64)
    std = np.std(raw[:train_end], axis=0).astype(np.float64).copy()
    std[std == 0.0] = 1.0
    return mean, std


def source_standardize(sequence, mean, std):
    raw = np.asarray(sequence, dtype=np.float64)
    return ((raw - mean) / std).astype(np.float32)


def source_trainval_eligibility(sequence, trainval_labels, bounds, channels):
    """Check only source train/validation eligibility (TS17 requirements)."""
    x = np.asarray(sequence)
    y = np.asarray(trainval_labels).reshape(-1)
    b = [int(v) for v in bounds]
    reasons = []
    if x.ndim != 2 or x.shape[1] != int(channels):
        reasons.append("source sequence must be 2-D with %d channels" % int(channels))
    if len(b) != 3 or not (b[0] == 0 and 0 < b[1] < b[2] == len(x)):
        reasons.append("bad source split bounds")
    if x.size and not np.isfinite(x).all():
        reasons.append("non-finite source values")
    if y.shape != (b[2],):
        reasons.append("trainval label length must equal bounds[2]")
    elif not np.isin(y, (0, 1)).all():
        reasons.append("source trainval labels contain values outside {0,1}")
    window_counts = {}
    point_counts = {}
    if len(reasons) == 0:
        for name, lo, hi in (("train", b[0], b[1]), ("val", b[1], b[2])):
            wl = window_labels(y[lo:hi])
            n = int(wl.size)
            pos = int(wl.sum())
            window_counts[name] = {"windows": n, "normal": n - pos, "anomaly": pos}
            yp = y[lo:hi]
            pp = int(yp.sum())
            point_counts[name] = {"points": int(yp.size), "normal": int(yp.size) - pp, "anomaly": pp}
            if n <= 0:
                reasons.append("%s has no windows" % name)
            elif pos == 0:
                reasons.append("%s has 0 positive windows" % name)
            elif n - pos == 0:
                reasons.append("%s has 0 negative windows" % name)
    return {
        "eligible": not reasons,
        "reasons": reasons,
        "window_counts": window_counts,
        "point_counts": point_counts,
    }


def model_protocol(plan, channels, dataset=None):
    """Return the TS19 ts3_model protocol with a scalar input channel count."""
    mc = plan.get("model") if isinstance(plan, dict) else None
    if not isinstance(mc, dict):
        mc = {}
    ch = mc.get("channels", mc.get("num_channels", DEFAULT_MODEL["channels"]))
    kernel = int(mc.get("kernel_size", DEFAULT_MODEL["kernel_size"]))
    dil = int(mc.get("dilation_factor", DEFAULT_MODEL["dilation_factor"]))
    stride = int(mc.get("stride", DEFAULT_MODEL["stride"]))
    dropout = float(mc.get("dropout", DEFAULT_MODEL["dropout"]))
    ncls = int(mc.get("num_classes", DEFAULT_MODEL["num_classes"]))
    if [int(v) for v in ch] != list(DEFAULT_MODEL["channels"]):
        raise ValueError("TS20 S1 protocol requires TS19 model channels [128, 256, 512], got %r" % (ch,))
    if (kernel, dil, stride) != (DEFAULT_MODEL["kernel_size"], DEFAULT_MODEL["dilation_factor"],
                                 DEFAULT_MODEL["stride"]):
        raise ValueError("TS20 S1 protocol model architecture mismatch in plan.json")
    if abs(dropout - DEFAULT_MODEL["dropout"]) > 1e-12 or ncls != NUM_CLASSES:
        raise ValueError("TS20 S1 protocol requires dropout=0.1 and num_classes=2")
    if channels is None:
        raise ValueError("channels is required")
    channels = int(channels)
    if "num_inputs" in mc:
        ni = mc["num_inputs"]
        if isinstance(ni, dict):
            if dataset is not None and dataset in ni and int(ni[dataset]) != channels:
                raise ValueError("channel mismatch for %s: plan=%r entry=%d" % (dataset, ni[dataset], channels))
        elif int(ni) != channels:
            raise ValueError("channel mismatch: plan=%r entry=%d" % (ni, channels))
    return {
        "model": {
            "num_classes": NUM_CLASSES,
            "anomaly_class": 1,
            "normal_class": 0,
            "temporal_conv": {
                "num_inputs": channels,
                "num_channels": list(DEFAULT_MODEL["channels"]),
                "kernel_size": DEFAULT_MODEL["kernel_size"],
                "dilation_factor": DEFAULT_MODEL["dilation_factor"],
                "stride": DEFAULT_MODEL["stride"],
                "dropout": DEFAULT_MODEL["dropout"],
            },
        }
    }


def build_model(plan, channels, dataset=None):
    return build_ts3_model(model_protocol(plan, channels, dataset))


def _plan_like(obj):
    return isinstance(obj, dict) and any(k in obj for k in ("seeds", "model", "sources", "training", "experiment", "schema"))


def _rel_to_root(path, root):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def resolve_plan(root, plan_path=None):
    """Resolve standalone local plan.json or bind authoritative ../plan.json.

    Parent/explicit plans override local seeds/model/sources/training when they
    provide them; the local plan supplies missing fields.  The SHA-256 of the
    authoritative plan file is the binding recorded in metadata/identity.
    """
    import copy
    root = Path(root).resolve()
    local_path = root / "plan.json"
    parent_path = root.parent / "plan.json"
    local = read_json(local_path) if local_path.is_file() else None
    if local is not None and not isinstance(local, dict):
        raise ValueError("local plan.json must be an object")
    authoritative = None
    source_obj = None
    mode = "local"
    if plan_path is not None:
        p = Path(plan_path).expanduser()
        if not p.is_absolute():
            p = (Path.cwd() / p) if (Path.cwd() / p).is_file() else (root / p)
        p = p.resolve()
        if not p.is_file():
            raise FileNotFoundError("explicit plan.json not found: " + str(p))
        source_obj = read_json(p)
        if not _plan_like(source_obj):
            raise ValueError("explicit plan is not a plan object: " + str(p))
        authoritative = p
        mode = "explicit"
    elif parent_path.is_file():
        try:
            obj = read_json(parent_path)
        except Exception as exc:
            raise ValueError("cannot parse parent plan.json %s: %s" % (parent_path, exc))
        if _plan_like(obj) and ("seeds" in obj or "model" in obj or str(obj.get("experiment", "")) == "TS21"):
            source_obj = obj
            authoritative = parent_path.resolve()
            mode = "parent"
        else:
            source_obj = None
    if authoritative is None:
        if local is None:
            raise FileNotFoundError("plan.json missing in source directory and parent: " + str(root))
        authoritative = local_path.resolve()
        source_obj = local
        mode = "local"
    plan = copy.deepcopy(local) if local is not None else {}
    if authoritative != local_path.resolve():
        for k, v in source_obj.items():
            plan[k] = copy.deepcopy(v)
    plan["_plan_binding"] = {
        "mode": mode,
        "path": _rel_to_root(authoritative, root),
        "sha256": file_sha256(authoritative),
        "authoritative_path": str(authoritative).replace("\\", "/"),
        "local_plan_path": "plan.json",
        "local_plan_sha256": file_sha256(local_path) if local_path.is_file() else None,
        "parent_plan_path": "../plan.json",
        "parent_plan_present": bool(parent_path.is_file()),
    }
    return plan


def validate_protocol(plan):
    tr = plan.get("training")
    if isinstance(tr, dict):
        checks = [
            ("epochs", EPOCHS), ("batch_size", BATCH_SIZE), ("eval_batch_size", EVAL_BATCH_SIZE),
            ("learning_rate", LEARNING_RATE), ("weight_decay", WEIGHT_DECAY),
        ]
        for k, expected in checks:
            if k in tr and float(tr[k]) != float(expected):
                raise ValueError("plan training.%s=%r disagrees with TS20 ordinary S1 value %r" % (k, tr[k], expected))
        if "adam_betas" in tr and [float(v) for v in tr["adam_betas"]] != [float(x) for x in ADAM_BETAS]:
            raise ValueError("plan training.adam_betas disagrees with TS20 ordinary S1")
        if "optimizer" in tr and str(tr["optimizer"]) != "Adam":
            raise ValueError("plan optimizer must be Adam")
        if "seeds" in tr and [int(v) for v in tr["seeds"]] != [int(v) for v in plan.get("seeds", [])]:
            raise ValueError("plan training.seeds disagrees with plan seeds")
    model = plan.get("model")
    if not isinstance(model, dict):
        raise ValueError("plan.json must contain model protocol")
    return plan


def plan_binding_summary(plan):
    b = plan.get("_plan_binding") or {}
    return {
        "mode": b.get("mode"),
        "path": b.get("path"),
        "sha256": b.get("sha256"),
        "local_plan_sha256": b.get("local_plan_sha256"),
        "parent_plan_path": b.get("parent_plan_path"),
        "parent_plan_present": b.get("parent_plan_present"),
    }


def load_plan_bundle(root, plan_path=None):
    root = Path(root)
    plan = validate_protocol(resolve_plan(root, plan_path))
    seeds = plan.get("seeds")
    if not isinstance(seeds, list) or len(seeds) == 0:
        raise ValueError("plan.json must contain non-empty seeds")
    seeds = [int(s) for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError("plan.json contains duplicate seeds")
    sources_path = root / "data" / "sources.json"
    entries = read_json(sources_path)
    if not isinstance(entries, list) or len(entries) == 0:
        raise ValueError("data/sources.json must be a non-empty list; run prepare21.py or check selected source")
    seen = set()
    for e in entries:
        if not isinstance(e, dict):
            raise ValueError("sources.json entries must be objects")
        dataset = e.get("dataset")
        source = str(e.get("source"))
        key = (dataset, source)
        if key in seen:
            raise ValueError("duplicate source in sources.json: %r" % (key,))
        seen.add(key)
        if dataset not in EXPECTED_CHANNELS:
            raise ValueError("train.py only handles new-domain sources Boiler/MSL, got %r" % (dataset,))
        if int(e.get("channels", -1)) != EXPECTED_CHANNELS[dataset]:
            raise ValueError("unexpected channels for %s/%s: %r" % (dataset, source, e.get("channels")))
        if int(e.get("window", -1)) != WINDOW or int(e.get("stride", -1)) != STRIDE:
            raise ValueError("unexpected window/stride for %s/%s" % (dataset, source))
        split = e.get("split")
        if not isinstance(split, list) or len(split) != 3:
            raise ValueError("bad split for %s/%s" % (dataset, source))
        # Cross-check required metadata if the bound plan contains this source entry.
        for pe in plan.get("sources", []) or []:
            if isinstance(pe, dict) and pe.get("dataset") == dataset and str(pe.get("source")) == source:
                if int(pe.get("channels", -1)) != int(e["channels"]) or [int(v) for v in pe.get("split", [])] != [int(v) for v in split]:
                    raise ValueError("sources.json disagrees with plan.json for %s/%s" % (dataset, source))
    return plan, entries, seeds, plan["_plan_binding"]


def load_plan_and_sources(root, plan_path=None):
    plan, entries, seeds, _binding = load_plan_bundle(root, plan_path)
    return plan, entries, seeds


def _check_tensor_meta(root, dataset, source, key, meta):
    if not isinstance(meta, dict):
        raise ValueError("missing tensor metadata %s/%s/%s" % (dataset, source, key))
    rel = Path(str(meta.get("path", "")))
    if not str(rel) or rel.is_absolute() or ".." in rel.parts:
        raise ValueError("unsafe tensor path in sources.json: %r" % (str(rel),))
    expected_prefix = Path("data") / "blind_src" / dataset / source
    try:
        rel.relative_to(expected_prefix)
    except ValueError:
        raise ValueError("source tensor must live under data/blind_src/%s/%s: %s" % (dataset, source, rel))
    p = (root / rel).resolve()
    try:
        p.relative_to(root.resolve())
    except ValueError:
        raise ValueError("tensor path escapes TS20 root: " + str(rel))
    if not p.is_file():
        raise FileNotFoundError(p)
    if int(meta.get("bytes", -1)) != p.stat().st_size:
        raise ValueError("source tensor size mismatch: " + str(p))
    sha = file_sha256(p)
    if sha != meta.get("sha256"):
        raise ValueError("source tensor sha256 mismatch: " + str(p))
    arr = np.load(p, allow_pickle=False)
    if [int(v) for v in arr.shape] != [int(v) for v in meta.get("shape", [])]:
        raise ValueError("source tensor shape mismatch: " + str(p))
    if str(arr.dtype) != str(meta.get("dtype")):
        raise ValueError("source tensor dtype mismatch: " + str(p))
    meta = dict(meta)
    meta["resolved_path"] = p
    return arr, meta


def load_source_data(root, entry):
    root = Path(root).resolve()
    dataset = entry["dataset"]
    source = str(entry["source"])
    channels = int(entry["channels"])
    split = [int(v) for v in entry["split"]]
    if dataset not in EXPECTED_CHANNELS or channels != EXPECTED_CHANNELS[dataset]:
        raise ValueError("bad dataset/channels for %s/%s" % (dataset, source))
    if len(split) != 3 or not (split[0] == 0 and 0 < split[1] < split[2]):
        raise ValueError("bad split metadata for %s/%s" % (dataset, source))
    if int(entry.get("window", -1)) != WINDOW or int(entry.get("stride", -1)) != STRIDE:
        raise ValueError("bad window/stride metadata for %s/%s" % (dataset, source))
    tensors = entry.get("tensors")
    if not isinstance(tensors, dict):
        raise ValueError("missing tensors metadata for %s/%s" % (dataset, source))
    required = ("train_x", "train_y", "val_x", "val_y")
    if set(tensors.keys()) != set(required):
        raise ValueError("blind_src tensors must be exactly train/val features and labels for %s/%s" % (dataset, source))
    arrs = {}
    for key in required:
        arr, _ = _check_tensor_meta(root, dataset, source, key, tensors[key])
        arrs[key] = arr
    train_x, train_y = arrs["train_x"], arrs["train_y"]
    val_x, val_y = arrs["val_x"], arrs["val_y"]
    train_end, val_end = split[1], split[2]
    if train_x.ndim != 2 or train_x.shape != (train_end, channels):
        raise ValueError("bad train_x shape for %s/%s: %r" % (dataset, source, train_x.shape))
    if val_x.ndim != 2 or val_x.shape != (val_end - train_end, channels):
        raise ValueError("bad val_x shape for %s/%s: %r" % (dataset, source, val_x.shape))
    if train_y.shape != (train_end,) or val_y.shape != (val_end - train_end,):
        raise ValueError("bad label shapes for %s/%s" % (dataset, source))
    if str(train_x.dtype) != "float64" or str(val_x.dtype) != "float64":
        raise ValueError("blind_src source features must be float64 raw tensors: %s/%s" % (dataset, source))
    if str(train_y.dtype) != "int64" or str(val_y.dtype) != "int64":
        raise ValueError("blind_src source labels must be int64: %s/%s" % (dataset, source))
    if not np.isfinite(train_x).all() or not np.isfinite(val_x).all():
        raise ValueError("non-finite source feature values: %s/%s" % (dataset, source))
    if not np.isin(train_y, (0, 1)).all() or not np.isin(val_y, (0, 1)).all():
        raise ValueError("source point labels outside {0,1}: %s/%s" % (dataset, source))
    source_points = int(entry.get("source_points", -1))
    if source_points != val_end:
        raise ValueError("source_points mismatch for %s/%s" % (dataset, source))
    # Recompute eligibility and counts from exported point labels; never trust metadata blindly.
    full_x = np.concatenate((train_x, val_x), axis=0) if dataset != "SMD" else None
    full_y = np.concatenate((train_y, val_y), axis=0)
    elig = source_trainval_eligibility(full_x, full_y, split, channels)
    stored_elig = entry.get("eligible")
    if stored_elig is not True:
        reasons = []
        if isinstance(entry.get("eligibility"), dict):
            reasons = list(entry["eligibility"].get("reasons", []))
        if not reasons:
            reasons = list(elig.get("reasons") or ["sources.json marks source ineligible"])
        raise SourceIneligibleError("SOURCE INELIGIBLE %s/%s: %s" % (dataset, source, "; ".join(reasons)))
    if not elig["eligible"]:
        raise SourceIneligibleError("SOURCE INELIGIBLE %s/%s: %s" % (dataset, source, "; ".join(elig["reasons"])))
    if entry.get("window_counts") != elig["window_counts"]:
        raise ValueError("sources.json window counts disagree with exported tensors for %s/%s" % (dataset, source))
    if entry.get("point_counts") != elig["point_counts"]:
        raise ValueError("sources.json point counts disagree with exported tensors for %s/%s" % (dataset, source))
    if entry.get("boundary", {}).get("event_disjoint") is not True or entry.get("boundary", {}).get("shared_event_train_val") is not False:
        raise ValueError("source metadata must record event_disjoint=true and shared_event_train_val=false for TS21 supervised sources")
    mean, std = source_standardizer(full_x, split)
    z = source_standardize(full_x, mean, std)
    train_raw, val_raw = z[:train_end], z[train_end:val_end]
    train_w = window_view(train_raw)
    val_w = window_view(val_raw)
    train_wy = window_labels(train_y)
    val_wy = window_labels(val_y)
    if train_w.shape != (train_wy.shape[0], WINDOW, channels) or val_w.shape != (val_wy.shape[0], WINDOW, channels):
        raise AssertionError("window feature/label shape mismatch for %s/%s" % (dataset, source))
    return {
        "dataset": dataset,
        "source": source,
        "channels": channels,
        "split": split,
        "b": split,
        "sequence": full_x,
        "labels": full_y,
        "mean": mean,
        "std": std,
        "z": z,
        "train_windows": train_w,
        "val_windows": val_w,
        "train_labels": train_wy,
        "val_labels": val_wy,
        "train_class_counts": [int((train_wy == 0).sum()), int((train_wy == 1).sum())],
        "val_class_counts": [int((val_wy == 0).sum()), int((val_wy == 1).sum())],
        "entry": entry,
        "num_inputs": channels,
    }


def set_tf32():
    if torch.cuda.is_available():
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(spec):
    spec = str(spec).lower()
    if spec == "auto":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for production S1 training; use --device cpu only for tiny local validation fixtures")
        return torch.device("cuda")
    if spec == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    if spec == "cpu":
        return torch.device("cpu")
    raise ValueError("unknown device: " + str(spec))


def rel(root, path):
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def run_id(dataset, source, seed):
    return "s1_%s_%s_seed%d" % (dataset, source, int(seed))


def run_paths(root, dataset, source, seed):
    d = Path(root) / "weights" / dataset / str(source)
    stem = "seed%d" % int(seed)
    return {
        "dir": d,
        "pt": d / (stem + ".pt"),
        "json": d / (stem + ".json"),
        "epochs": d / (stem + ".epochs.json"),
        "log": d / (stem + ".log"),
        "resume": d / (stem + ".resume.pt"),
        "name_pt": stem + ".pt",
        "name_json": stem + ".json",
        "name_epochs": stem + ".epochs.json",
        "name_log": stem + ".log",
        "name_resume": stem + ".resume.pt",
    }


def epoch_orders(seed, n, epochs):
    rows = []
    for epoch in range(1, int(epochs) + 1):
        g = torch.Generator(device="cpu").manual_seed(int(seed) * 1000 + int(epoch))
        p = torch.randperm(int(n), generator=g, dtype=torch.int64).numpy()
        rows.append(p)
    return np.stack(rows, axis=0)


def order_info(seed, n, epochs):
    orders = epoch_orders(seed, n, epochs)
    per = [hashlib.sha256(np.ascontiguousarray(orders[i], dtype="<i8").tobytes()).hexdigest()
           for i in range(orders.shape[0])]
    bs = BATCH_SIZE
    return orders, {
        "seed": int(seed), "n": int(n), "epochs": int(orders.shape[0]),
        "schedule": ORDER_SCHEDULE, "per_epoch_sha256": per,
        "aggregate_sha256": canonical_sha256({"per_epoch_sha256": per}),
        "batch_size": bs, "batches_per_epoch": int(math.ceil(int(n) / bs)),
        "last_batch_size": int(int(n) % bs) or bs,
    }


def predict_logits(model, windows, device, batch=EVAL_BATCH_SIZE):
    model.eval()
    parts = []
    with torch.no_grad():
        for s in range(0, len(windows), int(batch)):
            x = torch.from_numpy(np.ascontiguousarray(windows[s:s + batch], dtype=np.float32)).to(device)
            logits = model(x)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite logits during validation")
            parts.append(logits.detach().to(device="cpu", dtype=torch.float32).numpy())
    out = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
    if out.shape != (len(windows), NUM_CLASSES):
        raise AssertionError("logit shape mismatch")
    return out


def metrics_from_logits(logits, labels):
    logits = np.asarray(logits, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    if y.size == 0 or len(np.unique(y)) < 2:
        raise ValueError("validation metrics require both classes")
    logits_t = torch.from_numpy(logits)
    probs = torch.softmax(logits_t, dim=1).numpy()
    score = probs[:, -1].astype(np.float64)
    ap = float(average_precision_score(y, score))
    auroc = float(roc_auc_score(y, score))
    binary_logit = logits_t[:, -1] - torch.logsumexp(logits_t[:, :-1], dim=1)
    val_loss = float(F.binary_cross_entropy_with_logits(binary_logit, torch.from_numpy(y).to(torch.float32)).item())
    if not (math.isfinite(ap) and math.isfinite(auroc) and math.isfinite(val_loss)):
        raise FloatingPointError("non-finite validation metric")
    return {"val_average_precision": ap, "val_auroc": auroc, "val_loss": val_loss}


def select_best_epoch(rows):
    if not rows:
        raise ValueError("no epoch records to select from")
    return min(rows, key=lambda r: (-float(r["val_average_precision"]), -float(r["val_auroc"]), int(r["epoch"])))


def select_key(row):
    return (-float(row["val_average_precision"]), -float(row["val_auroc"]), int(row["epoch"]))


def source_files_digest(entry):
    items = entry.get("source_files")
    if not isinstance(items, list):
        raise ValueError("sources.json entry missing source_files list")
    return canonical_sha256(items)


def run_identity(plan, entry, data, seed, epochs):
    dataset = entry["dataset"]
    source = str(entry["source"])
    proto = model_protocol(plan, int(entry["channels"]), dataset)
    binding = plan.get("_plan_binding") or {}
    return {
        "schema": SCHEMA_IDENTITY,
        "experiment": "TS21",
        "stage": "S1",
        "plan_sha256": binding.get("sha256"),
        "dataset": dataset,
        "source": source,
        "seed": int(seed),
        "channels": int(entry["channels"]),
        "split": [int(v) for v in entry["split"]],
        "source_points": int(data["sequence"].shape[0]),
        "window": WINDOW,
        "stride": STRIDE,
        "epochs": int(epochs),
        "batch_size": BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "adam_betas": list(ADAM_BETAS),
        "optimizer": "Adam",
        "loss": "cross_entropy mean, natural window frequencies, no class weights",
        "order_schedule": ORDER_SCHEDULE,
        "model_protocol": proto,
        "tensor_sha256": {k: entry["tensors"][k]["sha256"] for k in ("train_x", "train_y", "val_x", "val_y")},
        "source_files_sha256": source_files_digest(entry),
    }


def _validate_rows(rows, epochs):
    if not isinstance(rows, list) or len(rows) > int(epochs):
        raise ValueError("bad epoch rows length")
    for i, r in enumerate(rows, start=1):
        if int(r.get("epoch", -1)) != i:
            raise ValueError("epoch rows are not contiguous from 1")
        for k in ("train_loss", "val_average_precision", "val_auroc", "val_loss", "seconds"):
            v = float(r[k])
            if not math.isfinite(v):
                raise ValueError("non-finite epoch field %s" % k)


def _validate_best_state(state, protocol):
    if not isinstance(state, dict) or not state or any(not torch.is_tensor(v) for v in state.values()):
        raise ValueError("best state must be a pure tensor state_dict")
    model = build_ts3_model(protocol)
    expected = model.state_dict()
    if set(state.keys()) != set(expected.keys()):
        raise ValueError("state_dict keys do not match TS19 ts3_model")
    for k, v in expected.items():
        if tuple(state[k].shape) != tuple(v.shape):
            raise ValueError("state_dict shape mismatch at %s" % k)
    model.load_state_dict(state, strict=True)
    return model


def verify_completed(root, plan, entry, data, seed, expected_epochs=None):
    root = Path(root).resolve()
    dataset, source = entry["dataset"], str(entry["source"])
    paths = run_paths(root, dataset, source, seed)
    for k in ("pt", "json", "epochs", "log"):
        if not paths[k].is_file():
            raise FileNotFoundError("completed run missing %s: %s" % (k, paths[k]))
    meta = read_json(paths["json"])
    if meta.get("schema") != SCHEMA_RUN or meta.get("completed") is not True:
        raise ValueError("run metadata schema/completion invalid: " + str(paths["json"]))
    epochs = int(meta.get("epochs", -1))
    if expected_epochs is not None and epochs != int(expected_epochs):
        raise ValueError("run epochs mismatch: stored=%d expected=%d" % (epochs, int(expected_epochs)))
    if epochs <= 0:
        raise ValueError("bad epochs in run metadata")
    if (meta.get("dataset") != dataset or str(meta.get("source")) != source
            or int(meta.get("seed", -1)) != int(seed) or int(meta.get("channels", -1)) != int(entry["channels"])
            or [int(v) for v in meta.get("split", [])] != [int(v) for v in entry["split"]]):
        raise ValueError("run metadata source identity mismatch: " + str(paths["json"]))
    identity = run_identity(plan, entry, data, seed, epochs)
    identity_sha = canonical_sha256(identity)
    if meta.get("identity_sha256") != identity_sha or canonical_sha256(meta.get("identity")) != identity_sha:
        raise ValueError("run identity/hash mismatch: " + str(paths["json"]))
    if meta.get("checkpoint_format") != "pure_state_dict":
        raise ValueError("checkpoint format must be pure_state_dict")
    if (meta.get("checkpoint_path") != rel(root, paths["pt"])
            or meta.get("epochs_path") != rel(root, paths["epochs"])
            or meta.get("log_path") != rel(root, paths["log"])):
        raise ValueError("run metadata path mismatch")
    if int(meta.get("checkpoint_bytes", -1)) != paths["pt"].stat().st_size:
        raise ValueError("checkpoint bytes mismatch")
    pt_sha = file_sha256(paths["pt"])
    ep_sha = file_sha256(paths["epochs"])
    log_sha = file_sha256(paths["log"])
    if meta.get("checkpoint_sha256") != pt_sha:
        raise ValueError("checkpoint sha256 mismatch")
    if meta.get("epochs_sha256") != ep_sha:
        raise ValueError("epochs sha256 mismatch")
    if meta.get("log_sha256") != log_sha:
        raise ValueError("log sha256 mismatch")
    files = meta.get("files")
    if (not isinstance(files, dict) or files.get(paths["name_pt"]) != pt_sha
            or files.get(paths["name_epochs"]) != ep_sha
            or files.get(paths["name_log"]) != log_sha):
        raise ValueError("run files hash map mismatch")
    rows = read_json(paths["epochs"])
    _validate_rows(rows, epochs)
    if len(rows) != epochs:
        raise ValueError("epochs record length mismatch")
    best = select_best_epoch(rows)
    if int(meta.get("selected_epoch", -1)) != int(best["epoch"]):
        raise ValueError("selected epoch does not follow AP->AUROC->earliest rule")
    for k in ("val_average_precision", "val_auroc", "val_loss"):
        if not math.isclose(float(meta.get(k)), float(best[k]), rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError("run metadata best metric mismatch: " + k)
    if int(meta.get("train_windows", -1)) != int(len(data["train_labels"])) or int(meta.get("val_windows", -1)) != int(len(data["val_labels"])):
        raise ValueError("run metadata window count mismatch")
    if [int(v) for v in meta.get("train_class_counts", [])] != data["train_class_counts"] or [int(v) for v in meta.get("val_class_counts", [])] != data["val_class_counts"]:
        raise ValueError("run metadata class count mismatch")
    orders, ometa = order_info(seed, len(data["train_labels"]), epochs)
    if meta.get("order_aggregate_sha256") != ometa["aggregate_sha256"] or meta.get("order_per_epoch_sha256") != ometa["per_epoch_sha256"]:
        raise ValueError("run metadata order schedule hash mismatch")
    proto = model_protocol(plan, int(entry["channels"]), dataset)
    sd = load_pure_state_dict(paths["pt"])
    if state_dict_digest(sd) != meta.get("state_dict_digest"):
        raise ValueError("checkpoint state_dict_digest mismatch")
    model = _validate_best_state(sd, proto)
    if not sd_equal(model.state_dict(), sd):
        raise ValueError("strict state_dict round-trip failed")
    if meta.get("config_file_sha256") != file_sha256(root / "data" / "sources.json"):
        raise ValueError("sources.json hash changed since run")
    binding = plan.get("_plan_binding") or {}
    if meta.get("plan_sha256") != binding.get("sha256"):
        raise ValueError("bound plan.json hash changed since run")
    if meta.get("plan_binding") != plan_binding_summary(plan):
        raise ValueError("plan binding metadata changed since run")
    return meta


def _load_resume(path, identity_sha, epochs):
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError("cannot load resume checkpoint %s: %s" % (path, exc))
    if not isinstance(obj, dict) or obj.get("schema") != SCHEMA_RESUME:
        raise RuntimeError("bad resume checkpoint schema: " + str(path))
    if obj.get("identity_sha256") != identity_sha or canonical_sha256(obj.get("identity")) != identity_sha:
        raise RuntimeError("resume checkpoint identity mismatch; refusing to continue incompatible work")
    if int(obj.get("epochs", -1)) != int(epochs):
        raise RuntimeError("resume checkpoint epochs mismatch")
    rows = obj.get("rows")
    _validate_rows(rows, epochs)
    next_epoch = int(obj.get("next_epoch", -1))
    if next_epoch != len(rows) + 1 or not (2 <= next_epoch <= epochs + 1):
        raise RuntimeError("resume checkpoint progress is inconsistent")
    best_epoch = int(obj.get("best_epoch", -1))
    best = select_best_epoch(rows)
    if int(best["epoch"]) != best_epoch or list(obj.get("best_key", [])) != list(select_key(best)):
        raise RuntimeError("resume checkpoint best epoch/key inconsistent")
    for k in ("best_state", "model_state", "optimizer_state", "torch_rng_state"):
        if k not in obj:
            raise RuntimeError("resume checkpoint missing " + k)
    return obj


def _finalize(root, plan, entry, data, seed, device, epochs, rows, best_epoch, best_state,
              resumed_from=None):
    root = Path(root).resolve()
    dataset, source = entry["dataset"], str(entry["source"])
    paths = run_paths(root, dataset, source, seed)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    _validate_rows(rows, epochs)
    if len(rows) != int(epochs):
        raise ValueError("cannot finalize incomplete epoch records")
    best = select_best_epoch(rows)
    if int(best["epoch"]) != int(best_epoch):
        raise RuntimeError("best epoch bookkeeping mismatch at finalize")
    proto = model_protocol(plan, int(entry["channels"]), dataset)
    best_state_cpu = {k: v.detach().to("cpu").contiguous().clone() for k, v in best_state.items()}
    _validate_best_state(best_state_cpu, proto)
    write_json_atomic(paths["epochs"], rows)
    atomic_torch_save(best_state_cpu, paths["pt"])
    # Strict pure-state round trip before publishing metadata.
    saved = load_pure_state_dict(paths["pt"])
    if not sd_equal(saved, best_state_cpu):
        raise RuntimeError("saved pure state_dict differs from best state")
    model = _validate_best_state(saved, proto)
    if not sd_equal(model.state_dict(), saved):
        raise RuntimeError("saved checkpoint does not round-trip through TS19 model")
    append_log(paths, "FINALIZE %s epochs=%d selected_epoch=%d val_average_precision=%.8f val_auroc=%.8f val_loss=%.8f" % (
        run_id(dataset, source, seed), int(epochs), int(best_epoch),
        float(best["val_average_precision"]), float(best["val_auroc"]), float(best["val_loss"])))
    pt_sha = file_sha256(paths["pt"])
    ep_sha = file_sha256(paths["epochs"])
    log_sha = file_sha256(paths["log"])
    binding = plan.get("_plan_binding") or {}
    identity = run_identity(plan, entry, data, seed, epochs)
    identity_sha = canonical_sha256(identity)
    orders, ometa = order_info(seed, len(data["train_labels"]), epochs)
    meta = {
        "schema": SCHEMA_RUN,
        "experiment": "TS21",
        "stage": "S1",
        "branch": "selected_msl_source_supervised_ordinary",
        "run_id": run_id(dataset, source, seed),
        "dataset": dataset,
        "source": source,
        "seed": int(seed),
        "channels": int(entry["channels"]),
        "classes": NUM_CLASSES,
        "normal_class_count": 1,
        "anomaly_index": 1,
        "split": [int(v) for v in entry["split"]],
        "split_bounds_points": [int(v) for v in entry["split"]],
        "source_points": int(len(data["sequence"])),
        "split_points": {"train": int(entry["split"][1]), "val": int(entry["split"][2] - entry["split"][1])},
        "window": WINDOW,
        "stride": STRIDE,
        "train_windows": int(len(data["train_labels"])),
        "val_windows": int(len(data["val_labels"])),
        "train_class_counts": [int(v) for v in data["train_class_counts"]],
        "val_class_counts": [int(v) for v in data["val_class_counts"]],
        "epochs": int(epochs),
        "selected_epoch": int(best_epoch),
        "selection_rule": SELECTION_RULE,
        "val_average_precision": float(best["val_average_precision"]),
        "val_auroc": float(best["val_auroc"]),
        "val_loss": float(best["val_loss"]),
        "checkpoint_path": rel(root, paths["pt"]),
        "checkpoint_format": "pure_state_dict",
        "checkpoint_bytes": int(paths["pt"].stat().st_size),
        "checkpoint_sha256": pt_sha,
        "state_dict_digest": state_dict_digest(saved),
        "epochs_path": rel(root, paths["epochs"]),
        "epochs_sha256": ep_sha,
        "log_path": rel(root, paths["log"]),
        "log_sha256": log_sha,
        "files": {paths["name_pt"]: pt_sha, paths["name_epochs"]: ep_sha, paths["name_log"]: log_sha},
        "identity": identity,
        "identity_sha256": identity_sha,
        "order_schedule": ometa["schedule"],
        "order_per_epoch_sha256": ometa["per_epoch_sha256"],
        "order_aggregate_sha256": ometa["aggregate_sha256"],
        "batches_per_epoch": ometa["batches_per_epoch"],
        "last_batch_size": ometa["last_batch_size"],
        "initialization": "scratch",
        "encoder_parent": None,
        "training_label_source": "source_train_window_binary",
        "source_eligible": True,
        "event_disjoint": entry.get("boundary", {}).get("event_disjoint"),
        "shared_event_train_val": entry.get("boundary", {}).get("shared_event_train_val"),
        "split_inside_event": entry.get("boundary", {}).get("inside_event"),
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "adam_betas": list(ADAM_BETAS),
        "batch_size": BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "model_protocol": proto,
        "source_tensor_sha256": {k: entry["tensors"][k]["sha256"] for k in ("train_x", "train_y", "val_x", "val_y")},
        "config_file_sha256": file_sha256(root / "data" / "sources.json"),
        "plan_sha256": binding.get("sha256"),
        "plan_binding": plan_binding_summary(plan),
        "train_script_sha256": file_sha256(Path(__file__)),
        "standardizer_fit": "source train segment only [0, split[1]); float64 mean/std; zero std -> 1.0",
        "device": str(device),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "resumed_from_epoch": int(resumed_from) if resumed_from is not None else None,
        "completed": True,
    }
    write_json_atomic(paths["json"], meta)
    checked = verify_completed(root, plan, entry, data, seed, expected_epochs=epochs)
    if paths["resume"].exists():
        paths["resume"].unlink()
    clean_stale_temps(paths)
    return checked


def train_one_run(root, plan, entry, data, seed, device, *, epochs=None, stop_after_epoch=None):
    root = Path(root).resolve()
    device = torch.device(device) if not isinstance(device, torch.device) else device
    seed = int(seed)
    epochs = EPOCHS if epochs is None else int(epochs)
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    dataset, source = entry["dataset"], str(entry["source"])
    paths = run_paths(root, dataset, source, seed)
    rid = run_id(dataset, source, seed)
    identity = run_identity(plan, entry, data, seed, epochs)
    identity_sha = canonical_sha256(identity)
    proto = model_protocol(plan, int(entry["channels"]), dataset)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    final_existing = [paths[k].exists() for k in ("pt", "json", "epochs", "log")]
    if all(final_existing):
        meta = verify_completed(root, plan, entry, data, seed, expected_epochs=epochs)
        if paths["resume"].exists():
            paths["resume"].unlink()
        clean_stale_temps(paths)
        print("SKIP %s verified completed epoch=%d AP=%.8f AUROC=%.8f sha256=%s" % (
            rid, int(meta["selected_epoch"]), float(meta["val_average_precision"]),
            float(meta["val_auroc"]), meta["checkpoint_sha256"]), flush=True)
        return meta
    if any(final_existing) and not paths["resume"].exists():
        raise FileExistsError("partial/unknown final artifacts exist without resume checkpoint: %s" % paths["dir"])
    set_tf32()
    n_train = int(len(data["train_labels"]))
    orders, ometa = order_info(seed, n_train, epochs)
    resumed_from = None
    if paths["resume"].exists():
        resume = _load_resume(paths["resume"], identity_sha, epochs)
        rows = list(resume["rows"])
        best_epoch = int(resume["best_epoch"])
        best_key = tuple(resume["best_key"])
        best_state = {k: v.detach().cpu().clone() for k, v in resume["best_state"].items()}
        _validate_best_state(best_state, proto)
        next_epoch = int(resume["next_epoch"])
        resumed_from = next_epoch - 1
        if next_epoch > epochs:
            append_log(paths, "RESUME %s all epochs already recorded; finalizing" % rid)
            return _finalize(root, plan, entry, data, seed, device, epochs, rows, best_epoch,
                             best_state, resumed_from=resumed_from)
        seed_all(seed)
        model = build_ts3_model(proto).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                                     weight_decay=WEIGHT_DECAY, betas=ADAM_BETAS)
        model.load_state_dict(resume["model_state"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state"])
        if "torch_rng_state" in resume and resume["torch_rng_state"] is not None:
            torch.set_rng_state(resume["torch_rng_state"])
        if resume.get("device_type") != device.type:
            raise RuntimeError("resume checkpoint device mismatch: stored=%r current=%r" % (
                resume.get("device_type"), device.type))
        if device.type == "cuda":
            if resume.get("cuda_rng_states") is not None:
                torch.cuda.set_rng_state_all(resume["cuda_rng_states"])
        write_json_atomic(paths["epochs"], rows)
        append_log(paths, "RESUME %s from epoch %d/%d best_epoch=%s rows=%d" % (
            rid, next_epoch, epochs, best_epoch, len(rows)))
        start_epoch = next_epoch
    else:
        if paths["log"].exists():
            paths["log"].unlink()
        binding = plan.get("_plan_binding") or {}
        append_log(paths, "RUN %s TS21 ordinary S1 device=%s channels=%d split=%r train_windows=%d val_windows=%d train_counts=%r val_counts=%r plan_mode=%s plan_sha256=%s identity_sha256=%s" % (
            rid, str(device), int(entry["channels"]), entry["split"],
            len(data["train_labels"]), len(data["val_labels"]),
            data["train_class_counts"], data["val_class_counts"],
            binding.get("mode"), binding.get("sha256"), identity_sha))
        seed_all(seed)
        model = build_ts3_model(proto).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                                     weight_decay=WEIGHT_DECAY, betas=ADAM_BETAS)
        rows = []
        best_state = None
        best_epoch = None
        best_key = None
        start_epoch = 1
    train_labels = data["train_labels"]
    if not np.isin(train_labels, (0, 1)).all():
        raise ValueError("training labels outside class range")
    bs = BATCH_SIZE
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = orders[epoch - 1].astype(np.int64, copy=False)
        if perm.shape[0] != n_train:
            raise ValueError("bad batch permutation")
        total_loss = 0.0
        seen = 0
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            x = torch.from_numpy(np.ascontiguousarray(data["train_windows"][idx], dtype=np.float32)).to(device)
            y = torch.from_numpy(np.asarray(train_labels[idx], dtype=np.int64)).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            n = int(idx.shape[0])
            total_loss += float(loss.detach().item()) * n
            seen += n
        if seen != len(perm):
            raise RuntimeError("training did not visit every window exactly once")
        val_logits = predict_logits(model, data["val_windows"], device)
        m = metrics_from_logits(val_logits, data["val_labels"])
        row = {"epoch": epoch, "train_loss": float(total_loss / seen),
               **m, "seconds": float(time.perf_counter() - t0)}
        rows.append(row)
        key = select_key(row)
        if best_key is None or key < best_key:
            best_key = key
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        write_json_atomic(paths["epochs"], rows)
        resume_obj = {
            "schema": SCHEMA_RESUME,
            "identity": identity,
            "identity_sha256": identity_sha,
            "epochs": int(epochs),
            "next_epoch": int(epoch + 1),
            "rows": rows,
            "best_epoch": int(best_epoch),
            "best_key": list(best_key),
            "best_state": best_state,
            "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "optimizer_state": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "device_type": device.type,
            "resumed_from_epoch": resumed_from,
        }
        atomic_torch_save(resume_obj, paths["resume"])
        append_log(paths, "%s epoch %02d/%02d train_loss=%.8f val_loss=%.8f AP=%.8f AUROC=%.8f%s" % (
            rid, epoch, epochs, row["train_loss"], row["val_loss"], row["val_average_precision"],
            row["val_auroc"], " *best" if best_epoch == epoch else ""))
        if stop_after_epoch is not None and epoch >= int(stop_after_epoch) and epoch < epochs:
            raise SimulatedInterrupt("local verification stop after epoch %d" % epoch)
    return _finalize(root, plan, entry, data, seed, device, epochs, rows, best_epoch, best_state,
                     resumed_from=resumed_from)


_WORKER_CACHE = {}


def _worker_entry(payload):
    root_s, plan, entry, seed, device_str = payload
    root = Path(root_s)
    device = torch.device(device_str)
    key = (root_s, entry["dataset"], str(entry["source"]), canonical_sha256(entry["tensors"]))
    data = _WORKER_CACHE.get(key)
    if data is None:
        data = load_source_data(root, entry)
        _WORKER_CACHE[key] = data
    meta = train_one_run(root, plan, entry, data, int(seed), device)
    return {
        "dataset": meta["dataset"], "source": meta["source"], "seed": meta["seed"],
        "selected_epoch": meta["selected_epoch"], "val_average_precision": meta["val_average_precision"],
        "val_auroc": meta["val_auroc"], "checkpoint_sha256": meta["checkpoint_sha256"],
        "checkpoint_path": meta["checkpoint_path"], "log_path": meta["log_path"],
    }


def write_manifest(root, plan, entries, seeds):
    """Verify every completed source/seed and publish aggregate hashes/logs manifest."""
    root = Path(root).resolve()
    runs = []
    for entry in entries:
        data = load_source_data(root, entry)
        for seed in seeds:
            meta = verify_completed(root, plan, entry, data, int(seed), expected_epochs=EPOCHS)
            runs.append({
                "dataset": meta["dataset"], "source": meta["source"], "seed": int(meta["seed"]),
                "selected_epoch": int(meta["selected_epoch"]),
                "val_average_precision": float(meta["val_average_precision"]),
                "val_auroc": float(meta["val_auroc"]),
                "checkpoint_path": meta["checkpoint_path"],
                "checkpoint_sha256": meta["checkpoint_sha256"],
                "state_dict_digest": meta["state_dict_digest"],
                "metadata_path": rel(root, run_paths(root, entry["dataset"], str(entry["source"]), int(seed))["json"]),
                "metadata_sha256": file_sha256(run_paths(root, entry["dataset"], str(entry["source"]), int(seed))["json"]),
                "epochs_path": meta["epochs_path"], "epochs_sha256": meta["epochs_sha256"],
                "log_path": meta["log_path"], "log_sha256": meta["log_sha256"],
            })
    manifest = {
        "schema": SCHEMA_MANIFEST,
        "experiment": "TS21",
        "stage": "source",
        "completed": True,
        "epochs": EPOCHS,
        "seeds": [int(s) for s in seeds],
        "plan_binding": plan_binding_summary(plan),
        "sources_json_sha256": file_sha256(root / "data" / "sources.json"),
        "train_script_sha256": file_sha256(Path(__file__)),
        "runs": runs,
        "files": {r["checkpoint_path"]: r["checkpoint_sha256"] for r in runs}
                 | {r["log_path"]: r["log_sha256"] for r in runs},
    }
    path = root / "weights" / "manifest.json"
    write_json_atomic(path, manifest)
    print("MANIFEST %s runs=%d sha256=%s" % (rel(root, path), len(runs), file_sha256(path)), flush=True)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description="TS21 isolated source-only S1 training (TS20 ordinary protocol)")
    ap.add_argument("--lanes", type=int, default=1, help="number of source/seed training workers (cloud: 3)")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--plan", default=None, help="explicit plan.json path (default: parent ../plan.json if present, else local plan.json)")
    ap.add_argument("--dry-run", action="store_true", help="load/bind plan, verify all sources and print run schedule; no training or weights written")
    args = ap.parse_args(argv)
    if args.lanes < 1:
        ap.error("--lanes must be >= 1")
    root = ROOT
    try:
        plan, entries, seeds, binding = load_plan_bundle(root, args.plan)
        print("PLAN BINDING mode=%s path=%s sha256=%s parent_plan_present=%s local_plan_sha256=%s" % (
            binding.get("mode"), binding.get("path"), binding.get("sha256"),
            binding.get("parent_plan_present"), binding.get("local_plan_sha256")), flush=True)
        device = resolve_device(args.device)
        # Preflight every source before any worker starts; ineligible/corrupt sources refuse here.
        preflight = {}
        for entry in entries:
            data = load_source_data(root, entry)
            preflight[(entry["dataset"], str(entry["source"]))] = data
            print("SOURCE READY %s/%s channels=%d split=%r train_windows=%d val_windows=%d train_counts=%r val_counts=%r" % (
                entry["dataset"], entry["source"], int(entry["channels"]), entry["split"],
                len(data["train_labels"]), len(data["val_labels"]),
                data["train_class_counts"], data["val_class_counts"]), flush=True)
        tasks = [(entry, int(seed)) for entry in entries for seed in seeds]
        print("TS21 SOURCE S1: sources=%d seeds=%r runs=%d lanes=%d device=%s epochs=%d" % (
            len(entries), seeds, len(tasks), args.lanes, device, EPOCHS), flush=True)
        if args.dry_run:
            print("DRY RUN OK: preflight passed; no training performed and no weights written; expected outputs:")
            for entry, seed in tasks:
                p = run_paths(root, entry["dataset"], str(entry["source"]), seed)
                print("  %s (log=%s metadata=%s epochs=%s)" % (
                    rel(root, p["pt"]), rel(root, p["log"]), rel(root, p["json"]), rel(root, p["epochs"])), flush=True)
            print("  weights/manifest.json")
            return 0
        if args.lanes == 1:
            for entry, seed in tasks:
                data = preflight[(entry["dataset"], str(entry["source"]))]
                train_one_run(root, plan, entry, data, seed, device)
        else:
            payloads = [(str(root), plan, entry, int(seed), str(device)) for entry, seed in tasks]
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.lanes), mp_context=ctx) as ex:
                futs = {ex.submit(_worker_entry, p): p for p in payloads}
                try:
                    for fut in concurrent.futures.as_completed(futs):
                        result = fut.result()
                        print("RUN DONE %s/%s seed=%d epoch=%d AP=%.8f AUROC=%.8f sha256=%s" % (
                            result["dataset"], result["source"], int(result["seed"]), int(result["selected_epoch"]),
                            float(result["val_average_precision"]), float(result["val_auroc"]),
                            result["checkpoint_sha256"]), flush=True)
                except Exception:
                    for f in futs:
                        f.cancel()
                    raise
        write_manifest(root, plan, entries, seeds)
        print("TS21 SOURCE S1 DONE runs=%d" % len(tasks), flush=True)
        return 0
    except SourceIneligibleError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 2
    except Exception as exc:
        traceback.print_exc()
        print("TS21 source training failed: %s" % exc, file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

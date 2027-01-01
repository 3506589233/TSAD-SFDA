#!/usr/bin/env python3
"""TS18 source-only protocol utilities, copied from TS17/TS1 source rules.

No target sequence or target-label loader is provided here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WINDOW = 100
FALLBACK_EPS = 1e-8


def load_config(root=ROOT):
    return json.loads((Path(root) / "config.json").read_text(encoding="utf-8"))


def canonical_json_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_sha256(obj):
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def file_sha256(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha256_i64(a):
    a = np.ascontiguousarray(np.asarray(a, dtype="<i8"))
    return hashlib.sha256(a.tobytes()).hexdigest()


def window_view(segment):
    x = np.asarray(segment)
    v = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0)[:-1].swapaxes(1, 2)
    if v.shape[0] != len(x) - WINDOW:
        raise AssertionError("unexpected window count")
    return v


def window_labels(point_labels):
    y = np.asarray(point_labels).reshape(-1)
    v = np.lib.stride_tricks.sliding_window_view(y, WINDOW)[:-1].max(axis=1)
    if v.shape[0] != y.size - WINDOW:
        raise AssertionError("unexpected window-label count")
    return v.astype(np.int64)


def source_standardizer(source_sequence, bounds):
    raw = np.asarray(source_sequence, dtype=np.float64)
    train_end = int(bounds[1])
    mean = np.mean(raw[:train_end], axis=0).astype(np.float64)
    std = np.std(raw[:train_end], axis=0).astype(np.float64)
    std = std.copy()
    std[std == 0.0] = 1.0
    return mean, std


def source_standardize(source_sequence, mean, std):
    raw = np.asarray(source_sequence, dtype=np.float64)
    return ((raw - mean) / std).astype(np.float32)


def split_bounds_for_length(n):
    n = int(n)
    if n <= WINDOW:
        raise ValueError("source sequence is too short for window 100")
    return [0, int(n * 0.70), int(n * 0.85), n]


def source_trainval_eligibility(sequence, trainval_labels, bounds, channels=38):
    """Check only source train/val data. Source test labels are never required."""
    x = np.asarray(sequence)
    y = np.asarray(trainval_labels).reshape(-1)
    b = [int(v) for v in bounds]
    reasons = []
    if x.ndim != 2 or x.shape[1] != int(channels):
        reasons.append("source sequence must be 2-D with %d channels" % int(channels))
    if len(b) != 4 or not (b[0] == 0 and b[1] < b[2] < b[3] == len(x)):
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
            neg = n - pos
            window_counts[name] = {"windows": n, "normal": neg, "anomaly": pos}
            yp = y[lo:hi]
            pp = int(yp.sum())
            point_counts[name] = {"points": int(yp.size), "normal": int(yp.size) - pp, "anomaly": pp}
            if n <= 0:
                reasons.append("%s has no windows" % name)
            elif pos == 0:
                reasons.append("%s has 0 positive windows" % name)
            elif neg == 0:
                reasons.append("%s has 0 negative windows" % name)
    return {
        "eligible": not reasons,
        "reasons": reasons,
        "window_counts": window_counts,
        "point_counts": point_counts,
    }


def state_dict_digest(state_dict):
    """Same digest definition used by TS3/TS5_v2 run5 S1 state loaders."""
    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        a = t.numpy()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(a.shape)).encode("ascii"))
        h.update(str(a.dtype).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def load_pure_state_dict_file(path):
    """Load a pure tensor mapping; reject metadata wrappers and non-tensors."""
    import torch

    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict) or not obj:
        raise ValueError("S1 checkpoint must be a non-empty pure state_dict mapping")
    if any(not torch.is_tensor(v) for v in obj.values()):
        raise ValueError("S1 checkpoint contains non-tensor values; metadata wrappers are forbidden")
    return obj


def _safe_cloud_path(cloud, rel):
    rel = str(rel)
    if not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise ValueError("unsafe cloud relative path: " + rel)
    path = (Path(cloud) / rel).resolve()
    try:
        path.relative_to(Path(cloud).resolve())
    except ValueError:
        raise ValueError("cloud path escapes cloud_data: " + rel)
    return path


def verify_cloud_source(root, cfg, source):
    """Verify source manifest allowlist, sizes, shapes, dtypes and SHA256."""
    root = Path(root)
    cloud = root / "cloud_data"
    man = json.loads((cloud / "manifest.json").read_text(encoding="utf-8"))
    if man.get("schema") != "ts18-source-cloud-data-v1":
        raise ValueError("bad TS18 cloud manifest schema")
    entry = man.get("sources", {}).get(str(source))
    if not isinstance(entry, dict):
        raise ValueError("source missing from cloud manifest: " + str(source))
    b = [int(v) for v in cfg["sources"][source]["split_bounds_points"]]
    if [int(v) for v in entry.get("split_bounds_points", [])] != b:
        raise ValueError("cloud manifest split bounds mismatch for " + str(source))
    checks = (
        ("sequence_path", "sequence_sha256", "sequence_bytes", "sequence_shape", "sequence_dtype"),
        ("labels_path", "labels_sha256", "labels_bytes", "labels_shape", "labels_dtype"),
    )
    for path_key, sha_key, bytes_key, shape_key, dtype_key in checks:
        path = _safe_cloud_path(cloud, entry[path_key])
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(entry[bytes_key]):
            raise ValueError("cloud file size mismatch: " + str(path))
        if file_sha256(path) != entry[sha_key]:
            raise ValueError("cloud file sha256 mismatch: " + str(path))
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(arr.shape) != list(entry[shape_key]) or str(arr.dtype) != str(entry[dtype_key]):
            raise ValueError("cloud file shape/dtype mismatch: " + str(path))
    if int(entry.get("labels_length", -1)) != b[2]:
        raise ValueError("cloud trainval label length mismatch")
    return entry

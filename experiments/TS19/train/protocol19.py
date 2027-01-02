#!/usr/bin/env python3
"""TS19 protocol helpers: IO, hashes, target standardization, model, MMD, RNG."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

WINDOW = 100
CHANNELS = 38


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def file_sha256(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def bytes_sha256(data):
    return hashlib.sha256(data).hexdigest()


def array_sha256(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(a.tobytes()).hexdigest()


def canonical_sha256(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                      allow_nan=False).encode("utf-8")).hexdigest()


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_npy(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    with open(tmp, "wb") as f:
        np.save(f, np.ascontiguousarray(arr))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    torch.save(obj, tmp)
    os.replace(tmp, path)


def window_view(segment):
    x = np.asarray(segment)
    v = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0)[:-1].swapaxes(1, 2)
    if v.shape[0] != len(x) - WINDOW:
        raise AssertionError("unexpected window count")
    return v


def target_standardize(target_sequence):
    x = np.asarray(target_sequence, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("target must be 2-D")
    lo = np.quantile(x, 0.01, axis=0)
    hi = np.quantile(x, 0.99, axis=0)
    clipped = np.clip(x, lo, hi)
    wm = clipped.mean(axis=0)
    ws = clipped.std(axis=0)
    rm = x.mean(axis=0)
    rs = x.std(axis=0)
    level1 = ws > 1e-8
    level2 = (~level1) & (rs > 1e-8)
    mean = np.where(level1, wm, rm).astype(np.float64)
    std = np.where(level1, ws, np.where(level2, rs, 0.0)).astype(np.float64)
    z = np.divide(x - mean, std, out=np.zeros_like(x, dtype=np.float64), where=std > 0.0).astype(np.float32)
    if not np.isfinite(z).all():
        raise FloatingPointError("non-finite target normalization")
    return z


def target_windows_from_raw(raw_sequence):
    z = target_standardize(raw_sequence)
    return np.ascontiguousarray(window_view(z), dtype=np.float32)


def model_protocol(model_cfg):
    return {
        "model": {
            "num_classes": int(model_cfg.get("num_classes", 2)),
            "anomaly_class": 1, "normal_class": 0,
            "temporal_conv": {
                "num_inputs": int(model_cfg["num_inputs"]),
                "num_channels": [int(x) for x in model_cfg["channels"]],
                "kernel_size": int(model_cfg["kernel_size"]),
                "dilation_factor": int(model_cfg["dilation_factor"]),
                "stride": int(model_cfg["stride"]),
                "dropout": float(model_cfg["dropout"]),
            },
        }
    }


def build_model_from_cfg(model_cfg, state_dict=None):
    import sys
    here = Path(__file__).resolve().parent
    libdir = str(here / "lib")
    if libdir not in sys.path:
        sys.path.insert(0, libdir)
    import ts3_model as M
    m = M.build_model(model_protocol(model_cfg))
    if state_dict is not None:
        m.load_state_dict(state_dict, strict=True)
    return m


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


def seed_words32(material):
    h = hashlib.sha256(str(material).encode("utf-8")).digest()
    return [int.from_bytes(h[i * 4:(i + 1) * 4], "little") for i in range(8)]


def np_rng(material):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed_words32(material))))


def has_batchnorm(module):
    return [name for name, m in module.named_modules()
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d,
                              torch.nn.SyncBatchNorm))]


def dropout_audit(module):
    mods = [(name, m) for name, m in module.named_modules() if isinstance(m, torch.nn.Dropout)]
    return {"batch_norm_modules": has_batchnorm(module), "dropout_modules": len(mods),
            "dropout_training_modules": sum(1 for _, m in mods if m.training),
            "module_training": bool(module.training),
            "dropout_p": sorted(set(float(m.p) for _, m in mods)),
            "all_dropout_eval": all(not m.training for _, m in mods)}


@torch.no_grad()
def infer_full(model, windows, device, batch_size=512):
    if torch.is_tensor(windows):
        n = int(windows.shape[0])
    else:
        n = int(windows.shape[0])
    d = int(model.classifier.in_features)
    logits = np.empty((n, 2), dtype=np.float32)
    feats = np.empty((n, d), dtype=np.float32)
    was = bool(model.training)
    model.eval()
    try:
        for s in range(0, n, int(batch_size)):
            e = min(n, s + int(batch_size))
            if torch.is_tensor(windows):
                xb = windows[s:e].to(device=device, dtype=torch.float32)
            else:
                xb = torch.from_numpy(np.ascontiguousarray(windows[s:e])).to(device)
            if not xb.is_contiguous():
                xb = xb.contiguous()
            f = model.encode(xb)
            l = model.classifier(f)
            if not torch.isfinite(f).all() or not torch.isfinite(l).all():
                raise FloatingPointError("non-finite inference values")
            feats[s:e] = f.detach().to("cpu", dtype=torch.float32).numpy()
            logits[s:e] = l.detach().to("cpu", dtype=torch.float32).numpy()
    finally:
        if was:
            model.train()
    return logits, feats


def anomaly_prob(logits):
    t = torch.from_numpy(np.ascontiguousarray(logits, dtype=np.float32))
    return np.ascontiguousarray(torch.softmax(t, dim=1)[:, 1].numpy(), dtype=np.float32)


def _sqdist(a, b):
    d = (a * a).sum(dim=1, keepdim=True) + (b * b).sum(dim=1).unsqueeze(0) - 2.0 * a @ b.t()
    return d.clamp_min_(0.0)


def mmd2_torch(source_features, target_features, sigmas=(0.25, 0.5, 1.0, 2.0)):
    total = 0.0
    for sig in sigmas:
        denom = 2.0 * float(sig) * float(sig)
        kss = torch.exp(-_sqdist(source_features, source_features) / denom)
        ktt = torch.exp(-_sqdist(target_features, target_features) / denom)
        kst = torch.exp(-_sqdist(source_features, target_features) / denom)
        total = total + kss.mean() + ktt.mean() - 2.0 * kst.mean()
    return total / float(len(sigmas))


def load_trip19(plan, root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parent
    rel = plan.get("trip", {}).get("path", "../trip/trip19.py")
    candidates = []
    p = Path(rel)
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append((root / p).resolve())
        candidates.append((root / "trip19.py").resolve())
    env = os.environ.get("TS19_TRIP19")
    if env:
        candidates.insert(0, Path(env))
    for c in candidates:
        if c.is_file():
            spec = importlib.util.spec_from_file_location("ts19_trip19", str(c))
            if spec is None or spec.loader is None:
                raise ImportError("cannot load trip19: " + str(c))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if not hasattr(mod, "build"):
                raise AttributeError("trip19 missing build(x,anchors,seed): " + str(c))
            return mod, str(c), file_sha256(c)
    raise FileNotFoundError("trip19.py not found; checked: " + ", ".join(str(c) for c in candidates))


def call_trip_build(module, x_raw_float32, anchors, seed):
    ret = module.build(np.ascontiguousarray(x_raw_float32, dtype=np.float32),
                       np.ascontiguousarray(anchors, dtype=np.int64), int(seed))
    stats = {}
    if isinstance(ret, dict):
        pos, neg = ret["pos"], ret["neg"]
        stats = ret.get("stats", {})
    elif isinstance(ret, (tuple, list)) and len(ret) >= 2:
        pos, neg = ret[0], ret[1]
        stats = ret[2] if len(ret) > 2 else {}
    else:
        pos, neg = ret.pos, ret.neg
        stats = getattr(ret, "stats", {})
    return pos, neg, stats


def jsonable_stats(stats):
    """Keep scalar/list summaries; arrays are replaced by shape/dtype/min/max/mean."""
    def conv(v):
        if isinstance(v, dict):
            return {str(k): conv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        if isinstance(v, np.ndarray):
            if v.size <= 64:
                return v.tolist()
            return {"shape": list(v.shape), "dtype": str(v.dtype),
                    "min": float(np.nanmin(v)), "max": float(np.nanmax(v))}
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        return v
    try:
        return conv(stats)
    except Exception:
        return {"repr": repr(stats)[:1000]}

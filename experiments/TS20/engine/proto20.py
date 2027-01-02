#!/usr/bin/env python3
"""TS20 self-contained protocol helpers (dynamic channels, IO, hashes, model)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

WINDOW = 100
STEPS = 200
BATCH = 128
LR = 1e-5
BETAS = (0.9, 0.999)
EPS = 1e-8
WEIGHT_DECAY = 0.0
EVAL_BATCH = 512
MMD_SIGMAS = (0.25, 0.5, 1.0, 2.0)
NH_CONFIG = {
    "steps": 500, "batch": 128, "segments": 10, "removed": 3,
    "sharing": "channel", "basis": "pool", "fraction": 0.1, "init": "prefill",
    "order": "write", "valid_only": False, "anchor": "H", "positive": False,
    "weighted": False, "temp": 0.1, "lr": 0.001, "wd": 0.0, "scale": 1.0,
    "kind": "conv",
}
SELECTOR = {"top_frac_num": 2, "top_frac_den": 5, "h_frac_num": 1, "h_frac_den": 10,
            "rank_bins": 50, "match_repeats": 3}
STABILITY = {"noise_std": 0.02, "repeats": 4, "noise_tag": 0x4E4F4953, "batch": 256}
G60_K = 10
G60_GAP = 100
SCHEMA_VERSION = "ts20.1"

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def _tmp(path):
    return Path(path).with_name(Path(path).name + ".tmp.%d.%d" % (os.getpid(), np.random.randint(0, 1 << 30)))

def write_bytes_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def write_json(path, obj):
    write_bytes_atomic(path, (json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode("utf-8"))

def write_jsonl(path, rows):
    text = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    write_bytes_atomic(path, text.encode("utf-8"))

def file_sha256(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def array_sha256(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(a.tobytes()).hexdigest()

def canonical_sha256(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()

def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def atomic_npy(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "wb") as f:
        np.save(f, np.ascontiguousarray(arr))
        f.flush()
        os.fsync(f.fileno())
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

def classifier_digest(sd):
    return state_dict_digest({k: v for k, v in sd.items() if k.startswith("classifier.")})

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

def model_config_from_plan(plan, channels):
    base = dict(plan.get("model", {}))
    channels_model = base.get("channels", [128, 256, 512])
    if isinstance(channels_model, dict):
        raise ValueError("plan model.channels must be a list")
    return {
        "num_inputs": int(channels),
        "num_classes": int(base.get("num_classes", 2)),
        "channels": [int(x) for x in channels_model],
        "kernel_size": int(base.get("kernel_size", 7)),
        "dilation_factor": int(base.get("dilation_factor", 3)),
        "stride": int(base.get("stride", 1)),
        "dropout": float(base.get("dropout", 0.1)),
    }

def build_model_from_cfg(model_cfg, state_dict=None):
    from _vendor import ts3_model as M
    proto = {"model": {"num_classes": int(model_cfg.get("num_classes", 2)),
                       "anomaly_class": 1, "normal_class": 0,
                       "temporal_conv": {
                           "num_inputs": int(model_cfg["num_inputs"]),
                           "num_channels": [int(x) for x in model_cfg["channels"]],
                           "kernel_size": int(model_cfg["kernel_size"]),
                           "dilation_factor": int(model_cfg["dilation_factor"]),
                           "stride": int(model_cfg["stride"]),
                           "dropout": float(model_cfg["dropout"]),
                       }}}
    m = M.build_model(proto)
    if state_dict is not None:
        m.load_state_dict(state_dict, strict=True)
    return m

def anomaly_prob(logits):
    t = torch.from_numpy(np.ascontiguousarray(logits, dtype=np.float32))
    return np.ascontiguousarray(torch.softmax(t, dim=1)[:, 1].numpy(), dtype=np.float32)

def infer_full(model, windows, device, batch_size=512):
    """TS18/TS19 full-window float32 inference, batch chunks, eval/no_grad."""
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
        with torch.no_grad():
            for s in range(0, n, int(batch_size)):
                e = min(n, s + int(batch_size))
                if torch.is_tensor(windows):
                    xb = windows[s:e].to(device=device, dtype=torch.float32)
                else:
                    xb = torch.from_numpy(np.ascontiguousarray(windows[s:e])).to(device=device, dtype=torch.float32)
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

def _sqdist(a, b):
    d = (a * a).sum(dim=1, keepdim=True) + (b * b).sum(dim=1).unsqueeze(0) - 2.0 * a @ b.t()
    return d.clamp_min_(0.0)

def mmd2_torch(source_features, target_features, sigmas=MMD_SIGMAS):
    total = 0.0
    for sig in sigmas:
        denom = 2.0 * float(sig) * float(sig)
        kss = torch.exp(-_sqdist(source_features, source_features) / denom)
        ktt = torch.exp(-_sqdist(target_features, target_features) / denom)
        kst = torch.exp(-_sqdist(source_features, target_features) / denom)
        total = total + kss.mean() + ktt.mean() - 2.0 * kst.mean()
    return total / float(len(sigmas))

def code_fingerprint():
    paths = sorted([p for p in HERE.rglob("*") if p.is_file() and p.suffix == ".py"])
    h = hashlib.sha256()
    for p in paths:
        rel = p.relative_to(HERE).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(file_sha256(p).encode("ascii"))
    return h.hexdigest()

def print_json(obj):
    print(json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False))

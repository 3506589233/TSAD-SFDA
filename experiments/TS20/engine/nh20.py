#!/usr/bin/env python3
"""Dynamic-channel TS19/TS17 chanFill_NH Fill P10 exact numerical path.

This is the TS19/train/nh19.py flow with the hard-coded 38-channel checks and
fastmask/channel-mask draws parameterized by C (38/20/55).  For C=38 every
tensor operation and RNG draw is identical to nh19.recover_nh_p10.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from proto20 import dropout_audit
from _vendor.recover import ops as O17
from _vendor.align import bank as B17
from _vendor import recovery as R17

TS2_SIGMAS = (0.25, 0.5, 1.0, 2.0)

def init_seed(seed):
    h = hashlib.sha256(("ts5-v2-recovery-init-v1|" + str(int(seed))).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)

def _mask_rng(tag, seed):
    h = hashlib.sha256((str(tag) + "|" + str(int(seed))).encode("utf-8")).digest()
    return np.random.default_rng(np.random.SeedSequence(np.frombuffer(h, "<u4")))

def _order_grid(d, device):
    lengths = [100 // d + int(i < (100 % d)) for i in range(d)]
    return torch.as_tensor(np.repeat(np.arange(d), lengths), dtype=torch.long, device=device)

def fastmask(ids, r, channels):
    bits = torch.zeros_like(ids, dtype=torch.bool).scatter_(-1, ids[..., :r], True)
    m = bits.index_select(-1, _order_grid(ids.size(-1), ids.device))
    if m.ndim == 2:
        return m.unsqueeze(-1).expand(-1, -1, int(channels))
    return m.transpose(1, 2)

def _recovery_orders(tag, seed, count, batch, segments=10, device="cpu", channels=38):
    if tag == "train":
        r = _mask_rng("ts5-v2-recovery-mask-stream-v1", seed)
        ids = r.random((int(count), int(channels), int(segments)), dtype=np.float32).argsort(-1, kind="stable")
        return torch.as_tensor(ids, dtype=torch.long, device=device)
    chunks = int(math.ceil(int(count) / float(int(batch))))
    r = _mask_rng(tag, seed)
    ids = r.random((chunks, int(channels), int(segments)), dtype=np.float32).argsort(-1, kind="stable")
    ids = np.repeat(ids, int(batch), axis=0)[:int(count)]
    return torch.as_tensor(ids, dtype=torch.long, device=device)

def _predict_backfill(net, x, ids, removed, channels):
    m = fastmask(ids, removed, channels)
    pred = O17.recover(net, x, m)
    return torch.where(m, pred, x), m

def _nh_full_windows(net, source_model, x, ids, removed, channels, chunk=256, no_grad=True):
    ys = []
    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        for xs, js in zip(x.split(chunk), ids.split(chunk)):
            pred = O17.recover(net, xs, fastmask(js, removed, channels))
            m = fastmask(js, removed, channels)
            ys.append(torch.where(m, pred, xs))
    return torch.cat(ys, dim=0)

def _nh_objective(source_model, y, local_ids, removed, channels):
    z = source_model.encode(y)
    f = source_model.classifier(z)
    d = int(local_ids.shape[-1])
    r = int(removed)
    rand = fastmask(local_ids.flip(-1), r, channels)
    t = _order_grid(d, y.device).view(1, 100, 1)
    windows = [
        y.masked_fill(rand, 0),
        y.masked_fill(t < r, 0),
        y.masked_fill(t >= d - r, 0),
    ]
    local = source_model(torch.cat(windows)).split(y.shape[0])
    logits4 = torch.stack([f, *local], dim=1)
    loss = O17.lca_from_logits(logits4, "NH", False)
    return loss, z, f

def _new_memmap(path, shape, dtype=np.float32):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(str(path), mode="w+", dtype=dtype, shape=shape)

def recover_nh_p10(source_model, windows, seed, device, channels, cfg=None, *,
                    y_path=None, z_path=None, chunk=256, log=None):
    """Recompute TS19 NH_P10 recovered windows + frozen source features.

    windows: float32 CPU/GPU torch tensor [N,100,C] or numpy; it is never
    copied wholesale to GPU by this implementation.  Large final outputs can
    be written to .npy memmaps y_path/z_path to bound peak host/device memory.
    Returns (diag, y_sha256, z_sha256, z_dim).
    """
    c = {
        "steps": 500, "batch": 128, "segments": 10, "removed": 3,
        "sharing": "channel", "basis": "pool", "fraction": 0.1, "init": "prefill",
        "order": "write", "valid_only": False, "anchor": "H", "positive": False,
        "weighted": False, "temp": 0.1, "lr": 0.001, "wd": 0.0, "scale": 1.0,
        "kind": "conv",
    }
    if cfg:
        c.update({k: v for k, v in cfg.items() if k in c})
    channels = int(channels)
    if not torch.is_tensor(windows):
        windows = torch.as_tensor(windows, dtype=torch.float32)
    if windows.ndim != 3 or tuple(windows.shape[1:]) != (100, channels):
        raise ValueError("windows must be [N,100,C], got " + str(tuple(windows.shape)))
    n = int(windows.shape[0])
    steps = int(c["steps"])
    batch = int(c["batch"])
    D = int(c["segments"])
    removed = int(c["removed"])
    if batch > n:
        raise ValueError("NH batch %d exceeds N=%d" % (batch, n))
    source_model.eval()
    for p in source_model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(init_seed(seed))
    net = O17.make(c["kind"], channels=channels).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=float(c["lr"]), weight_decay=float(c["wd"]))
    bank_cfg = {k: c[k] for k in B17.DEFAULT_CFG}
    bank = B17.Bank(windows, source_model, bank_cfg)
    init_ids = _recovery_orders("init", seed, n, batch, D, device, channels)

    def init_chunks():
        with torch.no_grad():
            for s in range(0, n, int(chunk)):
                e = min(n, s + int(chunk))
                xs = windows[s:e].to(device=device, dtype=torch.float32)
                js = init_ids[s:e].to(device=device)
                pred = O17.recover(net, xs, fastmask(js, removed, channels))
                m = fastmask(js, removed, channels)
                yield torch.where(m, pred, xs)

    bank.fill_chunks(init_chunks())
    train_ids = _recovery_orders("train", seed, steps, batch, D, device, channels)
    stream = R17.make_batch_index_stream(seed, steps, batch, n)
    if tuple(stream.shape) != (steps, batch):
        raise AssertionError("unexpected recovery batch stream shape")
    local_rng = _mask_rng("neutral", seed)
    local = torch.as_tensor(local_rng.random((steps, batch, D), dtype=np.float32).argsort(-1),
                            dtype=torch.long, device=device)
    first = []
    losses = []
    for j in range(steps):
        ix_np = np.asarray(stream[j], dtype=np.int64)
        ix = torch.as_tensor(ix_np, dtype=torch.long, device=device)
        ix_cpu = torch.as_tensor(ix_np, dtype=torch.long)
        order = train_ids[j].unsqueeze(0).expand(batch, -1, -1)
        if windows.device.type == "cpu":
            xb = windows.index_select(0, ix_cpu).to(device=device, dtype=torch.float32)
        else:
            xb = windows.index_select(0, ix.to(windows.device)).to(device=device, dtype=torch.float32)
        y, m = _predict_backfill(net, xb, order, removed, channels)
        lc, z, logits = _nh_objective(source_model, y, local[j], removed, channels)
        ar = bank.step(ix, y, z, logits)
        if ar is None:
            ar = lc.new_zeros(())
        loss = float(c["scale"]) * lc + ar
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite NH recovery loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for p in net.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError("non-finite NH recoverer gradient")
        opt.step()
        if j < 2:
            first.append([float(lc.detach()), float(ar.detach())])
        losses.append(float(loss.detach()))
        if log is not None and (j == 0 or (j + 1) % 100 == 0 or j + 1 == steps):
            log("nh step %d/%d loss=%.6g" % (j + 1, steps, losses[-1]))
    exp_k = max(1, int((n if c["basis"] == "pool" else batch) * float(c["fraction"])))
    if int(bank._last_k) != exp_k:
        raise AssertionError("unexpected NH bank anchor count: %r vs %r" % (bank._last_k, exp_k))
    final_ids = _recovery_orders("final", seed, n, batch, D, device, channels)
    z_dim = int(source_model.classifier.in_features)
    y_out = _new_memmap(y_path, (n, 100, channels)) if y_path is not None else np.empty((n, 100, channels), dtype=np.float32)
    z_out = _new_memmap(z_path, (n, z_dim)) if z_path is not None else np.empty((n, z_dim), dtype=np.float32)
    hy = hashlib.sha256()
    hz = hashlib.sha256()
    with torch.no_grad():
        for s in range(0, n, int(chunk)):
            e = min(n, s + int(chunk))
            xs = windows[s:e].to(device=device, dtype=torch.float32)
            js = final_ids[s:e].to(device=device)
            pred = O17.recover(net, xs, fastmask(js, removed, channels))
            m = fastmask(js, removed, channels)
            ys = torch.where(m, pred, xs)
            if not torch.isfinite(ys).all():
                raise FloatingPointError("non-finite recovered windows")
            zs = source_model.encode(ys)
            if not torch.isfinite(zs).all():
                raise FloatingPointError("non-finite recovered reference features")
            ya = np.ascontiguousarray(ys.detach().to("cpu", dtype=torch.float32).numpy())
            za = np.ascontiguousarray(zs.detach().to("cpu", dtype=torch.float32).numpy())
            y_out[s:e] = ya
            z_out[s:e] = za
            hy.update(ya.tobytes())
            hz.update(za.tobytes())
        if y_path is not None:
            y_out.flush()
        if z_path is not None:
            z_out.flush()
    y_sha = hy.hexdigest()
    z_sha = hz.hexdigest()
    diag = {
        "nh_steps": steps, "nh_batch": batch, "nh_k": exp_k,
        "nh_first_losses": first, "nh_loss_first": float(losses[0]),
        "nh_loss_last": float(losses[-1]),
        "nh_recovered_sha256": y_sha,
        "nh_reference_feature_sha256": z_sha,
        "nh_recoverer_init_digest": None,
        "nh_trainable_parameter_count": int(sum(p.numel() for p in net.parameters())),
        "recoverer_audit": dropout_audit(net),
        "nh_losses": losses,
        "nh_channels": channels,
        "nh_chunk": int(chunk),
        "nh_bank": {k: v for k, v in bank.stats().items() if k not in ("anchor_starts", "valid_anchor_starts")},
        "nh_dtype": "float32",
    }
    return diag, y_sha, z_sha, z_dim

#!/usr/bin/env python3
"""Exact TS15/TS17 chanFill_NH Fill P10 recomputation (used by M branch)."""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

from protocol19 import array_sha256, dropout_audit
from lib import recovery as R17
from lib.align import bank as B17
from lib.recover import ops as O17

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


def fastmask(ids, r):
    bits = torch.zeros_like(ids, dtype=torch.bool).scatter_(-1, ids[..., :r], True)
    m = bits.index_select(-1, _order_grid(ids.size(-1), ids.device))
    return m.unsqueeze(-1).expand(-1, -1, 38) if m.ndim == 2 else m.transpose(1, 2)


def _recovery_orders(tag, seed, count, batch, segments=10, device="cpu"):
    if tag == "train":
        r = _mask_rng("ts5-v2-recovery-mask-stream-v1", seed)
        ids = r.random((int(count), 38, int(segments)), dtype=np.float32).argsort(-1, kind="stable")
        return torch.as_tensor(ids, dtype=torch.long, device=device)
    chunks = int(math.ceil(int(count) / float(int(batch))))
    r = _mask_rng(tag, seed)
    ids = r.random((chunks, 38, int(segments)), dtype=np.float32).argsort(-1, kind="stable")
    ids = np.repeat(ids, int(batch), axis=0)[:int(count)]
    return torch.as_tensor(ids, dtype=torch.long, device=device)


def _predict_backfill(net, x, ids, removed):
    m = fastmask(ids, removed)
    pred = O17.recover(net, x, m)
    return torch.where(m, pred, x), m


def _nh_full_windows(net, source_model, x, ids, removed, chunk=256, no_grad=True):
    ys = []
    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        for xs, js in zip(x.split(chunk), ids.split(chunk)):
            pred = O17.recover(net, xs, fastmask(js, removed))
            m = fastmask(js, removed)
            ys.append(torch.where(m, pred, xs))
    return torch.cat(ys, dim=0)


def _nh_objective(source_model, y, local_ids, removed):
    z = source_model.encode(y)
    f = source_model.classifier(z)
    d = int(local_ids.shape[-1])
    r = int(removed)
    rand = fastmask(local_ids.flip(-1), r)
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


@torch.no_grad()
def features_torch(model, windows, device, batch_size=256):
    chunks = []
    for s in range(0, int(windows.shape[0]), int(batch_size)):
        e = min(int(windows.shape[0]), s + int(batch_size))
        xb = windows[s:e].to(device=device, dtype=torch.float32)
        f = model.encode(xb)
        if not torch.isfinite(f).all():
            raise FloatingPointError("non-finite encoder features")
        chunks.append(f)
    return torch.cat(chunks, dim=0)


def recover_nh_p10(source_model, windows, seed, device, cfg=None):
    """Recompute NH_P10 recovered windows and frozen-source features.

    Follows TS17/engine.py Context.run for config NH and TS18/B engine_b.py.
    windows: float32 standardized target windows [N,100,38] on device or CPU tensor.
    Returns (y_final [N,100,38] on device, z_final [N,512] on device, diag dict).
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
    if not torch.is_tensor(windows):
        windows = torch.as_tensor(windows, device=device, dtype=torch.float32)
    else:
        windows = windows.to(device=device, dtype=torch.float32)
    if tuple(windows.shape[1:]) != (100, 38):
        raise ValueError("windows must be [N,100,38]")
    n = int(windows.shape[0])
    steps = int(c["steps"])
    batch = int(c["batch"])
    D = int(c["segments"])
    removed = int(c["removed"])
    source_model.eval()
    for p in source_model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(init_seed(seed))
    net = O17.make(c["kind"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=float(c["lr"]), weight_decay=float(c["wd"]))
    bank_cfg = {k: c[k] for k in B17.DEFAULT_CFG}
    bank = B17.Bank(windows, source_model, bank_cfg)
    init_ids = _recovery_orders("init", seed, n, batch, D, device)
    with torch.no_grad():
        bank.fill(_nh_full_windows(net, source_model, windows, init_ids, removed, no_grad=True))
    train_ids = _recovery_orders("train", seed, steps, batch, D, device)
    stream = R17.make_batch_index_stream(seed, steps, batch, n)
    if tuple(stream.shape) != (steps, batch):
        raise AssertionError("unexpected recovery batch stream shape")
    local_rng = _mask_rng("neutral", seed)
    local = torch.as_tensor(local_rng.random((steps, batch, D), dtype=np.float32).argsort(-1),
                            dtype=torch.long, device=device)
    first = []
    losses = []
    for j in range(steps):
        ix = torch.as_tensor(np.asarray(stream[j], dtype=np.int64), dtype=torch.long, device=device)
        order = train_ids[j].unsqueeze(0).expand(batch, -1, -1)
        y, m = _predict_backfill(net, windows[ix], order, removed)
        lc, z, logits = _nh_objective(source_model, y, local[j], removed)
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
    exp_k = max(1, int((n if c["basis"] == "pool" else batch) * float(c["fraction"])))
    if int(bank._last_k) != exp_k:
        raise AssertionError("unexpected NH bank anchor count")
    final_ids = _recovery_orders("final", seed, n, batch, D, device)
    with torch.no_grad():
        y_final = _nh_full_windows(net, source_model, windows, final_ids, removed, no_grad=True)
    if not torch.isfinite(y_final).all():
        raise FloatingPointError("non-finite recovered windows")
    z_final = features_torch(source_model, y_final, device, 256)
    if not torch.isfinite(z_final).all():
        raise FloatingPointError("non-finite recovered reference features")
    diag = {
        "nh_steps": steps, "nh_batch": batch, "nh_k": exp_k,
        "recoverer_audit": dropout_audit(net),
        "nh_first_losses": first, "nh_loss_first": float(losses[0]),
        "nh_loss_last": float(losses[-1]),
        "nh_recovered_sha256": array_sha256(y_final.detach().cpu().numpy()),
        "nh_reference_feature_sha256": array_sha256(z_final.detach().cpu().numpy()),
        "nh_recoverer_init_digest": None, "nh_trainable_parameter_count": int(sum(p.numel() for p in net.parameters())),
    }
    return y_final, z_final, diag

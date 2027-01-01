#!/usr/bin/env python3
"""TS5-v2 shared masked-window recoverer (cloud-side, no labels).

Interface:
    recover(model, windows, ids, seed, out, *, steps=500, batch=128)
        -> torch.FloatTensor [len(ids), D], L2-unit, detached, same device as windows

model is a frozen-eval TS1TemporalClassifier; windows are all U windows
[Nw,100,38] float32; ids are ascending int64 original starts (the recovery pool)
into windows. Only ids are used for training inputs, anchor library and final
reference generation.

Written below out/:
  ref.npy                 final reference unit features [P,D] float32
  reference_state.npz     starts, initial/final block masks, ref logits/prob/pred/
                          entropy, per-window rewrite MAE
  library_state.npz       FINAL ONLINE LIBRARY: starts, entropy, last block masks,
                          30x38 filled point values (lossless with original window)
  recoverer_final.pt      state_dict + architecture for re-creating recovered windows
  trace.npz               per-step anchor starts, batches, mask stream, losses, grad norms
  steps.jsonl             human-readable per-step log
  summary.json            settings, hashes, checks, summaries (the evidence)
  evidence.json           identical copy of summary.json for discoverability
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SCHEMA = "ts5-v2-recovery-evidence-v1"
WINDOW = 100
CHANNELS = 38
N_BLOCKS = 10
MASK_BLOCKS = 3
BLOCK_SIZE = WINDOW // N_BLOCKS
MASKED_POINTS = MASK_BLOCKS * BLOCK_SIZE
FEATURE_DIM = 512
ENTROPY_EPS = 1e-5
LCA_CONSISTENCY_WEIGHT = 0.1
TEMPERATURE = 0.1
ANCHOR_RATIO = 0.10
LR = 1e-3
BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.0
EVAL_CHUNK = 256


class MaskRecoverer(nn.Module):
    """Conv1d 39 -> 64 -> 64 -> 38, kernel 5, padding 2, ReLU after first two."""

    def __init__(self, in_channels=39, hidden=(64, 64), out_channels=38,
                 kernel_size=5, padding=2, T=WINDOW, n_blocks=N_BLOCKS):
        super().__init__()
        self.T = int(T)
        self.n_blocks = int(n_blocks)
        self.in_channels = int(in_channels)
        self.hidden = tuple(int(x) for x in hidden)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.padding = int(padding)
        self.net = nn.Sequential(
            nn.Conv1d(self.in_channels, self.hidden[0], self.kernel_size, padding=self.padding),
            nn.ReLU(),
            nn.Conv1d(self.hidden[0], self.hidden[1], self.kernel_size, padding=self.padding),
            nn.ReLU(),
            nn.Conv1d(self.hidden[1], self.out_channels, self.kernel_size, padding=self.padding),
        )

    def forward(self, windows, mask):
        if windows.ndim != 3 or tuple(windows.shape[1:]) != (self.T, CHANNELS):
            raise ValueError("expected windows [B,T,38], got " + str(tuple(windows.shape)))
        if mask.shape != (windows.shape[0], self.T) or mask.dtype != torch.bool:
            raise ValueError("expected bool mask [B,T]")
        masked = windows * (~mask).unsqueeze(-1).to(windows.dtype)
        inp = torch.cat([masked.transpose(1, 2), mask.unsqueeze(1).to(windows.dtype)], dim=1)
        pred = self.net(inp).transpose(1, 2)
        return torch.where(mask.unsqueeze(-1), pred, windows), pred


def recoverer_architecture():
    return {"class": "MaskRecoverer", "in_channels": 39, "hidden": [64, 64],
            "out_channels": 38, "kernel_size": 5, "padding": 2,
            "T": WINDOW, "n_blocks": N_BLOCKS}


def _hash_words(tag, *parts):
    text = "|".join([str(tag)] + [str(x) for x in parts])
    h = hashlib.sha256(text.encode("utf-8")).digest()
    return [int.from_bytes(h[i:i + 4], "little") for i in range(0, 32, 4)]


def _numpy_rng(tag, *parts):
    return np.random.default_rng(np.random.SeedSequence(_hash_words(tag, *parts)))


def _init_seed(seed):
    h = hashlib.sha256(("ts5-v2-recovery-init-v1|" + str(int(seed))).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def make_recoverer(seed, device=None):
    """Paired initialisation: pure function of seed, independent of pool size."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_init_seed(seed))
        rec = MaskRecoverer(**{k: v for k, v in recoverer_architecture().items()
                               if k != "class"})
    rec = rec.to(device=device) if device is not None else rec
    return rec


def state_dict_digest(state_dict):
    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        a = t.numpy()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(a.shape)).encode("ascii"))
        h.update(str(a.dtype).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def array_sha256(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def file_sha256(path, chunk=4 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_json(path, obj):
    _atomic_bytes(path, (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def _atomic_jsonl(path, rows):
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in rows)
    _atomic_bytes(path, text.encode("utf-8"))


def _atomic_npy(path, arr):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, np.ascontiguousarray(arr), allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_npz(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_torch_save(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def blocks_to_mask(blocks, T=WINDOW, n_blocks=N_BLOCKS):
    """blocks int-like [B,K] -> bool mask [B,T], blocks are time-ordered equal chunks."""
    blocks = torch.as_tensor(blocks, dtype=torch.long)
    ids = torch.arange(T, device=blocks.device) * n_blocks // T
    mask = (ids.view(1, T) == blocks.unsqueeze(-1)).any(dim=1)
    if bool((mask.sum(dim=1) != (T // n_blocks) * blocks.shape[-1]).any()):
        raise ValueError("block mask does not cover the expected number of time points")
    return mask


def blocks_to_time_index(blocks, block_size=BLOCK_SIZE):
    """sorted 3 blocks -> their 30 original time-point indices in temporal order."""
    b = torch.as_tensor(blocks, dtype=torch.long)
    if b.ndim == 1:
        b = b.unsqueeze(0)
    off = torch.arange(block_size, device=b.device, dtype=torch.long)
    ti = (b.unsqueeze(-1) * block_size + off).reshape(b.shape[0], -1)
    if bool((ti[..., 1:] <= ti[..., :-1]).any()):
        raise ValueError("blocks must be unique and sorted in time order")
    return ti


def _fixed_blocks_for_start(seed, start, kind, forbid=None):
    for attempt in range(1000):
        rng = _numpy_rng("ts5-v2-recovery-" + str(kind) + "-blocks-v1", int(seed), int(start), attempt)
        keys = rng.random(N_BLOCKS, dtype=np.float32)
        blocks = np.sort(np.argsort(keys, kind="stable")[:MASK_BLOCKS]).astype(np.int8)
        if forbid is None or not np.array_equal(blocks, forbid):
            return blocks
    raise RuntimeError("could not sample a distinct fixed block mask")


def make_fixed_blocks(seed, ids, kind, forbid=None):
    return np.stack([_fixed_blocks_for_start(seed, int(g), kind,
                                               None if forbid is None else forbid[i])
                     for i, g in enumerate(np.asarray(ids))]).astype(np.int8)


def make_train_mask_stream(seed, steps, batch):
    rng = _numpy_rng("ts5-v2-recovery-mask-stream-v1", int(seed))
    keys = rng.random((int(steps), int(batch), N_BLOCKS), dtype=np.float32)
    blocks = np.sort(np.argsort(keys, axis=-1, kind="stable")[..., :MASK_BLOCKS], axis=-1)
    return blocks.astype(np.int8)


def make_batch_index_stream(seed, steps, batch, pool_len):
    rng = _numpy_rng("ts5-v2-recovery-batch-stream-v1", int(seed))
    return rng.integers(0, int(pool_len), size=(int(steps), int(batch)), dtype=np.int32)


def last_occurrence_positions(indices):
    """Positions of the last occurrence of every distinct index (duplicates: last wins)."""
    idx = np.asarray(indices)
    if idx.ndim != 1:
        raise ValueError("indices must be 1-D")
    if idx.size == 0:
        return np.empty((0,), dtype=np.int64)
    rev = idx[::-1]
    _, first_rev = np.unique(rev, return_index=True)
    pos = idx.size - 1 - first_rev
    return np.sort(pos.astype(np.int64))


def select_anchor_indices(entropy, start_ids):
    """Lowest entropy 10%: k=max(1,floor(P/10)), ties resolved by original start."""
    e = np.asarray(entropy.detach().cpu().numpy() if torch.is_tensor(entropy) else entropy).reshape(-1)
    s = np.asarray(start_ids).reshape(-1)
    if e.shape != s.shape or e.size == 0:
        raise ValueError("entropy/start_ids shape mismatch")
    if not np.isfinite(e).all():
        raise FloatingPointError("non-finite library entropy")
    k = max(1, int(e.size) // 10)
    order = np.lexsort((s, e))[:k]
    return order.astype(np.int64), k


def prediction_entropy(logits):
    """Per-sample author entropy: -sum_c p_c*log(p_c+1e-5), p=softmax(logits)."""
    p = torch.softmax(logits, dim=-1)
    return -(p * torch.log(p + ENTROPY_EPS)).sum(dim=-1)


def lca_loss(logits4):
    """Author Temporal_EntropyLoss_v1 semantics on 4 views per window.

    logits4: [B,4,2], views in order full100, prefix75, suffix75, points30.
    Per window: mean(H[4]) + 0.1*mean_{i,j in 1..4}|H_i-H_j|.
    The 4x4 mean includes the 4 zero diagonal entries (denominator 16), NOT 6 pairs.
    """
    if logits4.ndim != 3 or logits4.shape[1] != 4 or logits4.shape[2] != 2:
        raise ValueError("logits4 must be [B,4,2]")
    b = int(logits4.shape[0])
    h = prediction_entropy(logits4.reshape(b * 4, 2)).view(b, 4)
    per_window_entropy = h.mean(dim=1)
    pair = (h.unsqueeze(2) - h.unsqueeze(1)).abs().mean(dim=(1, 2))
    per_window = per_window_entropy + LCA_CONSISTENCY_WEIGHT * pair
    loss = per_window.mean()
    diag = {"lca_entropy": per_window_entropy.mean().detach(),
            "lca_consistency": pair.mean().detach(),
            "entropies": h.detach()}
    return loss, diag


def ardm_loss(recovered_features, anchor_features, original_features,
              temperature=TEMPERATURE):
    """TS5-v2 Eq(6): per sample logsumexp(negatives) - s(anchor); anchor NOT in denominator.

    Negatives: own original window + other in-batch recovered windows (diagonal removed).
    Original and anchor are detached here; in-batch recovered features keep the graph.
    """
    if recovered_features.ndim != 2:
        raise ValueError("recovered_features must be [B,D]")
    if anchor_features.ndim == 1:
        anchor_features = anchor_features.unsqueeze(0)
    if anchor_features.ndim != 2 or anchor_features.shape[0] != 1:
        raise ValueError("anchor_features must be [1,D]")
    if original_features.shape != recovered_features.shape:
        raise ValueError("original_features must be [B,D]")
    z = F.normalize(recovered_features.float(), p=2, dim=1)
    a = F.normalize(anchor_features.detach().float(), p=2, dim=1)
    o = F.normalize(original_features.detach().float(), p=2, dim=1)
    b = int(z.shape[0])
    positive = (z @ a.t()).squeeze(1) / float(temperature)
    neg_orig = (z * o).sum(dim=1, keepdim=True) / float(temperature)
    sim = (z @ z.t()) / float(temperature)
    neg_rec = sim.masked_fill(torch.eye(b, dtype=torch.bool, device=z.device), float("-inf"))
    negative = torch.cat([neg_orig, neg_rec], dim=1)
    return (torch.logsumexp(negative, dim=1) - positive).mean()


def _detect_local_input_mode(model, device):
    info = {"variable_length_supported": True, "tested_lengths": [75, 30],
            "output_shapes": {}, "probe": "zero tensor, model.eval, no_grad", "error": None}
    try:
        with torch.no_grad():
            for length in (75, 30):
                probe = torch.zeros((1, length, CHANNELS), dtype=torch.float32, device=device)
                out = model(probe)
                if tuple(out.shape) != (1, 2):
                    raise ValueError("unexpected local output shape " + str(tuple(out.shape)))
                if not bool(torch.isfinite(out).all()):
                    raise FloatingPointError("non-finite local probe output")
                info["output_shapes"][str(length)] = [int(x) for x in out.shape]
    except Exception as exc:
        info["variable_length_supported"] = False
        info["error"] = type(exc).__name__ + ": " + str(exc)[:500]
        return "linear_interpolate_to_100", info
    return "native_variable_length", info


def local_view_logits(model, x, mode):
    if mode == "native_variable_length":
        return model(x)
    if mode == "linear_interpolate_to_100":
        xi = F.interpolate(x.transpose(1, 2), size=WINDOW, mode="linear",
                           align_corners=False).transpose(1, 2)
        return model(xi)
    raise ValueError("unknown local input mode: " + str(mode))


def _library_windows_at(local_index, pool_windows, lib_values, lib_blocks):
    sel = pool_windows.index_select(0, local_index).clone()
    blocks = lib_blocks.index_select(0, local_index)
    ti = blocks_to_time_index(blocks)
    vals = lib_values.index_select(0, local_index)
    sel.scatter_(1, ti.unsqueeze(-1).expand(-1, -1, CHANNELS), vals)
    return sel


def _grad_norm(params, grads=None):
    if grads is None:
        grads = [p.grad for p in params]
    total = 0.0
    for g in grads:
        if g is not None:
            total += float(g.detach().float().pow(2).sum().item())
    return float(math.sqrt(total))


def _validate_inputs(model, windows, ids, seed, out, steps, batch):
    if not torch.is_tensor(windows):
        raise TypeError("windows must be a torch.Tensor")
    if windows.ndim != 3 or tuple(windows.shape[1:]) != (WINDOW, CHANNELS):
        raise ValueError("windows must be [Nw,100,38], got " + str(tuple(windows.shape)))
    if windows.dtype != torch.float32:
        raise TypeError("windows must be torch.float32")
    if not bool(torch.isfinite(windows).all()):
        raise FloatingPointError("non-finite windows")
    if not isinstance(ids, np.ndarray) or ids.dtype != np.int64:
        raise TypeError("ids must be a numpy int64 array")
    if ids.ndim != 1 or ids.size == 0:
        raise ValueError("ids must be a non-empty 1-D array")
    if ids.size > 1 and not bool(np.all(ids[1:] > ids[:-1])):
        raise ValueError("ids must be strictly ascending original starts")
    if int(ids[0]) < 0 or int(ids[-1]) >= int(windows.shape[0]):
        raise ValueError("ids out of range")
    if int(seed) != seed or int(steps) != steps or int(batch) != batch:
        raise TypeError("seed/steps/batch must be integers")
    steps = int(steps); batch = int(batch); seed = int(seed)
    if steps < 1 or batch < 2:
        raise ValueError("steps>=1 and batch>=2 required")
    if not isinstance(out, (str, os.PathLike)):
        raise TypeError("out must be a Path-like")
    try:
        p0 = next(model.parameters())
    except StopIteration:
        raise ValueError("model has no parameters")
    if p0.device != windows.device:
        raise ValueError("model and windows must be on the same device")
    return seed, steps, batch, Path(out)


def recover(model, windows, ids, seed, out, *, steps=500, batch=128):
    """Train one shared TS5-v2 recoverer on the recovery pool ids.

    Returns final fixed-new-mask reference unit features [len(ids),D] float32 on
    windows.device, detached, in ids order. out/ref.npy is the CPU copy.
    """
    seed, steps, batch, out = _validate_inputs(model, windows, ids, seed, out, steps, batch)
    t_start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    device = windows.device
    ids_np = np.ascontiguousarray(ids, dtype=np.int64)
    P = int(ids_np.size)
    k = max(1, P // 10)
    Nw = int(windows.shape[0])

    model_was_training = bool(model.training)
    model_was_frozen = all(not p.requires_grad for p in model.parameters())
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    model_digest_before = state_dict_digest(model.state_dict())

    ids_t = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
    pool_windows = windows.index_select(0, ids_t).contiguous()
    D = int(model.classifier.in_features)

    recoverer = make_recoverer(seed, device)
    recoverer.train()
    init_digest = state_dict_digest(recoverer.state_dict())
    params = [p for p in recoverer.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=LR, betas=BETAS, eps=ADAM_EPS,
                                 weight_decay=WEIGHT_DECAY)

    batch_local_np = make_batch_index_stream(seed, steps, batch, P)
    train_blocks_np = make_train_mask_stream(seed, steps, batch)
    init_blocks_np = make_fixed_blocks(seed, ids_np, "init")
    ref_blocks_np = make_fixed_blocks(seed, ids_np, "reference", forbid=init_blocks_np)
    if int(np.sum(np.all(ref_blocks_np == init_blocks_np, axis=1))) != 0:
        raise AssertionError("final reference mask collides with initial mask")

    batch_local_t = torch.from_numpy(batch_local_np.astype(np.int64)).to(device)
    train_blocks_t = torch.from_numpy(train_blocks_np.astype(np.int64)).to(device)
    init_blocks_t = torch.from_numpy(init_blocks_np.astype(np.int64)).to(device)
    ref_blocks_t = torch.from_numpy(ref_blocks_np.astype(np.int64)).to(device)
    last_positions = [last_occurrence_positions(batch_local_np[s]) for s in range(steps)]

    local_mode, local_info = _detect_local_input_mode(model, device)

    orig_feats = torch.empty((P, D), dtype=torch.float32, device=device)
    with torch.no_grad():
        for s in range(0, P, EVAL_CHUNK):
            e = min(P, s + EVAL_CHUNK)
            orig_feats[s:e].copy_(model.encode(pool_windows[s:e]).detach())

    lib_blocks = init_blocks_t.clone()
    lib_entropy = torch.empty(P, dtype=torch.float32, device=device)
    lib_values = torch.empty((P, MASKED_POINTS, CHANNELS), dtype=torch.float32, device=device)
    with torch.no_grad():
        for s in range(0, P, EVAL_CHUNK):
            e = min(P, s + EVAL_CHUNK)
            xb = pool_windows[s:e]
            mb = lib_blocks[s:e]
            mask = blocks_to_mask(mb)
            filled, pred = recoverer(xb, mask)
            feats = model.encode(filled)
            ent = prediction_entropy(model.classifier(feats))
            ti = blocks_to_time_index(mb)
            vals = filled.gather(1, ti.unsqueeze(-1).expand(-1, -1, CHANNELS))
            lib_values[s:e].copy_(vals)
            lib_entropy[s:e].copy_(ent)

    S, B = steps, batch
    anchor_start = np.empty((S, k), dtype=np.int64)
    batch_start = np.ascontiguousarray(ids_np[batch_local_np.astype(np.int64)])
    loss_t = np.empty(S, np.float64); lca_t = np.empty(S, np.float64)
    ardm_t = np.empty(S, np.float64); grad_t = np.empty(S, np.float64)
    aent_mean = np.empty(S, np.float64); aent_max = np.empty(S, np.float64)
    logit_std = np.empty(S, np.float64); masked_std = np.empty(S, np.float64)
    steps_sec = np.empty(S, np.float64); n_unique = np.empty(S, np.int32)
    step_logs = []
    constant_steps = []
    first_grad = {}

    with torch.enable_grad():
        for s in range(S):
            t0 = time.perf_counter()
            bl = batch_local_t[s]
            blk = train_blocks_t[s]
            xb = pool_windows.index_select(0, bl)
            mask = blocks_to_mask(blk)

            filled, pred = recoverer(xb, mask)
            feats = model.encode(filled)
            full_logits = model.classifier(feats)
            h_full = prediction_entropy(full_logits)

            ti = blocks_to_time_index(blk)
            ti_exp = ti.unsqueeze(-1).expand(-1, -1, CHANNELS)
            pts = filled.gather(1, ti_exp)
            pre_logits = local_view_logits(model, filled[:, :75, :], local_mode)
            suf_logits = local_view_logits(model, filled[:, 25:, :], local_mode)
            pts_logits = local_view_logits(model, pts, local_mode)
            logits4 = torch.stack([full_logits, pre_logits, suf_logits, pts_logits], dim=1)
            lca, lca_diag = lca_loss(logits4)

            with torch.no_grad():
                keep = torch.from_numpy(last_positions[s]).to(device=device, dtype=torch.long)
                upd_idx = bl.index_select(0, keep)
                lib_values.index_copy_(0, upd_idx, pts.detach().index_select(0, keep))
                lib_blocks.index_copy_(0, upd_idx, blk.index_select(0, keep))
                lib_entropy.index_copy_(0, upd_idx, h_full.detach().index_select(0, keep))
                n_unique[s] = int(upd_idx.numel())

                ent_cpu = lib_entropy.detach().cpu().numpy()
                apos, k_check = select_anchor_indices(ent_cpu, ids_np)
                if int(k_check) != int(k):
                    raise AssertionError("anchor count changed during run")
                anchor_start[s] = ids_np[apos]
                a_idx = torch.from_numpy(apos).to(device=device, dtype=torch.long)
                anchor_windows = _library_windows_at(a_idx, pool_windows, lib_values, lib_blocks)
                anchor_mean = anchor_windows.mean(dim=0)
                anchor_feat = model.encode(anchor_mean.unsqueeze(0)).detach()
                del anchor_windows

            ard = ardm_loss(feats, anchor_feat, orig_feats.index_select(0, bl))
            total = lca + ard
            if not bool(torch.isfinite(total).all()):
                raise FloatingPointError("non-finite loss at step %d" % (s + 1))

            optimizer.zero_grad(set_to_none=True)
            if s == 0:
                gl = torch.autograd.grad(lca, params, retain_graph=True, allow_unused=True)
                ga = torch.autograd.grad(ard, params, retain_graph=True, allow_unused=True)
                n_l = _grad_norm(params, gl)
                n_a = _grad_norm(params, ga)
                denom = max(n_l * n_a, 1e-30)
                dot = sum(float((x.detach().double() * y.detach().double()).sum().item())
                          for x, y in zip(gl, ga) if x is not None and y is not None)
                first_grad = {"lca_grad_norm": n_l, "ardm_grad_norm": n_a,
                              "cosine": float(dot / denom)}
            total.backward()
            gn = _grad_norm(params)
            if not math.isfinite(gn) or gn <= 0.0:
                raise FloatingPointError("bad recoverer gradient norm at step %d: %r" % (s + 1, gn))
            if any(p.grad is None for p in params):
                raise AssertionError("some recoverer parameters received no gradient")
            if any(p.grad is not None for p in model.parameters()):
                raise AssertionError("frozen model parameter received a gradient")
            optimizer.step()

            with torch.no_grad():
                ls = float(full_logits.detach().float().std(dim=0).mean().item())
                ms = float(pts.detach().float().std().item())
                em = float(lca_diag["lca_entropy"].item())
                ec = float(lca_diag["lca_consistency"].item())
                lm = float(lca.detach().item()); am = float(ard.detach().item())
                tm = float(total.detach().item())
                ae = lib_entropy[a_idx]
                ae_mean = float(ae.mean().item()); ae_max = float(ae.max().item())
                sec = float(time.perf_counter() - t0)

            const_flag = bool(ls < 1e-12 or ms < 1e-12)
            if const_flag:
                constant_steps.append(s + 1)
            for name, val in (("loss", tm), ("lca", lm), ("ardm", am), ("grad", gn),
                              ("aent_mean", ae_mean), ("aent_max", ae_max),
                              ("logit_std", ls), ("masked_std", ms)):
                if not math.isfinite(val):
                    raise FloatingPointError("non-finite %s at step %d" % (name, s + 1))

            loss_t[s] = tm; lca_t[s] = lm; ardm_t[s] = am; grad_t[s] = gn
            aent_mean[s] = ae_mean; aent_max[s] = ae_max
            logit_std[s] = ls; masked_std[s] = ms; steps_sec[s] = sec
            log = {"step": s + 1, "loss": tm, "lca": lm, "ardm": am,
                   "lca_entropy": em, "lca_consistency": ec,
                   "grad_norm": gn, "anchor_k": int(k),
                   "anchor_entropy_mean": ae_mean, "anchor_entropy_max": ae_max,
                   "output_logit_std": ls, "masked_value_std": ms,
                   "constant_output": const_flag, "unique_batch_items": int(n_unique[s]),
                   "batch_size": int(B), "lr": float(LR), "seconds": sec}
            if s == 0:
                log["lca_grad_norm"] = first_grad["lca_grad_norm"]
                log["ardm_grad_norm"] = first_grad["ardm_grad_norm"]
                log["lca_ardm_grad_cosine"] = first_grad["cosine"]
            step_logs.append(log)

    model_digest_after = state_dict_digest(model.state_dict())
    if model_digest_after != model_digest_before:
        raise AssertionError("frozen model state changed during recovery")
    if bool(model.training):
        raise AssertionError("model left eval mode")
    if any(p.requires_grad for p in model.parameters()) or any(p.grad is not None for p in model.parameters()):
        raise AssertionError("model parameters not frozen at end")
    final_digest = state_dict_digest(recoverer.state_dict())
    if final_digest == init_digest:
        raise AssertionError("recoverer did not change")
    recoverer.eval()

    ref_feats = torch.empty((P, D), dtype=torch.float32, device=device)
    ref_logits = np.empty((P, 2), dtype=np.float32)
    ref_prob = np.empty((P, 2), dtype=np.float32)
    ref_pred = np.empty((P,), dtype=np.int64)
    ref_entropy = np.empty((P,), dtype=np.float32)
    ref_mae_masked = np.empty((P,), dtype=np.float32)
    ref_mae_full = np.empty((P,), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, P, EVAL_CHUNK):
            e = min(P, s + EVAL_CHUNK)
            xb = pool_windows[s:e]
            mb = ref_blocks_t[s:e]
            mask = blocks_to_mask(mb)
            filled, pred = recoverer(xb, mask)
            feats = model.encode(filled)
            logits = model.classifier(feats)
            prob = torch.softmax(logits, dim=-1)
            ent = prediction_entropy(logits)
            ti = blocks_to_time_index(mb)
            ti_exp = ti.unsqueeze(-1).expand(-1, -1, CHANNELS)
            vals = filled.gather(1, ti_exp)
            origv = xb.gather(1, ti_exp)
            diff = (vals - origv).abs()
            ref_feats[s:e].copy_(feats.detach())
            ref_logits[s:e] = logits.detach().cpu().numpy()
            ref_prob[s:e] = prob.detach().cpu().numpy()
            ref_pred[s:e] = logits.detach().argmax(dim=1).cpu().numpy()
            ref_entropy[s:e] = ent.detach().cpu().numpy()
            ref_mae_masked[s:e] = diff.mean(dim=(1, 2)).detach().cpu().numpy()
            ref_mae_full[s:e] = (diff.sum(dim=(1, 2)) / float(WINDOW * CHANNELS)).detach().cpu().numpy()
    ref_np = ref_feats.detach().cpu().numpy().astype(np.float32, copy=False)
    norm_err = float(np.max(np.abs(np.linalg.norm(ref_np.astype(np.float64), axis=1) - 1.0)))
    if not np.isfinite(ref_np).all() or norm_err > 5e-5:
        raise AssertionError("invalid final reference features, norm_err=%r" % norm_err)

    # Use the original forward batch shapes. cuDNN can change convolution
    # algorithms with batch size. Verify all entries, including untouched ones.
    lib_hash = hashlib.sha256()
    lib_ent_err = 0.0
    cross_shape_err = 0.0
    touched = torch.zeros(P, dtype=torch.bool, device=device)
    touched[batch_local_t.flatten()] = True
    with torch.no_grad():
        for s in range(0, P, EVAL_CHUNK):
            e = min(P, s + EVAL_CHUNK)
            idx = torch.arange(s, e, device=device, dtype=torch.long)
            lw = _library_windows_at(idx, pool_windows, lib_values, lib_blocks)
            lib_hash.update(lw.cpu().numpy().tobytes())
            err = (prediction_entropy(model(lw)) - lib_entropy[s:e]).abs()
            cross_shape_err = max(cross_shape_err, float(err.max()))
            unmodified = ~touched[s:e]
            if unmodified.any():
                lib_ent_err = max(lib_ent_err, float(err[unmodified].max()))
        rows = torch.nonzero(touched, as_tuple=True)[0]
        for idx in rows.split(B):
            size = len(idx)
            if size < B:
                idx = torch.cat([idx,idx[:1].expand(B-size)])
            lw = _library_windows_at(idx, pool_windows, lib_values, lib_blocks)
            err = (prediction_entropy(model(lw)) - lib_entropy[idx]).abs()[:size]
            lib_ent_err = max(lib_ent_err, float(err.max()))
    if lib_ent_err > 1e-4:
        raise AssertionError("library sparse reconstruction entropy mismatch: %r" % lib_ent_err)

    _atomic_npy(out / "ref.npy", ref_np)

    _atomic_npz(out / "reference_state.npz",
                start=ids_np, init_blocks=init_blocks_np, ref_blocks=ref_blocks_np,
                ref_logits=ref_logits, ref_prob=ref_prob, ref_pred=ref_pred,
                ref_entropy=ref_entropy, ref_rewrite_mae_masked=ref_mae_masked,
                ref_rewrite_mae_full=ref_mae_full)

    lib_entropy_np = lib_entropy.detach().cpu().numpy().astype(np.float32)
    lib_blocks_np = lib_blocks.detach().cpu().numpy().astype(np.int8)
    lib_values_np = lib_values.detach().cpu().numpy().astype(np.float32, copy=False)
    _atomic_npz(out / "library_state.npz", start=ids_np, entropy=lib_entropy_np,
                blocks=lib_blocks_np, values=lib_values_np)

    recoverer_obj = {"schema": "ts5-v2-recoverer-state-v1", "architecture": recoverer_architecture(),
                     "state_dict": {kk: v.detach().cpu().clone() for kk, v in recoverer.state_dict().items()},
                     "seed": int(seed), "state_dict_digest": final_digest,
                     "init_state_dict_digest": init_digest}
    _atomic_torch_save(recoverer_obj, out / "recoverer_final.pt")

    _atomic_npz(out / "trace.npz",
                batch_local=batch_local_np, batch_start=batch_start,
                train_blocks=train_blocks_np, anchor_start=anchor_start,
                loss=loss_t, lca=lca_t, ardm=ardm_t, grad_norm=grad_t,
                anchor_entropy_mean=aent_mean, anchor_entropy_max=aent_max,
                output_logit_std=logit_std, masked_value_std=masked_std,
                seconds=steps_sec, unique_batch_items=n_unique,
                anchor_k=np.asarray(k, dtype=np.int64),
                first_lca_grad_norm=np.asarray(first_grad.get("lca_grad_norm", float("nan")), dtype=np.float64),
                first_ardm_grad_norm=np.asarray(first_grad.get("ardm_grad_norm", float("nan")), dtype=np.float64),
                first_grad_cosine=np.asarray(first_grad.get("cosine", float("nan")), dtype=np.float64))
    _atomic_jsonl(out / "steps.jsonl", step_logs)

    elapsed = float(time.perf_counter() - t_start)
    hashed_names = ["ref.npy", "reference_state.npz", "library_state.npz",
                    "recoverer_final.pt", "trace.npz", "steps.jsonl"]
    file_entries = {}
    for name in hashed_names:
        fp = out / name
        file_entries[name] = {"bytes": int(fp.stat().st_size), "sha256": file_sha256(fp)}

    summary = {
        "schema": SCHEMA, "experiment": "TS5_v2", "module": "recovery.py",
        "interface": "recover(model, windows, ids, seed, out, *, steps=500, batch=128)",
        "seed": int(seed), "pool_len": int(P), "window_count": int(Nw), "feature_dim": int(D),
        "device": str(device), "torch_version": str(torch.__version__),
        "elapsed_seconds": elapsed,
        "settings": {
            "steps": int(S), "batch_size": int(B), "replacement": True,
            "optimizer": "Adam", "lr": LR, "betas": list(BETAS), "eps": ADAM_EPS,
            "weight_decay": WEIGHT_DECAY, "n_blocks": N_BLOCKS, "mask_blocks": MASK_BLOCKS,
            "block_size": BLOCK_SIZE, "masked_points": MASKED_POINTS,
            "masked_channels": CHANNELS, "mask_value": 0.0, "mask_channel": True,
            "temperature": TEMPERATURE, "lca_consistency_weight": LCA_CONSISTENCY_WEIGHT,
            "loss_weights": {"lca": 1.0, "ardm": 1.0}, "total_loss": "lca + ardm",
            "anchor_ratio": ANCHOR_RATIO, "anchor_k": int(k), "entropy_eps": ENTROPY_EPS,
            "entropy": "-sum_c p_c log(p_c + 1e-5), p=softmax(logits, dim=-1)",
            "lca_views": ["full_100", "prefix_75", "suffix_75", "masked_points_30_time_order"],
            "lca_formula": "mean_b(mean_4(H) + 0.1*mean_{i,j in 1..4}|H_i-H_j|), 16 pairs incl diagonal",
            "ardm_formula": "mean_b(logsumexp_i([s(rec_i,orig_i)] + [s(rec_i,rec_j), j!=i]) - s(rec_i,anchor)); anchor excluded from denominator",
            "anchor_selection": "lexsort((start, entropy))[:max(1,pool_len//10)] over full library",
            "library_order": "init full-pool no-grad -> each step overwrite batch entries with detached latest forward (last duplicate wins) -> anchor -> losses -> backward -> Adam.step; library final state is after the step-S overwrite/anchor/loss (before the last Adam update)",
            "reference_mask": "one fresh fixed mask per pool window, function of (seed, global start), distinct from initial mask",
            "training_mask_stream": "function of seed only, shape [steps,batch,3]; same for paired U/N0 runs",
            "batch_sampler": "numpy PCG64 SeedSequence(sha256(tag|seed)); integers(0,pool_len,(steps,batch)), with replacement",
            "init": "torch default Conv init with manual_seed(sha256('ts5-v2-recovery-init-v1|seed')) via fork_rng; depends only on seed",
        },
        "local_input_mode": local_mode,
        "variable_length_validation": local_info,
        "model": {"was_training_at_entry": model_was_training, "was_frozen_at_entry": model_was_frozen,
                  "final_eval": not bool(model.training),
                  "state_dict_digest_before": model_digest_before,
                  "state_dict_digest_after": model_digest_after,
                  "state_dict_unchanged": model_digest_before == model_digest_after,
                  "any_model_grad_at_end": False, "requires_grad_false": True},
        "recoverer": {"init_state_dict_digest": init_digest, "final_state_dict_digest": final_digest,
                      "changed": init_digest != final_digest,
                      "architecture": recoverer_architecture()},
        "hashes": {"ids_sha256": array_sha256(ids_np),
                   "init_blocks_sha256": array_sha256(init_blocks_np),
                   "ref_blocks_sha256": array_sha256(ref_blocks_np),
                   "train_mask_stream_sha256": array_sha256(train_blocks_np),
                   "batch_local_sha256": array_sha256(batch_local_np),
                   "batch_start_sha256": array_sha256(batch_start),
                   "anchor_start_sha256": array_sha256(anchor_start),
                   "library_values_sha256": array_sha256(lib_values_np),
                   "library_entropy_sha256": array_sha256(lib_entropy_np),
                   "ref_features_sha256": array_sha256(ref_np),
                   "library_windows_sha256": lib_hash.hexdigest()},
        "masks": {"initial_ref_collisions": 0,
                  "ref_blocks_min": int(ref_blocks_np.min()), "ref_blocks_max": int(ref_blocks_np.max()),
                  "train_blocks_min": int(train_blocks_np.min()), "train_blocks_max": int(train_blocks_np.max()),
                  "all_blocks_sorted_unique": True,
                  "masked_points_per_window": int(blocks_to_mask(ref_blocks_t[:1]).sum(dim=1).item())},
        "library": {"file": "library_state.npz", "arrays": ["start", "entropy", "blocks", "values"],
                    "values_shape": [int(P), MASKED_POINTS, CHANNELS],
                    "mask_rule": "blocks [P,3] sorted time-block ids; block id b covers [10b,10b+10); values rows are the 30 masked time points in temporal order",
                    "reconstruct": "recovered = original.clone(); recovered[blocks->mask, :] = values",
                    "cross_shape_max_abs_error": float(cross_shape_err), "entropy_recompute_max_abs_error": float(lib_ent_err),
                    "windows_sha256": lib_hash.hexdigest(),
                    "is_final_online_library_not_reference": True},
        "reference": {"file": "ref.npy", "shape": [int(P), int(D)], "dtype": "float32",
                      "order": "same as ids (saved in reference_state.npz:start)",
                      "unit_norm_max_abs_error": norm_err,
                      "rewrite_mae_definition_primary": "mean |recovered-original| over the 30 masked time points x 38 channels",
                      "state_file": "reference_state.npz",
                      "reconstruct": "build MaskRecoverer from recoverer_final.pt, apply block masks ref_blocks, then model.encode(filled) -> unit features"},
        "loss_summary": {"first": float(loss_t[0]), "last": float(loss_t[-1]),
                         "min": float(np.min(loss_t)), "max": float(np.max(loss_t)),
                         "lca_first": float(lca_t[0]), "lca_last": float(lca_t[-1]),
                         "ardm_first": float(ardm_t[0]), "ardm_last": float(ardm_t[-1]),
                         "grad_norm_first": float(grad_t[0]), "grad_norm_last": float(grad_t[-1]),
                         "grad_norm_min": float(np.min(grad_t)), "grad_norm_max": float(np.max(grad_t))},
        "first_step_gradients": first_grad,
        "numerical": {"any_nonfinite": False, "constant_output_steps": constant_steps,
                      "min_output_logit_std": float(np.min(logit_std)),
                      "min_masked_value_std": float(np.min(masked_std)),
                      "grad_norm_min": float(np.min(grad_t)), "grad_norm_max": float(np.max(grad_t)),
                      "all_losses_finite": bool(np.isfinite(loss_t).all())},
        "anchor_check": {"count_per_step": int(k), "original_starts_recorded": True,
                         "anchors_all_in_pool": bool(np.isin(anchor_start, ids_np).all()),
                         "anchor_steps": int(S), "anchor_array": "trace.npz:anchor_start [steps,k] int64"},
        "trace": {"file": "trace.npz", "batch_local": [int(S), int(B)],
                  "batch_start": [int(S), int(B)], "train_blocks": [int(S), int(B), MASK_BLOCKS],
                  "anchor_start": [int(S), int(k)]},
        "files": file_entries,
    }

    _atomic_json(out / "summary.json", summary)
    _atomic_json(out / "evidence.json", summary)

    del pool_windows, orig_feats, lib_values, lib_entropy, lib_blocks
    return ref_feats.detach()

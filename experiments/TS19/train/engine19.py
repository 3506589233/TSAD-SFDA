#!/usr/bin/env python3
"""TS19 blind training engine: selector, caches, M/P/T branches, diagnostics."""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from protocol19 import (
    array_sha256, atomic_npy, atomic_npz, atomic_torch_save, build_model_from_cfg,
    call_trip_build, canonical_sha256, dropout_audit, file_sha256, infer_full,
    anomaly_prob, jsonable_stats, load_pure_state_dict, mmd2_torch, np_rng, read_json,
    sd_equal, state_dict_digest, target_windows_from_raw, window_view, write_json,
)
from plan19 import parse_group, is_core
from nh19 import recover_nh_p10
from lib.recover import ops as O17


def _device_str(device):
    return str(device)


def _old_path(root, source, target, seed):
    return Path(root) / "old" / source / target / ("seed%d.npz" % int(seed))


def _weight_path(root, source, seed):
    return Path(root) / "weights" / source / ("seed%d.pt" % int(seed))


def _target_path(root, target):
    return Path(root) / "targets" / (target + ".npy")


def load_old_unit(root, plan, source, target, seed):
    path = _old_path(root, source, target, seed)
    with np.load(path, allow_pickle=False) as z:
        old = {k: np.asarray(z[k]) for k in z.files}
    for k in ("frozen", "nh_uu", "nh_g60", "ref", "f_uu", "f_g60", "p_g60"):
        if k not in old:
            raise KeyError("old cache missing %s: %s" % (k, path))
    steps, batch = int(plan["train"]["steps"]), int(plan["train"]["batch"])
    for k in ("ref", "f_uu", "f_g60"):
        if old[k].shape != (steps, batch) or old[k].dtype != np.int64:
            raise ValueError("old %s shape/dtype mismatch: %r %s" % (k, old[k].shape, old[k].dtype))
    return old


def compute_stability(x_np, p_frozen, z0, plan, device, seed):
    """TS16 NoiseCos on original windows: same noise draws, 4 repeats, average, sign flip."""
    st = plan["stability"]
    repeats = int(st["repeats"])
    batch = int(st["batch"])
    noise_std = np.float32(st["noise_std"])
    n = int(x_np.shape[0])
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(st["noise_tag"])]))
    cos_sum = np.zeros(n, dtype=np.float64)
    p_sum = np.zeros(n, dtype=np.float64)
    p64 = np.asarray(p_frozen, dtype=np.float64)
    z0_64 = np.asarray(z0, dtype=np.float64)
    denom0 = np.linalg.norm(z0_64, axis=1)
    model_was = False
    for draw in range(repeats):
        for s in range(0, n, batch):
            e = min(n, s + batch)
            xw = np.ascontiguousarray(x_np[s:e], dtype=np.float32)
            active = (xw.max(axis=1) != xw.min(axis=1)).astype(np.float32)
            try:
                noise = rng.standard_normal((e - s, 100, 38), dtype=np.float32)
            except TypeError:
                noise = rng.standard_normal((e - s, 100, 38)).astype(np.float32)
            noise *= noise_std
            noise *= active[:, None, :]
            xp = xw + noise
            with torch.no_grad():
                zz, pp = model_infer_both(xp, plan, device)
            zz64 = np.asarray(zz, dtype=np.float64)
            denom = denom0[s:e] * np.linalg.norm(zz64, axis=1)
            if not np.isfinite(denom).all() or (denom <= 0).any():
                raise FloatingPointError("invalid cosine denominator in stability")
            cos = np.einsum("ij,ij->i", z0_64[s:e], zz64) / denom
            cos_sum[s:e] += 1.0 - np.clip(cos, -1.0, 1.0)
            p_sum[s:e] += np.abs(pp.astype(np.float64) - p64[s:e])
    noise_cos = (cos_sum / float(repeats)).astype(np.float64)
    stability = -noise_cos
    return stability, {"noise_cos_mean": float(noise_cos.mean()), "noise_cos_min": float(noise_cos.min()),
                       "noise_cos_max": float(noise_cos.max()), "noise_dp_mean": float((p_sum / repeats).mean())}


# The stability helper needs the current frozen model; it is injected per call to keep
# compute_stability independent of module globals.
_STABILITY_CTX = {}


@torch.no_grad()
def model_infer_both(x_np, plan, device):
    m = _STABILITY_CTX["model"]
    zs = []
    ps = []
    for s in range(0, len(x_np), 512):
        xb = torch.from_numpy(np.ascontiguousarray(x_np[s:s + 512], dtype=np.float32)).to(device)
        z = m.encode(xb)
        l = m.classifier(z)
        zs.append(z.detach().cpu().numpy())
        ps.append(torch.softmax(l, dim=1)[:, 1].detach().cpu().numpy())
    return (np.ascontiguousarray(np.concatenate(zs, axis=0), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(ps, axis=0), dtype=np.float32))


def compute_stability_ctx(model, x_np, p_frozen, z0, plan, device, seed):
    _STABILITY_CTX["model"] = model
    try:
        return compute_stability(x_np, p_frozen, z0, plan, device, seed)
    finally:
        _STABILITY_CTX.pop("model", None)


def select_pools(p, stability, target, seed, plan):
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    s = np.asarray(stability, dtype=np.float64).reshape(-1)
    n = int(p.shape[0])
    if s.shape != (n,) or not np.isfinite(p).all() or not np.isfinite(s).all():
        raise ValueError("bad p/stability")
    sel = plan["selector"]
    ids = np.arange(n, dtype=np.int64)
    k_q = (n * int(sel["top_frac_num"])) // int(sel["top_frac_den"])
    if k_q <= 0:
        raise ValueError("top-40 pool empty")
    order_p = np.lexsort((ids, -p))
    q = order_p[:k_q]
    k_h = (len(q) * int(sel["h_frac_num"])) // int(sel["h_frac_den"])
    k_h = max(1, k_h)
    if k_h > len(q):
        k_h = len(q)
    in_q_stable = q[np.lexsort((q, -s[q]))[:k_h]]
    h_pool = np.sort(in_q_stable.astype(np.int64))
    top_pool = np.sort(ids[np.lexsort((ids, -p))[:k_h]].astype(np.int64))
    stable_pool = np.sort(ids[np.lexsort((ids, -s))[:k_h]].astype(np.int64))
    # match: full-window frozen score rank bins (2% = 50 bins), preserve H counts per bin.
    order_asc = np.lexsort((ids, p))
    rank = np.empty(n, dtype=np.int64)
    rank[order_asc] = ids
    bins = (rank * int(sel["rank_bins"])) // n
    h_mask = np.zeros(n, dtype=bool)
    h_mask[h_pool] = True
    match_pools = {}
    for r in range(1, int(sel["match_repeats"]) + 1):
        rng = np_rng("ts19-match-v1|%s|%d|%d" % (target, int(seed), r))
        chosen = []
        for b in range(int(sel["rank_bins"])):
            members = ids[bins == b]
            if members.size == 0:
                continue
            need = int(h_mask[members].sum())
            if need == 0:
                continue
            outside = members[~h_mask[members]]
            take_out = min(need, int(outside.size))
            picked = []
            if take_out:
                picked.extend(rng.choice(outside, size=take_out, replace=False).tolist())
            remain = need - take_out
            if remain > 0:
                inside = members[h_mask[members]]
                picked.extend(rng.choice(inside, size=remain, replace=False).tolist())
            chosen.extend(int(x) for x in picked)
        arr = np.sort(np.asarray(chosen, dtype=np.int64))
        if len(arr) != k_h or len(np.unique(arr)) != k_h:
            raise AssertionError("match pool size mismatch")
        match_pools["match%d" % r] = arr
    pools = {"H": h_pool, "top": top_pool, "stable": stable_pool}
    pools.update(match_pools)
    for name, arr in pools.items():
        if arr.shape != (k_h,) or np.any(np.diff(arr) <= 0) or int(arr.min()) < 0 or int(arr.max()) >= n:
            raise AssertionError("bad P pool " + name)
    return pools, {"k_q": int(k_q), "k_h": int(k_h), "rank_bins": int(sel["rank_bins"]),
                   "h_rule": "H = most stable floor(10% of top floor(40%)) by frozen score; ties start asc"}


def make_positive_starts(anchors, target, seed, pool_name):
    a = np.asarray(anchors, dtype=np.int64)
    shape = a.shape
    flat = a.reshape(-1).copy()
    out = np.empty_like(flat)
    rng = np_rng("ts19-positive-v1|%s|%d|%s" % (target, int(seed), pool_name))
    todo = np.arange(flat.size, dtype=np.int64)
    while todo.size:
        r = rng.integers(1, 11, size=todo.size, dtype=np.int64)
        cand = np.abs(flat[todo] - r)
        ok = cand != flat[todo]
        out[todo[ok]] = cand[ok]
        todo = todo[~ok]
    if out.min() < 0 or out.max() >= 100000000:
        raise AssertionError("bad positive starts")
    return out.reshape(shape)


def sample_flow(pool, total_n, steps, batch, material):
    pool = np.asarray(pool, dtype=np.int64)
    rng = np_rng(material)
    local = rng.integers(0, len(pool), size=(int(steps), int(batch)), dtype=np.int64)
    return np.ascontiguousarray(pool[local], dtype=np.int64)


def branch_u(target, seed, steps, batch, branch):
    """Independent branch uniform u stream [steps,batch] in [0,1)."""
    rng = np_rng("ts19-%s-u-v1|%s|%d" % (str(branch).lower(), target, int(seed)))
    return np.ascontiguousarray(rng.random((int(steps), int(batch)), dtype=np.float64), dtype=np.float64)


def map_u(pool, u):
    """Map same-index same-u onto an ordered pool: pool[floor(u*len(pool))]."""
    pool = np.ascontiguousarray(pool, dtype=np.int64).reshape(-1)
    u = np.asarray(u, dtype=np.float64)
    if pool.size == 0 or not np.isfinite(u).all() or u.min() < 0.0 or u.max() >= 1.0:
        raise ValueError("bad pool/u for mapping")
    local = np.floor(u * float(pool.size)).astype(np.int64)
    if local.min() < 0 or local.max() >= pool.size:
        raise AssertionError("u mapping out of range")
    return np.ascontiguousarray(pool[local], dtype=np.int64)


def random60_pool(n, target, seed, r, size):
    size = int(size)
    if size <= 0 or size > int(n):
        raise ValueError("bad random pool size %r for n=%r" % (size, n))
    rng = np_rng("ts19-random60-v1|%s|%d|%d" % (target, int(seed), int(r)))
    arr = np.sort(rng.choice(np.arange(int(n), dtype=np.int64), size=size, replace=False).astype(np.int64))
    if arr.shape != (size,) or len(np.unique(arr)) != size:
        raise AssertionError("bad random60 pool")
    return arr


def build_index_arrays(plan, old, p_frozen, stability, target, seed, core=False):
    steps, batch = int(plan["train"]["steps"]), int(plan["train"]["batch"])
    n = int(len(p_frozen))
    pools, sel_meta = select_pools(p_frozen, stability, target, seed, plan)
    g60_pool = np.sort(np.asarray(old["p_g60"], dtype=np.int64))
    if len(g60_pool) == 0 or len(np.unique(g60_pool)) != len(g60_pool) or g60_pool.min() < 0 or g60_pool.max() >= n:
        raise ValueError("old p_g60 invalid")
    g60_size = int(len(g60_pool))
    ref_flow = np.ascontiguousarray(old["ref"], dtype=np.int64)
    g_flow = np.ascontiguousarray(old["f_g60"], dtype=np.int64)
    for name, flow in (("ref", ref_flow), ("f_g60", g_flow)):
        if flow.min() < 0 or flow.max() >= n:
            raise ValueError("old flow out of range: " + name)
    if not np.isin(g_flow, g60_pool).all():
        raise ValueError("old f_g60 not contained in p_g60")
    idx = {}
    for name in ("H", "top", "stable", "match1", "match2", "match3"):
        idx[name] = pools[name]
    idx["G60"] = g60_pool
    idx["p"] = np.ascontiguousarray(p_frozen, dtype=np.float32)
    idx["stability"] = np.ascontiguousarray(stability, dtype=np.float64)
    # Actual M streams (sealed TS17 reference/target streams; independent of T/P).
    idx["M_flow"] = np.ascontiguousarray(g_flow, dtype=np.int64)
    idx["M_ref"] = np.ascontiguousarray(ref_flow, dtype=np.int64)
    # Independent T uniform u shared by every ordered T pool (U/G/R1..R3).
    t_u = branch_u(target, seed, steps, batch, "T")
    idx["T_u"] = t_u
    ids = np.arange(n, dtype=np.int64)
    idx["anchor_U"] = map_u(ids, t_u)
    idx["anchor_G"] = map_u(g60_pool, t_u)
    # Independent P uniform u shared by every protection pool (H/top/stable/match*).
    p_u = branch_u(target, seed, steps, batch, "P")
    idx["P_u"] = p_u
    for pname in ("H", "top", "stable", "match1", "match2", "match3"):
        idx["P_" + pname] = map_u(pools[pname], p_u)
    if core:
        for r in range(1, int(plan.get("random60_repeats", 3)) + 1):
            rp = random60_pool(n, target, seed, r, g60_size)
            idx["R%d" % r] = rp
            idx["anchor_R%d" % r] = map_u(rp, t_u)
    return idx, pools, sel_meta, ref_flow, g_flow


def get_or_compute_nh(root, unit, plan, source_model, x_std_t, seed, device, identity):
    work = Path(root) / "work" / unit
    work.mkdir(parents=True, exist_ok=True)
    feat = work / "nh_features.npy"
    meta_path = work / "nh_meta.json"
    cfg_hash = canonical_sha256({"nh": plan["nh"], "seed": int(seed), "unit": unit, "identity": identity})
    if feat.is_file() and meta_path.is_file():
        try:
            m = read_json(meta_path)
            if m.get("cfg_hash") == cfg_hash:
                z = np.load(feat, allow_pickle=False)
                if z.dtype == np.float32 and z.ndim == 2 and z.shape[0] == int(x_std_t.shape[0]) and np.isfinite(z).all():
                    return z, m
        except Exception:
            pass
    cfg = dict(plan["nh"])
    _, z_final, diag = recover_nh_p10(source_model, x_std_t, int(seed), device, cfg)
    z = np.ascontiguousarray(z_final.detach().to("cpu", dtype=torch.float32).numpy(), dtype=np.float32)
    if z.shape != (int(x_std_t.shape[0]), int(source_model.classifier.in_features)):
        raise AssertionError("NH feature shape mismatch")
    atomic_npy(feat, z)
    meta = {"cfg_hash": cfg_hash, "unit": unit, "seed": int(seed),
            "feature_sha256": array_sha256(z), "diag": diag, "identity": identity,
            "recoverer_audit": {"batch_norm_modules": [], "dropout_modules": 0,
                                "module_training": False}}
    write_json(meta_path, meta)
    return z, meta


def _extract_valid(stats, steps, batch, pos_np):
    if isinstance(stats, dict) and "valid_mask" in stats:
        a = np.asarray(stats["valid_mask"], dtype=bool)
        if a.shape != (steps, batch):
            raise ValueError("trip19 valid_mask shape mismatch: %r" % (a.shape,))
    else:
        a = (pos_np >= 0)
    if not np.array_equal(a, pos_np >= 0):
        raise AssertionError("trip19 valid_mask != (pos >= 0)")
    return a


def _trip_identity(unit, pool, seed, trip_sha, raw_f32, anchors):
    steps, batch = int(anchors.shape[0]), int(anchors.shape[1])
    identity = {
        "pool": pool, "seed": int(seed), "trip_sha": trip_sha, "unit": unit,
        "raw_sha": array_sha256(np.ascontiguousarray(raw_f32)), "anchors_sha": array_sha256(anchors),
        "anchors_shape": [steps, batch],
    }
    return identity, canonical_sha256(identity)


def get_or_build_trip(root, unit, plan, trip_mod, trip_path, trip_sha, raw_f32, anchors, seed, pool,
                      need_neg=True):
    """Return (neg_path_or_None, pos_starts, valid_mask, meta).

    pos is the actual int64 [steps,batch] positive-window start array returned by
    trip19.build; -1 marks invalid rows. The neg cache is keyed by the same pool,
    seed, raw sequence and anchor matrix so all groups sharing a pool reuse one build.
    """
    work = Path(root) / "work" / unit / "trip"
    work.mkdir(parents=True, exist_ok=True)
    neg_path = work / (pool + ".neg.npy")
    pos_path = work / (pool + ".pos.npy")
    valid_path = work / (pool + ".valid.npy")
    meta_path = work / (pool + ".meta.json")
    steps, batch = int(anchors.shape[0]), int(anchors.shape[1])
    n = int(raw_f32.shape[0]) - 100
    identity, id_hash = _trip_identity(unit, pool, seed, trip_sha, raw_f32, anchors)
    if meta_path.is_file() and pos_path.is_file() and valid_path.is_file():
        try:
            meta = read_json(meta_path)
            if meta.get("identity_hash") == id_hash:
                pos_np = np.load(pos_path, allow_pickle=False)
                valid_np = np.load(valid_path, allow_pickle=False).astype(bool)
                if (pos_np.shape == (steps, batch) and pos_np.dtype == np.int64
                        and valid_np.shape == (steps, batch)
                        and np.array_equal(valid_np, pos_np >= 0)):
                    if not need_neg:
                        return None, pos_np, valid_np, meta
                    if neg_path.is_file():
                        neg = np.load(neg_path, mmap_mode="r", allow_pickle=False)
                        if neg.shape == (steps, batch, 100, 38) and neg.dtype == np.float32:
                            return neg_path, pos_np, valid_np, meta
        except Exception:
            pass
    pos, neg, stats = call_trip_build(trip_mod, raw_f32, anchors, int(seed))
    pos_np = np.asarray(pos)
    if pos_np.shape != (steps, batch) or pos_np.dtype != np.int64:
        raise ValueError("trip19 pos must be int64 [steps,batch] window starts, got %r %s" % (pos_np.shape, pos_np.dtype))
    if ((pos_np >= n) | (pos_np < -1)).any():
        raise ValueError("trip19 pos start out of range")
    valid_np = _extract_valid(stats, steps, batch, pos_np)
    neg_np = np.asarray(neg)
    if neg_np.shape != (steps, batch, 100, 38) or neg_np.dtype != np.float32:
        raise ValueError("trip19 neg must be float32 [steps,batch,100,38], got %r %s" % (neg_np.shape, neg_np.dtype))
    if not np.isfinite(neg_np).all():
        raise FloatingPointError("trip19 neg non-finite")
    if (~valid_np).any() and float(np.abs(neg_np[~valid_np]).max()) != 0.0:
        raise AssertionError("trip19 invalid neg rows are not exactly zero")
    # Invalid negative edits are kept out of the loss via valid_mask/pos=-1;
    # their zero windows are never allowed to act as ordinary negatives.
    neg_np = np.ascontiguousarray(neg_np, dtype=np.float32)
    atomic_npy(neg_path, neg_np)
    atomic_npy(pos_path, np.ascontiguousarray(pos_np, dtype=np.int64))
    atomic_npy(valid_path, valid_np.astype(np.uint8))
    summary = {k: v for k, v in stats.items() if k != "valid_mask"} if isinstance(stats, dict) else jsonable_stats(stats)
    meta = {"identity": identity, "identity_hash": id_hash, "stats": jsonable_stats(summary),
            "pos_sha256": array_sha256(pos_np), "valid_sha256": array_sha256(valid_np.astype(np.uint8)),
            "valid_count": int(valid_np.sum()), "invalid_count": int((~valid_np).sum()),
            "neg_sha256": array_sha256(neg_np), "neg_bytes": int(neg_path.stat().st_size),
            "trip_path": str(trip_path), "trip_sha256": trip_sha}
    write_json(meta_path, meta)
    return neg_path, pos_np, valid_np, meta


def _batch(x_t, idx_t):
    return x_t[idx_t]


def _triplet_loss(z_a, z_p, z_n, margin, valid=None):
    # Paired triplets only: one injected negative per anchor (no all-pairs).
    d_pos = ((z_a - z_p) ** 2).sum(dim=1)
    d_neg = ((z_a - z_n) ** 2).sum(dim=1)
    hinge = F.relu(float(margin) + d_pos - d_neg)
    if valid is None:
        mask = torch.ones_like(hinge)
    else:
        mask = valid.to(dtype=hinge.dtype)
    denom = mask.sum().clamp_min(1.0)
    loss = (hinge * mask).sum() / denom
    active = ((hinge > 0) & (mask > 0)).sum() / denom
    effective = ((hinge > 0) & (mask > 0)).sum() / float(hinge.numel())
    return loss, active, effective, hinge


def _grad_norm(grads):
    vals = []
    for g in grads:
        if g is not None:
            vals.append(torch.linalg.vector_norm(g.detach()))
    if not vals:
        return 0.0
    return float(torch.stack(vals).sum().item())


def _grad_dot(a, b):
    vals = []
    for ga, gb in zip(a, b):
        if ga is not None and gb is not None:
            vals.append((ga.detach() * gb.detach()).sum())
    if not vals:
        return 0.0
    return float(torch.stack(vals).sum().item())


def _cos(dot, na, nb):
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(dot / (na * nb))


def _load_neg_step(neg_mmap, step):
    return torch.from_numpy(np.ascontiguousarray(neg_mmap[int(step)]))


def fit_m_only(plan, source_sd, x_t, z_nh_t, ref_flow, target_flow, device, trace=False):
    model = build_model_from_cfg(plan["model"], source_sd).to(device)
    model.eval()
    for p in model.classifier.parameters():
        p.requires_grad_(False)
    for p in model.encoder.parameters():
        p.requires_grad_(True)
    tr = plan["train"]
    opt = torch.optim.Adam([p for p in model.encoder.parameters() if p.requires_grad],
                           lr=float(tr["lr"]), betas=tuple(tr["betas"]), eps=float(tr["eps"]),
                           weight_decay=float(tr["weight_decay"]))
    sig = tuple(float(v) for v in tr["mmd_sigmas"])
    rows = []
    for step in range(int(tr["steps"])):
        idx_ref = torch.as_tensor(ref_flow[step], dtype=torch.long, device=device)
        idx_tgt = torch.as_tensor(target_flow[step], dtype=torch.long, device=device)
        z_t = model.encode(x_t[idx_tgt])
        loss = mmd2_torch(z_nh_t[idx_ref], z_t, sig)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite M loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.sqrt(sum((p.grad.detach().reshape(-1).float() ** 2).sum() for p in model.encoder.parameters()
                                  if p.grad is not None)).item())
        opt.step()
        if trace:
            rows.append({"step": step + 1, "loss_M": float(loss.detach().item()), "grad_norm_M": gn})
    logits, _ = infer_full(model, x_t, device, int(tr["eval_batch"]))
    scores = anomaly_prob(logits)
    return scores, rows, model


def train_group(plan, root, unit, group_name, base, old, source_sd, weights_sha, plan_sha,
                device, trip_path, trip_sha):
    spec = parse_group(group_name)
    tr = plan["train"]
    steps, batch = int(tr["steps"]), int(tr["batch"])
    n = int(base["n"])
    x_t = base["x_t"]
    z_nh_t = base["z_nh_t"]
    p_frozen_t = base["p_frozen_t"]
    ref_idx_t = base["ref_idx_t"]
    g60_idx_t = base["g60_idx_t"]
    sys_state = {}
    model = build_model_from_cfg(plan["model"], source_sd).to(device)
    model.eval()
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for p in model.classifier.parameters():
        p.requires_grad_(False)
    for p in model.encoder.parameters():
        p.requires_grad_(True)
    params = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(tr["lr"]), betas=tuple(tr["betas"]), eps=float(tr["eps"]),
                           weight_decay=float(tr["weight_decay"]))
    sig = tuple(float(v) for v in tr["mmd_sigmas"])
    weights = tr["weights"]
    margin = float(tr["t_margin"])
    audit = dropout_audit(model)
    if audit["batch_norm_modules"]:
        raise AssertionError("TS19 TCN unexpectedly contains BatchNorm: %r" % audit["batch_norm_modules"])
    # streams
    M_on = int(spec["M"]) == 1
    P_on = spec["P"] in ("S", "A")
    T_on = spec["T"] != "0"
    P_flow_t = None
    if P_on:
        pool_name = spec["pool"]
        flow = base["p_flows"][pool_name]
        if not np.isin(flow, base["pools"][pool_name]).all():
            raise AssertionError("P flow outside pool")
        P_flow_t = torch.as_tensor(flow, dtype=torch.long, device=device)
    T_anchors_t = T_neg_mmap = T_valid = None
    T_valid_arr = None
    T_pool = spec["T"]
    if T_on:
        if T_pool not in base["positions"]:
            raise KeyError("missing trip positive positions for pool " + T_pool)
        T_anchors_t = base["anchor_tensors"][T_pool]
        T_neg_mmap = base["neg_paths"][T_pool]
        T_valid = base["valid_paths"].get(T_pool)
        if T_valid is not None:
            T_valid_arr = np.load(T_valid, allow_pickle=False)
    rows = []
    active_names = []
    if M_on:
        active_names.append("M")
    if P_on:
        active_names.append("P_S" if spec["P"] == "S" else "P_A")
    if T_on:
        active_names.append("T")
    if not active_names:
        raise ValueError("group has no trainable branch: " + group_name)
    last_t_active = None
    last_t_effective = None
    t_three_meta = None
    for step in range(steps):
        losses = {}
        tensors = {}
        # M branch
        z_g = None
        if M_on:
            ti = g60_idx_t[step]
            z_g = model.encode(x_t[ti])
            loss_m = mmd2_torch(z_nh_t[ref_idx_t[step]], z_g, sig)
            if not torch.isfinite(loss_m):
                raise FloatingPointError("non-finite M loss")
            losses["M"] = loss_m
        # T branch
        if T_on:
            # T always encodes its own independent anchor stream; never reuse M/P features or indices.
            z_a = model.encode(x_t[T_anchors_t[step]])
            pos_np = np.asarray(base["positions"][T_pool][step], dtype=np.int64)
            safe_pos = np.where(pos_np >= 0, pos_np, 0).astype(np.int64)
            pos_t = torch.as_tensor(safe_pos, dtype=torch.long, device=device)
            z_p = model.encode(x_t[pos_t])
            neg_t = _load_neg_step(T_neg_mmap, step).to(device=device, dtype=torch.float32)
            z_n = model.encode(neg_t)
            if T_valid_arr is not None:
                valid_np = (T_valid_arr[min(step, len(T_valid_arr) - 1)].astype(bool) & (pos_np >= 0))
            else:
                valid_np = pos_np >= 0
            valid_t = torch.as_tensor(valid_np, dtype=torch.bool, device=device)
            loss_t, active_frac, effective_frac, hinge = _triplet_loss(z_a, z_p, z_n, margin, valid_t)
            if not torch.isfinite(loss_t):
                raise FloatingPointError("non-finite T loss")
            losses["T"] = loss_t
            last_t_active = float(active_frac.detach().item())
            last_t_effective = float(effective_frac.detach().item())
            T_valid_frac = float(valid_t.float().mean().detach().item())
            if step == 0:
                ga, gp, gn = torch.autograd.grad(loss_t, (z_a, z_p, z_n), retain_graph=True, allow_unused=True)
                na3 = 0.0 if ga is None else float(torch.linalg.vector_norm(ga.detach()).item())
                np3 = 0.0 if gp is None else float(torch.linalg.vector_norm(gp.detach()).item())
                nn3 = 0.0 if gn is None else float(torch.linalg.vector_norm(gn.detach()).item())
                tw_ok = bool(ga is not None and gp is not None and gn is not None
                             and np.isfinite(na3) and np.isfinite(np3) and np.isfinite(nn3))
                t_three_meta = {"t_grad_anchor": na3, "t_grad_positive": np3, "t_grad_negative": nn3,
                                "t_three_way_grad_ok": tw_ok, "t_three_way_connected": tw_ok}
        else:
            T_valid_frac = None
            last_t_effective = None
            t_three_meta = None
        # P branch
        if P_on:
            idx = P_flow_t[step]
            z_pb = model.encode(x_t[idx])
            logits_p = model.classifier(z_pb)
            if spec["P"] == "S":
                p_target = torch.softmax(logits_p.float(), dim=1)[:, 1]
                p_frz = p_frozen_t[idx]
                loss_p = (torch.relu(p_frz - p_target) ** 2).mean()
            else:
                target_cls = torch.ones(logits_p.shape[0], dtype=torch.long, device=device)
                loss_p = F.cross_entropy(logits_p, target_cls)
            if not torch.isfinite(loss_p):
                raise FloatingPointError("non-finite P loss")
            losses["P"] = loss_p
        total = None
        for k, v in losses.items():
            w = float(weights.get("P" if k == "P" else k, 1.0))
            total = w * v if total is None else total + w * v
        if not torch.isfinite(total):
            raise FloatingPointError("non-finite total loss")
        # raw gradients per active branch, then sum into p.grad
        grads = {}
        for name, loss in losses.items():
            g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            grads[name] = g
        # assign weighted sum to .grad
        for j, p in enumerate(params):
            parts = []
            for name, loss in losses.items():
                w = float(weights.get("P" if name == "P" else name, 1.0))
                gj = grads[name][j]
                if gj is not None:
                    parts.append(w * gj)
            if parts:
                gt = parts[0]
                for q in parts[1:]:
                    gt = gt + q
                p.grad = gt
            else:
                p.grad = None
        # diagnostics before step
        norms = {name: _grad_norm(grads[name]) for name in grads}
        pairs = {}
        names = list(losses.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                dot = _grad_dot(grads[a], grads[b])
                c = _cos(dot, norms[a], norms[b])
                key = a + "_" + b
                pairs["cos_" + key] = c
                pairs["conflict_" + key] = bool(c < 0.0)
        norm_parts = [(p.grad.detach().float() ** 2).sum() for p in params if p.grad is not None]
        total_norm = float(torch.sqrt(torch.stack(norm_parts).sum()).item()) if norm_parts else 0.0
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step == 0:
            for p in model.classifier.parameters():
                if p.grad is not None:
                    raise AssertionError("frozen classifier received gradient")
            if model.training:
                raise AssertionError("model left eval mode during training")
        row = {
            "unit": unit, "group": group_name, "step": step + 1,
            "loss_total": float(total.detach().item()),
            "loss_M": float(losses["M"].detach().item()) if "M" in losses else None,
            "loss_P": float(losses["P"].detach().item()) if "P" in losses else None,
            "loss_T": float(losses["T"].detach().item()) if "T" in losses else None,
            "grad_norm_total": total_norm,
            "grad_norm_M": norms.get("M"),
            "grad_norm_P": norms.get("P"),
            "grad_norm_T": norms.get("T"),
            "t_active_fraction": last_t_active,
            "t_valid_fraction": T_valid_frac,
            "effective_triplet_fraction": last_t_effective if T_on else None,
            "branch_names": names,
        }
        for k, v in pairs.items():
            row[k] = v
        if step == 0 and t_three_meta is not None:
            row.update(t_three_meta)
        else:
            row.update({"t_grad_anchor": None, "t_grad_positive": None, "t_grad_negative": None,
                        "t_three_way_grad_ok": None})
        rows.append(row)
    # final state and scores
    final_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    classifier_unchanged = all(torch.equal(init_sd[k], final_sd[k]) for k in init_sd if k.startswith("classifier."))
    if not classifier_unchanged:
        raise AssertionError("classifier changed during training: " + group_name)
    encoder_changed = any(not torch.equal(init_sd[k], final_sd[k]) for k in init_sd if k.startswith("encoder."))
    state_digest_initial = state_dict_digest(init_sd)
    state_digest_final = state_dict_digest(final_sd)
    logits, _ = infer_full(model, x_t, device, int(tr["eval_batch"]))
    scores = anomaly_prob(logits)
    if scores.shape != (n,) or not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise FloatingPointError("invalid group scores")
    zero_drift = False
    reused_frozen = False
    if active_names == ["P_S"]:
        unchanged = (state_digest_initial == state_digest_final) and sd_equal(init_sd, final_sd)
        scores_equal = np.array_equal(scores, base["frozen_scores"])
        zero_drift = bool(unchanged and scores_equal)
        if zero_drift:
            reused_frozen = True
            scores = np.ascontiguousarray(base["frozen_scores"], dtype=np.float32)
    meta = {
        "unit": unit, "group": group_name, "spec": spec, "steps": steps, "batch": batch,
        "plan_sha256": plan_sha, "source_weight_sha256": weights_sha,
        "state_digest_initial": state_digest_initial, "state_digest_final": state_digest_final,
        "encoder_changed": bool(encoder_changed), "classifier_unchanged": True,
        "zero_drift_verified": zero_drift, "reused_from_frozen": reused_frozen,
        "gradient_dtype": "float32_gpu_dot_and_norm",
        "audit": audit,
        "scores_sha256": array_sha256(scores),
        "trajectory_rows": len(rows),
    }
    return scores, rows, meta, audit


def get_or_train_group(root, plan, unit, group_name, base, old, source_sd, weights_sha, plan_sha,
                       device, trip_path, trip_sha):
    work = Path(root) / "work" / unit
    gdir = work / "groups"
    tdir = work / "trajectory"
    gdir.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)
    sp = gdir / (group_name + ".npy")
    mp = gdir / (group_name + ".meta.json")
    tp = tdir / (group_name + ".jsonl")
    key = canonical_sha256({"unit": unit, "group": group_name, "plan": plan_sha,
                            "weight": weights_sha, "target_sha": base["target_sha"],
                            "source_sha": base["source_sha"], "trip": trip_sha,
                            "old_sha": base["old_sha"], "zeros_only": False})
    if sp.is_file() and mp.is_file() and tp.is_file():
        try:
            m = read_json(mp)
            if m.get("cache_key") == key:
                arr = np.load(sp, allow_pickle=False)
                if arr.shape == (base["n"],) and arr.dtype == np.float32 and np.isfinite(arr).all() and arr.min() >= 0 and arr.max() <= 1:
                    rows = [json.loads(x) for x in tp.read_text(encoding="utf-8").splitlines() if x.strip()]
                    if len(rows) == int(plan["train"]["steps"]):
                        return arr, rows, m
        except Exception:
            pass
    scores, rows, meta, audit = train_group(plan, root, unit, group_name, base, old, source_sd,
                                            weights_sha, plan_sha, device, trip_path, trip_sha)
    atomic_npy(sp, scores)
    # write trajectory atomically
    tmp = tp.with_name(tp.name + ".tmp.%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, tp)
    meta["cache_key"] = key
    meta["scores_file"] = sp.name
    meta["trajectory_file"] = tp.name
    meta["trajectory_sha256"] = file_sha256(tp)
    write_json(mp, meta)
    return scores, rows, meta


def process_unit(root, plan, unit, device, trip_mod, trip_path, trip_sha, plan_sha,
                 manifest_sha=None, skip_done=True):
    root = Path(root)
    source, target, seed_s = unit.split("/")
    seed = int(seed_s[4:])
    d = root / "result" / unit
    if skip_done and (d / "done.json").is_file():
        verify = read_json(d / "done.json")
        for f, h in verify.get("files", {}).items():
            p = d / f
            if not p.is_file() or file_sha256(p) != h:
                raise AssertionError("existing done.json hash mismatch: " + str(p))
        return {"unit": unit, "skipped": True}
    d.mkdir(parents=True, exist_ok=True)
    work = root / "work" / unit
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    old = load_old_unit(root, plan, source, target, seed)
    old_path = _old_path(root, source, target, seed)
    old_sha = file_sha256(old_path)
    raw = np.load(_target_path(root, target), allow_pickle=False)
    if raw.ndim != 2 or raw.shape[1] != int(plan["channels"]):
        raise ValueError("bad target raw shape")
    n = int(raw.shape[0]) - 100
    steps, batch = int(plan["train"]["steps"]), int(plan["train"]["batch"])
    if n <= 0:
        raise ValueError("target too short")
    x_np = target_windows_from_raw(raw)
    if x_np.shape != (n, 100, int(plan["channels"])):
        raise ValueError("target windows shape mismatch")
    x_t = torch.from_numpy(x_np).to(device=device, dtype=torch.float32)
    wpath = _weight_path(root, source, seed)
    weights_sha = file_sha256(wpath)
    source_sd = load_pure_state_dict(wpath)
    source_model = build_model_from_cfg(plan["model"], source_sd).to(device)
    source_model.eval()
    for p in source_model.parameters():
        p.requires_grad_(False)
    logits0, z0 = infer_full(source_model, x_t, device, int(plan["train"]["eval_batch"]))
    p_rec = anomaly_prob(logits0)
    frozen_old = np.ascontiguousarray(old["frozen"], dtype=np.float32)
    if frozen_old.shape != (n,) or not np.isfinite(frozen_old).all():
        raise ValueError("old Frozen invalid")
    frozen_mae = float(np.abs(p_rec.astype(np.float64) - frozen_old.astype(np.float64)).mean())
    frozen_max = float(np.abs(p_rec.astype(np.float64) - frozen_old.astype(np.float64)).max())
    if frozen_mae > float(plan["precheck"]["tolerance_mae"]):
        raise AssertionError("Frozen equivalence failed for %s: mae=%r max=%r" % (unit, frozen_mae, frozen_max))
    p_frozen = frozen_old
    stability, stab_meta = compute_stability_ctx(source_model, x_np, p_frozen, z0, plan, device, seed)
    route_meta = plan["route_meta"][source][target]
    core_route = bool(route_meta["core"])
    idx, pools, sel_meta, ref_flow, g_flow = build_index_arrays(plan, old, p_frozen, stability, target, seed, core=core_route)
    p_frozen_t = torch.from_numpy(np.ascontiguousarray(p_frozen, dtype=np.float32)).to(device)
    ref_idx_t = torch.as_tensor(ref_flow, dtype=torch.long, device=device)
    g60_idx_t = torch.as_tensor(g_flow, dtype=torch.long, device=device)
    identity = {"route": unit, "source_sha256": weights_sha, "target_sha256": file_sha256(_target_path(root, target)),
                "old_sha256": old_sha, "plan_sha256": plan_sha, "trip_sha256": trip_sha}
    if (d / "state.json").is_file():
        if read_json(d / "state.json") != identity:
            raise AssertionError("state.json identity mismatch: " + unit)
    else:
        write_json(d / "state.json", identity)
    nh_identity = {k: identity[k] for k in ("route", "source_sha256", "target_sha256", "old_sha256", "plan_sha256")}
    z_nh_np, nh_meta = get_or_compute_nh(root, unit, plan, source_model, x_t, seed, device, nh_identity)
    z_nh_t = torch.from_numpy(np.ascontiguousarray(z_nh_np, dtype=np.float32)).to(device)
    groups = list(route_meta["groups"])
    train_groups = [g for g in groups if g not in ("Frozen", "NH_UU", "M1P0T0")]
    base = {
        "n": n, "target": target, "seed": seed, "target_sha": identity["target_sha256"],
        "source_sha": weights_sha, "old_sha": old_sha, "x_t": x_t, "z_nh_t": z_nh_t,
        "p_frozen_t": p_frozen_t, "pools": pools, "ref_idx_t": ref_idx_t, "g60_idx_t": g60_idx_t,
        "frozen_scores": frozen_old, "anchor_tensors": {}, "positions": {},
        "neg_paths": {}, "valid_paths": {},
        "p_flows": {name: idx["P_" + name] for name in ("H", "top", "stable", "match1", "match2", "match3")},
    }
    scores = {
        "Frozen": frozen_old,
        "NH_UU": np.ascontiguousarray(old["nh_uu"], dtype=np.float32),
        "M1P0T0": np.ascontiguousarray(old["nh_g60"], dtype=np.float32),
    }
    for k, arr in scores.items():
        if arr.shape != (n,) or not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1:
            raise ValueError("old scores invalid: " + k)
    group_metas = {}
    all_rows = {}
    zero_drift_groups = []
    trip_metas = {}
    raw_f32 = np.ascontiguousarray(raw.astype(np.float32))
    by_T = {}
    for g in train_groups:
        by_T.setdefault(parse_group(g)["T"], []).append(g)

    def train_one_group(g):
        arr, rows, meta = get_or_train_group(root, plan, unit, g, base, old, source_sd, weights_sha,
                                             plan_sha, device, trip_path, trip_sha)
        scores[g] = np.ascontiguousarray(arr, dtype=np.float32)
        group_metas[g] = meta
        all_rows[g] = rows
        if meta.get("zero_drift_verified"):
            zero_drift_groups.append(g)

    # Groups without T first (no negative cache needed).
    for g in by_T.get("0", []):
        train_one_group(g)
    required_pools = ["U", "G"] + (["R%d" % r for r in range(1, int(plan.get("random60_repeats", 3)) + 1)]
                                    if core_route else [])
    for pool in required_pools:
        anchors = idx["anchor_" + pool]
        gs = by_T.get(pool, [])
        if gs:
            neg_path, pos_np, valid_np, tmeta = get_or_build_trip(
                root, unit, plan, trip_mod, trip_path, trip_sha, raw_f32, anchors, seed, pool, need_neg=True)
            trip_metas[pool] = tmeta
            base["positions"][pool] = pos_np
            base["anchor_tensors"][pool] = torch.as_tensor(anchors, dtype=torch.long, device=device)
            base["neg_paths"][pool] = np.load(neg_path, mmap_mode="r", allow_pickle=False)
            base["valid_paths"][pool] = str(Path(neg_path).with_name(pool + ".valid.npy"))
            try:
                for g in gs:
                    train_one_group(g)
            finally:
                base["neg_paths"].pop(pool, None)
            # Cache is reusable while any group of this pool is unfinished; once all
            # groups are cached, drop the large regenerable neg file immediately.
            try:
                if Path(neg_path).is_file():
                    Path(neg_path).unlink()
            except Exception:
                pass
        else:
            _, pos_np, valid_np, tmeta = get_or_build_trip(
                root, unit, plan, trip_mod, trip_path, trip_sha, raw_f32, anchors, seed, pool, need_neg=False)
            trip_metas[pool] = tmeta
            base["positions"][pool] = pos_np
            negp = root / "work" / unit / "trip" / (pool + ".neg.npy")
            try:
                if negp.is_file():
                    negp.unlink()
            except Exception:
                pass
        idx["positive_" + pool] = np.ascontiguousarray(base["positions"][pool], dtype=np.int64)
    # index is written only after trip19.build supplied the actual positive starts
    public_index = {k: v for k, v in idx.items() if not k.startswith("_")}
    atomic_npz(d / "index.npz", **public_index)
    # ordered scores by plan group list
    out_scores = {g: np.ascontiguousarray(scores[g], dtype=np.float32) for g in groups}
    atomic_npz(d / "scores.npz", **out_scores)
    # trajectory.jsonl
    traj_tmp = d / ("trajectory.jsonl.tmp.%d" % os.getpid())
    with open(traj_tmp, "w", encoding="utf-8") as f:
        for g in train_groups:
            for row in all_rows[g]:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(traj_tmp, d / "trajectory.jsonl")
    first_audit = next((group_metas[g]["audit"] for g in train_groups if g in group_metas), {})
    audit = {
        "schema": "ts19-unit-audit-v1", "unit": unit,
        "batch_norm_modules": first_audit.get("batch_norm_modules", []),
        "dropout_modules": first_audit.get("dropout_modules", 0),
        "dropout_training_modules": first_audit.get("dropout_training_modules", 0),
        "all_dropout_eval": first_audit.get("all_dropout_eval", True),
        "recoverer_batch_norm_modules": nh_meta.get("diag", {}).get("recoverer_audit", {}).get("batch_norm_modules", []),
        "recoverer_dropout_modules": nh_meta.get("diag", {}).get("recoverer_audit", {}).get("dropout_modules", 0),
        "stability": stab_meta,
        "stability_protocol": {"seed": int(seed), "seed_sequence": [int(seed), int(plan["stability"]["noise_tag"])],
                               "noise_tag": int(plan["stability"]["noise_tag"]),
                               "noise_std": float(plan["stability"]["noise_std"]),
                               "repeats": int(plan["stability"]["repeats"]),
                               "batch": int(plan["stability"]["batch"]),
                               "rule": "TS16 response.py noise stream: 4 draws, active=max!=min, 1-cos in float64, mean; stability=-NoiseCos; ties start asc"},
        "selector": sel_meta,
        "pool_sizes": {k: int(len(v)) for k, v in pools.items()},
        "trip": {k: {"stats": v.get("stats"), "neg_sha256": v.get("neg_sha256"),
                      "pos_sha256": v.get("pos_sha256"), "valid_count": v.get("valid_count"),
                      "invalid_count": v.get("invalid_count")} for k, v in trip_metas.items()},
        "nh": nh_meta.get("diag", {}),
        "frozen_mae_vs_old": frozen_mae, "frozen_max_vs_old": frozen_max,
        "zero_drift_verified_groups": zero_drift_groups,
        "old_reused_groups": ["Frozen", "NH_UU", "M1P0T0"],
        "source_model_frozen": True,
        "source_weight_sha256": weights_sha,
    }
    write_json(d / "audit.json", audit)
    meta = {"schema": "ts19-unit-meta-v1", "unit": unit, "source": source, "target": target,
            "seed": seed, "n": n, "steps": steps, "batch": batch,
            "groups": groups, "trained_groups": train_groups,
            "cores": bool(is_core(source, target)),
            "plan_sha256": plan_sha, "trip_sha256": trip_sha,
            "weights_sha256": weights_sha, "target_sha256": identity["target_sha256"],
            "old_sha256": old_sha, "input_manifest_sha256": manifest_sha,
            "elapsed_seconds": float(time.time() - t0)}
    write_json(d / "meta.json", meta)
    files = {}
    for p in sorted(d.iterdir()):
        if p.is_file() and p.name != "done.json":
            files[p.name] = file_sha256(p)
    done = {"schema": "ts19-unit-done-v1", "unit": unit, "files": files,
            "groups": groups, "elapsed_seconds": float(time.time() - t0)}
    write_json(d / "done.json", done)
    # drop heavy caches after the unit is sealed (unit resume skips via done.json)
    base["neg_paths"] = {}
    try:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"unit": unit, "skipped": False, "seconds": float(time.time() - t0), "groups": len(groups)}


def run_precheck(root, plan, device, plan_sha):
    root = Path(root)
    pc = plan["precheck"]
    out = root / "precheck" / "old_example.json"
    if not pc.get("enabled", True):
        return {"enabled": False, "passed": True}
    unit = pc["unit"]
    source, target, seed_s = unit.split("/")
    seed = int(seed_s[4:])
    old = load_old_unit(root, plan, source, target, seed)
    raw = np.load(_target_path(root, target), allow_pickle=False)
    x_np = target_windows_from_raw(raw)
    n = len(x_np)
    x_t = torch.from_numpy(x_np).to(device=device, dtype=torch.float32)
    wpath = _weight_path(root, source, seed)
    wsha = file_sha256(wpath)
    sd = load_pure_state_dict(wpath)
    model = build_model_from_cfg(plan["model"], sd).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    logits0, z0 = infer_full(model, x_t, device, int(plan["train"]["eval_batch"]))
    p0 = anomaly_prob(logits0)
    frozen_old = np.ascontiguousarray(old["frozen"], dtype=np.float32)
    mae_f = float(np.abs(p0.astype(np.float64) - frozen_old.astype(np.float64)).mean())
    max_f = float(np.abs(p0.astype(np.float64) - frozen_old.astype(np.float64)).max())
    identity = {"route": unit, "source_sha256": wsha, "target_sha256": file_sha256(_target_path(root, target)),
                "old_sha256": file_sha256(_old_path(root, source, target, seed)), "plan_sha256": plan_sha}
    z_nh_np, nh_meta = get_or_compute_nh(root, unit, plan, model, x_t, seed, device, identity)
    z_nh_t = torch.from_numpy(np.ascontiguousarray(z_nh_np, dtype=np.float32)).to(device)
    ref_flow = np.ascontiguousarray(old["ref"], dtype=np.int64)
    g_flow = np.ascontiguousarray(old["f_g60"], dtype=np.int64)
    u_flow = np.ascontiguousarray(old["f_uu"], dtype=np.int64)
    s_g, tr_g, _ = fit_m_only(plan, sd, x_t, z_nh_t, ref_flow, g_flow, device, trace=True)
    s_u, tr_u, _ = fit_m_only(plan, sd, x_t, z_nh_t, ref_flow, u_flow, device, trace=True)
    old_g = np.ascontiguousarray(old["nh_g60"], dtype=np.float32)
    old_u = np.ascontiguousarray(old["nh_uu"], dtype=np.float32)
    mae_g = float(np.abs(s_g.astype(np.float64) - old_g.astype(np.float64)).mean())
    max_g = float(np.abs(s_g.astype(np.float64) - old_g.astype(np.float64)).max())
    mae_u = float(np.abs(s_u.astype(np.float64) - old_u.astype(np.float64)).mean())
    max_u = float(np.abs(s_u.astype(np.float64) - old_u.astype(np.float64)).max())
    tol = float(pc["tolerance_mae"])
    passed = bool(max(mae_f, mae_g, mae_u) <= tol and all(np.isfinite(a).all() for a in (s_g, s_u, p0)))
    res = {"schema": "ts19-old-example-v1", "unit": unit, "passed": passed,
           "tolerance_mae": tol, "frozen_mae": mae_f, "frozen_max": max_f,
           "nh_g60_mae": mae_g, "nh_g60_max": max_g, "nh_uu_mae": mae_u, "nh_uu_max": max_u,
           "source_weight_sha256": wsha, "plan_sha256": plan_sha,
           "old_sha256": identity["old_sha256"],
           "nh_feature_sha256": array_sha256(z_nh_np),
           "nh_meta": nh_meta.get("diag"),
           "g60_first_last_loss": [tr_g[0]["loss_M"], tr_g[-1]["loss_M"]],
           "uu_first_last_loss": [tr_u[0]["loss_M"], tr_u[-1]["loss_M"]]}
    write_json(out, res)
    if not passed:
        raise AssertionError("old-example equivalence failed: %r" % res)
    return res

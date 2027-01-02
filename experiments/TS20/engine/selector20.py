#!/usr/bin/env python3
"""TS20 selectors: TS17 G60/streams, TS19 NoiseCos and protection pools."""
from __future__ import annotations

import hashlib
import re

import numpy as np
import torch

from proto20 import WINDOW, BATCH, STEPS, SELECTOR, STABILITY, G60_K, G60_GAP, array_sha256, canonical_sha256, np_rng, seed_words32
from _vendor.selectors import _pool17_select9 as S9

def _target_suffix(target):
    """TS17 trailing-integer suffix rule, extended to new numeric/short labels."""
    text = str(target)
    m = re.search(r"(\d+)$", text)
    if m:
        return int(m.group(1))
    h = hashlib.sha256(("ts20-target-suffix-v1|" + text).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") % 1000000

def ts3_alignment_streams(target, seed, n):
    """Exact TS3 build_sampling alignment_orig_idx / alignment_ref_idx replay."""
    n = int(n)
    h = hashlib.sha256(("ts3-sampling-v1|%s|%d" % (str(target), int(seed))).encode("utf-8")).digest()
    ss = np.random.SeedSequence([int.from_bytes(h[i:i + 4], "little") for i in range(0, 32, 4)])
    rng = np.random.default_rng(np.random.PCG64(ss))
    R, RB, K, A, B = 500, 128, 10, STEPS, BATCH
    rng.integers(0, n, size=(R, RB), dtype=np.int32)
    rng.random((R, RB, K), dtype=np.float32)
    rng.random((n, K), dtype=np.float32)
    orig = rng.integers(0, n, size=(A, B), dtype=np.int32).astype(np.int64)
    ref = rng.integers(0, n, size=(A, B), dtype=np.int32).astype(np.int64)
    return np.ascontiguousarray(orig), np.ascontiguousarray(ref)

def g60_flow_from_pool(pool, orig, target, seed, n, jitter=None):
    """TS17 flow mapping: u=(orig+jitter)/N -> pool[floor(u*|pool|)]."""
    pool = np.ascontiguousarray(pool, dtype=np.int64).reshape(-1)
    orig = np.ascontiguousarray(orig, dtype=np.int64)
    n = int(n)
    if jitter is None:
        suffix = _target_suffix(target)
        jitter = np.random.default_rng(int(seed) + suffix * 100000).random((STEPS, BATCH))
    u = (orig.astype(np.int64) + jitter) / float(n)
    if u.min() < 0.0 or u.max() >= 1.0:
        raise ValueError("flow u out of range")
    return np.ascontiguousarray(pool[(u * len(pool)).astype(np.int64)], dtype=np.int64)

def g60_pool_from_frozen(z0, p0, seed):
    """TS9/TS17 G60: global 10NN mean Euclidean distance, gap>=100, smallest 60%."""
    z_arr, p_arr, seed_i = S9._validate_inputs(z0, p0, seed)
    n = int(z_arr.shape[0])
    with S9._single_thread_blas():
        density, neighbor_idx, used, eligible, info = S9._global_neighbor_density(z_arr, G60_K, G60_GAP)
        tie_key = np.random.default_rng(seed_i).random(n).astype(np.float64)
        budget = int((n * 60) // 100)
        g60 = np.sort(S9._take_smallest(np.arange(n, dtype=np.int64), density, tie_key, budget).astype(np.int64))
    if g60.shape != (budget,) or np.any(np.diff(g60) <= 0) or g60.min() < 0 or g60.max() >= n:
        raise AssertionError("bad G60 pool")
    meta = {
        "rule": "TS17/TS9 global 10-neighbor mean Euclidean distance on frozen source full-window features; eligible |i-j|>=100; smallest floor(0.6*N); tie_key=default_rng(seed).random(N), index tie-break",
        "k": int(G60_K), "gap": int(G60_GAP), "n": n, "budget": int(budget),
        "density_sha256": array_sha256(density),
        "tie_key_sha256": array_sha256(tie_key),
        "neighbor_info": info,
        "z_dtype_after_validate": str(z_arr.dtype), "p_dtype_after_validate": str(p_arr.dtype),
    }
    return g60, meta

def new_domain_streams(target, seed, n, z0, p0):
    orig, ref = ts3_alignment_streams(target, seed, n)
    g60, g60_meta = g60_pool_from_frozen(z0, p0, seed)
    suffix = _target_suffix(target)
    jitter_rng = "numpy.random.default_rng(seed + suffix*100000).random((200,128)) float64"
    f_g60 = g60_flow_from_pool(g60, orig, target, seed, n)
    streams = {"ref": ref, "f_uu": orig, "f_g60": f_g60, "p_g60": g60}
    meta = {
        "source": "generated_new_domain",
        "seed_mapping": {
            "alignment_rng": "sha256(ts3-sampling-v1|{target}|{seed}) -> 8 little-endian uint32 -> SeedSequence -> PCG64; consumes rec_idx(500x128), rec_keys(500x128x10), ref_keys(Nx10), alignment_orig_idx(200x128), alignment_ref_idx(200x128)",
            "g60_flow_jitter": jitter_rng,
            "target_suffix_rule": "trailing decimal digits of target label; fallback sha256(ts20-target-suffix-v1|{target}) mod 1000000",
            "target_suffix": int(suffix),
            "g60_pool": "TS17/TS9 k=10 gap=100 tie default_rng(seed).random(N); budget floor(0.60*N)",
        },
        "g60_meta": g60_meta,
        "ref_sha256": array_sha256(ref), "f_uu_sha256": array_sha256(orig),
        "f_g60_sha256": array_sha256(f_g60), "p_g60_sha256": array_sha256(g60),
    }
    return streams, meta

OLD_KEYS = ("ref", "f_uu", "f_g60", "p_g60", "frozen")

def load_and_check_old_streams(path, target, seed, n, frozen_replay=None, tolerance_mae=5e-4, tolerance_max=None):
    """Read only the five agreed keys; return (accepted_components, info).

    This does not read any label array.  Old ref/f_uu/f_g60/p_g60 are reused
    only if all deterministic TS3/TS17 relations replay exactly and, when given,
    Frozen replays within tolerance.  Otherwise the caller regenerates every
    reference/target stream together (no mixed-reference endpoints).
    """
    path = path
    info = {"path": str(path), "exists": path.is_file(), "keys_allowed": list(OLD_KEYS)}
    if not path.is_file():
        info["accepted"] = False
        info["reason"] = "missing"
        return None, info
    info["file_sha256"] = __import__("proto20").file_sha256(path)
    try:
        with np.load(path, allow_pickle=False) as z:
            keys = list(z.files)
            info["keys"] = keys
            unknown = sorted(set(keys) - set(OLD_KEYS))
            missing = sorted(set(OLD_KEYS) - set(keys))
            info["unknown_keys"] = unknown
            info["missing_keys"] = missing
            if unknown or missing:
                info["accepted"] = False
                info["reason"] = "key set != agreed keys"
                return None, info
            raw_arrays = {k: np.asarray(z[k]) for k in OLD_KEYS}
    except Exception as exc:
        info["accepted"] = False
        info["reason"] = "load_error: %r" % (exc,)
        return None, info
    errors = []
    ref = raw_arrays["ref"]
    f_uu = raw_arrays["f_uu"]
    f_g60 = raw_arrays["f_g60"]
    p_g60 = raw_arrays["p_g60"]
    frozen = raw_arrays["frozen"]
    for name, a in (("ref", ref), ("f_uu", f_uu), ("f_g60", f_g60)):
        if a.shape != (STEPS, BATCH):
            errors.append("%s shape %r" % (name, a.shape))
        elif not np.issubdtype(a.dtype, np.integer):
            errors.append("%s dtype %s not integer" % (name, a.dtype))
    if p_g60.ndim != 1 or p_g60.size == 0 or not np.issubdtype(p_g60.dtype, np.integer):
        errors.append("p_g60 not 1D integer")
    else:
        p_g60 = np.asarray(p_g60, dtype=np.int64)
        if np.any(np.diff(p_g60) <= 0):
            errors.append("p_g60 not strictly increasing")
        if p_g60.min() < 0 or p_g60.max() >= n:
            errors.append("p_g60 out of range")
        if len(p_g60) != int((n * 60) // 100):
            errors.append("p_g60 size %d != %d" % (len(p_g60), int((n * 60) // 100)))
    if frozen.shape != (n,) or not np.issubdtype(frozen.dtype, np.floating):
        errors.append("frozen shape/dtype %r/%s" % (frozen.shape, frozen.dtype))
    elif not np.isfinite(frozen).all() or float(frozen.min()) < 0.0 or float(frozen.max()) > 1.0:
        errors.append("frozen values invalid")
    if not errors:
        ref = np.ascontiguousarray(ref, dtype=np.int64)
        f_uu = np.ascontiguousarray(f_uu, dtype=np.int64)
        f_g60 = np.ascontiguousarray(f_g60, dtype=np.int64)
        for name, a in (("ref", ref), ("f_uu", f_uu), ("f_g60", f_g60)):
            if a.min() < 0 or a.max() >= n:
                errors.append("%s out of range" % name)
        if not errors:
            if not np.isin(f_g60, p_g60).all():
                errors.append("f_g60 outside p_g60")
            if np.array_equal(ref, f_uu):
                errors.append("ref equals f_uu (not independent)")
            orig_exp, ref_exp = ts3_alignment_streams(target, seed, n)
            if not np.array_equal(f_uu, orig_exp):
                errors.append("f_uu != TS3 alignment_orig_idx")
            if not np.array_equal(ref, ref_exp):
                errors.append("ref != TS3 alignment_ref_idx")
            if not errors:
                f_g60_exp = g60_flow_from_pool(p_g60, orig_exp, target, seed, n)
                if not np.array_equal(f_g60, f_g60_exp):
                    errors.append("f_g60 != TS17 pool-flow map from p_g60")
    frozen_ok = None
    if frozen_replay is not None and not errors:
        p0 = np.asarray(frozen_replay, dtype=np.float32)
        fo = np.asarray(frozen, dtype=np.float32)
        if p0.shape != (n,):
            errors.append("frozen replay shape mismatch")
        else:
            mae = float(np.abs(p0.astype(np.float64) - fo.astype(np.float64)).mean())
            mx = float(np.abs(p0.astype(np.float64) - fo.astype(np.float64)).max())
            info["frozen_replay_mae"] = mae
            info["frozen_replay_max"] = mx
            info["frozen_tolerance_mae"] = float(tolerance_mae)
            info["frozen_tolerance_max"] = None if tolerance_max is None else float(tolerance_max)
            frozen_ok = bool(mae <= tolerance_mae and (tolerance_max is None or mx <= tolerance_max))
            if not frozen_ok:
                errors.append("frozen replay MAE outside tolerance")
    if errors:
        info["accepted"] = False
        info["errors"] = errors
        info["reason"] = "stream replay mismatch"
        return None, info
    info["accepted"] = True
    info["frozen_replay_ok"] = frozen_ok
    info["array_sha256"] = {k: array_sha256(raw_arrays[k]) for k in OLD_KEYS}
    info["shapes"] = {k: list(raw_arrays[k].shape) for k in OLD_KEYS}
    info["dtypes"] = {k: str(raw_arrays[k].dtype) for k in OLD_KEYS}
    streams = {"ref": ref, "f_uu": f_uu, "f_g60": f_g60, "p_g60": p_g60}
    return {"streams": streams, "frozen": np.ascontiguousarray(frozen, dtype=np.float32)}, info

def select_pools(p, stability, target, seed):
    """Exact TS19 engine19.select_pools: H/top/stable/match1..3."""
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    s = np.asarray(stability, dtype=np.float64).reshape(-1)
    n = int(p.shape[0])
    if s.shape != (n,) or not np.isfinite(p).all() or not np.isfinite(s).all():
        raise ValueError("bad p/stability")
    sel = SELECTOR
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
    order_asc = np.lexsort((ids, p))
    rank = np.empty(n, dtype=np.int64)
    rank[order_asc] = ids
    bins = (rank * int(sel["rank_bins"])) // n
    h_mask = np.zeros(n, dtype=bool)
    h_mask[h_pool] = True
    match_pools = {}
    for r in range(1, int(sel["match_repeats"]) + 1):
        rng = np_rng("ts19-match-v1|%s|%d|%d" % (str(target), int(seed), r))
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

def branch_u(target, seed, steps=STEPS, batch=BATCH, branch="P"):
    rng = np_rng("ts19-%s-u-v1|%s|%d" % (str(branch).lower(), str(target), int(seed)))
    return np.ascontiguousarray(rng.random((int(steps), int(batch)), dtype=np.float64), dtype=np.float64)

def map_u(pool, u):
    pool = np.ascontiguousarray(pool, dtype=np.int64).reshape(-1)
    u = np.asarray(u, dtype=np.float64)
    if pool.size == 0 or not np.isfinite(u).all() or u.min() < 0.0 or u.max() >= 1.0:
        raise ValueError("bad pool/u for mapping")
    local = np.floor(u * float(pool.size)).astype(np.int64)
    if local.min() < 0 or local.max() >= pool.size:
        raise AssertionError("u mapping out of range")
    return np.ascontiguousarray(pool[local], dtype=np.int64)

@torch.no_grad()
def model_infer_both(x_np, model, device):
    zs = []
    ps = []
    model.eval()
    for s in range(0, len(x_np), 512):
        xb = torch.from_numpy(np.ascontiguousarray(x_np[s:s + 512], dtype=np.float32)).to(device)
        z = model.encode(xb)
        l = model.classifier(z)
        zs.append(z.detach().cpu().numpy())
        ps.append(torch.softmax(l, dim=1)[:, 1].detach().cpu().numpy())
    return (np.ascontiguousarray(np.concatenate(zs, axis=0), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(ps, axis=0), dtype=np.float32))

def compute_stability(model, x_np, p_frozen, z0, seed, channels, device):
    """Exact TS19 NoiseCos over original windows, batch 256, active channels."""
    st = STABILITY
    repeats = int(st["repeats"])
    batch = int(st["batch"])
    noise_std = np.float32(st["noise_std"])
    n = int(x_np.shape[0])
    channels = int(channels)
    if x_np.ndim != 3 or tuple(x_np.shape[1:]) != (WINDOW, channels):
        raise ValueError("x_np must be [N,100,C]")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(st["noise_tag"])]))
    cos_sum = np.zeros(n, dtype=np.float64)
    p_sum = np.zeros(n, dtype=np.float64)
    p64 = np.asarray(p_frozen, dtype=np.float64)
    z0_64 = np.asarray(z0, dtype=np.float64)
    denom0 = np.linalg.norm(z0_64, axis=1)
    model.eval()
    for draw in range(repeats):
        for s in range(0, n, batch):
            e = min(n, s + batch)
            xw = np.ascontiguousarray(x_np[s:e], dtype=np.float32)
            active = (xw.max(axis=1) != xw.min(axis=1)).astype(np.float32)
            try:
                noise = rng.standard_normal((e - s, WINDOW, channels), dtype=np.float32)
            except TypeError:
                noise = rng.standard_normal((e - s, WINDOW, channels)).astype(np.float32)
            noise *= noise_std
            noise *= active[:, None, :]
            xp = xw + noise
            zz, pp = model_infer_both(xp, model, device)
            zz64 = np.asarray(zz, dtype=np.float64)
            denom = denom0[s:e] * np.linalg.norm(zz64, axis=1)
            if not np.isfinite(denom).all() or (denom <= 0).any():
                raise FloatingPointError("invalid cosine denominator in stability")
            cos = np.einsum("ij,ij->i", z0_64[s:e], zz64) / denom
            cos_sum[s:e] += 1.0 - np.clip(cos, -1.0, 1.0)
            p_sum[s:e] += np.abs(pp.astype(np.float64) - p64[s:e])
    noise_cos = (cos_sum / float(repeats)).astype(np.float64)
    stability = -noise_cos
    meta = {
        "noise_cos_mean": float(noise_cos.mean()),
        "noise_cos_min": float(noise_cos.min()),
        "noise_cos_max": float(noise_cos.max()),
        "noise_dp_mean": float((p_sum / repeats).mean()),
        "protocol": {"seed": int(seed), "seed_sequence": [int(seed), int(st["noise_tag"])],
                     "noise_tag": int(st["noise_tag"]), "noise_std": float(st["noise_std"]),
                     "repeats": int(st["repeats"]), "batch": int(st["batch"]),
                     "channels": channels, "active_channel_rule": "max_t != min_t per channel per window (original float32 windows)",
                     "rule": "4 draws, full batches of 256 (or final remainder), 1-cos float64 averaged; stability=-NoiseCos; ties start asc"},
    }
    return stability, meta

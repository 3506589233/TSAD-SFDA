#!/usr/bin/env python3
"""TS20 blind adaptation engine: F/J x UU/G60 x 0/S/A plus controls."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import proto20 as P20
import nh20
import selector20 as SEL
from plan20 import parse_group, task_sha256, BASE_GROUPS, EXTRA_GROUPS

REQUIRED_INDEX_KEYS = ("p", "stability", "H", "top", "stable", "match1", "match2", "match3", "G60")
PROTECT_POOLS = ("H", "top", "stable", "match1", "match2", "match3")

def _log(unit, *args):
    print("[" + unit + "] " + " ".join(str(a) for a in args), flush=True)

def result_dir(root, unit_id):
    return Path(root) / "result" / unit_id

def work_dir(root, unit_id):
    return Path(root) / "work" / unit_id

def raw_path(root, task):
    return Path(root) / "inputs" / task["dataset"] / (task["target"] + ".npy")

def weight_path(root, task, seed):
    return Path(root) / "weights" / task["dataset"] / task["source"] / ("seed%d.pt" % int(seed))

def old_stream_path(root, task, seed):
    return Path(root) / "inputs" / task["dataset"] / task["source"] / task["target"] / ("seed%d.npz" % int(seed))

def _load_raw(root, task):
    path = raw_path(root, task)
    if not path.is_file():
        raise FileNotFoundError("missing target input: " + str(path))
    raw = np.load(path, allow_pickle=False)
    if not isinstance(raw, np.ndarray) or raw.ndim != 2:
        raise ValueError("target input must be 2-D raw sequence: " + str(path))
    ch = int(task["channels"]) if task.get("channels") is not None else int(raw.shape[1])
    if int(raw.shape[1]) != ch:
        raise ValueError("target channels %d != expected %d: %s" % (raw.shape[1], ch, path))
    if not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise ValueError("target input must be real numeric: " + str(path))
    if not np.isfinite(np.asarray(raw, dtype=np.float64)).all():
        raise ValueError("target input contains NaN/Inf: " + str(path))
    if int(raw.shape[0]) <= P20.WINDOW:
        raise ValueError("target sequence too short for windows: " + str(path))
    return raw, path

def _identity(root, norm, task, seed):
    raw = raw_path(root, task)
    w = weight_path(root, task, seed)
    old = old_stream_path(root, task, seed)
    if not raw.is_file():
        raise FileNotFoundError("missing target input: " + str(raw))
    if not w.is_file():
        raise FileNotFoundError("missing source weights: " + str(w))
    channels = task.get("channels")
    if channels is None:
        raw_arr = np.load(raw, mmap_mode="r", allow_pickle=False)
        channels = int(raw_arr.shape[1])
        task["channels"] = channels
    if int(channels) not in (38, 20, 55):
        raise ValueError("unsupported channels: %r" % (channels,))
    mcfg = P20.model_config_from_plan(norm, int(channels))
    base = {
        "schema": "ts20-unit-identity-v1",
        "unit": "%s/%s/%s/seed%d" % (task["dataset"], task["source"], task["target"], int(seed)),
        "dataset": task["dataset"], "source": task["source"], "target": task["target"],
        "seed": int(seed), "channels": int(channels), "split": task.get("split"),
        "task_sha256": task_sha256(task), "groups": list(task["groups"]),
        "plan_file_sha256": norm["plan_file_sha256"], "plan_sha256": norm["plan_sha256"],
        "target_input_sha256": P20.file_sha256(raw), "weights_sha256": P20.file_sha256(w),
        "old_stream_path": str(old.relative_to(root)).replace("\\", "/") if old.is_file() else None,
        "old_stream_sha256": P20.file_sha256(old) if old.is_file() else None,
        "model_config": mcfg, "protocol": {
            "window": P20.WINDOW, "steps": int(P20.STEPS), "batch": int(P20.BATCH),
            "lr": float(P20.LR), "betas": list(P20.BETAS), "eps": float(P20.EPS),
            "weight_decay": float(P20.WEIGHT_DECAY), "mmd_sigmas": list(P20.MMD_SIGMAS),
            "nh": dict(P20.NH_CONFIG), "selector": dict(P20.SELECTOR),
            "stability": dict(P20.STABILITY), "g60_k": P20.G60_K, "g60_gap": P20.G60_GAP,
            "loss_weights": {"M": 1.0, "P": 1.0}, "optimizer": "Adam",
            "eval_mode_fixed_classifier": True, "reset_group_from_source_weights": True,
        },
        "code_fingerprint": P20.code_fingerprint(),
        "source_meta": task.get("source_meta", {}),
    }
    return base, P20.canonical_sha256(base)

def _sha_entry(path, root):
    p = Path(path)
    return {"path": p.relative_to(root).as_posix(), "bytes": int(p.stat().st_size), "sha256": P20.file_sha256(p)}

def _validate_index_flows(index, flows, n, steps, batch, target, seed, deep=True):
    errors = []
    for k in REQUIRED_INDEX_KEYS:
        if k not in index:
            errors.append("missing index key " + k)
    if errors:
        return errors
    p = index["p"]
    stability = index["stability"]
    if p.shape != (n,) or not np.issubdtype(p.dtype, np.floating) or not np.isfinite(p).all() or float(p.min()) < 0.0 or float(p.max()) > 1.0:
        errors.append("bad index p")
    if stability.shape != (n,) or not np.isfinite(stability).all():
        errors.append("bad index stability")
    for k in ("H", "top", "stable", "match1", "match2", "match3", "G60"):
        a = index[k]
        if a.ndim != 1 or a.dtype != np.int64 or len(a) == 0 or np.any(np.diff(a) <= 0) or int(a.min()) < 0 or int(a.max()) >= n:
            errors.append("bad pool " + k)
    if errors:
        return errors
    k_h = len(index["H"])
    for k in ("top", "stable", "match1", "match2", "match3"):
        if len(index[k]) != k_h:
            errors.append("control pool size mismatch " + k)
    if deep:
        pools, sel_meta = SEL.select_pools(p, stability, target, seed)
        for k, arr in pools.items():
            if not np.array_equal(index[k], arr):
                errors.append("pool rule mismatch " + k)
    for k in ("ref", "f_uu", "f_g60", "P_u", "P_H", "P_top", "P_stable", "P_match1", "P_match2", "P_match3"):
        if k not in flows:
            errors.append("missing flow " + k)
    if errors:
        return errors
    for k in ("ref", "f_uu", "f_g60"):
        a = flows[k]
        if a.shape != (steps, batch) or a.dtype != np.int64 or int(a.min()) < 0 or int(a.max()) >= n:
            errors.append("bad stream " + k)
    if not errors:
        if np.array_equal(flows["ref"], flows["f_uu"]):
            errors.append("ref equals f_uu")
        if not np.isin(flows["f_g60"], index["G60"]).all():
            errors.append("f_g60 outside G60")
    u = flows["P_u"]
    if u.shape != (steps, batch) or u.dtype != np.float64 or not np.isfinite(u).all() or u.min() < 0.0 or u.max() >= 1.0:
        errors.append("bad P_u")
    if not errors:
        for pool_name in PROTECT_POOLS:
            key = "P_" + pool_name
            if flows[key].shape != (steps, batch) or flows[key].dtype != np.int64:
                errors.append("bad protected flow shape " + key)
                continue
            exp = SEL.map_u(index[pool_name], u)
            if not np.array_equal(flows[key], exp) or not np.isin(flows[key], index[pool_name]).all():
                errors.append("protected flow rule mismatch " + key)
    return errors

def _prepare(root, norm, task, seed, identity, identity_hash, device, uid):
    root = Path(root)
    raw, raw_file = _load_raw(root, task)
    ch = int(task["channels"])
    n = int(raw.shape[0]) - P20.WINDOW
    if ch not in (38, 20, 55):
        raise ValueError("unsupported channels %r" % (ch,))
    work = work_dir(root, uid) / "prep"
    meta_path = work / "prep_meta.json"
    files = [work / "index.npz", work / "flows.npz", work / "p.npy", work / "stability.npy"]
    if meta_path.is_file() and all(p.is_file() for p in files):
        try:
            m = P20.read_json(meta_path)
            if m.get("identity_hash") == identity_hash and m.get("n") == n and m.get("channels") == ch:
                ok = True
                for p in files:
                    if P20.file_sha256(p) != m.get("files_sha256", {}).get(p.name):
                        ok = False
                        break
                if ok:
                    with np.load(files[0], allow_pickle=False) as z:
                        index = {k: np.asarray(z[k]) for k in z.files}
                    with np.load(files[1], allow_pickle=False) as z:
                        flows = {k: np.asarray(z[k]) for k in z.files}
                    p_arr = np.load(files[2], allow_pickle=False)
                    stability = np.load(files[3], allow_pickle=False)
                    errs = _validate_index_flows(index, flows, n, int(P20.STEPS), int(P20.BATCH), task["target"], seed, deep=False)
                    if not errs and np.array_equal(index["p"], p_arr) and np.array_equal(index["stability"], stability):
                        _log(uid, "prep cache hit", identity_hash[:12])
                        return m, index, flows, np.asarray(p_arr, dtype=np.float32), np.asarray(stability, dtype=np.float64), raw
        except Exception as exc:
            _log(uid, "prep cache invalid:", repr(exc))
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _log(uid, "prep start n=%d channels=%d device=%s" % (n, ch, device))
    raw_f64 = np.asarray(raw, dtype=np.float64)
    x_np = P20.target_windows_from_raw(raw_f64)
    if x_np.shape != (n, P20.WINDOW, ch):
        raise AssertionError("window shape mismatch")
    x_t = torch.from_numpy(x_np)
    wpath = weight_path(root, task, seed)
    source_sd = P20.load_pure_state_dict(wpath)
    model_cfg = P20.model_config_from_plan(norm, ch)
    model = P20.build_model_from_cfg(model_cfg, source_sd).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    logits0, z0 = P20.infer_full(model, x_t, device, int(P20.EVAL_BATCH))
    p0 = P20.anomaly_prob(logits0)
    oldp = old_stream_path(root, task, seed)
    frozen_replay = {"replayed_from_source_model": True, "frozen_mae_vs_recomputed": None, "frozen_max_vs_recomputed": None}
    frozen_replay["frozen_mae_vs_recomputed"] = None
    old_info = {"exists": oldp.is_file()}
    streams = None
    p_frozen = None
    stream_meta = None
    old_accepted = None
    if oldp.is_file():
        old_accepted, old_info = SEL.load_and_check_old_streams(oldp, task["target"], seed, n, frozen_replay=p0)
        _log(uid, "old stream check", "accepted" if old_accepted is not None else "rejected")
    if old_accepted is not None:
        streams = old_accepted["streams"]
        p_frozen = np.ascontiguousarray(old_accepted["frozen"], dtype=np.float32)
        old_info["frozen_reuse"] = "reused_old_frozen_after_replay"
        stream_meta = {
            "source": "reused_old_streams", "accepted": True,
            "old_stream_sha256": identity["old_stream_sha256"],
            "array_sha256": old_info.get("array_sha256"),
            "shapes": old_info.get("shapes"), "dtypes": old_info.get("dtypes"),
            "deterministic_replay": "ref/f_uu == TS3 alignment streams; f_g60 == p_g60[floor(u*|p_g60|)] with TS17 jitter; p_g60 length=floor(0.60*N)",
            "frozen_replay_mae": old_info.get("frozen_replay_mae"),
            "frozen_replay_max": old_info.get("frozen_replay_max"),
            "frozen_reuse": "reused_old_frozen_after_replay",
        }
    else:
        p_frozen = np.ascontiguousarray(p0, dtype=np.float32)
        streams, stream_meta = SEL.new_domain_streams(task["target"], seed, n, z0, p_frozen)
        stream_meta["source"] = "regenerated_after_old_mismatch" if oldp.is_file() else "generated_new_domain"
        if oldp.is_file():
            stream_meta["old_rejection"] = old_info
        else:
            stream_meta["old_stream_absent"] = True
    streams = {k: np.ascontiguousarray(v) for k, v in streams.items()}
    p_frozen = np.ascontiguousarray(p_frozen, dtype=np.float32)
    if p_frozen.shape != (n,) or not np.isfinite(p_frozen).all() or p_frozen.min() < 0.0 or p_frozen.max() > 1.0:
        raise ValueError("bad Frozen scores")
    stability, stability_meta = SEL.compute_stability(model, x_np, p_frozen, z0, seed, ch, device)
    pools, selector_meta = SEL.select_pools(p_frozen, stability, task["target"], seed)
    steps = int(P20.STEPS)
    batch = int(P20.BATCH)
    p_u = SEL.branch_u(task["target"], seed, steps, batch, "P")
    flows = {"ref": streams["ref"], "f_uu": streams["f_uu"], "f_g60": streams["f_g60"],
             "P_u": p_u}
    for name in PROTECT_POOLS:
        flows["P_" + name] = SEL.map_u(pools[name], p_u)
    index = {"p": p_frozen, "stability": np.ascontiguousarray(stability, dtype=np.float64)}
    for name in PROTECT_POOLS:
        index[name] = np.ascontiguousarray(pools[name], dtype=np.int64)
    index["G60"] = np.ascontiguousarray(streams["p_g60"], dtype=np.int64)
    errs = _validate_index_flows(index, flows, n, steps, batch, task["target"], seed, deep=True)
    if errs:
        raise AssertionError("prep validation failed: %r" % (errs,))
    P20.atomic_npz(files[0], **index)
    P20.atomic_npz(files[1], **flows)
    P20.atomic_npy(files[2], p_frozen)
    P20.atomic_npy(files[3], np.asarray(stability, dtype=np.float64))
    boundaries = {}
    for name in ("H", "top", "stable", "match1", "match2", "match3", "G60"):
        a = index[name]
        boundaries[name] = {"size": int(len(a)), "min": int(a.min()), "max": int(a.max()),
                            "first": int(a[0]), "last": int(a[-1]), "sha256": P20.array_sha256(a)}
    files_sha = {p.name: P20.file_sha256(p) for p in files}
    meta = {
        "schema": "ts20-unit-prep-v1", "unit": uid, "identity_hash": identity_hash,
        "dataset": task["dataset"], "source": task["source"], "target": task["target"], "seed": int(seed),
        "channels": ch, "n": n, "window": P20.WINDOW, "input_points": int(raw.shape[0]),
        "input_path": raw_file.relative_to(root).as_posix(), "input_sha256": identity["target_input_sha256"],
        "input_dtype": str(raw.dtype), "input_shape": [int(x) for x in raw.shape],
        "weights_path": wpath.relative_to(root).as_posix(), "weights_sha256": identity["weights_sha256"],
        "model_config": model_cfg, "source_meta": task.get("source_meta", {}), "split": task.get("split"),
        "frozen_replay": {"frozen_mae": float(np.abs(p0.astype(np.float64) - p_frozen.astype(np.float64)).mean()),
                          "frozen_max": float(np.abs(p0.astype(np.float64) - p_frozen.astype(np.float64)).max()),
                          "reused_old_frozen": bool(old_accepted is not None),
                          "source_weight_sha256": identity["weights_sha256"]},
        "old_stream_check": old_info, "stream_meta": stream_meta,
        "frozen_sha256": P20.array_sha256(p_frozen),
        "z0_sha256": P20.array_sha256(z0),
        "noise_cos": stability_meta,
        "selector": selector_meta, "pool_boundaries": boundaries,
        "pool_sizes": {k: int(len(index[k])) for k in ("H", "top", "stable", "match1", "match2", "match3", "G60")},
        "H_boundary": {"size": int(len(index["H"])), "k_q": int(selector_meta["k_q"]), "k_h": int(selector_meta["k_h"]),
                       "top_frac": "floor(0.40*N)", "h_frac": "floor(0.10*|Q|)", "min": int(index["H"].min()), "max": int(index["H"].max())},
        "G60_boundary": {"size": int(len(index["G60"])), "budget": int((n * 60) // 100),
                         "min": int(index["G60"].min()), "max": int(index["G60"].max()),
                         "rule": "smallest floor(0.60*N) mean Euclidean TS17/TS9 10NN gap>=100 on frozen features"},
        "index_meta": {"keys": list(REQUIRED_INDEX_KEYS), "shapes": {k: [int(x) for x in index[k].shape] for k in REQUIRED_INDEX_KEYS},
                       "dtypes": {k: str(index[k].dtype) for k in REQUIRED_INDEX_KEYS},
                       "sha256": {k: P20.array_sha256(index[k]) for k in REQUIRED_INDEX_KEYS}},
        "flows_meta": {"keys": sorted(flows), "shapes": {k: [int(x) for x in flows[k].shape] for k in flows},
                       "dtypes": {k: str(flows[k].dtype) for k in flows},
                       "sha256": {k: P20.array_sha256(flows[k]) for k in flows},
                       "P_u_independent_stream": True, "branch_u_material": "ts19-p-u-v1|%s|%d" % (task["target"], int(seed)),
                       "ref_full_pool_independent": True,
                       "target_only_sampling_changes": True},
        "files_sha256": files_sha, "files_bytes": {p.name: int(p.stat().st_size) for p in files},
        "protocol": {"steps": steps, "batch": batch, "selector": dict(P20.SELECTOR), "stability": dict(P20.STABILITY)},
        "elapsed_seconds": float(time.time() - t0),
    }
    P20.write_json(meta_path, meta)
    _log(uid, "prep done in %.1fs" % (time.time() - t0))
    return meta, index, flows, p_frozen, stability, raw

def _load_or_compute_nh(root, norm, task, seed, identity, identity_hash, x_np, source_sd, device, uid, log):
    work = work_dir(root, uid)
    yp = work / "nh_y.npy"
    zp = work / "nh_z.npy"
    mp = work / "nh_meta.json"
    nh_key = P20.canonical_sha256({"prep_identity": identity_hash, "nh": dict(P20.NH_CONFIG),
                                   "channels": int(task["channels"]), "target": task["target"], "seed": int(seed),
                                   "code": identity.get("code_fingerprint")})
    if mp.is_file() and yp.is_file() and zp.is_file():
        try:
            m = P20.read_json(mp)
            if m.get("nh_key") == nh_key and m.get("identity_hash") == identity_hash:
                if (yp.stat().st_size == m["y_bytes"] and zp.stat().st_size == m["z_bytes"]
                        and P20.file_sha256(yp) == m["y_file_sha256"] and P20.file_sha256(zp) == m["z_file_sha256"]):
                    _log(uid, "NH cache hit", m["y_sha256"][:12], m["z_sha256"][:12])
                    return m, yp, zp
                _log(uid, "NH cache hash/size mismatch; recomputing")
        except Exception as exc:
            _log(uid, "NH cache invalid:", repr(exc))
    for p in (yp, zp, mp):
        if p.is_file():
            p.unlink()
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _log(uid, "NH start steps=%d batch=%d channels=%d" % (int(P20.NH_CONFIG["steps"]), int(P20.NH_CONFIG["batch"]), int(task["channels"])))
    model_cfg = P20.model_config_from_plan(norm, int(task["channels"]))
    source_model = P20.build_model_from_cfg(model_cfg, source_sd).to(device)
    source_model.eval()
    for p in source_model.parameters():
        p.requires_grad_(False)
    x_t = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32))
    diag, y_sha, z_sha, z_dim = nh20.recover_nh_p10(
        source_model, x_t, int(seed), device, int(task["channels"]), cfg=P20.NH_CONFIG,
        y_path=str(yp), z_path=str(zp), chunk=256, log=lambda s: _log(uid, s))
    y_file_sha = P20.file_sha256(yp)
    z_file_sha = P20.file_sha256(zp)
    meta = {
        "schema": "ts20-nh-cache-v1", "unit": uid, "nh_key": nh_key, "identity_hash": identity_hash,
        "dataset": task["dataset"], "source": task["source"], "target": task["target"], "seed": int(seed),
        "channels": int(task["channels"]), "n": int(x_np.shape[0]),
        "y_path": str(yp.relative_to(root)).replace("\\", "/"), "y_sha256": y_sha, "y_file_sha256": y_file_sha,
        "y_bytes": int(yp.stat().st_size),
        "z_path": str(zp.relative_to(root)).replace("\\", "/"), "z_sha256": z_sha, "z_file_sha256": z_file_sha,
        "z_bytes": int(zp.stat().st_size),
        "y_shape": [int(x_np.shape[0]), 100, int(task["channels"])], "z_shape": [int(x_np.shape[0]), int(z_dim)],
        "diag": diag, "config": dict(P20.NH_CONFIG), "elapsed_seconds": float(time.time() - t0),
        "cache_policy": "one shared NH full recovered-window + frozen-source feature cache per unit; deleted after unit done",
    }
    P20.write_json(mp, meta)
    _log(uid, "NH done in %.1fs y_sha=%s z_sha=%s" % (time.time() - t0, y_sha[:12], z_sha[:12]))
    return meta, yp, zp

def _batch_fetch(x_t, idx_np, device):
    idx = torch.as_tensor(np.asarray(idx_np, dtype=np.int64), dtype=torch.long)
    return x_t.index_select(0, idx).to(device=device, dtype=torch.float32)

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

def _train_group(norm, task, seed, unit_id, group_name, spec, x_t, flows, p_frozen, y_mm, z_nh_np,
                 source_sd, device, log):
    steps = int(P20.STEPS)
    batch = int(P20.BATCH)
    ch = int(task["channels"])
    n = int(x_t.shape[0])
    model_cfg = P20.model_config_from_plan(norm, ch)
    model = P20.build_model_from_cfg(model_cfg, source_sd).to(device)
    model.eval()
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for p in model.classifier.parameters():
        p.requires_grad_(False)
    for p in model.encoder.parameters():
        p.requires_grad_(True)
    params = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(P20.LR), betas=tuple(P20.BETAS), eps=float(P20.EPS), weight_decay=float(P20.WEIGHT_DECAY))
    sigmas = tuple(float(v) for v in P20.MMD_SIGMAS)
    p_frozen_t = torch.from_numpy(np.ascontiguousarray(p_frozen, dtype=np.float32)).to(device)
    z_nh_cpu = (z_nh_np.detach().cpu().contiguous() if torch.is_tensor(z_nh_np)
                else torch.from_numpy(np.ascontiguousarray(z_nh_np, dtype=np.float32)))
    has_m = spec["align"] is not None
    has_p = spec["protect"] in ("S", "A")
    if not has_m and not has_p:
        raise ValueError("group has no trainable branch: " + group_name)
    active_names = []
    if has_m:
        active_names.append("M")
    if has_p:
        active_names.append("P_" + spec["protect"])
    weights = {"M": 1.0, "P": 1.0}
    rows = []
    t0 = time.time()
    for step in range(steps):
        losses = {}
        tensors = {}
        if has_m:
            target_flow = flows["f_" + spec["target_pool"].lower()]
            ti = np.asarray(target_flow[step], dtype=np.int64)
            x_tgt = _batch_fetch(x_t, ti, device)
            z_tgt = model.encode(x_tgt)
            ri = np.asarray(flows["ref"][step], dtype=np.int64)
            if spec["facet"] == "F":
                ri_t = torch.as_tensor(ri, dtype=torch.long)
                z_ref = z_nh_cpu.index_select(0, ri_t).to(device=device, dtype=torch.float32)
                ref_mode = "F_fixed_frozen_source_NH_features_detached"
            else:
                if spec["ref_input"] == "raw":
                    ref_win = _batch_fetch(x_t, ri, device)
                    ref_mode = "J_shared_target_encoder_raw_reference_windows"
                else:
                    ref_np = np.ascontiguousarray(y_mm[ri])
                    ref_win = torch.from_numpy(ref_np).to(device=device, dtype=torch.float32)
                    ref_mode = "J_shared_target_encoder_NH_recovered_reference_windows"
                z_ref = model.encode(ref_win)
            loss_m = P20.mmd2_torch(z_ref, z_tgt, sigmas)
            if not torch.isfinite(loss_m):
                raise FloatingPointError("non-finite M loss")
            losses["M"] = loss_m
            tensors["z_ref"] = z_ref
            tensors["z_tgt"] = z_tgt
            tensors["ref_mode"] = ref_mode
        else:
            ref_mode = None
        if has_p:
            pool_name = spec["protect_pool"]
            pi_np = np.asarray(flows["P_" + pool_name][step], dtype=np.int64)
            pi_t = torch.as_tensor(pi_np, dtype=torch.long)
            x_p = _batch_fetch(x_t, pi_np, device)
            z_p = model.encode(x_p)
            logits_p = model.classifier(z_p)
            if spec["protect"] == "S":
                p_target = torch.softmax(logits_p.float(), dim=1)[:, 1]
                p_frz = p_frozen_t.index_select(0, pi_t.to(device))
                loss_p = (torch.relu(p_frz - p_target) ** 2).mean()
            else:
                target_cls = torch.ones(logits_p.shape[0], dtype=torch.long, device=device)
                loss_p = F.cross_entropy(logits_p, target_cls)
            if not torch.isfinite(loss_p):
                raise FloatingPointError("non-finite P loss")
            losses["P"] = loss_p
            tensors["z_p"] = z_p
            tensors["logits_p"] = logits_p
            tensors["P_pool_name"] = pool_name
        total = None
        for k, v in losses.items():
            key = "P" if k == "P" else k
            w = float(weights.get(key, 1.0))
            total = w * v if total is None else total + w * v
        if not torch.isfinite(total):
            raise FloatingPointError("non-finite total loss")
        detailed = {}
        if step == 0:
            if has_m:
                if spec["facet"] == "J":
                    g_ref, g_tgt = torch.autograd.grad(loss_m if has_m else losses["M"], (tensors["z_ref"], tensors["z_tgt"]),
                                                       retain_graph=True, allow_unused=True)
                    nr = 0.0 if g_ref is None else float(torch.linalg.vector_norm(g_ref.detach()).item())
                    nt = 0.0 if g_tgt is None else float(torch.linalg.vector_norm(g_tgt.detach()).item())
                else:
                    (g_tgt,) = torch.autograd.grad(losses["M"], (tensors["z_tgt"],), retain_graph=True, allow_unused=True)
                    nr = 0.0
                    nt = 0.0 if g_tgt is None else float(torch.linalg.vector_norm(g_tgt.detach()).item())
                detailed.update({"reference_grad_norm_step1": nr, "target_grad_norm_step1": nt,
                                 "shared_two_branch_grad_ok_step1": bool(spec["facet"] == "J" and nr > 0.0 and nt > 0.0 and np.isfinite(nr) and np.isfinite(nt)),
                                 "fixed_reference_detached_step1": bool(spec["facet"] == "F")})
            else:
                detailed.update({"reference_grad_norm_step1": None, "target_grad_norm_step1": None,
                                 "shared_two_branch_grad_ok_step1": None, "fixed_reference_detached_step1": None})
        grads = {}
        for name, loss in losses.items():
            grads[name] = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        for j, p in enumerate(params):
            parts = []
            for name, loss in losses.items():
                key = "P" if name == "P" else name
                w = float(weights.get(key, 1.0))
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
        norms = {name: _grad_norm(grads[name]) for name in grads}
        pairs = {}
        names = list(losses.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                dot = _grad_dot(grads[a], grads[b])
                c = _cos(dot, norms[a], norms[b])
                pairs["cos_" + a + "_" + b] = c
                pairs["conflict_" + a + "_" + b] = bool(c < 0.0)
        norm_parts = [(p.grad.detach().float() ** 2).sum() for p in params if p.grad is not None]
        total_norm = float(torch.sqrt(torch.stack(norm_parts).sum()).item()) if norm_parts else 0.0
        classifier_grad_none = all(p.grad is None for p in model.classifier.parameters())
        if not classifier_grad_none:
            raise AssertionError("frozen classifier received gradient")
        if model.training:
            raise AssertionError("model left eval mode during training")
        for p in params:
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError("non-finite encoder gradient")
        opt.step()
        opt.zero_grad(set_to_none=True)
        if has_m:
            ref_req = bool(tensors["z_ref"].requires_grad and tensors["z_ref"].grad_fn is not None)
            tgt_req = bool(tensors["z_tgt"].requires_grad and tensors["z_tgt"].grad_fn is not None)
            shared_ok = bool(ref_req and tgt_req) if spec["facet"] == "J" else False
            ref_mode_step = tensors["ref_mode"]
        else:
            ref_req = False
            tgt_req = False
            shared_ok = False
            ref_mode_step = None
        p_req = bool(tensors["z_p"].requires_grad and tensors["z_p"].grad_fn is not None) if has_p else False
        row = {
            "dataset": task["dataset"], "source": task["source"], "target": task["target"], "seed": int(seed),
            "unit": unit_id, "group": group_name, "step": int(step + 1),
            "loss_total": float(total.detach().item()),
            "loss_M": float(losses["M"].detach().item()) if "M" in losses else None,
            "loss_P": float(losses["P"].detach().item()) if "P" in losses else None,
            "losses": {k: float(v.detach().item()) for k, v in losses.items()},
            "loss_weights": {k: float(weights.get("P" if k == "P" else k, 1.0)) for k in losses},
            "grad_norm_total": total_norm,
            "grad_norm_M": norms.get("M"), "grad_norm_P": norms.get("P"),
            "branch_names": names, **pairs,
            "reference_requires_grad": ref_req, "target_requires_grad": tgt_req,
            "shared_two_branch_grad_ok": shared_ok,
            "fixed_reference_detached": bool(spec["facet"] == "F") if has_m else False,
            "reference_mode": ref_mode_step,
            "protection_requires_grad": p_req,
            "P_pool": spec["protect_pool"] if has_p else None,
            "classifier_grad_none": bool(classifier_grad_none),
            "model_training": bool(model.training), "grad_dtype": "float32",
            "lr": float(P20.LR), "batch": batch,
            "encoder_parameter_count": int(sum(p.numel() for p in params)),
        }
        row.update(detailed)
        rows.append(row)
        if log is not None and (step == 0 or (step + 1) % 50 == 0 or step + 1 == steps):
            log("train %s step %d/%d loss=%s" % (group_name, step + 1, steps,
                                                ("%.6g" % row["loss_total"])))
    final_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    classifier_unchanged = all(torch.equal(init_sd[k], final_sd[k]) for k in init_sd if k.startswith("classifier."))
    if not classifier_unchanged:
        raise AssertionError("classifier changed during training: " + group_name)
    encoder_changed = any(not torch.equal(init_sd[k], final_sd[k]) for k in init_sd if k.startswith("encoder."))
    for p in model.encoder.parameters():
        if not torch.isfinite(p).all():
            raise FloatingPointError("non-finite encoder parameter after training")
    logits, _ = P20.infer_full(model, x_t, device, int(P20.EVAL_BATCH))
    scores = P20.anomaly_prob(logits)
    if scores.shape != (n,) or not np.isfinite(scores).all() or scores.min() < 0.0 or scores.max() > 1.0:
        raise FloatingPointError("invalid group scores")
    audit = P20.dropout_audit(model)
    meta = {
        "schema": "ts20-group-meta-v1", "unit": unit_id, "group": group_name, "spec": spec,
        "dataset": task["dataset"], "source": task["source"], "target": task["target"], "seed": int(seed),
        "steps": steps, "batch": batch, "lr": float(P20.LR), "betas": list(P20.BETAS), "eps": float(P20.EPS),
        "weight_decay": float(P20.WEIGHT_DECAY), "mmd_sigmas": list(P20.MMD_SIGMAS),
        "loss_weights": {"M": 1.0, "P": 1.0}, "active_branches": active_names,
        "gradient_paths": {
            "M": None if not has_m else {
                "mode": "fixed_source_NH_features_detached" if spec["facet"] == "F" else "shared_target_encoder_both_sides",
                "reference_windows": None if spec["facet"] == "F" else spec["ref_input"],
                "reference_requires_grad": bool(spec["facet"] == "J"),
                "target_requires_grad": True,
                "same_target_encoder_instance": bool(spec["facet"] == "J"),
                "loss": "mmd2_torch(reference, target, sigmas=[0.25,0.5,1.0,2.0]), biased diagonal, mean kernels",
            },
            "P": None if not has_p else {
                "mode": spec["protect"], "pool": spec["protect_pool"], "flow_key": "P_" + spec["protect_pool"],
                "encoder_requires_grad": True, "classifier_frozen": True,
                "loss": "mean(relu(p_frozen-p_target)^2)" if spec["protect"] == "S" else "cross_entropy(logits, class=1 anomaly)",
            },
        },
        "source_weight_sha256": "recorded_in_unit_meta",
        "state_digest_initial": P20.state_dict_digest(init_sd),
        "state_digest_final": P20.state_dict_digest(final_sd),
        "classifier_digest_initial": P20.classifier_digest(init_sd),
        "classifier_digest_final": P20.classifier_digest(final_sd),
        "encoder_changed": bool(encoder_changed), "classifier_unchanged": bool(classifier_unchanged),
        "classifier_fixed": True, "fresh_reset_from_source_state": True,
        "classifier_requires_grad": False, "encoder_requires_grad": True,
        "eval_mode": True, "audit": audit,
        "scores_sha256": P20.array_sha256(scores),
        "trajectory_rows": len(rows),
        "elapsed_seconds": float(time.time() - t0),
        "step1_gradient_path_diagnostics": {k: rows[0].get(k) for k in (
            "reference_grad_norm_step1", "target_grad_norm_step1", "shared_two_branch_grad_ok_step1",
            "fixed_reference_detached_step1", "reference_requires_grad", "target_requires_grad",
            "protection_requires_grad", "classifier_grad_none")} if rows else {},
    }
    return scores, rows, meta

def _load_or_train_group(root, norm, task, seed, unit_id, group_name, spec, x_t, flows, p_frozen, y_mm,
                         z_nh_np, source_sd, device, identity_hash, nh_meta, log):
    work = work_dir(root, unit_id) / "groups"
    work.mkdir(parents=True, exist_ok=True)
    sp = work / (group_name + ".npy")
    tp = work / (group_name + ".jsonl")
    mp = work / (group_name + ".meta.json")
    cache_key = P20.canonical_sha256({"identity_hash": identity_hash, "nh_key": nh_meta["nh_key"],
                                      "y_sha256": nh_meta["y_sha256"], "z_sha256": nh_meta["z_sha256"],
                                      "group": group_name, "group_spec": spec, "steps": int(P20.STEPS), "batch": int(P20.BATCH)})
    if sp.is_file() and tp.is_file() and mp.is_file():
        try:
            m = P20.read_json(mp)
            if m.get("cache_key") == cache_key:
                arr = np.load(sp, allow_pickle=False)
                rows = [json.loads(x) for x in tp.read_text(encoding="utf-8").splitlines() if x.strip()]
                if (arr.shape == (int(x_t.shape[0]),) and arr.dtype == np.float32 and np.isfinite(arr).all()
                        and arr.min() >= 0 and arr.max() <= 1 and len(rows) == int(P20.STEPS)
                        and P20.file_sha256(sp) == m.get("scores_file_sha256")
                        and P20.file_sha256(tp) == m.get("trajectory_sha256")):
                    _log(unit_id, "group cache hit", group_name)
                    return np.ascontiguousarray(arr, dtype=np.float32), rows, m, True
        except Exception as exc:
            _log(unit_id, "group cache invalid", group_name, repr(exc))
    _log(unit_id, "group train start", group_name)
    scores, rows, meta = _train_group(norm, task, seed, unit_id, group_name, spec, x_t, flows, p_frozen,
                                       y_mm, z_nh_np, source_sd, device, log)
    meta["cache_key"] = cache_key
    meta["scores_array_sha256"] = P20.array_sha256(scores)
    P20.atomic_npy(sp, scores)
    P20.write_jsonl(tp, rows)
    meta["trajectory_sha256"] = P20.file_sha256(tp)
    meta["scores_file_sha256"] = P20.file_sha256(sp)
    meta["scores_sha256"] = meta["scores_file_sha256"]
    P20.write_json(mp, meta)
    _log(unit_id, "group done", group_name, "%.1fs" % meta["elapsed_seconds"])
    return scores, rows, meta, False

def verify_unit_result(root, norm, task, seed, *, require_done=True, deep=True):
    root = Path(root)
    uid = "%s/%s/%s/seed%d" % (task["dataset"], task["source"], task["target"], int(seed))
    d = result_dir(root, uid)
    errors = []
    if not d.is_dir():
        return {"ok": False, "unit": uid, "errors": ["result dir missing"]}
    if require_done:
        dp = d / "done.json"
        if not dp.is_file():
            return {"ok": False, "unit": uid, "errors": ["done.json missing"]}
        try:
            done = P20.read_json(dp)
            if done.get("schema") != "ts20-unit-done-v1" or done.get("unit") != uid:
                errors.append("done schema/unit mismatch")
            if done.get("dataset") != task["dataset"] or done.get("source") != task["source"] or done.get("target") != task["target"] or int(done.get("seed", -1)) != int(seed):
                errors.append("done task/seed mismatch")
            if list(done.get("groups", [])) != list(task["groups"]):
                errors.append("done groups mismatch")
            files = done.get("files", {})
            if not isinstance(files, dict):
                errors.append("done.files not dict")
                files = {}
            cur = {p.name for p in d.iterdir() if p.is_file() and p.name != "done.json"}
            if set(files) != cur:
                errors.append("done.files != actual file set")
            for name, h in files.items():
                if not isinstance(name, str) or Path(name).name != name or not isinstance(h, str):
                    errors.append("bad done file entry")
                    continue
                p = d / name
                if not p.is_file() or P20.file_sha256(p) != h:
                    errors.append("done hash mismatch: " + name)
        except Exception as exc:
            errors.append("done read error: %r" % (exc,))
    required = ("scores.npz", "index.npz", "flows.npz", "trajectory.jsonl", "meta.json")
    for name in required:
        if not (d / name).is_file():
            errors.append("missing " + name)
    if errors:
        return {"ok": False, "unit": uid, "errors": errors}
    try:
        raw = np.load(raw_path(root, task), mmap_mode="r", allow_pickle=False)
        n = int(raw.shape[0]) - P20.WINDOW
        with np.load(d / "scores.npz", allow_pickle=False) as z:
            score_names = list(z.files)
            scores = {k: np.asarray(z[k]) for k in score_names}
        if set(score_names) != set(task["groups"]) or len(score_names) != len(task["groups"]):
            errors.append("scores keys mismatch")
        for k, a in scores.items():
            if a.shape != (n,) or a.dtype != np.float32 or not np.isfinite(a).all() or float(a.min()) < 0.0 or float(a.max()) > 1.0:
                errors.append("bad score " + k)
        with np.load(d / "index.npz", allow_pickle=False) as z:
            index = {k: np.asarray(z[k]) for k in z.files}
        with np.load(d / "flows.npz", allow_pickle=False) as z:
            flows = {k: np.asarray(z[k]) for k in z.files}
        meta = P20.read_json(d / "meta.json")
        steps = int(meta.get("steps", P20.STEPS))
        batch = int(meta.get("batch", P20.BATCH))
        errs = _validate_index_flows(index, flows, n, steps, batch, task["target"], seed, deep=deep)
        errors.extend(errs)
        if set(index) != set(REQUIRED_INDEX_KEYS) and not any("extra index" in e for e in errors):
            if set(index) != set(REQUIRED_INDEX_KEYS):
                errors.append("index key set mismatch")
        if "Frozen" in scores and "p" in index and not np.array_equal(scores["Frozen"], index["p"]):
            errors.append("index p != scores Frozen")
        if meta.get("schema") != "ts20-unit-meta-v1" or meta.get("unit") != uid:
            errors.append("meta schema/unit mismatch")
        if meta.get("dataset") != task["dataset"] or meta.get("source") != task["source"] or meta.get("target") != task["target"] or int(meta.get("seed", -1)) != int(seed):
            errors.append("meta task/seed mismatch")
        if int(meta.get("n", -1)) != n or int(meta.get("channels", -1)) != int(task["channels"]):
            errors.append("meta n/channels mismatch")
        if list(meta.get("groups", [])) != list(task["groups"]):
            errors.append("meta groups mismatch")
        if meta.get("cleanup", {}).get("work_dir_removed") is not True:
            errors.append("meta cleanup not marked removed")
        if (Path(root) / "work" / uid).exists():
            errors.append("work cache dir still exists after done")
        lines = [json.loads(x) for x in (d / "trajectory.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        trained = [g for g in task["groups"] if g != "Frozen"]
        if len(lines) != len(trained) * steps:
            errors.append("trajectory row count mismatch")
        else:
            pos = 0
            for g in trained:
                for st in range(steps):
                    row = lines[pos]
                    pos += 1
                    if row.get("group") != g or int(row.get("step", -1)) != st + 1:
                        errors.append("trajectory order/step mismatch %s/%d" % (g, st + 1))
                        break
                    for lk in ("loss_total", "loss_M", "loss_P"):
                        v = row.get(lk)
                        if v is not None and (not isinstance(v, (int, float)) or not math.isfinite(float(v))):
                            errors.append("non-finite loss " + lk)
                    if row.get("classifier_grad_none") is not True or row.get("model_training") is not False:
                        errors.append("bad frozen classifier/eval audit")
                    if row.get("reference_requires_grad") is True and row.get("fixed_reference_detached") is True:
                        errors.append("F reference should be detached")
                    if g.startswith("J_") or g == "Only_A":
                        if g.startswith("J_") and row.get("reference_requires_grad") is not True:
                            errors.append("J reference not requires_grad")
                        if g.startswith("J_") and row.get("shared_two_branch_grad_ok") is not True:
                            errors.append("J two-branch grad path not connected")
        if meta.get("cleanup", {}).get("temporary_caches") is None:
            errors.append("meta missing temporary cache manifest")
        for tc in meta.get("cleanup", {}).get("temporary_caches", []):
            if tc.get("removed") is not True:
                errors.append("temporary cache not marked removed")
    except Exception as exc:
        errors.append("verify exception: %r" % (exc,))
    return {"ok": not errors, "unit": uid, "errors": errors, "n": n if "n" in locals() else None}

def process_unit(root, norm, unit, device="cpu", progress=None):
    root = Path(root).resolve()
    task = unit["task"]
    seed = int(unit["seed"])
    uid = unit["id"]
    d = result_dir(root, uid)
    log = progress if progress is not None else (lambda *a: _log(uid, *a))
    if (d / "done.json").is_file():
        res = verify_unit_result(root, norm, task, seed, require_done=True, deep=True)
        if not res["ok"]:
            raise AssertionError("existing done failed verification: %s: %r" % (uid, res["errors"]))
        wd = work_dir(root, uid)
        if wd.exists():
            shutil.rmtree(wd, ignore_errors=True)
        log("skip verified done unit")
        return {"unit": uid, "skipped": True, "resumed_groups": 0, "trained_groups": 0}
    wd = work_dir(root, uid)
    wd.mkdir(parents=True, exist_ok=True)
    identity, identity_hash = _identity(root, norm, task, seed)
    state_path = wd / "state.json"
    if state_path.is_file():
        try:
            old_state = P20.read_json(state_path)
            if old_state.get("identity_hash") != identity_hash:
                log("identity changed; clearing old work cache")
                shutil.rmtree(wd, ignore_errors=True)
                wd.mkdir(parents=True, exist_ok=True)
        except Exception:
            shutil.rmtree(wd, ignore_errors=True)
            wd.mkdir(parents=True, exist_ok=True)
    P20.write_json(state_path, {"identity_hash": identity_hash, "identity": identity})
    if task.get("channels") is None:
        raw_arr = np.load(raw_path(root, task), mmap_mode="r", allow_pickle=False)
        task["channels"] = int(raw_arr.shape[1])
    ch = int(task["channels"])
    _log(uid, "unit start device=%s groups=%d" % (device, len(task["groups"])))
    t0 = time.time()
    prep_meta, index, flows, p_frozen, stability, raw = _prepare(root, norm, task, seed, identity, identity_hash, device, uid)
    n = int(prep_meta["n"])
    x_np = P20.target_windows_from_raw(np.asarray(raw, dtype=np.float64))
    x_t = torch.from_numpy(x_np)
    wpath = weight_path(root, task, seed)
    source_sd = P20.load_pure_state_dict(wpath)
    nh_meta, y_path, z_path = _load_or_compute_nh(root, norm, task, seed, identity, identity_hash, x_np, source_sd, device, uid, log)
    y_mm = np.load(y_path, mmap_mode="r", allow_pickle=False)
    z_nh_np = np.ascontiguousarray(np.load(z_path, allow_pickle=False), dtype=np.float32)
    scores = {"Frozen": np.ascontiguousarray(p_frozen, dtype=np.float32)}
    all_rows = []
    group_metas = {}
    resumed = 0
    trained = 0
    spec_by_group = {g: parse_group(g) for g in task["groups"]}
    for g in task["groups"]:
        if g == "Frozen":
            continue
        arr, rows, gm, was_cached = _load_or_train_group(root, norm, task, seed, uid, g, spec_by_group[g], x_t, flows,
                                                         p_frozen, y_mm, z_nh_np, source_sd, device, identity_hash,
                                                         nh_meta, log)
        scores[g] = np.ascontiguousarray(arr, dtype=np.float32)
        all_rows.extend(rows)
        group_metas[g] = gm
        if was_cached:
            resumed += 1
        else:
            trained += 1
    y_mm = None
    z_nh_np = None
    y_sha = nh_meta["y_sha256"]
    z_sha = nh_meta["z_sha256"]
    # Write result payload before dropping work caches.
    d.mkdir(parents=True, exist_ok=True)
    for p in sorted(d.iterdir()):
        if p.is_file():
            p.unlink()
    out_scores = {g: np.ascontiguousarray(scores[g], dtype=np.float32) for g in task["groups"]}
    P20.atomic_npz(d / "scores.npz", **out_scores)
    P20.atomic_npz(d / "index.npz", **{k: index[k] for k in REQUIRED_INDEX_KEYS})
    P20.atomic_npz(d / "flows.npz", **flows)
    P20.write_jsonl(d / "trajectory.jsonl", all_rows)
    # Hash all temporary caches while they still exist.
    temp_manifest = []
    for p in sorted(wd.rglob("*")):
        if p.is_file() and p.name not in ("state.json",):
            temp_manifest.append({"path": p.relative_to(root).as_posix(), "bytes": int(p.stat().st_size),
                                  "sha256": P20.file_sha256(p), "removed": True})
    large_cache = [
        {"path": y_path.relative_to(root).as_posix(), "kind": "NH_recovered_windows", "bytes": int(y_path.stat().st_size),
         "array_sha256": y_sha, "file_sha256": nh_meta.get("y_file_sha256"), "removed": True},
        {"path": z_path.relative_to(root).as_posix(), "kind": "NH_frozen_source_features", "bytes": int(z_path.stat().st_size),
         "array_sha256": z_sha, "file_sha256": nh_meta.get("z_file_sha256"), "removed": True},
    ]
    # Remove work cache (unit is now fully materialized; no target model is saved).
    shutil.rmtree(wd)
    result_hashes = {name: P20.file_sha256(d / name) for name in ("scores.npz", "index.npz", "flows.npz", "trajectory.jsonl")}
    meta = {
        "schema": "ts20-unit-meta-v1", "unit": uid, "dataset": task["dataset"], "source": task["source"],
        "target": task["target"], "seed": seed, "n": n, "channels": ch, "window": P20.WINDOW,
        "steps": int(P20.STEPS), "batch": int(P20.BATCH), "groups": list(task["groups"]),
        "trained_groups": [g for g in task["groups"] if g != "Frozen"], "frozen_group": "Frozen",
        "extra": bool(task.get("extra", False)), "source_meta": task.get("source_meta", {}), "split": task.get("split"),
        "plan_file_sha256": norm["plan_file_sha256"], "plan_sha256": norm["plan_sha256"],
        "task_sha256": task_sha256(task), "identity_hash": identity_hash,
        "target_input": {"path": raw_path(root, task).relative_to(root).as_posix(),
                         "sha256": identity["target_input_sha256"], "dtype": prep_meta["input_dtype"],
                         "shape": prep_meta["input_shape"]},
        "source_weights": {"path": weight_path(root, task, seed).relative_to(root).as_posix(),
                           "sha256": identity["weights_sha256"]},
        "model_config": prep_meta["model_config"],
        "protocol": {"window": P20.WINDOW, "stride": 1, "steps": int(P20.STEPS), "batch": int(P20.BATCH),
                     "lr": float(P20.LR), "betas": list(P20.BETAS), "eps": float(P20.EPS), "weight_decay": float(P20.WEIGHT_DECAY),
                     "loss_weights": {"M": 1.0, "P": 1.0}, "mmd_sigmas": list(P20.MMD_SIGMAS),
                     "optimizer": "Adam", "trainable": "target encoder only", "classifier": "frozen eval",
                     "reset": "fresh strict source state_dict and optimizer per group", "nh": dict(P20.NH_CONFIG),
                     "selector": dict(P20.SELECTOR), "stability": dict(P20.STABILITY),
                     "g60": {"k": int(P20.G60_K), "gap": int(P20.G60_GAP), "fraction": 0.6},
                     "seed_mapping_rules": {
                         "old_stream_reuse": "SMD/old npz accepted only when frozen replay within tolerance and ref/f_uu/f_g60/p_g60 relations replay exactly; otherwise all streams regenerated together",
                         "new_domain_alignment": "TS3 build_sampling seed material ts3-sampling-v1|{target}|{seed}; sha256 -> SeedSequence(8 little-endian uint32) -> PCG64; consumes rec(500x128), rec_keys(500x128x10), ref_keys(Nx10), alignment_orig(200x128), alignment_ref(200x128)",
                         "new_domain_g60_flow_jitter": "numpy.random.default_rng(seed + suffix*100000).random((200,128)) float64; u=(orig+jitter)/N; G60 flow=pool[floor(u*|pool|)]; suffix=trailing decimal digits of target (fallback sha256 mod 1000000)",
                         "protection_p_stream": "np_rng sha256(ts19-p-u-v1|{target}|{seed}) -> PCG64 SeedSequence -> random (200,128) float64; pool[floor(u*|pool|)] independent of target/reference branches",
                         "g60_pool": "TS17/TS9 k=10 gap=100 mean Euclidean density on frozen full-window features; smallest floor(0.60*N); tie_key=default_rng(seed).random(N); index tie-break",
                         "noise_cos": "numpy.random.default_rng(SeedSequence([seed, 0x4E4F4953])); 4 draws, batch 256, active channels, std 0.02, stability=-mean(1-cos)",
                     }},
        "prep": prep_meta,
        "selector": prep_meta["selector"], "pool_sizes": prep_meta["pool_sizes"],
        "H_boundary": prep_meta["H_boundary"], "G60_boundary": prep_meta["G60_boundary"],
        "index_meta": prep_meta["index_meta"], "flows_meta": prep_meta["flows_meta"],
        "old_stream_check": prep_meta["old_stream_check"], "stream_meta": prep_meta["stream_meta"],
        "frozen_replay": prep_meta["frozen_replay"], "noise_cos": prep_meta["noise_cos"],
        "nh": {"cache_meta": nh_meta, "y_sha256": y_sha, "z_sha256": z_sha, "diag": nh_meta.get("diag")},
        "group_metas": group_metas,
        "gradient_paths": {g: group_metas[g].get("gradient_paths") for g in group_metas},
        "fixed_weights": {g: {"source_weight_sha256": identity["weights_sha256"],
                              "classifier_digest_initial": group_metas[g].get("classifier_digest_initial"),
                              "classifier_digest_final": group_metas[g].get("classifier_digest_final"),
                              "classifier_unchanged": group_metas[g].get("classifier_unchanged")} for g in group_metas},
        "cache_hashes": {"nh_y_array": y_sha, "nh_z_array": z_sha,
                          "nh_y_file": nh_meta.get("y_file_sha256"), "nh_z_file": nh_meta.get("z_file_sha256"),
                          "prep_files": prep_meta.get("files_sha256"),
                          "group_cache_files": {g: {"scores": group_metas[g].get("scores_file_sha256"),
                                                     "trajectory": group_metas[g].get("trajectory_sha256")} for g in group_metas}},
        "cleanup": {"work_dir": wd.relative_to(root).as_posix(), "work_dir_removed": True,
                    "large_caches": large_cache, "temporary_caches": temp_manifest,
                    "note": "all work caches hashed before deletion; only result payload retained"},
        "result_files_initial": result_hashes,
        "resumed_groups": resumed, "trained_groups_count": trained,
        "elapsed_seconds": float(time.time() - t0), "device": str(device),
        "code_fingerprint": identity["code_fingerprint"],
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
                        "cuda_available": bool(torch.cuda.is_available())},
    }
    P20.write_json(d / "meta.json", meta)
    v = verify_unit_result(root, norm, task, seed, require_done=False, deep=True)
    if not v["ok"]:
        raise AssertionError("unit payload verification failed: %r" % (v["errors"],))
    files = {p.name: P20.file_sha256(p) for p in sorted(d.iterdir()) if p.is_file() and p.name != "done.json"}
    done = {"schema": "ts20-unit-done-v1", "unit": uid, "dataset": task["dataset"], "source": task["source"],
            "target": task["target"], "seed": seed, "groups": list(task["groups"]),
            "files": files, "elapsed_seconds": float(time.time() - t0)}
    P20.write_json(d / "done.json", done)
    v2 = verify_unit_result(root, norm, task, seed, require_done=True, deep=True)
    if not v2["ok"]:
        raise AssertionError("unit done verification failed: %r" % (v2["errors"],))
    log("unit done in %.1fs trained=%d resumed=%d files=%d" % (time.time() - t0, trained, resumed, len(files)))
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"unit": uid, "skipped": False, "elapsed_seconds": float(time.time() - t0),
            "resumed_groups": resumed, "trained_groups": trained}

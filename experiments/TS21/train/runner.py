#!/usr/bin/env python3
"""TS21 label-free incremental training runner (reuses ../../TS20/engine directly).

Run from TS21 root:
    python train/runner.py --lanes 3 --device cuda
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TS20_ENGINE = (ROOT.parent / "TS20" / "engine").resolve()
for _p in (str(TS20_ENGINE), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import proto20 as P20
import nh20
import selector20 as SEL
import engine20 as E20
import plan20 as PLAN20

ALIASES = {"Frozen": "Frozen", "F0": "F_UU_0", "00": "J_UU_0", "A0": "J_UU_A", "S0": "J_UU_S"}
BASE21 = ["Frozen", "F0", "00", "A0", "S0"]
NEW_GROUPS = ["0C", "0R", "AC", "AR", "SC", "SR", "Ah", "Sh"]
R_GROUPS = ["00r", "A0r", "S0r"]
ALLOWED_GROUPS = set(BASE21) | set(NEW_GROUPS)
HISTORY_FILES = ("index.npz", "flows.npz", "meta.json")


def _log(unit, *args):
    print("[" + unit + "] " + " ".join(str(a) for a in args), flush=True)


def result_dir(root, uid):
    return Path(root) / "result" / uid


def work_dir(root, uid):
    return Path(root) / "work" / uid


def history_dir(root, unit):
    return (Path(root) / "history" / unit["dataset"] / unit["source"] /
            unit["target"] / ("seed%d" % int(unit["seed"])))


def has_history(root, unit):
    hd = history_dir(root, unit)
    present = [hd / n for n in HISTORY_FILES if (hd / n).is_file()]
    if present and len(present) != len(HISTORY_FILES):
        raise ValueError("incomplete history dir: " + str(hd))
    return len(present) == len(HISTORY_FILES)


def normalize_plan(root, plan_path=None):
    root = Path(root).resolve()
    plan_path = Path(plan_path) if plan_path is not None else root / "plan.json"
    if not plan_path.is_absolute():
        plan_path = (root / plan_path).resolve()
    raw = P20.read_json(plan_path)
    units_in = raw.get("units")
    if not isinstance(units_in, list) or not units_in:
        raise ValueError("plan.units must be a non-empty list")
    units = []
    seen = set()
    for i, u in enumerate(units_in):
        if not isinstance(u, dict):
            raise ValueError("unit %d must be an object" % i)
        ds, src, tgt = u.get("dataset"), u.get("source"), u.get("target")
        if not all(isinstance(x, str) and x for x in (ds, src, tgt)):
            raise ValueError("unit %d requires non-empty string dataset/source/target" % i)
        seed = u.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("unit %d requires non-negative integer seed" % i)
        groups = u.get("groups")
        if not isinstance(groups, list) or not groups:
            raise ValueError("unit %d requires non-empty groups list" % i)
        if any(not isinstance(g, str) for g in groups):
            raise ValueError("unit %d groups must be strings" % i)
        if len(set(groups)) != len(groups):
            raise ValueError("unit %d duplicate groups" % i)
        bad = [g for g in groups if g not in ALLOWED_GROUPS]
        if bad:
            raise ValueError("unit %d unknown/TS21-reserved groups: %r" % (i, bad))
        key = (ds, src, tgt, int(seed))
        if key in seen:
            raise ValueError("duplicate unit: %s/%s/%s/seed%d" % (ds, src, tgt, seed))
        seen.add(key)
        uid = "%s/%s/%s/seed%d" % (ds, src, tgt, int(seed))
        units.append({"id": uid, "dataset": ds, "source": src, "target": tgt,
                      "seed": int(seed), "groups": list(groups)})
    return raw, units, plan_path


def select_units(units, dataset=None, unit_filter=None):
    out = []
    ds_filter = None
    if dataset:
        ds_filter = set(x.strip() for x in str(dataset).split(",") if x.strip())
    for u in units:
        if ds_filter is not None and u["dataset"] not in ds_filter:
            continue
        if unit_filter and str(unit_filter) not in u["id"]:
            continue
        out.append(u)
    return out


def make_task20(unit, channels, plan):
    source_meta = {}
    for s in plan.get("sources", []) or []:
        if isinstance(s, dict) and s.get("dataset") == unit["dataset"] and s.get("source") == unit["source"]:
            source_meta = dict(s)
            break
    return {"dataset": unit["dataset"], "source": unit["source"], "target": unit["target"],
            "channels": int(channels), "groups": list(unit["groups"]), "extra": False,
            "source_meta": source_meta, "split": source_meta.get("split")}


def make_norm20(plan, plan_path):
    return {"model": dict(plan.get("model", {}) or {}),
            "plan_file_sha256": P20.file_sha256(plan_path),
            "plan_sha256": P20.canonical_sha256({"ts21_plan": plan})}


def parse_new_group(name):
    if name not in NEW_GROUPS:
        raise ValueError("not a TS21 new group: " + str(name))
    anom = name[0] if name[0] in ("A", "S") else "0"
    if name in ("Ah", "Sh"):
        if name[0] not in ("A", "S"):
            raise ValueError("bad TS21 h group: " + name)
        normal = None
        anom_weight = 0.5
    else:
        normal = name[1]
        if normal not in ("C", "R") or anom not in ("0", "A", "S"):
            raise ValueError("bad TS21 group: " + name)
        anom_weight = 1.0
    return {"name": name, "kind": "ts21_new", "align": "J_UU", "ref_input": "nh",
            "facet": "J", "target_pool": "UU", "anomaly": anom,
            "normal": normal, "anomaly_weight": float(anom_weight), "normal_weight": 1.0 if normal else None}


def compute_n_pool(p, H):
    """TS21 N: lowest floor(20%) frozen probability, ties start asc, excluding H."""
    p_arr = np.asarray(p)
    n = int(p_arr.shape[0])
    H_arr = np.asarray(H, dtype=np.int64).reshape(-1)
    ids = np.arange(n, dtype=np.int64)
    order = np.lexsort((ids, p_arr))
    if H_arr.size:
        keep = ~np.isin(order, H_arr)
    else:
        keep = np.ones(n, dtype=bool)
    chosen = order[keep][: n // 5]
    return np.ascontiguousarray(np.sort(chosen.astype(np.int64)), dtype=np.int64)


def anomaly_loss(logits, p_frozen_sel, mode):
    if mode == "A":
        target_cls = torch.ones(logits.shape[0], dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, target_cls)
    if mode == "S":
        p_target = torch.softmax(logits.float(), dim=1)[:, 1]
        return (torch.relu(p_frozen_sel - p_target) ** 2).mean()
    raise ValueError("bad anomaly mode " + str(mode))


def normal_loss(logits, p_frozen_sel, mode):
    if mode == "C":
        target_cls = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, target_cls)
    if mode == "R":
        p = torch.softmax(logits.float(), dim=1)[:, 1]
        diff = p - p_frozen_sel.detach() - 0.05
        return (torch.relu(diff) ** 2).mean()
    raise ValueError("bad normal mode " + str(mode))


def _batch_fetch(x_t, idx_np, device):
    idx = torch.as_tensor(np.asarray(idx_np, dtype=np.int64), dtype=torch.long)
    return x_t.index_select(0, idx).to(device=device, dtype=torch.float32)


def train_group_ts21(norm, task, seed, unit_id, group_name, spec, x_t, flows, p_frozen, y_mm,
                     source_sd, device, log, *, H_pool, N_pool):
    """Train one TS21 new group: fixed NH + shared J_UU alignment + optional H anomaly + N normal."""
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
    opt = torch.optim.Adam(params, lr=float(P20.LR), betas=tuple(P20.BETAS), eps=float(P20.EPS),
                           weight_decay=float(P20.WEIGHT_DECAY))
    sigmas = tuple(float(v) for v in P20.MMD_SIGMAS)
    p_frozen_t = torch.from_numpy(np.ascontiguousarray(p_frozen, dtype=np.float32)).to(device)
    H_pool = np.asarray(H_pool, dtype=np.int64).reshape(-1)
    N_pool = np.asarray(N_pool, dtype=np.int64).reshape(-1)
    anom_mode = spec["anomaly"]
    normal_mode = spec["normal"]
    anom_on = anom_mode in ("A", "S") and H_pool.size > 0
    normal_on = normal_mode in ("C", "R") and N_pool.size > 0
    empty_pools = []
    if anom_mode in ("A", "S") and H_pool.size == 0:
        empty_pools.append("H")
    if normal_mode in ("C", "R") and N_pool.size == 0:
        empty_pools.append("N")
    anom_key = ("PA" if anom_mode == "A" else "PS") if anom_on else None
    normal_key = ("NC" if normal_mode == "C" else "NR") if normal_on else None
    weights = {"M": 1.0}
    if anom_on:
        weights[anom_key] = float(spec["anomaly_weight"])
    if normal_on:
        weights[normal_key] = float(spec["normal_weight"])
    active_names = ["M"] + ([anom_key] if anom_on else []) + ([normal_key] if normal_on else [])
    P_H_flow = flows.get("P_H")
    P_N_flow = flows.get("P_N")
    if anom_on:
        P_H_flow = np.asarray(P_H_flow, dtype=np.int64)
        if P_H_flow.shape != (steps, batch):
            raise ValueError("P_H flow shape mismatch for " + group_name)
    if normal_on:
        P_N_flow = np.asarray(P_N_flow, dtype=np.int64)
        if P_N_flow.shape != (steps, batch):
            raise ValueError("P_N flow shape mismatch for " + group_name)
    rows = []
    t0 = time.time()
    for step in range(steps):
        losses = {}
        tensors = {}
        # M: fixed NH reference windows + raw full-pool target, shared encoder both sides.
        ti = np.asarray(flows["f_uu"][step], dtype=np.int64)
        x_tgt = _batch_fetch(x_t, ti, device)
        z_tgt = model.encode(x_tgt)
        ri = np.asarray(flows["ref"][step], dtype=np.int64)
        ref_np = np.ascontiguousarray(y_mm[ri])
        ref_win = torch.from_numpy(ref_np).to(device=device, dtype=torch.float32)
        z_ref = model.encode(ref_win)
        loss_m = P20.mmd2_torch(z_ref, z_tgt, sigmas)
        if not torch.isfinite(loss_m):
            raise FloatingPointError("non-finite M loss")
        losses["M"] = loss_m
        tensors["z_ref"] = z_ref
        tensors["z_tgt"] = z_tgt
        ref_mode = "J_shared_target_encoder_NH_recovered_reference_windows"
        if anom_on:
            pi_np = np.asarray(P_H_flow[step], dtype=np.int64)
            pi_t = torch.as_tensor(pi_np, dtype=torch.long)
            x_p = _batch_fetch(x_t, pi_np, device)
            z_a = model.encode(x_p)
            logits_a = model.classifier(z_a)
            p_frz_a = p_frozen_t.index_select(0, pi_t.to(device)).detach()
            loss_a = anomaly_loss(logits_a, p_frz_a, anom_mode)
            if not torch.isfinite(loss_a):
                raise FloatingPointError("non-finite anomaly loss")
            losses[anom_key] = loss_a
            tensors["z_a"] = z_a
            tensors["logits_a"] = logits_a
        if normal_on:
            ni_np = np.asarray(P_N_flow[step], dtype=np.int64)
            ni_t = torch.as_tensor(ni_np, dtype=torch.long)
            x_n = _batch_fetch(x_t, ni_np, device)
            z_n = model.encode(x_n)
            logits_n = model.classifier(z_n)
            p_frz_n = p_frozen_t.index_select(0, ni_t.to(device)).detach()
            loss_n = normal_loss(logits_n, p_frz_n, normal_mode)
            if not torch.isfinite(loss_n):
                raise FloatingPointError("non-finite normal loss")
            losses[normal_key] = loss_n
            tensors["z_n"] = z_n
            tensors["logits_n"] = logits_n
            if normal_mode == "R":
                p_n = torch.softmax(logits_n.float(), dim=1)[:, 1]
                diff = p_n - p_frz_n.detach() - 0.05
                r_active_ratio = float((diff.detach() > 0).float().mean().item())
                r_margin_mean = float(diff.detach().mean().item())
                r_active_count = int((diff.detach() > 0).sum().item())
                r_batch_size = int(diff.shape[0])
            else:
                r_active_ratio = r_margin_mean = None
                r_active_count = r_batch_size = None
        else:
            r_active_ratio = r_margin_mean = None
            r_active_count = r_batch_size = None
        total = None
        for k, v in losses.items():
            w = float(weights.get(k, 1.0))
            total = w * v if total is None else total + w * v
        if not torch.isfinite(total):
            raise FloatingPointError("non-finite total loss")
        detailed = {}
        if step == 0:
            g_ref, g_tgt = torch.autograd.grad(loss_m, (tensors["z_ref"], tensors["z_tgt"]),
                                               retain_graph=True, allow_unused=True)
            nr = 0.0 if g_ref is None else float(torch.linalg.vector_norm(g_ref.detach()).item())
            nt = 0.0 if g_tgt is None else float(torch.linalg.vector_norm(g_tgt.detach()).item())
            detailed.update({"reference_grad_norm_step1": nr, "target_grad_norm_step1": nt,
                             "shared_two_branch_grad_ok_step1": bool(nr > 0.0 and nt > 0.0 and
                                                                     np.isfinite(nr) and np.isfinite(nt)),
                             "fixed_reference_detached_step1": False})
        grads = {}
        for name, loss in losses.items():
            grads[name] = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        for j, p in enumerate(params):
            parts = []
            for name, loss in losses.items():
                gj = grads[name][j]
                if gj is not None:
                    parts.append(float(weights.get(name, 1.0)) * gj)
            if parts:
                gt = parts[0]
                for q in parts[1:]:
                    gt = gt + q
                p.grad = gt
            else:
                p.grad = None
        norms = {name: E20._grad_norm(grads[name]) for name in grads}
        pairs = {}
        names = list(losses.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                dot = E20._grad_dot(grads[a], grads[b])
                c = E20._cos(dot, norms[a], norms[b])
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
        ref_req = bool(tensors["z_ref"].requires_grad and tensors["z_ref"].grad_fn is not None)
        tgt_req = bool(tensors["z_tgt"].requires_grad and tensors["z_tgt"].grad_fn is not None)
        shared_ok = bool(ref_req and tgt_req)
        p_req = bool(tensors["z_a"].requires_grad and tensors["z_a"].grad_fn is not None) if anom_on else False
        n_req = bool(tensors["z_n"].requires_grad and tensors["z_n"].grad_fn is not None) if normal_on else False
        row = {
            "dataset": task["dataset"], "source": task["source"], "target": task["target"],
            "seed": int(seed), "unit": unit_id, "group": group_name, "step": int(step + 1),
            "loss_total": float(total.detach().item()),
            "loss_M": float(losses["M"].detach().item()),
            "loss_anomaly": float(losses[anom_key].detach().item()) if anom_on else None,
            "loss_normal": float(losses[normal_key].detach().item()) if normal_on else None,
            "losses": {k: float(v.detach().item()) for k, v in losses.items()},
            "loss_weights": {k: float(weights.get(k, 1.0)) for k in losses},
            "grad_norm_total": total_norm,
            "grad_norm_M": norms.get("M"),
            "grad_norm_anomaly": norms.get(anom_key) if anom_on else None,
            "grad_norm_normal": norms.get(normal_key) if normal_on else None,
            "branch_names": names, **pairs,
            "reference_requires_grad": ref_req, "target_requires_grad": tgt_req,
            "shared_two_branch_grad_ok": shared_ok,
            "fixed_reference_detached": False,
            "reference_mode": ref_mode,
            "protection_requires_grad": p_req,
            "normal_requires_grad": n_req,
            "anomaly_mode": anom_mode if anom_on else None,
            "normal_mode": normal_mode if normal_on else None,
            "anomaly_weight": float(spec["anomaly_weight"]) if anom_mode in ("A", "S") else None,
            "normal_weight": float(spec["normal_weight"]) if normal_mode in ("C", "R") else None,
            "anomaly_branch_active": bool(anom_on), "normal_branch_active": bool(normal_on),
            "empty_pools": list(empty_pools),
            "H_pool_size": int(H_pool.size), "N_pool_size": int(N_pool.size),
            "anomaly_batch_size": int(len(np.asarray(flows["P_H"][step]))) if anom_on else 0,
            "normal_batch_size": int(len(np.asarray(flows["P_N"][step]))) if normal_on else 0,
            "R_active_ratio": r_active_ratio, "R_active_count": r_active_count,
            "R_batch_size": r_batch_size, "R_margin_mean": r_margin_mean,
            "classifier_grad_none": bool(classifier_grad_none),
            "model_training": bool(model.training), "grad_dtype": "float32",
            "lr": float(P20.LR), "batch": batch,
            "encoder_parameter_count": int(sum(p.numel() for p in params)),
        }
        row.update(detailed)
        rows.append(row)
        if log is not None and (step == 0 or (step + 1) % 50 == 0 or step + 1 == steps):
            log("train %s step %d/%d loss=%s" % (group_name, step + 1, steps, ("%.6g" % row["loss_total"])))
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
        "schema": "ts21-group-meta-v1", "unit": unit_id, "group": group_name, "spec": spec,
        "dataset": task["dataset"], "source": task["source"], "target": task["target"], "seed": int(seed),
        "steps": steps, "batch": batch, "lr": float(P20.LR), "betas": list(P20.BETAS),
        "eps": float(P20.EPS), "weight_decay": float(P20.WEIGHT_DECAY), "mmd_sigmas": list(P20.MMD_SIGMAS),
        "loss_weights": {k: float(v) for k, v in weights.items()},
        "active_branches": list(active_names), "empty_pools": list(empty_pools),
        "H_pool_size": int(H_pool.size), "N_pool_size": int(N_pool.size),
        "gradient_paths": {
            "M": {"mode": "shared_target_encoder_both_sides", "reference_windows": "nh",
                  "reference_requires_grad": True, "target_requires_grad": True,
                  "same_target_encoder_instance": True,
                  "loss": "mmd2_torch(reference, target, sigmas=[0.25,0.5,1.0,2.0]), biased diagonal, mean kernels"},
            "anomaly": None if not anom_on else {
                "mode": anom_mode, "pool": "H", "flow_key": "P_H", "encoder_requires_grad": True,
                "classifier_frozen": True, "weight": float(spec["anomaly_weight"]),
                "loss": "cross_entropy(logits, class=1 anomaly)" if anom_mode == "A" else "mean(relu(p_frozen-p_target)^2)"},
            "normal": None if not normal_on else {
                "mode": normal_mode, "pool": "N", "flow_key": "P_N", "encoder_requires_grad": True,
                "classifier_frozen": True, "weight": 1.0,
                "loss": "cross_entropy(logits, class=0 normal)" if normal_mode == "C" else "mean(relu(p-p_frozen.detach()-0.05)^2)"},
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
        "scores_sha256": P20.array_sha256(scores), "trajectory_rows": len(rows),
        "elapsed_seconds": float(time.time() - t0),
        "step1_gradient_path_diagnostics": {k: rows[0].get(k) for k in (
            "reference_grad_norm_step1", "target_grad_norm_step1", "shared_two_branch_grad_ok_step1",
            "fixed_reference_detached_step1", "reference_requires_grad", "target_requires_grad",
            "protection_requires_grad", "normal_requires_grad", "classifier_grad_none")} if rows else {},
    }
    return scores, rows, meta


def _load_or_train_group(root, uid, group_name, cache_key, train_fn, steps, n, log):
    work = work_dir(root, uid) / "groups"
    work.mkdir(parents=True, exist_ok=True)
    sp = work / (group_name + ".npy")
    tp = work / (group_name + ".jsonl")
    mp = work / (group_name + ".meta.json")
    if sp.is_file() and tp.is_file() and mp.is_file():
        try:
            m = P20.read_json(mp)
            if m.get("cache_key") == cache_key:
                arr = np.load(sp, allow_pickle=False)
                rows = [json.loads(x) for x in tp.read_text(encoding="utf-8").splitlines() if x.strip()]
                if (arr.shape == (n,) and arr.dtype == np.float32 and np.isfinite(arr).all()
                        and arr.min() >= 0 and arr.max() <= 1 and len(rows) == steps
                        and P20.file_sha256(sp) == m.get("scores_file_sha256")
                        and P20.file_sha256(tp) == m.get("trajectory_sha256")):
                    log("group cache hit", group_name)
                    return np.ascontiguousarray(arr, dtype=np.float32), rows, m, True
        except Exception as exc:
            log("group cache invalid", group_name, repr(exc))
    log("group train start", group_name)
    scores, rows, meta = train_fn()
    meta = dict(meta)
    meta["cache_key"] = cache_key
    meta["scores_array_sha256"] = P20.array_sha256(scores)
    P20.atomic_npy(sp, scores)
    P20.write_jsonl(tp, rows)
    meta["trajectory_sha256"] = P20.file_sha256(tp)
    meta["scores_file_sha256"] = P20.file_sha256(sp)
    meta["scores_sha256"] = meta["scores_file_sha256"]
    P20.write_json(mp, meta)
    log("group done", group_name, "%.1fs" % float(meta.get("elapsed_seconds", 0.0)))
    return np.ascontiguousarray(scores, dtype=np.float32), rows, meta, False


def _history_nh_summary(meta):
    nh = meta.get("nh", {}) if isinstance(meta, dict) else {}
    diag = nh.get("diag", {}) if isinstance(nh, dict) else {}
    y = nh.get("y_sha256") if isinstance(nh, dict) else None
    z = nh.get("z_sha256") if isinstance(nh, dict) else None
    if not y and isinstance(diag, dict):
        y = diag.get("nh_recovered_sha256")
    if not z and isinstance(diag, dict):
        z = diag.get("nh_reference_feature_sha256")
    return y, z


def _load_history(root, unit, n, steps, batch):
    hd = history_dir(root, unit)
    files = {name: hd / name for name in HISTORY_FILES}
    hashes = {name: P20.file_sha256(p) for name, p in files.items()}
    with np.load(files["index.npz"], allow_pickle=False) as z:
        index = {k: np.asarray(z[k]) for k in z.files}
    with np.load(files["flows.npz"], allow_pickle=False) as z:
        flows = {k: np.ascontiguousarray(z[k]) for k in z.files}
    meta = P20.read_json(files["meta.json"])
    if "p" not in index or "H" not in index:
        raise ValueError("history index missing p/H: " + str(hd))
    p = np.ascontiguousarray(index["p"], dtype=np.float32)
    H = np.ascontiguousarray(index["H"], dtype=np.int64)
    if p.shape != (n,) or not np.issubdtype(index["p"].dtype, np.floating) or not np.isfinite(p).all() \
            or float(p.min()) < 0.0 or float(p.max()) > 1.0:
        raise ValueError("history p invalid: " + str(hd))
    if H.ndim != 1 or H.size == 0:
        raise ValueError("history H empty/bad: " + str(hd))
    if np.any(np.diff(H) <= 0) or int(H.min()) < 0 or int(H.max()) >= n:
        raise ValueError("history H not strictly increasing in range: " + str(hd))
    for k in ("ref", "f_uu", "P_H"):
        if k not in flows:
            raise ValueError("history flows missing " + k + ": " + str(hd))
    for k in ("ref", "f_uu", "P_H"):
        a = flows[k]
        if a.shape != (steps, batch) or not np.issubdtype(a.dtype, np.integer):
            raise ValueError("history flow %s shape/dtype bad: %s" % (k, hd))
        a = np.ascontiguousarray(a, dtype=np.int64)
        flows[k] = a
        if int(a.min()) < 0 or int(a.max()) >= n:
            raise ValueError("history flow %s out of range: %s" % (k, hd))
    if np.array_equal(flows["ref"], flows["f_uu"]):
        raise ValueError("history ref equals f_uu: " + str(hd))
    if not np.isin(flows["P_H"], H).all():
        raise ValueError("history P_H outside H: " + str(hd))
    if "P_u" in flows:
        flows["P_u"] = np.asarray(flows["P_u"], dtype=np.float64)
        if flows["P_u"].shape != (steps, batch) or not np.isfinite(flows["P_u"]).all() \
                or flows["P_u"].min() < 0.0 or flows["P_u"].max() >= 1.0:
            raise ValueError("history P_u invalid: " + str(hd))
        if not np.array_equal(flows["P_H"], SEL.map_u(H, flows["P_u"])):
            raise ValueError("history P_H != map_u(H,P_u): " + str(hd))
    return p, H, flows, meta, hashes, hd


def process_unit(root, plan, plan_path, unit, device="cpu", progress=None):
    root = Path(root).resolve()
    plan_path = Path(plan_path).resolve()
    uid = unit["id"]
    seed = int(unit["seed"])
    d = result_dir(root, uid)
    log = progress if progress is not None else (lambda *a: _log(uid, *a))
    if (d / "done.json").is_file():
        res = verify_unit_result(root, plan, plan_path, unit, require_done=True, deep=True)
        if not res["ok"]:
            raise AssertionError("existing done failed verification: %s: %r" % (uid, res["errors"]))
        wd = work_dir(root, uid)
        if wd.exists():
            shutil.rmtree(wd, ignore_errors=True)
        log("skip verified done unit")
        return {"unit": uid, "skipped": True, "resumed_groups": 0, "trained_groups": 0}
    wd = work_dir(root, uid)
    wd.mkdir(parents=True, exist_ok=True)
    raw_path = root / "inputs" / unit["dataset"] / (unit["target"] + ".npy")
    if not raw_path.is_file():
        raise FileNotFoundError("missing target input: " + str(raw_path))
    raw_head = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    if raw_head.ndim != 2:
        raise ValueError("target input must be 2-D: " + str(raw_path))
    channels = int(raw_head.shape[1])
    n_points = int(raw_head.shape[0])
    raw_head._mmap.close()
    raw_head = None
    if channels not in (38, 20, 55):
        raise ValueError("unsupported channels %r" % channels)
    task20 = make_task20(unit, channels, plan)
    norm20 = make_norm20(plan, plan_path)
    history_mode = has_history(root, unit)
    identity, identity_hash = E20._identity(root, norm20, task20, seed)
    hist_hashes = None
    if history_mode:
        hd = history_dir(root, unit)
        hist_hashes = {name: P20.file_sha256(hd / name) for name in HISTORY_FILES}
    steps = int(P20.STEPS)
    batch = int(P20.BATCH)
    unit_key = P20.canonical_sha256({
        "schema": "ts21-unit-key-v1", "engine_identity_hash": identity_hash,
        "history": hist_hashes, "mode": "history_reuse" if history_mode else "new_domain",
        "steps": steps, "batch": batch, "runner": P20.file_sha256(__file__),
        "groups": list(unit["groups"])})
    state_path = wd / "state.json"
    if state_path.is_file():
        try:
            old_state = P20.read_json(state_path)
            if old_state.get("unit_key") != unit_key:
                log("unit identity/history changed; clearing old work cache")
                shutil.rmtree(wd, ignore_errors=True)
                wd.mkdir(parents=True, exist_ok=True)
        except Exception:
            shutil.rmtree(wd, ignore_errors=True)
            wd.mkdir(parents=True, exist_ok=True)
    P20.write_json(state_path, {"schema": "ts21-unit-state-v1", "unit_key": unit_key,
                                "engine_identity_hash": identity_hash, "history": hist_hashes,
                                "identity": identity})
    log("unit start device=%s groups=%s mode=%s" % (device, unit["groups"],
        "history_reuse" if history_mode else "new_domain"))
    t0 = time.time()
    prep_meta = None
    if history_mode:
        p_frozen, H_pool, flows, hist_meta, hist_hashes, hd = _load_history(root, unit, n_points - P20.WINDOW, steps, batch)
        raw = raw_path
        source_mode = "history_reuse"
    else:
        prep_meta, index, flows, p_frozen, stability, raw = E20._prepare(
            root, norm20, task20, seed, identity, identity_hash, device, uid)
        p_frozen = np.ascontiguousarray(p_frozen, dtype=np.float32)
        H_pool = np.ascontiguousarray(index["H"], dtype=np.int64)
        raw = raw_path
        hist_meta = None
        hist_hashes = None
        source_mode = (prep_meta.get("stream_meta", {}) or {}).get("source", "generated_new_domain")
    raw_arr, _ = E20._load_raw(root, task20)
    ch = int(task20["channels"])
    n = int(raw_arr.shape[0]) - P20.WINDOW
    if n != int(p_frozen.shape[0]):
        raise AssertionError("n mismatch between raw and p")
    x_np = P20.target_windows_from_raw(np.asarray(raw_arr, dtype=np.float64))
    x_t = torch.from_numpy(x_np)
    source_sd = P20.load_pure_state_dict(E20.weight_path(root, task20, seed))
    nh_meta, y_path, z_path = E20._load_or_compute_nh(
        root, norm20, task20, seed, identity, identity_hash, x_np, source_sd, device, uid, log)
    y_mm = np.load(y_path, mmap_mode="r", allow_pickle=False)
    z_nh_np = np.ascontiguousarray(np.load(z_path, allow_pickle=False), dtype=np.float32)
    rebuilt_y = nh_meta.get("diag", {}).get("nh_recovered_sha256", nh_meta.get("y_sha256"))
    rebuilt_z = nh_meta.get("diag", {}).get("nh_reference_feature_sha256", nh_meta.get("z_sha256"))
    if history_mode:
        hy, hz = _history_nh_summary(hist_meta)
        y_match = bool(isinstance(hy, str) and hy == rebuilt_y)
        z_match = bool(isinstance(hz, str) and hz == rebuilt_z)
        nh_match = bool(y_match and z_match)
        nh_check = {
            "applicable": True, "match": nh_match, "y_match": y_match, "z_match": z_match,
            "history_y_sha256": hy, "history_z_sha256": hz,
            "rebuilt_y_sha256": rebuilt_y, "rebuilt_z_sha256": rebuilt_z,
            "history_meta_sha256": hist_hashes["meta.json"],
            "action": "reuse_history_reference" if nh_match else "recompute_00r_A0r_S0r_matched_controls",
            "note": ("rebuilt NH equals history summary" if nh_match else
                     "rebuilt NH differs from history summary; 00r/A0r/S0r recomputed with the same rebuilt NH reference as matched controls"),
        }
    else:
        nh_match = None
        nh_check = {"applicable": False, "match": None, "y_match": None, "z_match": None,
                    "history_y_sha256": None, "history_z_sha256": None,
                    "rebuilt_y_sha256": rebuilt_y, "rebuilt_z_sha256": rebuilt_z,
                    "action": "no_history", "note": "new-domain unit; no historical NH summary"}
    N_pool = compute_n_pool(p_frozen, H_pool)
    if H_pool.size and N_pool.size and np.intersect1d(H_pool, N_pool).size:
        raise AssertionError("H and N pools overlap")
    N_u = SEL.branch_u(unit["target"], seed, steps, batch, "N")
    flows_out = {k: np.ascontiguousarray(v) for k, v in flows.items()}
    flows_out["N_u"] = np.ascontiguousarray(N_u, dtype=np.float64)
    if N_pool.size:
        flows_out["P_N"] = np.ascontiguousarray(SEL.map_u(N_pool, N_u), dtype=np.int64)
    else:
        flows_out["P_N"] = np.empty((0,), dtype=np.int64)
    if "P_H" in flows_out and H_pool.size:
        flows_out["P_H"] = np.ascontiguousarray(flows_out["P_H"], dtype=np.int64)
    r_groups = list(R_GROUPS) if (history_mode and not nh_match) else []
    out_groups = list(unit["groups"])
    train_groups = out_groups + r_groups
    log("nh check: match=%s history=(%s,%s) rebuilt=(%s,%s)" % (
        nh_match, str(nh_check.get("history_y_sha256"))[:12], str(nh_check.get("history_z_sha256"))[:12],
        str(rebuilt_y)[:12], str(rebuilt_z)[:12]))
    scores = {}
    all_rows = []
    group_metas = {}
    resumed = 0
    trained = 0
    nh_key = nh_meta.get("nh_key")
    for g in train_groups:
        if g == "Frozen":
            scores[g] = np.ascontiguousarray(p_frozen, dtype=np.float32)
            continue
        if g in BASE21 or g in R_GROUPS:
            alias_name = g[:-1] if g in R_GROUPS else g
            ts20_name = ALIASES[alias_name]
            spec = PLAN20.parse_group(ts20_name)
            cache_spec = spec

            def make_trainer(gg=g, sp=spec):
                def _train():
                    return E20._train_group(norm20, task20, seed, uid, gg, sp, x_t, flows_out,
                                            p_frozen, y_mm, z_nh_np, source_sd, device, log)
                return _train
        elif g in NEW_GROUPS:
            spec = parse_new_group(g)
            cache_spec = spec

            def make_trainer(gg=g, sp=spec):
                def _train():
                    return train_group_ts21(norm20, task20, seed, uid, gg, sp, x_t, flows_out,
                                            p_frozen, y_mm, source_sd, device, log,
                                            H_pool=H_pool, N_pool=N_pool)
                return _train
        else:
            raise ValueError("unsupported group: " + g)
        cache_key = P20.canonical_sha256({
            "schema": "ts21-group-cache-v1", "unit_key": unit_key,
            "engine_identity_hash": identity_hash, "nh_key": nh_key,
            "nh_y_sha256": rebuilt_y, "nh_z_sha256": rebuilt_z, "history": hist_hashes,
            "p_sha256": P20.array_sha256(p_frozen), "H_sha256": P20.array_sha256(H_pool),
            "N_sha256": P20.array_sha256(N_pool), "ref_sha256": P20.array_sha256(flows_out["ref"]),
            "f_uu_sha256": P20.array_sha256(flows_out["f_uu"]),
            "P_H_sha256": P20.array_sha256(flows_out["P_H"]) if "P_H" in flows_out else None,
            "N_u_sha256": P20.array_sha256(flows_out["N_u"]),
            "P_N_sha256": P20.array_sha256(flows_out["P_N"]),
            "group": g, "group_spec": cache_spec, "steps": steps, "batch": batch,
            "runner_sha256": P20.file_sha256(__file__)})
        arr, rows, gm, was_cached = _load_or_train_group(root, uid, g, cache_key, make_trainer(), steps, n, log)
        if g in R_GROUPS:
            gm = dict(gm)
            gm["matched_control"] = True
            gm["matched_control_for"] = {"00r": "00", "A0r": "A0", "S0r": "S0"}[g]
            gm["matched_control_note"] = "recomputed 00/A0/S0 with rebuilt NH reference after NH summary mismatch"
            gm["nh_check_match"] = False
        elif history_mode:
            gm = dict(gm)
            gm["nh_check_match"] = nh_match
        scores[g] = np.ascontiguousarray(arr, dtype=np.float32)
        all_rows.extend(rows)
        group_metas[g] = gm
        if was_cached:
            resumed += 1
        else:
            trained += 1
    if getattr(y_mm, "_mmap", None) is not None:
        y_mm._mmap.close()
    y_mm = None
    z_nh_np = None
    d.mkdir(parents=True, exist_ok=True)
    for p in sorted(d.iterdir()):
        if p.is_file():
            p.unlink()
    out_scores = {g: np.ascontiguousarray(scores[g], dtype=np.float32) for g in train_groups}
    P20.atomic_npz(d / "scores.npz", **out_scores)
    index_out = {"p": np.ascontiguousarray(p_frozen, dtype=np.float32),
                 "H": np.ascontiguousarray(H_pool, dtype=np.int64),
                 "N": np.ascontiguousarray(N_pool, dtype=np.int64)}
    P20.atomic_npz(d / "index.npz", **index_out)
    P20.atomic_npz(d / "flows.npz", **flows_out)
    P20.write_jsonl(d / "trajectory.jsonl", all_rows)
    temp_manifest = []
    for p in sorted(wd.rglob("*")):
        if p.is_file() and p.name not in ("state.json",):
            temp_manifest.append({"path": p.relative_to(root).as_posix(), "bytes": int(p.stat().st_size),
                                  "sha256": P20.file_sha256(p), "removed": True})
    large_cache = [
        {"path": y_path.relative_to(root).as_posix(), "kind": "NH_recovered_windows",
         "bytes": int(y_path.stat().st_size), "array_sha256": rebuilt_y,
         "file_sha256": nh_meta.get("y_file_sha256"), "removed": True},
        {"path": z_path.relative_to(root).as_posix(), "kind": "NH_frozen_source_features",
         "bytes": int(z_path.stat().st_size), "array_sha256": rebuilt_z,
         "file_sha256": nh_meta.get("z_file_sha256"), "removed": True},
    ]
    shutil.rmtree(wd)
    result_hashes = {name: P20.file_sha256(d / name) for name in
                     ("scores.npz", "index.npz", "flows.npz", "trajectory.jsonl")}
    H_boundary = {"size": int(H_pool.size), "min": int(H_pool.min()) if H_pool.size else None,
                  "max": int(H_pool.max()) if H_pool.size else None,
                  "sha256": P20.array_sha256(H_pool), "rule": "history H (TS20) reused" if history_mode else "TS20 selector H"}
    N_boundary = {"size": int(N_pool.size), "min": int(N_pool.min()) if N_pool.size else None,
                  "max": int(N_pool.max()) if N_pool.size else None,
                  "sha256": P20.array_sha256(N_pool),
                  "rule": "lowest floor(0.20*N) frozen p, ties start asc, excluding H; stored start-ascending"}
    flow_shapes = {k: [int(x) for x in np.asarray(v).shape] for k, v in flows_out.items()}
    flow_dtypes = {k: str(np.asarray(v).dtype) for k, v in flows_out.items()}
    flow_sha = {k: P20.array_sha256(v) for k, v in flows_out.items()}
    meta = {
        "schema": "ts21-unit-meta-v1", "unit": uid, "dataset": unit["dataset"],
        "source": unit["source"], "target": unit["target"], "seed": seed,
        "n": n, "channels": ch, "window": P20.WINDOW, "steps": steps, "batch": batch,
        "groups": list(train_groups), "trained_groups": [g for g in train_groups if g != "Frozen"],
        "frozen_group": "Frozen" if "Frozen" in train_groups else None,
        "matched_control_groups": list(r_groups), "matched_controls_marked": bool(r_groups),
        "mode": "history_reuse" if history_mode else "new_domain", "source_mode": source_mode,
        "aliases": dict(ALIASES), "new_groups": list(NEW_GROUPS),
        "plan_file_sha256": P20.file_sha256(plan_path), "plan_sha256": norm20["plan_sha256"],
        "unit_key": unit_key, "identity_hash": identity_hash, "engine_identity_hash": identity_hash,
        "target_input": {"path": E20.raw_path(root, task20).relative_to(root).as_posix(),
                         "sha256": identity["target_input_sha256"], "dtype": str(raw_arr.dtype),
                         "shape": [int(x) for x in raw_arr.shape]},
        "source_weights": {"path": E20.weight_path(root, task20, seed).relative_to(root).as_posix(),
                           "sha256": identity["weights_sha256"]},
        "model_config": P20.model_config_from_plan(norm20, ch),
        "protocol": {"window": P20.WINDOW, "stride": 1, "steps": steps, "batch": batch,
                     "lr": float(P20.LR), "betas": list(P20.BETAS), "eps": float(P20.EPS),
                     "weight_decay": float(P20.WEIGHT_DECAY), "loss_weights": {"M": 1.0, "anomaly": 1.0, "normal": 1.0, "h_anomaly": 0.5},
                     "mmd_sigmas": list(P20.MMD_SIGMAS), "optimizer": "Adam",
                     "trainable": "target encoder only", "classifier": "frozen eval",
                     "reset": "fresh strict source state_dict and optimizer per group",
                     "nh": dict(P20.NH_CONFIG), "selector": dict(P20.SELECTOR), "stability": dict(P20.STABILITY),
                     "n_pool": N_boundary["rule"],
                     "n_stream": "ts19-n-u-v1|%s|%d -> np_rng PCG64 random(%d,%d) float64 -> pool[floor(u*|pool|)]" % (unit["target"], seed, steps, batch),
                     "h_flow": "history P_H reused (TS20 ts19-p-u-v1|target|seed mapped H)" if history_mode else "TS20 prep P_H",
                     "r_loss": "mean(relu(p - p0.detach() - 0.05)^2) on independent N batch",
                     "c_loss": "cross_entropy(logits, class=0) on independent N batch",
                     "h_group": "no normal branch; anomaly A/S weight 0.5"},
        "history": None if not history_mode else {
            "dir": hd.relative_to(root).as_posix() if hd.is_relative_to(root) else hd.name,
            "files": hist_hashes,
            "reused": {"p": "index.npz p (Frozen scores)", "H": "index.npz H",
                       "ref": "flows.npz ref (main reference batch)", "f_uu": "flows.npz f_uu (main target batch)",
                       "P_H": "flows.npz P_H (H sampling flow)"},
            "p_sha256": P20.array_sha256(p_frozen), "H_sha256": P20.array_sha256(H_pool),
            "P_H_sha256": P20.array_sha256(flows_out["P_H"])},
        "history_checks": None if not history_mode else {
            "flows_ref_f_uu_are_TS3_alignment": bool(np.array_equal(flows_out["ref"], SEL.ts3_alignment_streams(unit["target"], seed, n)[1]) and np.array_equal(flows_out["f_uu"], SEL.ts3_alignment_streams(unit["target"], seed, n)[0])),
            "P_H_inside_H": bool(np.isin(flows_out["P_H"], H_pool).all()),
            "H_N_disjoint": bool(not (H_pool.size and N_pool.size and np.intersect1d(H_pool, N_pool).size)),
        },
        "prep": prep_meta,
        "old_stream_check": prep_meta.get("old_stream_check") if prep_meta else None,
        "stream_meta": prep_meta.get("stream_meta") if prep_meta else None,
        "frozen_replay": prep_meta.get("frozen_replay") if prep_meta else None,
        "nh": {"cache_meta": nh_meta, "y_sha256": rebuilt_y, "z_sha256": rebuilt_z,
               "diag": nh_meta.get("diag"), "check": nh_check},
        "nh_check": nh_check,
        "matched_control_mark": (None if not r_groups else {
            "groups": list(r_groups), "reason": "rebuilt NH summary differs from history",
            "reference": "rebuilt NH (same reference as new groups)", "for": {"00r": "00", "A0r": "A0", "S0r": "S0"}}),
        "index_meta": {"keys": ["p", "H", "N"],
                       "shapes": {k: [int(x) for x in index_out[k].shape] for k in index_out},
                       "dtypes": {k: str(index_out[k].dtype) for k in index_out},
                       "sha256": {k: P20.array_sha256(index_out[k]) for k in index_out}},
        "pool_meta": {"H": H_boundary, "N": N_boundary, "disjoint": True},
        "flows_meta": {"keys": sorted(flows_out), "shapes": flow_shapes, "dtypes": flow_dtypes,
                       "sha256": flow_sha,
                       "N_u_independent_stream": True,
                       "N_u_material": "ts19-n-u-v1|%s|%d" % (unit["target"], seed)},
        "group_metas": group_metas,
        "gradient_paths": {g: group_metas[g].get("gradient_paths") for g in group_metas},
        "fixed_weights": {g: {"source_weight_sha256": identity["weights_sha256"],
                              "classifier_digest_initial": group_metas[g].get("classifier_digest_initial"),
                              "classifier_digest_final": group_metas[g].get("classifier_digest_final"),
                              "classifier_unchanged": group_metas[g].get("classifier_unchanged")} for g in group_metas},
        "cache_hashes": {"nh_y_array": rebuilt_y, "nh_z_array": rebuilt_z,
                         "nh_y_file": nh_meta.get("y_file_sha256"), "nh_z_file": nh_meta.get("z_file_sha256"),
                         "prep_files": prep_meta.get("files_sha256") if prep_meta else None,
                         "group_cache_files": {g: {"scores": group_metas[g].get("scores_file_sha256"),
                                                   "trajectory": group_metas[g].get("trajectory_sha256")} for g in group_metas}},
        "cleanup": {"work_dir": wd.relative_to(root).as_posix(), "work_dir_removed": True,
                    "large_caches": large_cache, "temporary_caches": temp_manifest,
                    "note": "all work caches hashed before deletion; only result payload retained"},
        "result_files_initial": result_hashes,
        "resumed_groups": resumed, "trained_groups_count": trained,
        "elapsed_seconds": float(time.time() - t0), "device": str(device),
        "code_fingerprint": {"ts20_engine": identity["code_fingerprint"],
                             "ts21_runner_file_sha256": P20.file_sha256(__file__)},
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "torch": torch.__version__, "cuda_available": bool(torch.cuda.is_available())},
    }
    P20.write_json(d / "meta.json", meta)
    v = verify_unit_result(root, plan, plan_path, unit, require_done=False, deep=True)
    if not v["ok"]:
        raise AssertionError("unit payload verification failed: %r" % (v["errors"],))
    files = {p.name: P20.file_sha256(p) for p in sorted(d.iterdir()) if p.is_file() and p.name != "done.json"}
    done = {"schema": "ts21-unit-done-v1", "unit": uid, "dataset": unit["dataset"],
            "source": unit["source"], "target": unit["target"], "seed": seed,
            "groups": list(train_groups), "files": files,
            "elapsed_seconds": float(time.time() - t0)}
    P20.write_json(d / "done.json", done)
    v2 = verify_unit_result(root, plan, plan_path, unit, require_done=True, deep=True)
    if not v2["ok"]:
        raise AssertionError("unit done verification failed: %r" % (v2["errors"],))
    log("unit done in %.1fs trained=%d resumed=%d files=%d" % (time.time() - t0, trained, resumed, len(files)))
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"unit": uid, "skipped": False, "elapsed_seconds": float(time.time() - t0),
            "resumed_groups": resumed, "trained_groups": trained}


def verify_unit_result(root, plan, plan_path, unit, *, require_done=True, deep=True):
    root = Path(root)
    uid = unit["id"]
    d = result_dir(root, uid)
    errors = []
    if not d.is_dir():
        return {"ok": False, "unit": uid, "errors": ["result dir missing"]}
    meta = None
    try:
        meta = P20.read_json(d / "meta.json") if (d / "meta.json").is_file() else None
    except Exception as exc:
        errors.append("meta read error: %r" % (exc,))
    if require_done:
        dp = d / "done.json"
        if not dp.is_file():
            return {"ok": False, "unit": uid, "errors": ["done.json missing"]}
        try:
            done = P20.read_json(dp)
            if done.get("schema") != "ts21-unit-done-v1" or done.get("unit") != uid:
                errors.append("done schema/unit mismatch")
            if done.get("dataset") != unit["dataset"] or done.get("source") != unit["source"] \
                    or done.get("target") != unit["target"] or int(done.get("seed", -1)) != int(unit["seed"]):
                errors.append("done task/seed mismatch")
            if meta is not None and list(done.get("groups", [])) != list(meta.get("groups", [])):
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
    for name in ("scores.npz", "index.npz", "flows.npz", "trajectory.jsonl", "meta.json"):
        if not (d / name).is_file():
            errors.append("missing " + name)
    if errors:
        return {"ok": False, "unit": uid, "errors": errors}
    try:
        raw = np.load(root / "inputs" / unit["dataset"] / (unit["target"] + ".npy"), mmap_mode="r", allow_pickle=False)
        ch = int(raw.shape[1])
        n = int(raw.shape[0]) - P20.WINDOW
    except Exception:
        ch = None
        n = None
    if meta is None:
        return {"ok": False, "unit": uid, "errors": errors + ["missing meta"]}
    if ch is not None:
        if meta.get("schema") != "ts21-unit-meta-v1" or meta.get("unit") != uid:
            errors.append("meta schema/unit mismatch")
        if meta.get("dataset") != unit["dataset"] or meta.get("source") != unit["source"] \
                or meta.get("target") != unit["target"] or int(meta.get("seed", -1)) != int(unit["seed"]):
            errors.append("meta task/seed mismatch")
        if int(meta.get("n", -1)) != n or int(meta.get("channels", -1)) != ch:
            errors.append("meta n/channels mismatch")
    steps = int(meta.get("steps", P20.STEPS))
    batch = int(meta.get("batch", P20.BATCH))
    r_groups = list(meta.get("matched_control_groups", []))
    nh_check = meta.get("nh_check", {})
    expected_groups = list(unit["groups"])
    if meta.get("mode") == "history_reuse" and nh_check.get("match") is False:
        expected_groups = expected_groups + list(R_GROUPS)
    if list(meta.get("groups", [])) != expected_groups:
        errors.append("meta groups mismatch expected %r" % (expected_groups,))
    expected_r = list(R_GROUPS) if (meta.get("mode") == "history_reuse" and nh_check.get("match") is False) else []
    if r_groups != expected_r:
        errors.append("matched_control_groups mismatch")
    if list(meta.get("trained_groups", [])) != [g for g in expected_groups if g != "Frozen"]:
        errors.append("trained_groups mismatch")
    try:
        with np.load(d / "scores.npz", allow_pickle=False) as z:
            score_names = list(z.files)
            scores = {k: np.asarray(z[k]) for k in score_names}
        if set(score_names) != set(expected_groups) or len(score_names) != len(expected_groups):
            errors.append("scores keys mismatch")
        for k, a in scores.items():
            if a.shape != (n,) or a.dtype != np.float32 or not np.isfinite(a).all() \
                    or float(a.min()) < 0.0 or float(a.max()) > 1.0:
                errors.append("bad score " + k)
        with np.load(d / "index.npz", allow_pickle=False) as z:
            index = {k: np.asarray(z[k]) for k in z.files}
        with np.load(d / "flows.npz", allow_pickle=False) as z:
            flows = {k: np.asarray(z[k]) for k in z.files}
        if not {"p", "H", "N"} <= set(index):
            errors.append("index missing p/H/N")
        else:
            p = index["p"]
            H = index["H"]
            N = index["N"]
            if p.shape != (n,) or p.dtype != np.float32 or not np.isfinite(p).all() \
                    or float(p.min()) < 0.0 or float(p.max()) > 1.0:
                errors.append("bad index p")
            for nm, arr in (("H", H), ("N", N)):
                if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer) \
                        or (arr.size and (int(arr.min()) < 0 or int(arr.max()) >= n or np.any(np.diff(arr) <= 0))):
                    errors.append("bad index " + nm)
            if H.size and N.size and np.intersect1d(H, N).size:
                errors.append("H/N overlap")
            if deep and "p" in index and np.isfinite(p).all() and H.size:
                exp_n = compute_n_pool(p, H)
                if not np.array_equal(np.asarray(N, dtype=np.int64), exp_n):
                    errors.append("N pool rule mismatch")
        for k in ("ref", "f_uu", "P_H", "P_N", "N_u"):
            if k not in flows:
                errors.append("missing flow " + k)
        if not errors:
            for k in ("ref", "f_uu", "P_H", "P_N"):
                a = flows[k]
                if k == "P_N" and not N.size:
                    if a.size != 0:
                        errors.append("bad empty P_N")
                    continue
                if a.shape != (steps, batch) or not np.issubdtype(a.dtype, np.integer):
                    errors.append("bad flow shape/dtype " + k)
                    continue
                if int(a.min()) < 0 or int(a.max()) >= n:
                    errors.append("flow out of range " + k)
            nu = flows["N_u"]
            if nu.shape != (steps, batch) or nu.dtype != np.float64 or not np.isfinite(nu).all() \
                    or float(nu.min()) < 0.0 or float(nu.max()) >= 1.0:
                errors.append("bad N_u")
            if "P_H" in flows and H.size and not np.isin(flows["P_H"], H).all():
                errors.append("P_H outside H")
            if N.size and "P_N" in flows and "N_u" in flows:
                if not np.isin(flows["P_N"], N).all():
                    errors.append("P_N outside N")
                elif not np.array_equal(flows["P_N"], SEL.map_u(N, flows["N_u"])):
                    errors.append("P_N != map_u(N,N_u)")
            if deep:
                try:
                    old_s, old_b = SEL.STEPS, SEL.BATCH
                    try:
                        SEL.STEPS, SEL.BATCH = steps, batch
                        orig, ref = SEL.ts3_alignment_streams(unit["target"], int(unit["seed"]), n)
                    finally:
                        SEL.STEPS, SEL.BATCH = old_s, old_b
                    if flows["ref"].shape != ref.shape or not np.array_equal(flows["ref"], ref):
                        errors.append("ref != TS3 alignment_ref_idx")
                    if flows["f_uu"].shape != orig.shape or not np.array_equal(flows["f_uu"], orig):
                        errors.append("f_uu != TS3 alignment_orig_idx")
                except Exception as exc:
                    errors.append("TS3 replay error: %r" % (exc,))
                if "P_H" in flows and "P_u" in flows and H.size:
                    if not np.array_equal(flows["P_H"], SEL.map_u(H, flows["P_u"])):
                        errors.append("P_H != map_u(H,P_u)")
                if meta.get("mode") == "history_reuse":
                    hd = history_dir(root, unit)
                    if all((hd / nm).is_file() for nm in HISTORY_FILES):
                        with np.load(hd / "index.npz", allow_pickle=False) as hz:
                            if "p" in index and not np.array_equal(index["p"], hz["p"]):
                                errors.append("result p != history p")
                            if "H" in index and not np.array_equal(index["H"], hz["H"]):
                                errors.append("result H != history H")
                    else:
                        errors.append("history files missing for history mode")
        if meta.get("cleanup", {}).get("work_dir_removed") is not True:
            errors.append("meta cleanup not marked removed")
        if (Path(root) / "work" / uid).exists():
            errors.append("work cache dir still exists after done")
        lines = [json.loads(x) for x in (d / "trajectory.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        trained = [g for g in expected_groups if g != "Frozen"]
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
                    lt = row.get("loss_total")
                    if not isinstance(lt, (int, float)) or not math.isfinite(float(lt)):
                        errors.append("non-finite loss_total")
                    if row.get("classifier_grad_none") is not True or row.get("model_training") is not False:
                        errors.append("bad frozen classifier/eval audit")
                    if g in NEW_GROUPS or g in R_GROUPS or g in ("00", "A0", "S0"):
                        if row.get("reference_requires_grad") is not True or row.get("shared_two_branch_grad_ok") is not True:
                            errors.append("J two-branch grad path not connected")
                    if g == "F0":
                        if row.get("fixed_reference_detached") is not True or row.get("reference_requires_grad") is not False:
                            errors.append("F reference should be detached")
                    if g in NEW_GROUPS:
                        if not row.get("losses") or "M" not in row.get("losses", {}):
                            errors.append("new group missing M loss")
                        if g in ("Ah", "Sh") and abs(float(row.get("loss_weights", {}).get("PA" if g == "Ah" else "PS", -1)) - 0.5) > 1e-12:
                            errors.append("h group anomaly weight != 0.5")
        if meta.get("cleanup", {}).get("temporary_caches") is None:
            errors.append("meta missing temporary cache manifest")
        for tc in meta.get("cleanup", {}).get("temporary_caches", []):
            if tc.get("removed") is not True:
                errors.append("temporary cache not marked removed")
        if meta.get("mode") == "history_reuse":
            if nh_check.get("applicable") is not True:
                errors.append("history mode nh check missing")
            if nh_check.get("match") is False:
                if r_groups != list(R_GROUPS) or not all(g in scores for g in R_GROUPS):
                    errors.append("NH mismatch matched controls not marked")
            if nh_check.get("match") is True and any(g in scores for g in R_GROUPS):
                errors.append("unexpected r groups with matching NH")
    except Exception as exc:
        errors.append("verify exception: %r" % (exc,))
    return {"ok": not errors, "unit": uid, "errors": errors, "n": n if "n" in locals() else None}


def choose_device(name):
    if name in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA device but CUDA is unavailable")
    return torch.device(name)


def _preflight(root, plan, plan_path, units):
    missing = []
    errors = []
    for u in units:
        raw = root / "inputs" / u["dataset"] / (u["target"] + ".npy")
        w = root / "weights" / u["dataset"] / u["source"] / ("seed%d.pt" % int(u["seed"]))
        if not raw.is_file():
            missing.append(str(raw.relative_to(root)))
            continue
        if not w.is_file():
            missing.append(str(w.relative_to(root)))
            continue
        try:
            arr = np.load(raw, mmap_mode="r", allow_pickle=False)
            if arr.ndim != 2:
                errors.append("input not 2D: " + str(raw))
            ch = int(arr.shape[1])
            if ch not in (38, 20, 55):
                errors.append("unsupported channels %d: %s" % (ch, raw))
            if int(arr.shape[0]) <= P20.WINDOW:
                errors.append("target too short: " + str(raw))
            hd = history_dir(root, u)
            present = [hd / n for n in HISTORY_FILES if (hd / n).is_file()]
            if present and len(present) != len(HISTORY_FILES):
                errors.append("incomplete history: " + str(hd))
        except Exception as exc:
            errors.append("input check failed %s: %r" % (raw, exc))
    return {"ok": not missing and not errors, "missing": sorted(set(missing)), "errors": errors}


def _worker_main(args):
    root = Path(args.root).resolve()
    raw_plan, units, plan_path = normalize_plan(root, args.plan)
    exact = [u for u in units if u["id"] == args.unit]
    if len(exact) != 1:
        raise ValueError("unit not uniquely found: " + args.unit)
    torch.set_num_threads(max(1, int(os.environ.get("TS21_TORCH_THREADS",
                                                    os.environ.get("TS20_TORCH_THREADS", "2")))))
    dev = choose_device(args.device)
    t0 = time.time()
    res = process_unit(root, raw_plan, plan_path, exact[0], device=dev, progress=None)
    print("[worker] %s finished in %.1fs: %r" % (args.unit, time.time() - t0, res), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="TS21 blind incremental training runner")
    ap.add_argument("--lanes", type=int, default=1, help="parallel unit worker processes")
    ap.add_argument("--dataset", default=None, help="comma-separated dataset filter, e.g. SMD or Boiler,MSL")
    ap.add_argument("--unit", default=None, help="unit id substring or exact dataset/source/target/seedN")
    ap.add_argument("--plan", default=None, help="plan path (default ROOT/plan.json)")
    ap.add_argument("--root", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--device", default=os.environ.get("TS21_DEVICE", os.environ.get("TS20_DEVICE", "auto")))
    ap.add_argument("--verify-only", action="store_true", help="verify existing done units without training")
    ap.add_argument("--selftest", action="store_true", help="run local no-label synthetic/unit tests and exit")
    ap.add_argument("--retries", type=int, default=1, help="retries for failed unit worker")
    ap.add_argument("--allow-missing", action="store_true", help="skip units whose input/weight file is missing")
    ap.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.selftest:
        import importlib.util
        _spec = importlib.util.spec_from_file_location("ts21_train_selftest", HERE / "selftest.py")
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        return _mod.main()
    root = Path(args.root).resolve() if args.root else ROOT.resolve()
    if args._worker:
        return _worker_main(args)
    raw_plan, units, plan_path = normalize_plan(root, args.plan)
    units = select_units(units, dataset=args.dataset, unit_filter=args.unit)
    if not units:
        print("[runner] no units selected", flush=True)
        return 2
    if args.verify_only:
        bad = []
        for u in units:
            res = verify_unit_result(root, raw_plan, plan_path, u, require_done=True, deep=True)
            print("[verify] %s %s %s" % ("OK" if res["ok"] else "FAIL", u["id"],
                                          "" if res["ok"] else res["errors"]), flush=True)
            if not res["ok"]:
                bad.append(u["id"])
        print("[verify] total=%d bad=%d" % (len(units), len(bad)), flush=True)
        return 0 if not bad else 1
    pre = _preflight(root, raw_plan, plan_path, units)
    if not pre["ok"]:
        print("[runner] preflight failed missing=%d errors=%d" % (len(pre["missing"]), len(pre["errors"])), flush=True)
        for m in pre["missing"][:40]:
            print("[runner] missing:", m, flush=True)
        for e in pre["errors"][:40]:
            print("[runner] error:", e, flush=True)
        if not args.allow_missing:
            return 2
    missing_set = set(pre["missing"])
    if missing_set:
        kept = []
        for u in units:
            raw_rel = (Path("inputs") / u["dataset"] / (u["target"] + ".npy")).as_posix()
            w_rel = (Path("weights") / u["dataset"] / u["source"] / ("seed%d.pt" % int(u["seed"]))).as_posix()
            if raw_rel in missing_set or w_rel in missing_set:
                continue
            kept.append(u)
        units = kept
        if not units:
            print("[runner] no units left after allow-missing filter", flush=True)
            return 2
    pending = []
    skipped = 0
    for u in units:
        d = result_dir(root, u["id"])
        if (d / "done.json").is_file():
            res = verify_unit_result(root, raw_plan, plan_path, u, require_done=True, deep=True)
            if not res["ok"]:
                print("[runner] existing done invalid for %s: %r" % (u["id"], res["errors"]), flush=True)
                return 1
            skipped += 1
        else:
            pending.append(u["id"])
    print("[runner] root=%s dataset=%s selected=%d skip_done=%d pending=%d lanes=%d device=%s" % (
        root, args.dataset or "all", len(units), skipped, len(pending), max(1, args.lanes), args.device), flush=True)
    if not pending:
        print("[runner] all selected units already done and verified", flush=True)
        return 0
    lanes = max(1, int(args.lanes))
    retries_left = {uid: max(0, int(args.retries)) for uid in pending}
    active = {}
    done_count = 0
    failed = []
    log_dir = root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    def launch(uid):
        logp = log_dir / (uid.replace("/", "__") + ".log")
        f = open(logp, "ab", buffering=0)
        cmd = [sys.executable, "-B", "-X", "utf8", str(HERE / "runner.py"),
               "--_worker", "--root", str(root), "--plan", str(plan_path),
               "--unit", uid, "--device", args.device]
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        proc = subprocess.Popen(cmd, cwd=str(root), env=env, stdout=f, stderr=subprocess.STDOUT)
        active[uid] = (proc, f, logp)
        print("[runner] start %s -> %s" % (uid, logp.relative_to(root).as_posix()), flush=True)

    queue = list(pending)
    while queue or active:
        while queue and len(active) < lanes:
            launch(queue.pop(0))
        finished = []
        for uid, (proc, f, logp) in list(active.items()):
            rc = proc.poll()
            if rc is not None:
                finished.append((uid, rc, f, logp))
        for uid, rc, f, logp in finished:
            f.close()
            active.pop(uid, None)
            u = next(x for x in units if x["id"] == uid)
            if rc == 0:
                res = verify_unit_result(root, raw_plan, plan_path, u, require_done=True, deep=True)
                if res["ok"]:
                    done_count += 1
                    print("[runner] done %s (verified, %d/%d)" % (uid, done_count, len(pending)), flush=True)
                else:
                    print("[runner] worker exited 0 but verification failed for %s: %r" % (uid, res["errors"]), flush=True)
                    rc = 1
            if rc != 0:
                tail = ""
                try:
                    lines = logp.read_text(encoding="utf-8", errors="replace").splitlines()
                    tail = " | ".join(lines[-6:])
                except Exception:
                    pass
                if retries_left.get(uid, 0) > 0:
                    retries_left[uid] -= 1
                    print("[runner] retry %s rc=%s log=%s tail=%s" % (uid, rc, logp.name, tail), flush=True)
                    queue.append(uid)
                else:
                    failed.append(uid)
                    print("[runner] FAILED %s rc=%s log=%s tail=%s" % (uid, rc, logp.name, tail), flush=True)
        if active:
            time.sleep(0.5)
    ok = done_count == len(pending) and not failed
    print("[runner] summary selected=%d skipped_done=%d completed=%d failed=%d" % (
        len(units), skipped, done_count, len(failed)), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

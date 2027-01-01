#!/usr/bin/env python3
"""TS18-B independent formal/oracle engine (no label access).

The adaptation primitives (TS1 TCN, TS17/TS15 recovery operators, recovery
bank and TS3 protocol helpers) are vendored unchanged under ref17/.  This
module implements the TS18-B factorial adaptation, diagnostics, endpoint
reuse and deterministic oracle pools on top of those primitives.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REF_DIR = ROOT / "ref17"
if str(REF_DIR) not in sys.path:
    sys.path.insert(0, str(REF_DIR))

import ts3_model as M17  # noqa: E402
import ts3_protocol as P17  # noqa: E402
import ops as O17  # noqa: E402
import recovery as R17  # noqa: E402
import bank as B17  # noqa: E402

SEEDS = (42, 1234, 2026)
SOURCES = ("machine-1-1", "machine-2-1")
TARGETS = ("machine-2-2", "machine-2-5", "machine-2-8")
REF_INPUTS = ("raw", "NH_P10")
ALIGNS = ("fixed", "shared")
POOLS = ("UU", "G60")
SNAPSHOTS = (0, 50, 100, 200)
FORMAL_COMBOS = tuple(
    f"{r}_{a}_{p}" for r in REF_INPUTS for a in ALIGNS for p in POOLS
)
ORACLE_POOLS = ("normal", "random1", "random2", "random3")
ORACLE_COMBOS = tuple(
    f"NH_P10_{a}_{p}" for a in ALIGNS for p in ORACLE_POOLS
)
REUSED_ENDPOINTS = {
    "NH_P10_fixed_UU": "NH_UU",
    "NH_P10_fixed_G60": "NH_G60",
}
SIGMAS = (0.25, 0.5, 1.0, 2.0)
UNIT_ORDER = tuple(
    f"{s}/{t}/seed{seed}" for s in SOURCES for t in TARGETS for seed in SEEDS
)


# ---------------------------------------------------------------------------
# Small deterministic IO helpers


def sha256_file(path, chunk=4 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def array_sha256(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def canonical_json_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_sha256(obj):
    return sha256_bytes(canonical_json_bytes(obj))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.{time.time_ns()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path, obj):
    atomic_write_bytes(path, (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def write_jsonl(path, rows):
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in rows)
    atomic_write_bytes(path, text.encode("utf-8"))


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.{time.time_ns()}")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def file_entry(base, rel):
    p = Path(base) / rel
    return {"path": str(rel), "sha256": sha256_file(p), "bytes": p.stat().st_size}


def torch_load_state(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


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


def classifier_digest(sd):
    return state_dict_digest({k: v for k, v in sd.items() if k.startswith("classifier.")})


def load_config(root=ROOT):
    root = Path(root)
    cfg = read_json(root / "config.json")
    side = read_json(root / "config_sha256.json")
    if sha256_file(root / "config.json") != side["config_file_sha256"]:
        raise ValueError("config.json file hash mismatch")
    if canonical_sha256(cfg) != side["config_sha256"]:
        raise ValueError("config canonical hash mismatch")
    return cfg, side


def verify_input_files(root, cfg):
    root = Path(root)
    for group in ("sources", "targets"):
        for key, entry in cfg["inputs"][group].items():
            items = entry.items() if group == "sources" and "path" not in entry else [(None, entry)]
            for _, e in items:
                if not isinstance(e, dict) or "path" not in e:
                    continue
                p = root / e["path"]
                if not p.is_file() or p.stat().st_size != int(e["bytes"]) or sha256_file(p) != e["sha256"]:
                    raise ValueError("input hash/size mismatch: " + e["path"])
    for unit, e in cfg["inputs"]["sealed"].items():
        for kind in ("index", "scores", "state", "done"):
            x = e[kind]
            p = root / x["path"]
            if not p.is_file() or p.stat().st_size != int(x["bytes"]) or sha256_file(p) != x["sha256"]:
                raise ValueError("sealed input hash/size mismatch: " + x["path"])


def load_ts17_protocol(root=ROOT):
    return read_json(Path(root) / "inputs" / "ts17_protocol.json")


def load_source_state(root, cfg, source, seed):
    e = cfg["inputs"]["sources"][source][str(int(seed))]
    p = Path(root) / e["path"]
    if not p.is_file() or p.stat().st_size != int(e["bytes"]) or sha256_file(p) != e["sha256"]:
        raise ValueError("source weight mismatch: " + e["path"])
    sd = torch_load_state(p)
    if not isinstance(sd, dict) or not all(torch.is_tensor(v) for v in sd.values()):
        raise TypeError("source weight is not a pure state_dict")
    return sd


def load_target_windows(root, cfg, target):
    e = cfg["inputs"]["targets"][target]
    p = Path(root) / e["path"]
    if not p.is_file() or p.stat().st_size != int(e["bytes"]) or sha256_file(p) != e["sha256"]:
        raise ValueError("target sequence mismatch: " + e["path"])
    seq = np.load(p, allow_pickle=False)
    if list(seq.shape) != list(e["shape"]) or str(seq.dtype) != str(e["dtype"]):
        raise ValueError("target shape/dtype mismatch: " + target)
    z = P17.target_standardize(seq)
    w = np.ascontiguousarray(P17.window_view(z), dtype=np.float32)
    n = int(w.shape[0])
    if w.ndim != 3 or tuple(w.shape[1:]) != (100, 38) or n != int(e["n_windows"]):
        raise ValueError("target window shape mismatch: " + target)
    if not np.isfinite(w).all():
        raise FloatingPointError("non-finite standardized target windows")
    return w


def make_model(proto, state_dict, device, train_encoder=False):
    model = M17.build_model(proto)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if train_encoder:
        for p in model.encoder.parameters():
            p.requires_grad_(True)
    return model


def make_frozen_source(proto, state_dict, device):
    return make_model(proto, state_dict, device, train_encoder=False)


@torch.no_grad()
def infer_full_windows(model, windows, device, batch_size=512):
    """Exact TS17 run5.infer_full_windows: float32 logits and features."""
    n = int(windows.shape[0])
    d = int(model.classifier.in_features)
    logits = np.empty((n, 2), dtype=np.float32)
    feats = np.empty((n, d), dtype=np.float32)
    was_training = bool(model.training)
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
            if not torch.isfinite(f).all():
                raise FloatingPointError("non-finite full-window encoder features")
            if not torch.isfinite(l).all():
                raise FloatingPointError("non-finite full-window logits")
            feats[s:e] = f.detach().to("cpu", dtype=torch.float32).numpy()
            logits[s:e] = l.detach().to("cpu", dtype=torch.float32).numpy()
    finally:
        if was_training:
            model.train()
    return logits, feats


def probability_from_logits(logits):
    t = torch.from_numpy(np.ascontiguousarray(logits, dtype=np.float32))
    return np.ascontiguousarray(torch.softmax(t, dim=1)[:, 1].numpy().astype(np.float32, copy=False))


@torch.no_grad()
def encode_features_np(model, windows, device, batch_size=256):
    chunks = []
    for s in range(0, int(windows.shape[0]), int(batch_size)):
        e = min(int(windows.shape[0]), s + int(batch_size))
        if torch.is_tensor(windows):
            xb = windows[s:e].to(device=device, dtype=torch.float32)
        else:
            xb = torch.from_numpy(np.ascontiguousarray(windows[s:e])).to(device)
        f = model.encode(xb)
        if not torch.isfinite(f).all():
            raise FloatingPointError("non-finite encoder features")
        chunks.append(f.detach().to("cpu", dtype=torch.float32).numpy())
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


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


# ---------------------------------------------------------------------------
# Exact TS17 MMD numeric order


def _sqdist(a, b):
    d = (a * a).sum(dim=1, keepdim=True) + (b * b).sum(dim=1).unsqueeze(0) - 2.0 * a @ b.t()
    return d.clamp_min_(0.0)


def mmd2_torch(source_features, target_features, sigmas=SIGMAS):
    total = 0.0
    for sig in sigmas:
        denom = 2.0 * float(sig) * float(sig)
        kss = torch.exp(-_sqdist(source_features, source_features) / denom)
        ktt = torch.exp(-_sqdist(target_features, target_features) / denom)
        kst = torch.exp(-_sqdist(source_features, target_features) / denom)
        total = total + kss.mean() + ktt.mean() - 2.0 * kst.mean()
    return total / float(len(sigmas))


# ---------------------------------------------------------------------------
# TS15/TS17 chanFill_NH Fill P10 full-window recomputation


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


def recover_nh_p10(source_model, windows, seed, device, rec_cfg=None):
    """Recompute TS15/TS17 chanFill_NH Fill P10 all-window recovered windows.

    Returns recovered windows (N,100,38) float32 on device, source features
    (N,D) float32 torch tensor, and scalar diagnostics.  This follows
    TS17/engine.py Context.run for config['NH'] exactly: channel masks,
    neutral local masks, NH objective, prefill bank, 500 Adam steps, final
    per-batch channel masks, source-encoder feature extraction.
    """
    if not torch.is_tensor(windows) or windows.ndim != 3 or tuple(windows.shape[1:]) != (100, 38):
        raise ValueError("windows must be torch float tensor [N,100,38]")
    cfg = {
        "kind": "conv", "steps": 500, "batch": 128, "segments": 10, "removed": 3,
        "sharing": "channel", "basis": "pool", "fraction": 0.1, "init": "prefill",
        "order": "write", "valid_only": False, "anchor": "H", "positive": False,
        "weighted": False, "temp": 0.1, "lr": 0.001, "wd": 0.0, "scale": 1.0,
    }
    if rec_cfg:
        cfg.update(rec_cfg)
    n = int(windows.shape[0])
    steps = int(cfg["steps"])
    batch = int(cfg["batch"])
    D = int(cfg["segments"])
    removed = int(cfg["removed"])
    # Paired recoverer reset: torch.manual_seed before make, then move to device.
    torch.manual_seed(init_seed(seed))
    net = O17.make(cfg["kind"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["wd"]))
    bank_cfg = {k: cfg[k] for k in B17.DEFAULT_CFG}
    bank = B17.Bank(windows, source_model, bank_cfg)
    init_ids = _recovery_orders("init", seed, n, batch, D, device)
    with torch.no_grad():
        bank.fill(_nh_full_windows(net, source_model, windows, init_ids, removed, no_grad=True))
    train_ids = _recovery_orders("train", seed, steps, batch, D, device)
    stream = R17.make_batch_index_stream(seed, steps, batch, n)
    if tuple(stream.shape) != (steps, batch):
        raise AssertionError("unexpected recovery batch stream shape")
    local_rng = _mask_rng("neutral", seed)
    local = torch.as_tensor(
        local_rng.random((steps, batch, D), dtype=np.float32).argsort(-1),
        dtype=torch.long, device=device,
    )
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
        loss = float(cfg["scale"]) * lc + ar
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
    exp_k = max(1, int((n if cfg["basis"] == "pool" else batch) * float(cfg["fraction"])))
    if int(bank._last_k) != exp_k:
        raise AssertionError("unexpected bank anchor count")
    final_ids = _recovery_orders("final", seed, n, batch, D, device)
    y_final = _nh_full_windows(net, source_model, windows, final_ids, removed, no_grad=True)
    if not torch.isfinite(y_final).all():
        raise FloatingPointError("non-finite recovered windows")
    z_final = features_torch(source_model, y_final, device, 256)
    if not torch.isfinite(z_final).all():
        raise FloatingPointError("non-finite recovered reference features")
    diag = {
        "nh_steps": steps, "nh_batch": batch, "nh_k": exp_k,
        "nh_first_losses": first, "nh_loss_first": float(losses[0]),
        "nh_loss_last": float(losses[-1]),
        "nh_recovered_sha256": array_sha256(y_final.detach().cpu().numpy()),
        "nh_reference_feature_sha256": array_sha256(z_final.detach().cpu().numpy()),
    }
    return y_final, z_final, diag


# ---------------------------------------------------------------------------
# Diagnostic metrics


def feature_shift_np(cur, base):
    cur = np.ascontiguousarray(cur, dtype=np.float32)
    base = np.ascontiguousarray(base, dtype=np.float32)
    if cur.shape != base.shape or cur.ndim != 2:
        raise ValueError("feature shape mismatch")
    diff = cur.astype(np.float64) - base.astype(np.float64)
    l2 = np.sqrt(np.einsum("ij,ij->i", diff, diff))
    cos = np.einsum("ij,ij->i", cur.astype(np.float64), base.astype(np.float64))
    cen = np.linalg.norm(cur.mean(axis=0, dtype=np.float64) - base.mean(axis=0, dtype=np.float64))
    return {
        "l2_mean": float(l2.mean()),
        "l2_median": float(np.median(l2)),
        "l2_q95": float(np.quantile(l2, 0.95)),
        "cosine_mean": float(cos.mean()),
        "cosine_distance_mean": float(1.0 - cos.mean()),
        "centroid_l2": float(cen),
    }


SCORE_Q = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)


def score_stats(scores):
    s = np.asarray(scores, dtype=np.float64)
    qs = np.quantile(s, SCORE_Q)
    out = {f"score_q{int(round(q * 100)):02d}": float(v) for q, v in zip(SCORE_Q, qs)}
    out.update(
        score_mean=float(s.mean()), score_std=float(s.std()),
        score_min=float(s.min()), score_max=float(s.max()),
    )
    return out


def score_shift_stats(scores, reference):
    s = np.asarray(scores, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    return {
        "score_l1_shift_mean": float(np.abs(s - r).mean()),
        "score_mean_shift": float(s.mean() - r.mean()),
        "score_max_abs_shift": float(np.abs(s - r).max()),
    }


def _mmd_eval_batch(model, x_t, ref_windows_t, frozen_ref_feats_t, align, ref_batch_np, target_batch_np, sigmas, device):
    with torch.no_grad():
        ri = torch.as_tensor(np.asarray(ref_batch_np, dtype=np.int64), dtype=torch.long, device=device)
        ti = torch.as_tensor(np.asarray(target_batch_np, dtype=np.int64), dtype=torch.long, device=device)
        tgt = model.encode(x_t[ti])
        if align == "fixed":
            src = frozen_ref_feats_t[ri].detach()
        elif align == "shared":
            src = model.encode(ref_windows_t[ri])
        else:
            raise ValueError("alignment must be fixed/shared")
        return float(mmd2_torch(src, tgt, sigmas))


def _snapshot_row(
    *, step, model, x_t, ref_windows_t, align, device, eval_batch,
    scores_np, frozen_scores_np, frozen_x_feats_np, frozen_ref_feats_np,
    ref_is_raw, feats_cur_np=None, ref_cur_np=None, mmd_train, mmd_eval,
    grad_norm, grad_max_abs, grad_zero, grad_tiny, grad_finite,
    ref_requires_grad, target_requires_grad, classifier_grad_none,
    static_nh_shift=None, labels=None,
):
    if feats_cur_np is None:
        logits, feats_cur_np = infer_full_windows(model, x_t, device, eval_batch)
    if ref_cur_np is None:
        if ref_is_raw:
            ref_cur_np = feats_cur_np
        else:
            ref_cur_np = encode_features_np(model, ref_windows_t, device, 256)
    feat_shift = feature_shift_np(feats_cur_np, frozen_x_feats_np)
    ref_drift = feature_shift_np(ref_cur_np, frozen_ref_feats_np)
    row = {
        "step": int(step),
        "scores_sha256": array_sha256(scores_np),
        "mmd_train": float(mmd_train),
        "mmd_fixed_eval_batch": float(mmd_eval),
        "grad_norm": float(grad_norm),
        "grad_max_abs": float(grad_max_abs),
        "grad_zero": bool(grad_zero),
        "grad_tiny": bool(grad_tiny),
        "grad_small_1e-8": bool(float(grad_norm) <= 1e-8),
        "grad_small_1e-6": bool(float(grad_norm) <= 1e-6),
        "grad_small_1e-4": bool(float(grad_norm) <= 1e-4),
        "grad_finite": bool(grad_finite),
        "reference_requires_grad": bool(ref_requires_grad),
        "target_requires_grad": bool(target_requires_grad),
        "classifier_grad_none": bool(classifier_grad_none),
        "reference_used_feature_change_l2_mean": 0.0 if align == "fixed" else ref_drift["l2_mean"],
        **score_stats(scores_np),
        **score_shift_stats(scores_np, frozen_scores_np),
    }
    for k, v in feat_shift.items():
        row["target_" + k] = float(v)
    for k, v in ref_drift.items():
        row["ref_encoder_" + k] = float(v)
    # Common-frozen-coordinate reference displacement (raw <-> NH_P10).
    if static_nh_shift is not None:
        for k in ("l2_mean", "cosine_mean", "cosine_distance_mean", "centroid_l2"):
            row["ref_frozen_coord_" + k] = float(static_nh_shift[k])
    if labels:
        row = {**labels, **row}
    return row


def _encoder_grad_stats(model):
    params = list(model.encoder.parameters())
    sq = 0.0
    mx = 0.0
    finite = True
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.detach()
        if not torch.isfinite(g).all():
            finite = False
        gs = g.float()
        sq += float((gs * gs).sum())
        mx = max(mx, float(gs.abs().max()))
    norm = math.sqrt(sq) if finite else float("nan")
    return norm, mx, bool(finite), bool(norm == 0.0), bool(norm <= 1e-12)


def _classifier_unchanged(model, initial_classifier_digest):
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if k.startswith("classifier.")}
    return state_dict_digest(sd) == initial_classifier_digest


def run_alignment(
    protocol, s1_state_dict, x_t, ref_windows_t, frozen_ref_feats_t,
    ref_idx, target_idx, align, *, device, ref_is_raw,
    frozen_scores_np, frozen_x_feats_np, frozen_ref_feats_np,
    labels=None, settings=None, s1_classifier_digest=None,
    static_nh_shift=None,
):
    """Run one TS17-protocol 200-step MMD alignment from a fresh S1 reset.

    align='fixed': frozen source-encoder reference features, target encoder
    updated.  align='shared': the same target encoder is applied to both
    reference and target batches and gradients flow through both sides.
    Only MMD is optimized; the classifier and source model are frozen.
    """
    cfg = {
        "steps": 200, "batch_size": 128, "lr": 1e-5, "sigmas": SIGMAS,
        "eval_batch_size": 512, "snapshots": [0, 50, 100, 200],
    }
    if settings:
        cfg.update(settings)
    steps = int(cfg["steps"])
    batch = int(cfg["batch_size"])
    eval_batch = int(cfg["eval_batch_size"])
    snapshots = [int(v) for v in cfg["snapshots"]]
    sigmas = tuple(float(v) for v in cfg["sigmas"])
    if align not in ALIGNS:
        raise ValueError("align must be fixed/shared")
    ref_idx = np.ascontiguousarray(np.asarray(ref_idx, dtype=np.int64))
    target_idx = np.ascontiguousarray(np.asarray(target_idx, dtype=np.int64))
    if ref_idx.shape != (steps, batch) or target_idx.shape != (steps, batch):
        raise ValueError("alignment index stream shape mismatch")
    n = int(x_t.shape[0])
    if ref_idx.min() < 0 or ref_idx.max() >= int(ref_windows_t.shape[0]) or target_idx.min() < 0 or target_idx.max() >= n:
        raise ValueError("alignment index out of range")
    frozen_scores_np = np.ascontiguousarray(frozen_scores_np, dtype=np.float32)
    if frozen_scores_np.shape != (n,):
        raise ValueError("frozen score shape mismatch")

    model = make_model(protocol, s1_state_dict, device, train_encoder=True)
    initial_cd = s1_classifier_digest or classifier_digest({k: v.detach().cpu() for k, v in s1_state_dict.items()})
    if not _classifier_unchanged(model, initial_cd):
        raise AssertionError("initial classifier mismatch")
    opt = torch.optim.Adam(model.encoder.parameters(), lr=float(cfg["lr"]))
    encoder_params = list(model.encoder.parameters())
    if any(not p.requires_grad for p in encoder_params):
        raise AssertionError("encoder not trainable")
    if any(p.requires_grad for p in model.classifier.parameters()):
        raise AssertionError("classifier must be frozen")

    snapshots_set = set(snapshots)
    scores_by_step = {}
    snapshot_rows = []
    step_rows = []
    diag = {}

    def add_snapshot(step, scores_np, mmd_train, mmd_eval, gstats, ref_req, tgt_req, cls_none, feats_cur=None, ref_cur=None):
        gnorm, gmax, gfin, gzero, gtiny = gstats
        row = _snapshot_row(
            step=step, model=model, x_t=x_t, ref_windows_t=ref_windows_t,
            align=align, device=device, eval_batch=eval_batch,
            scores_np=scores_np, frozen_scores_np=frozen_scores_np,
            frozen_x_feats_np=frozen_x_feats_np, frozen_ref_feats_np=frozen_ref_feats_np,
            ref_is_raw=ref_is_raw, feats_cur_np=feats_cur, ref_cur_np=ref_cur,
            mmd_train=mmd_train, mmd_eval=mmd_eval,
            grad_norm=gnorm, grad_max_abs=gmax, grad_zero=gzero,
            grad_tiny=gtiny, grad_finite=gfin,
            ref_requires_grad=ref_req, target_requires_grad=tgt_req,
            classifier_grad_none=cls_none, static_nh_shift=static_nh_shift,
            labels=labels,
        )
        row["snapshot_step"] = int(step)
        snapshot_rows.append(row)
        scores_by_step[int(step)] = np.ascontiguousarray(scores_np, dtype=np.float32)
        return row

    for step in range(1, steps + 1):
        ri_np = ref_idx[step - 1]
        ti_np = target_idx[step - 1]
        ri = torch.as_tensor(ri_np, dtype=torch.long, device=device)
        ti = torch.as_tensor(ti_np, dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        if align == "fixed":
            ref_batch = frozen_ref_feats_t[ri].detach()
            target_feat = model.encode(x_t[ti])
            loss = mmd2_torch(ref_batch, target_feat, sigmas)
            ref_req = False
        else:
            ref_batch = model.encode(ref_windows_t[ri])
            target_feat = model.encode(x_t[ti])
            loss = mmd2_torch(ref_batch, target_feat, sigmas)
            ref_req = bool(ref_batch.requires_grad and ref_batch.grad_fn is not None)
        target_req = bool(target_feat.requires_grad and target_feat.grad_fn is not None)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite alignment loss at step {step}")
        loss.backward()
        cls_grad_none = all(p.grad is None for p in model.classifier.parameters())
        if not cls_grad_none:
            raise AssertionError("frozen classifier received gradient")
        gstats = _encoder_grad_stats(model)
        if not gstats[2]:
            raise FloatingPointError(f"non-finite encoder gradient at step {step}")
        step_row = {
            "step": int(step),
            "mmd": float(loss.detach()),
            "grad_norm": float(gstats[0]),
            "grad_max_abs": float(gstats[1]),
            "grad_finite": bool(gstats[2]),
            "grad_zero": bool(gstats[3]),
            "grad_tiny": bool(gstats[4]),
            "grad_small_1e-8": bool(gstats[0] <= 1e-8),
            "grad_small_1e-6": bool(gstats[0] <= 1e-6),
            "grad_small_1e-4": bool(gstats[0] <= 1e-4),
            "reference_requires_grad": bool(ref_req),
            "target_requires_grad": bool(target_req),
            "classifier_grad_none": bool(cls_grad_none),
            "lr": float(cfg["lr"]),
            "loss_requires_grad": bool(loss.requires_grad),
        }
        if labels:
            step_row = {**labels, **step_row}
        step_rows.append(step_row)

        if step == 1 and 0 in snapshots_set:
            add_snapshot(
                0, frozen_scores_np, float(loss.detach()), float(loss.detach()),
                gstats, ref_req, target_req, cls_grad_none,
                feats_cur=frozen_x_feats_np,
                ref_cur=frozen_ref_feats_np if not ref_is_raw else frozen_x_feats_np,
            )

        opt.step()

        if step in snapshots_set:
            if not _classifier_unchanged(model, initial_cd):
                raise AssertionError("classifier changed during alignment")
            logits, feats_cur = infer_full_windows(model, x_t, device, eval_batch)
            scores_now = probability_from_logits(logits)
            mmd_eval = _mmd_eval_batch(
                model, x_t, ref_windows_t, frozen_ref_feats_t, align,
                ref_idx[0], target_idx[0], sigmas, device,
            )
            add_snapshot(
                step, scores_now, float(loss.detach()), mmd_eval,
                gstats, ref_req, target_req, cls_grad_none,
                feats_cur=feats_cur, ref_cur=None,
            )
    if len(step_rows) != steps:
        raise AssertionError("step log length mismatch")
    if snapshots_set != set(scores_by_step.keys()):
        raise AssertionError("snapshot scores missing")
    if not _classifier_unchanged(model, initial_cd):
        raise AssertionError("final classifier changed")
    final_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    diag = {
        "final_classifier_unchanged": True,
        "final_encoder_changed": state_dict_digest({k: v for k, v in final_sd.items() if k.startswith("encoder.")})
        != state_dict_digest({k: v for k, v in s1_state_dict.items() if k.startswith("encoder.")}),
        "final_state_dict_digest": state_dict_digest(final_sd),
    }
    return {
        "scores_by_step": scores_by_step,
        "snapshots": snapshot_rows,
        "steps": step_rows,
        "diag": diag,
    }


# ---------------------------------------------------------------------------
# Formal / Oracle unit processing


def _sealed_unit(root, cfg, unit):
    e = cfg["inputs"]["sealed"][unit]
    old = Path(root)
    paths = {k: old / e[k]["path"] for k in ("index", "scores", "state", "done")}
    return paths


class _ArrayDict(dict):
    @property
    def files(self):
        return list(self.keys())


def _load_sealed(old_paths, cfg_unit, n=None):
    with np.load(old_paths["index"], allow_pickle=False) as zi:
        idx = _ArrayDict({k: np.ascontiguousarray(zi[k]) for k in zi.files})
    with np.load(old_paths["scores"], allow_pickle=False) as zs:
        scores = _ArrayDict({k: np.ascontiguousarray(zs[k]) for k in zs.files})
    required_i = ("ref", "f_UU", "f_G60", "p_UU", "p_G60", "Frozen")
    for k in required_i:
        if k not in idx.files:
            raise KeyError("sealed index missing key " + k)
    if n is None:
        n = int(idx["Frozen"].shape[0])
    if int(idx["Frozen"].shape[0]) != n or int(scores["Frozen"].shape[0]) != n:
        raise ValueError("sealed score length mismatch")
    if not np.array_equal(idx["Frozen"], scores["Frozen"]):
        raise ValueError("sealed index/scores Frozen differ")
    frozen = np.ascontiguousarray(scores["Frozen"], dtype=np.float32)
    if not np.isfinite(frozen).all():
        raise FloatingPointError("non-finite sealed Frozen")
    return idx, scores, frozen


def _base_indices(idx, n, steps=200, batch=128):
    ref = np.ascontiguousarray(idx["ref"], dtype=np.int64)
    f_uu = np.ascontiguousarray(idx["f_UU"], dtype=np.int64)
    f_g60 = np.ascontiguousarray(idx["f_G60"], dtype=np.int64)
    p_u = np.ascontiguousarray(idx["p_UU"], dtype=np.int64)
    p_g = np.ascontiguousarray(idx["p_G60"], dtype=np.int64)
    if ref.shape != (int(steps), int(batch)) or f_uu.shape != (int(steps), int(batch)) or f_g60.shape != (int(steps), int(batch)):
        raise ValueError("sealed stream shape mismatch")
    if not (np.array_equal(p_u, np.arange(n, dtype=np.int64)) and np.all(np.diff(p_g) > 0)):
        raise ValueError("sealed pool mismatch")
    if np.array_equal(ref, f_uu):
        raise ValueError("reference and UU target streams are not independent")
    return ref, f_uu, f_g60, p_g


def _index_npz_for_unit(ref, target_by_pool, p_g60=None):
    out = {"ref": np.ascontiguousarray(ref, dtype=np.int64)}
    for k, v in target_by_pool.items():
        out["flow_" + k] = np.ascontiguousarray(v, dtype=np.int64)
    if p_g60 is not None:
        out["p_G60"] = np.ascontiguousarray(p_g60, dtype=np.int64)
    return out


def _unit_paths(root, mode, unit):
    src, tgt, seed = unit.split("/")
    return Path(root) / mode / "units" / src / tgt / seed


def unit_is_done(root, mode, unit, cfg, side):
    d = _unit_paths(root, mode, unit)
    done = d / "done.json"
    if not done.is_file():
        return False
    try:
        obj = read_json(done)
        if obj.get("config_sha256") != side["config_sha256"] or obj.get("unit") != unit or obj.get("mode") != mode:
            return False
        for rel, e in obj["files"].items():
            p = d / rel
            if not p.is_file() or p.stat().st_size != int(e["bytes"]) or sha256_file(p) != e["sha256"]:
                return False
        return True
    except Exception:
        return False


def _write_unit_outputs(root, mode, unit, side, cfg, *, scores, index_arrays, step_rows, snapshot_rows, meta):
    d = _unit_paths(root, mode, unit)
    d.mkdir(parents=True, exist_ok=True)
    # Remove stale done marker before replacing outputs.
    done_path = d / "done.json"
    if done_path.exists():
        done_path.unlink()
    save_npz(d / "scores.npz", **scores)
    save_npz(d / "index.npz", **index_arrays)
    write_jsonl(d / "trajectory.jsonl", step_rows)
    write_jsonl(d / "snapshots.jsonl", snapshot_rows)
    write_json(d / "meta.json", meta)
    files = {}
    for name in ("scores.npz", "index.npz", "trajectory.jsonl", "snapshots.jsonl", "meta.json"):
        files[name] = {"sha256": sha256_file(d / name), "bytes": (d / name).stat().st_size}
    done = {
        "schema": "ts18-b-unit-done-v1", "mode": mode, "unit": unit,
        "config_sha256": side["config_sha256"], "files": files,
        "scores_sha256": files["scores.npz"]["sha256"],
        "index_sha256": files["index.npz"]["sha256"],
        "completed_utc": time.time(),
    }
    write_json(done_path, done)
    return done


def resolve_endpoint(combo, rerun_200, old_scores, tolerance):
    """Return stored step-200 endpoint and metadata; reuse sealed TS17 endpoints."""
    rerun_200 = np.ascontiguousarray(np.asarray(rerun_200, dtype=np.float32))
    reuse_key = REUSED_ENDPOINTS.get(combo)
    meta = {"endpoint_reused": bool(reuse_key), "old_endpoint_key": reuse_key}
    if not reuse_key:
        meta.update({"reuse_mae": None, "reuse_max_abs": None})
        return rerun_200, meta
    old_endpoint = np.ascontiguousarray(np.asarray(old_scores[reuse_key], dtype=np.float32))
    mae = float(np.abs(rerun_200 - old_endpoint).mean())
    mx = float(np.abs(rerun_200 - old_endpoint).max())
    if not np.isfinite(mae) or mae > float(tolerance):
        raise AssertionError(f"reuse endpoint deviation too large for {combo}: mae={mae}")
    meta.update({
        "reuse_mae": mae, "reuse_max_abs": mx, "reuse_tolerance_mae": float(tolerance),
        "reuse_old_sha256": array_sha256(old_endpoint),
        "rerun_sha256": array_sha256(rerun_200),
    })
    return old_endpoint, meta


def process_formal_unit(root, cfg, side, unit, device, progress=None):
    root = Path(root)
    src, tgt, seed_s = unit.split("/")
    seed = int(seed_s[4:])
    proto = load_ts17_protocol(root)
    old_paths = _sealed_unit(root, cfg, unit)
    x_np = load_target_windows(root, cfg, tgt)
    n = int(x_np.shape[0])
    s1_sd = load_source_state(root, cfg, src, seed)
    x_t = torch.from_numpy(x_np).to(device)
    source = make_frozen_source(proto, s1_sd, device)
    idx, old_scores, frozen_old = _load_sealed(old_paths, cfg["inputs"]["sealed"][unit], n)
    align_cfg = cfg["protocol"]["alignment"]
    ref_idx, f_uu, f_g60, p_g60 = _base_indices(idx, n, align_cfg["steps"], align_cfg["batch_size"])
    # Canonical Frozen is the sealed TS17 value shared by all combos.
    logits0, frozen_x_feats_np = infer_full_windows(source, x_t, device, int(cfg["protocol"]["alignment"]["eval_batch_size"]))
    frozen_rerun = probability_from_logits(logits0)
    frozen_mae = float(np.abs(frozen_rerun - frozen_old).mean())
    frozen_max = float(np.abs(frozen_rerun - frozen_old).max())
    if not np.isfinite(frozen_mae) or not np.isfinite(frozen_max):
        raise FloatingPointError("non-finite Frozen deviation")
    # Recompute TS15/TS17 chanFill_NH Fill P10 reference windows from scratch.
    rec_cfg = dict(cfg["protocol"]["recovery"])
    y_t, z_t, nh_diag = recover_nh_p10(source, x_t, seed, device, rec_cfg)
    done_old = read_json(old_paths["done"])
    expected_nh_ref = done_old.get("refs", {}).get("NH")
    nh_feature_sha = nh_diag["nh_reference_feature_sha256"]
    nh_feature_hash_equal = bool(expected_nh_ref == nh_feature_sha)
    z_np = np.ascontiguousarray(z_t.detach().cpu().numpy(), dtype=np.float32)
    static_shift = feature_shift_np(z_np, frozen_x_feats_np)

    scores_out = {"Frozen": frozen_old}
    scores_out["Frozen_rerun"] = np.ascontiguousarray(frozen_rerun, dtype=np.float32)
    all_step_rows = []
    all_snap_rows = []
    combo_meta = {}
    for combo in cfg["formal"]["combos"]:
        if combo.startswith("NH_P10_"):
            ref_input = "NH_P10"
            rest = combo[len("NH_P10_"):]
        elif combo.startswith("raw_"):
            ref_input = "raw"
            rest = combo[len("raw_"):]
        else:
            raise ValueError("unknown formal combo " + combo)
        align, pool = rest.split("_")
        if pool == "UU":
            target_idx = f_uu
        elif pool == "G60":
            target_idx = f_g60
        else:
            raise ValueError("unknown pool " + pool)
        if ref_input == "raw":
            ref_windows = x_t
            frozen_ref_feat_np = frozen_x_feats_np
            frozen_ref_t = torch.from_numpy(frozen_ref_feat_np).to(device)
            ref_is_raw = True
        elif ref_input == "NH_P10":
            ref_windows = y_t
            frozen_ref_feat_np = z_np
            frozen_ref_t = z_t.detach()
            ref_is_raw = False
        else:
            raise ValueError("unknown reference input " + ref_input)
        labels = {
            "unit": unit, "source": src, "target": tgt, "seed": seed,
            "combo": combo, "ref_input": ref_input, "alignment": align, "pool": pool,
        }
        settings = {
            "steps": int(align_cfg["steps"]),
            "batch_size": int(align_cfg["batch_size"]),
            "lr": float(align_cfg["lr"]),
            "sigmas": list(align_cfg["sigmas"]),
            "eval_batch_size": int(align_cfg["eval_batch_size"]),
            "snapshots": list(cfg["formal"].get("snapshots", cfg["snapshots"])),
        }
        result = run_alignment(
            proto, s1_sd, x_t, ref_windows, frozen_ref_t, ref_idx, target_idx,
            align, device=device, ref_is_raw=ref_is_raw,
            frozen_scores_np=frozen_old, frozen_x_feats_np=frozen_x_feats_np,
            frozen_ref_feats_np=frozen_ref_feat_np,
            labels=labels, settings=settings,
            static_nh_shift=static_shift,
        )
        reuse_key = REUSED_ENDPOINTS.get(combo)
        rerun_200 = result["scores_by_step"][int(cfg["formal"]["primary_step"])]
        final_200, score_meta = resolve_endpoint(
            combo, rerun_200, old_scores, float(cfg["formal"]["reuse_tolerance_mae"]),
        )
        # Record all snapshots; canonical s000 and reused primary endpoint are written;
        # rerun primary step is retained separately whenever the endpoint is reused.
        primary_step = int(cfg["formal"]["primary_step"])
        for step in cfg["formal"].get("snapshots", cfg["snapshots"]):
            arr = result["scores_by_step"][int(step)]
            if int(step) == 0:
                arr = frozen_old
            elif int(step) == primary_step and reuse_key:
                arr = final_200
            scores_out[f"{combo}__step{int(step):03d}"] = np.ascontiguousarray(arr, dtype=np.float32)
        scores_out[f"{combo}__step{primary_step:03d}_rerun"] = np.ascontiguousarray(rerun_200, dtype=np.float32)
        # Ensure frozen s000 rerun deviation is small and recorded once per combo.
        s0_rerun_mae = float(np.abs(result["scores_by_step"][0] - frozen_old).mean())
        step_rows = result["steps"]
        snap_rows = result["snapshots"]
        for r in snap_rows:
            r["endpoint_reused"] = bool(reuse_key)
            r["reuse_key"] = reuse_key
            stored_key = f"{combo}__step{int(r['step']):03d}"
            r["stored_scores_sha256"] = array_sha256(scores_out[stored_key])
        combo_meta[combo] = {
            **labels, **score_meta,
            "s0_rerun_mae": s0_rerun_mae,
            "n_steps": len(step_rows),
            "n_snapshots": len(snap_rows),
            "grad_min": float(min(r["grad_norm"] for r in step_rows)),
            "grad_first": float(step_rows[0]["grad_norm"]),
            "grad_last": float(step_rows[-1]["grad_norm"]),
            "grad_steps_zero": int(sum(1 for r in step_rows if r["grad_zero"])),
            "grad_steps_tiny": int(sum(1 for r in step_rows if r["grad_tiny"])),
            "grad_zero_steps": int(sum(1 for r in step_rows if r["grad_zero"])),
            "grad_degenerate": bool(any(r["grad_tiny"] for r in step_rows)),
            "grad_steps_small_1e-6": int(sum(1 for r in step_rows if r.get("grad_small_1e-6", r["grad_norm"] <= 1e-6))),
            "grad_steps_small_1e-4": int(sum(1 for r in step_rows if r.get("grad_small_1e-4", r["grad_norm"] <= 1e-4))),
            "grad_degenerate_1e-6": bool(any(r.get("grad_small_1e-6", r["grad_norm"] <= 1e-6) for r in step_rows)),
            "grad_degenerate_1e-4": bool(any(r.get("grad_small_1e-4", r["grad_norm"] <= 1e-4) for r in step_rows)),
            "grad_step0_tiny": bool(snap_rows[0]["grad_tiny"]),
            "ref_requires_grad_steps": int(sum(1 for r in step_rows if r["reference_requires_grad"])),
            "target_requires_grad_steps": int(sum(1 for r in step_rows if r["target_requires_grad"])),
            "classifier_grad_none": bool(all(r["classifier_grad_none"] for r in step_rows)),
            "final_state_dict_digest": result["diag"]["final_state_dict_digest"],
            "final_encoder_changed": bool(result["diag"]["final_encoder_changed"]),
            "final_classifier_unchanged": bool(result["diag"]["final_classifier_unchanged"]),
        }
        all_step_rows.extend(step_rows)
        all_snap_rows.extend(snap_rows)
        if progress:
            progress(f"{unit} {combo} done")
    index_arrays = _index_npz_for_unit(
        ref_idx, {"UU": f_uu, "G60": f_g60}, p_g60=p_g60,
    )
    index_arrays["starts"] = np.arange(n, dtype=np.int64)
    index_arrays["source_index_sha256"] = np.asarray(sha256_file(old_paths["index"]))
    meta = {
        "schema": "ts18-b-unit-meta-v1", "mode": "formal", "unit": unit,
        "source": src, "target": tgt, "seed": seed,
        "n_windows": n, "frozen_sha256": array_sha256(frozen_old),
        "frozen_rerun_mae": frozen_mae, "frozen_rerun_max_abs": frozen_max,
        "old_index_sha256": sha256_file(old_paths["index"]),
        "old_scores_sha256": sha256_file(old_paths["scores"]),
        "old_scores_full_sha256": cfg["inputs"]["sealed"][unit]["scores"]["sha256"],
        "sealed_nh_feature_ref_sha": expected_nh_ref,
        "recomputed_nh_feature_sha": nh_feature_sha,
        "nh_feature_hash_equal": nh_feature_hash_equal,
        "nh_feature_sha256": nh_feature_sha,
        "static_nh_reference_shift_in_frozen_coords": static_shift,
        "combos": combo_meta,
        "config_sha256": side["config_sha256"],
        "input_device": str(torch.device(device)),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "scores_keys": sorted(scores_out.keys()),
    }
    done = _write_unit_outputs(
        root, "formal", unit, side, cfg,
        scores=scores_out, index_arrays=index_arrays,
        step_rows=all_step_rows, snapshot_rows=all_snap_rows, meta=meta,
    )
    return {"unit": unit, "done": done, "nh_diag": nh_diag, "frozen_rerun_mae": frozen_mae,
            "reuse": {k: v.get("reuse_mae") for k, v in combo_meta.items() if v.get("endpoint_reused")}}


# ---------------------------------------------------------------------------
# Oracle pools and oracle unit


def machine_suffix(target):
    parts = str(target).rsplit("-", 1)
    if len(parts) != 2 or not parts[1].isdigit():
        raise ValueError("bad machine name " + str(target))
    return int(parts[1])


def load_oracle_pool(path, n_windows):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("missing oracle pool file: " + str(path))
    a = np.load(path, allow_pickle=False)
    if a.dtype != np.int64 or a.ndim != 1 or a.size == 0:
        raise ValueError("oracle pool must be non-empty 1-D int64: " + str(path))
    a = np.ascontiguousarray(a, dtype=np.int64)
    if int(a[0]) < 0 or int(a[-1]) >= int(n_windows) or np.any(np.diff(a) <= 0):
        raise ValueError("oracle pool starts must be strictly ascending in [0,N): " + str(path))
    return a, {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size, "size": int(a.size)}


def build_random_pool(target, n_windows, size):
    # Target-level deterministic draw, independent of source and alignment seed.
    if int(size) <= 0 or int(size) > int(n_windows):
        raise ValueError("random pool size must be in [1,N]")
    out = {}
    for r in (1, 2, 3):
        tag = f"ts18-oracle-random-pool-v1|{target}|random{r}"
        h = hashlib.sha256(tag.encode("utf-8")).digest()
        rng = np.random.default_rng(np.random.SeedSequence(np.frombuffer(h, "<u4")))
        p = np.sort(rng.choice(int(n_windows), size=int(size), replace=False)).astype(np.int64)
        out[f"random{r}"] = np.ascontiguousarray(p, dtype=np.int64)
    return out


def oracle_flow_u(f_uu, target, seed, n_windows):
    orig = np.ascontiguousarray(f_uu, dtype=np.int64)
    jitter = np.random.default_rng(int(seed) + machine_suffix(target) * 100000).random(orig.shape)
    if float(jitter.max()) >= 1.0 or float(jitter.min()) < 0.0:
        raise AssertionError("bad TS17 u jitter")
    return (orig.astype(np.int64) + jitter) / float(int(n_windows))


def flow_for_pool(pool_starts, u):
    p = np.ascontiguousarray(pool_starts, dtype=np.int64)
    idx = (u * float(len(p))).astype(np.int64)
    if idx.min() < 0 or idx.max() >= len(p):
        raise ValueError("u mapping out of range")
    return np.ascontiguousarray(p[idx], dtype=np.int64)


def process_oracle_unit(root, cfg, side, unit, device, oracle_dir, progress=None):
    root = Path(root)
    src, tgt, seed_s = unit.split("/")
    seed = int(seed_s[4:])
    proto = load_ts17_protocol(root)
    old_paths = _sealed_unit(root, cfg, unit)
    x_np = load_target_windows(root, cfg, tgt)
    n = int(x_np.shape[0])
    s1_sd = load_source_state(root, cfg, src, seed)
    x_t = torch.from_numpy(x_np).to(device)
    source = make_frozen_source(proto, s1_sd, device)
    idx, old_scores, frozen_old = _load_sealed(old_paths, cfg["inputs"]["sealed"][unit], n)
    align_cfg = cfg["protocol"]["alignment"]
    ref_idx, f_uu, f_g60, p_g60 = _base_indices(idx, n, align_cfg["steps"], align_cfg["batch_size"])
    logits0, frozen_x_feats_np = infer_full_windows(source, x_t, device, int(cfg["protocol"]["alignment"]["eval_batch_size"]))
    frozen_rerun = probability_from_logits(logits0)
    frozen_mae = float(np.abs(frozen_rerun - frozen_old).mean())
    rec_cfg = dict(cfg["protocol"]["recovery"])
    y_t, z_t, nh_diag = recover_nh_p10(source, x_t, seed, device, rec_cfg)
    done_old = read_json(old_paths["done"])
    expected_nh_ref = done_old.get("refs", {}).get("NH")
    nh_feature_sha = nh_diag["nh_reference_feature_sha256"]
    z_np = np.ascontiguousarray(z_t.detach().cpu().numpy(), dtype=np.float32)
    static_shift = feature_shift_np(z_np, frozen_x_feats_np)
    pool_path = Path(oracle_dir) / (tgt + ".npy")
    normal_starts, normal_meta = load_oracle_pool(pool_path, n)
    size = int(normal_starts.size)
    pools = {"normal": normal_starts}
    pools.update(build_random_pool(tgt, n, size))
    pool_metas = {"normal": normal_meta}
    for r in (1, 2, 3):
        p = pools[f"random{r}"]
        pool_metas[f"random{r}"] = {
            "size": int(p.size), "sha256": array_sha256(p), "target_level": True,
            "sampling": "deterministic permutation of full N, equal size to normal; target only",
        }
    if not all(int(v.size) == size for v in pools.values()):
        raise AssertionError("oracle random pool size mismatch")
    if len({array_sha256(v) for v in pools.values()}) != 4:
        raise AssertionError("oracle pools are not distinct")
    u = oracle_flow_u(f_uu, tgt, seed, n)
    flows = {k: flow_for_pool(v, u) for k, v in pools.items()}
    if not np.array_equal(flows["normal"], flows["normal"]):
        raise AssertionError("unreachable")
    scores_out = {"Frozen": frozen_old}
    scores_out["Frozen_rerun"] = np.ascontiguousarray(frozen_rerun, dtype=np.float32)
    all_step_rows = []
    all_snap_rows = []
    combo_meta = {}
    ref_windows = y_t
    frozen_ref_t = z_t.detach()
    for align in ALIGNS:
        for pool in ORACLE_POOLS:
            combo = f"NH_P10_{align}_{pool}"
            target_idx = flows[pool]
            labels = {
                "unit": unit, "source": src, "target": tgt, "seed": seed,
                "combo": combo, "ref_input": "NH_P10", "alignment": align, "pool": pool,
            }
            settings = {
                "steps": int(align_cfg["steps"]), "batch_size": int(align_cfg["batch_size"]),
                "lr": float(align_cfg["lr"]), "sigmas": list(align_cfg["sigmas"]),
                "eval_batch_size": int(align_cfg["eval_batch_size"]),
                "snapshots": list(cfg["formal"].get("snapshots", cfg["snapshots"])),

            }
            result = run_alignment(
                proto, s1_sd, x_t, ref_windows, frozen_ref_t, ref_idx, target_idx,
                align, device=device, ref_is_raw=False,
                frozen_scores_np=frozen_old, frozen_x_feats_np=frozen_x_feats_np,
                frozen_ref_feats_np=z_np, labels=labels, settings=settings,
                static_nh_shift=static_shift,
            )
            for step in cfg["formal"].get("snapshots", cfg["snapshots"]):
                arr = result["scores_by_step"][int(step)]
                if int(step) == 0:
                    arr = frozen_old
                scores_out[f"{combo}__step{int(step):03d}"] = np.ascontiguousarray(arr, dtype=np.float32)
            s0_mae = float(np.abs(result["scores_by_step"][0] - frozen_old).mean())
            step_rows = result["steps"]
            snap_rows = result["snapshots"]
            combo_meta[combo] = {
                **labels, "s0_rerun_mae": s0_mae, "target_pool_size": int(pools[pool].size),
                "target_pool_sha256": array_sha256(pools[pool]),
                "target_flow_sha256": array_sha256(flows[pool]),
                "n_steps": len(step_rows), "n_snapshots": len(snap_rows),
                "grad_min": float(min(r["grad_norm"] for r in step_rows)),
                "grad_first": float(step_rows[0]["grad_norm"]),
                "grad_last": float(step_rows[-1]["grad_norm"]),
                "grad_steps_zero": int(sum(1 for r in step_rows if r["grad_zero"])),
                "grad_steps_tiny": int(sum(1 for r in step_rows if r["grad_tiny"])),
                "grad_degenerate": bool(any(r["grad_tiny"] for r in step_rows)),
                "grad_steps_small_1e-6": int(sum(1 for r in step_rows if r.get("grad_small_1e-6", r["grad_norm"] <= 1e-6))),
                "grad_steps_small_1e-4": int(sum(1 for r in step_rows if r.get("grad_small_1e-4", r["grad_norm"] <= 1e-4))),
                "grad_degenerate_1e-6": bool(any(r.get("grad_small_1e-6", r["grad_norm"] <= 1e-6) for r in step_rows)),
                "grad_degenerate_1e-4": bool(any(r.get("grad_small_1e-4", r["grad_norm"] <= 1e-4) for r in step_rows)),
                "grad_step0_tiny": bool(snap_rows[0]["grad_tiny"]),
                "ref_requires_grad_steps": int(sum(1 for r in step_rows if r["reference_requires_grad"])),
                "target_requires_grad_steps": int(sum(1 for r in step_rows if r["target_requires_grad"])),
                "classifier_grad_none": bool(all(r["classifier_grad_none"] for r in step_rows)),
                "final_state_dict_digest": result["diag"]["final_state_dict_digest"],
                "final_encoder_changed": bool(result["diag"]["final_encoder_changed"]),
                "final_classifier_unchanged": bool(result["diag"]["final_classifier_unchanged"]),
            }
            all_step_rows.extend(step_rows)
            all_snap_rows.extend(snap_rows)
            if progress:
                progress(f"{unit} {combo} done")
    index_arrays = {
        "starts": np.arange(n, dtype=np.int64),
        "ref": ref_idx,
        "u": np.ascontiguousarray(u, dtype=np.float64),
        "pool_normal": normal_starts,
        "flow_normal": flows["normal"],
    }
    for r in (1, 2, 3):
        index_arrays[f"pool_random{r}"] = pools[f"random{r}"]
        index_arrays[f"flow_random{r}"] = flows[f"random{r}"]
    index_arrays["source_index_sha256"] = np.asarray(sha256_file(old_paths["index"]))
    meta = {
        "schema": "ts18-b-unit-meta-v1", "mode": "oracle", "unit": unit,
        "source": src, "target": tgt, "seed": seed,
        "n_windows": n, "frozen_sha256": array_sha256(frozen_old),
        "frozen_rerun_mae": frozen_mae,
        "old_index_sha256": sha256_file(old_paths["index"]),
        "old_scores_sha256": sha256_file(old_paths["scores"]),
        "sealed_nh_feature_ref_sha": expected_nh_ref,
        "recomputed_nh_feature_sha": nh_feature_sha,
        "nh_feature_hash_equal": bool(expected_nh_ref == nh_feature_sha),
        "static_nh_reference_shift_in_frozen_coords": static_shift,
        "oracle_pool_dir": str(oracle_dir), "oracle_pool_meta": pool_metas,
        "oracle_reference_stream": "sealed TS17 full-N ref stream unchanged",
        "oracle_target_flow": "TS17 u=(f_UU+jitter)/N mapped into each sorted pool",
        "combos": combo_meta, "config_sha256": side["config_sha256"],
        "input_device": str(torch.device(device)), "torch_version": torch.__version__,
        "numpy_version": np.__version__, "scores_keys": sorted(scores_out.keys()),
    }
    done = _write_unit_outputs(
        root, "oracle", unit, side, cfg,
        scores=scores_out, index_arrays=index_arrays,
        step_rows=all_step_rows, snapshot_rows=all_snap_rows, meta=meta,
    )
    return {"unit": unit, "done": done, "nh_diag": nh_diag, "frozen_rerun_mae": frozen_mae}


# ---------------------------------------------------------------------------
# Sealing and archives


def finalize_mode(root, mode, cfg, side, extra_summary=None):
    root = Path(root)
    base = root / mode
    units = list(cfg["units"])
    if not all(unit_is_done(root, mode, u, cfg, side) for u in units):
        missing = [u for u in units if not unit_is_done(root, mode, u, cfg, side)]
        raise RuntimeError("cannot seal incomplete mode; missing: " + ", ".join(missing))
    trajectory = []
    snapshots = []
    units_meta = {}
    for unit in units:
        d = _unit_paths(root, mode, unit)
        for line in (d / "trajectory.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                trajectory.append(json.loads(line))
        for line in (d / "snapshots.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                snapshots.append(json.loads(line))
        units_meta[unit] = read_json(d / "meta.json")
    write_jsonl(base / "trajectory.jsonl", trajectory)
    write_jsonl(base / "snapshots.jsonl", snapshots)
    shutil.copyfile(root / "config.json", base / "config.json")
    shutil.copyfile(root / "config_sha256.json", base / "config_sha256.json")
    summary = {
        "schema": "ts18-b-summary-v1", "mode": mode,
        "config_sha256": side["config_sha256"],
        "n_units": len(units), "units": units,
        "n_trajectory_rows": len(trajectory), "n_snapshot_rows": len(snapshots),
        "frozen_rerun_mae": {u: units_meta[u]["frozen_rerun_mae"] for u in units},
        "nh_feature_hash_equal": {u: bool(units_meta[u].get("nh_feature_hash_equal", False)) for u in units},
        "reuse": {
            u: {c: v for c, v in units_meta[u].get("combos", {}).items() if v.get("endpoint_reused")}
            for u in units
        },
        "extra": extra_summary or {},
    }
    write_json(base / "summary.json", summary)
    # Manifest over all files currently in mode tree, excluding seal/manifest.
    files = []
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.name not in ("manifest.json", "_SEAL.json"):
            rel = p.relative_to(base).as_posix()
            files.append(file_entry(base, rel))
    manifest = {
        "schema": "ts18-b-archive-manifest-v1", "mode": mode,
        "config_sha256": side["config_sha256"],
        "n_units": len(units), "trajectory_rows": len(trajectory),
        "snapshot_rows": len(snapshots), "files": files,
    }
    write_json(base / "manifest.json", manifest)
    seal = {
        "schema": "ts18-b-archive-seal-v1", "mode": mode,
        "config_sha256": side["config_sha256"],
        "manifest_sha256": sha256_file(base / "manifest.json"),
        "done_units": len(units),
    }
    write_json(base / "_SEAL.json", seal)
    zip_path = root / (mode + ".zip")
    if zip_path.exists():
        zip_path.unlink()
    import zipfile
    with zipfile.ZipFile(zip_path, "w", compression=8, compresslevel=1) as z:
        for p in sorted(base.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(root).as_posix())
    return {"zip": str(zip_path), "sha256": sha256_file(zip_path), "bytes": zip_path.stat().st_size,
            "manifest_sha256": seal["manifest_sha256"]}


def verify_formal_seal(root, cfg, side):
    root = Path(root)
    zp = root / "formal.zip"
    if not zp.is_file():
        raise FileNotFoundError("oracle requires sealed formal.zip; run job.py formal first")
    import zipfile
    with zipfile.ZipFile(zp) as z:
        names = set(z.namelist())
        if "formal/manifest.json" not in names or "formal/_SEAL.json" not in names:
            raise ValueError("formal.zip lacks manifest/seal")
        manifest = json.loads(z.read("formal/manifest.json").decode("utf-8"))
        seal = json.loads(z.read("formal/_SEAL.json").decode("utf-8"))
        if manifest.get("config_sha256") != side["config_sha256"] or seal.get("config_sha256") != side["config_sha256"]:
            raise ValueError("formal seal config hash mismatch")
        if manifest.get("n_units") != len(UNIT_ORDER) or seal.get("done_units") != len(UNIT_ORDER):
            raise ValueError("formal seal unit count mismatch")
    return {"formal_zip_sha256": sha256_file(zp), "manifest_sha256": seal["manifest_sha256"]}


# ---------------------------------------------------------------------------
# Core sealed-input precheck


def _read_state_done(paths):
    return read_json(paths["state"]), read_json(paths["done"])


def precheck_core(root=ROOT):
    """Verify old scores, indices, cache keys and hashes without GPU forward."""
    root = Path(root)
    cfg, side = load_config(root)
    verify_input_files(root, cfg)
    # Verify code hashes against the locked config.
    for rel, want in cfg["code_sha256"].items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != want:
            raise ValueError("code hash mismatch: " + rel)
    proto17 = load_ts17_protocol(root)
    plan17 = root / cfg["reference"]["ts17_plan_path"]
    if sha256_file(plan17) != cfg["reference"]["ts17_plan_sha256"]:
        raise ValueError("TS17 plan hash mismatch")
    ts17_plan_sha = sha256_file(plan17)
    details = []
    for unit in UNIT_ORDER:
        src, tgt, seed_s = unit.split("/")
        seed = int(seed_s[4:])
        e = cfg["inputs"]["sealed"][unit]
        paths = _sealed_unit(root, cfg, unit)
        state, done = _read_state_done(paths)
        # Cache/identity key review.
        if state.get("route") != unit:
            raise ValueError("state route mismatch: " + unit)
        if state.get("plan") != ts17_plan_sha:
            raise ValueError("state plan hash mismatch: " + unit)
        source_entry = cfg["inputs"]["sources"][src][str(seed)]
        target_entry = cfg["inputs"]["targets"][tgt]
        if state.get("source") != source_entry["sha256"]:
            raise ValueError("state source hash mismatch: " + unit)
        if state.get("target") != target_entry["sha256"]:
            raise ValueError("state target hash mismatch: " + unit)
        if done.get("files", {}) != {k: e[k]["sha256"] for k in ("state", "index", "scores")}:
            # done.json keys are file basenames state.json/index.npz/scores.npz
            want = {"state.json": e["state"]["sha256"], "index.npz": e["index"]["sha256"], "scores.npz": e["scores"]["sha256"]}
            if done.get("files", {}) != want:
                raise ValueError("done file hash set mismatch: " + unit)
        if "refs" not in done or "NH" not in done["refs"]:
            raise ValueError("done refs/NH missing: " + unit)
        # Scores/index contract.
        target_n = int(target_entry["n_windows"])
        idx, scores, frozen = _load_sealed(paths, e, target_n)
        for key in ("NH_UU", "NH_G60"):
            if key not in scores.files:
                raise KeyError("sealed score key missing: " + unit + " " + key)
            a = np.asarray(scores[key])
            if a.shape != (target_n,) or a.dtype != np.float32 or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
                raise ValueError("sealed score contract mismatch: " + unit + " " + key)
        # Exact TS3 alignment streams and G60 u-mapping replay.
        samp = P17.build_sampling(target_n, tgt, seed, proto17)
        want_ref = np.ascontiguousarray(samp["alignment_ref_idx"].astype(np.int64))
        want_uu = np.ascontiguousarray(samp["alignment_orig_idx"].astype(np.int64))
        ref = np.asarray(idx["ref"], dtype=np.int64)
        f_uu = np.asarray(idx["f_UU"], dtype=np.int64)
        f_g60 = np.asarray(idx["f_G60"], dtype=np.int64)
        if not np.array_equal(ref, want_ref) or not np.array_equal(f_uu, want_uu):
            raise ValueError("sealed TS3 stream replay mismatch: " + unit)
        if not np.array_equal(np.asarray(idx["p_UU"], dtype=np.int64), np.arange(target_n, dtype=np.int64)):
            raise ValueError("sealed p_UU mismatch: " + unit)
        p_g60 = np.ascontiguousarray(idx["p_G60"], dtype=np.int64)
        u = (want_uu.astype(np.int64) + np.random.default_rng(seed + machine_suffix(tgt) * 100000).random((200, 128))) / float(target_n)
        want_g60 = np.ascontiguousarray(p_g60[(u * len(p_g60)).astype(np.int64)], dtype=np.int64)
        if not np.array_equal(f_g60, want_g60):
            raise ValueError("sealed G60 flow replay mismatch: " + unit)
        if not np.isin(f_uu, np.arange(target_n)).all() or not np.isin(f_g60, p_g60).all():
            raise ValueError("sealed flow range mismatch: " + unit)
        details.append({
            "unit": unit, "n_windows": target_n,
            "done_files_ok": True, "cache_keys_ok": True,
            "index_ts3_ref_ok": True, "index_ts3_uu_ok": True, "index_g60_u_map_ok": True,
            "scores_contract_ok": True, "frozen_index_scores_equal": True,
            "independent_ref_uu": not np.array_equal(ref, f_uu),
        })
    return {
        "schema": "ts18-b-precheck-core-v1", "ok": True,
        "n_units": len(details), "units": details,
        "config_sha256": side["config_sha256"],
        "ts17_plan_sha256": ts17_plan_sha,
        "old_scores_keys": ["Frozen", "NH_UU", "NH_G60"],
    }


__all__ = [name for name in globals() if not name.startswith("_")]


#!/usr/bin/env python3
"""TS18 source-only S1 training entry.

Reuses the TS1 S1 protocol exactly, but supports per-source, per-seed runs and
writes pure state_dict weights plus JSON metadata only. Target data/labels are
never read by this program.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from model import build_model, load_model_checkpoint
from protocol import (
    ROOT, canonical_sha256, file_sha256, load_config, load_pure_state_dict_file,
    sha256_i64, source_standardize, source_standardizer, source_trainval_eligibility,
    state_dict_digest, verify_cloud_source, window_labels, window_view, write_json,
)

STAGE_S1 = "S1"


class SourceIneligibleError(RuntimeError):
    pass


def set_tf32():
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rel(root, path):
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def rid(source, seed):
    return "s1_%s_seed%d" % (str(source), int(seed))


def run_dir(root, source, seed):
    return Path(root) / "outputs" / "s1" / str(source) / ("seed" + str(int(seed)))


def ensure_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for TS18 S1 training; local verification does not start training")
    set_tf32()


def load_training_data(root, cfg, source):
    root = Path(root)
    source = str(source)
    if source not in cfg["sources"]:
        raise ValueError("unknown source: " + source)
    entry = verify_cloud_source(root, cfg, source)
    data_root = root / "cloud_data"
    seq = np.load(data_root / entry["sequence_path"], allow_pickle=False)
    labels = np.load(data_root / entry["labels_path"], allow_pickle=False)
    b = [int(x) for x in cfg["sources"][source]["split_bounds_points"]]
    if [int(x) for x in entry["split_bounds_points"]] != b:
        raise ValueError("source bounds mismatch in manifest")
    if seq.ndim != 2 or seq.shape[1] != int(cfg["model"]["input_channels"]):
        raise ValueError("bad source sequence shape")
    if seq.shape[0] != b[3] or labels.shape != (b[2],):
        raise ValueError("source sequence/labels do not match source bounds or trainval-only length")
    if not np.isfinite(seq).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("bad source values/labels")
    eligibility = source_trainval_eligibility(seq, labels, b, channels=int(seq.shape[1]))
    if bool(entry.get("eligible")) != bool(eligibility["eligible"]):
        raise ValueError("cloud manifest eligibility disagrees with recomputed source eligibility")
    if entry.get("train_window_counts") != eligibility["window_counts"].get("train") or entry.get("val_window_counts") != eligibility["window_counts"].get("val"):
        raise ValueError("cloud manifest window counts disagree with recomputed counts")
    if not eligibility["eligible"]:
        raise SourceIneligibleError("SOURCE INELIGIBLE %s: %s" % (source, "; ".join(eligibility["reasons"])))

    mean, std = source_standardizer(seq, b)
    z = source_standardize(seq, mean, std)
    train_raw, val_raw = z[b[0]:b[1]], z[b[1]:b[2]]
    train_w = window_view(train_raw)
    val_w = window_view(val_raw)
    train_y = window_labels(labels[b[0]:b[1]])
    val_y = window_labels(labels[b[1]:b[2]])
    if train_w.shape[0] != (b[1] - b[0]) - int(cfg["data"]["window"]):
        raise ValueError("unexpected source train window count")
    if val_w.shape[0] != (b[2] - b[1]) - int(cfg["data"]["window"]):
        raise ValueError("unexpected source val window count")
    if train_y.shape != (train_w.shape[0],) or val_y.shape != (val_w.shape[0],):
        raise ValueError("window label shape mismatch")
    return dict(
        source=source, entry=entry, sequence=seq, labels=labels, mean=mean, std=std, z=z,
        train_windows=train_w, val_windows=val_w, train_labels=train_y, val_labels=val_y,
        num_inputs=int(seq.shape[1]), bounds=b,
        train_class_counts=[int((train_y == 0).sum()), int((train_y == 1).sum())],
        val_class_counts=[int((val_y == 0).sum()), int((val_y == 1).sum())],
    )


def epoch_orders(seed, n, epochs):
    rows = []
    for epoch in range(1, int(epochs) + 1):
        g = torch.Generator(device="cpu").manual_seed(int(seed) * 1000 + int(epoch))
        p = torch.randperm(int(n), generator=g, dtype=torch.int64).numpy()
        rows.append(p)
    return np.stack(rows, axis=0)


def order_info(seed, n, epochs, cfg):
    orders = epoch_orders(seed, n, epochs)
    per = [sha256_i64(orders[i]) for i in range(orders.shape[0])]
    bs = int(cfg["optimization"]["batch_size"])
    return orders, {
        "seed": int(seed),
        "n": int(n),
        "epochs": int(orders.shape[0]),
        "schedule": "torch.Generator(device='cpu').manual_seed(seed*1000+epoch); torch.randperm(n, dtype=int64)",
        "per_epoch_sha256": per,
        "aggregate_sha256": canonical_sha256({"per_epoch_sha256": per}),
        "batch_size": bs,
        "batches_per_epoch": int(math.ceil(n / bs)),
        "last_batch_size": int(n % bs) or bs,
    }


def predict_logits(model, windows, labels, device, batch=256):
    model.eval()
    parts = []
    with torch.no_grad():
        for s in range(0, len(windows), int(batch)):
            x = torch.from_numpy(np.ascontiguousarray(windows[s:s + batch], dtype=np.float32)).to(device)
            logits = model(x)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite logits during validation")
            parts.append(logits.detach().to(device="cpu", dtype=torch.float32).numpy())
    out = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
    if out.shape != (len(windows), int(model.classifier.out_features)):
        raise AssertionError("logit shape mismatch")
    return out


def metrics_from_logits(logits, labels):
    """Binary source-validation metrics using TS1 S1 definitions."""
    logits = np.asarray(logits, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    logits_t = torch.from_numpy(logits)
    probs = torch.softmax(logits_t, dim=1).numpy()
    score = probs[:, -1].astype(np.float64)
    ap = float(average_precision_score(y, score))
    auroc = float(roc_auc_score(y, score))
    binary_logit = logits_t[:, -1] - torch.logsumexp(logits_t[:, :-1], dim=1)
    val_loss = float(F.binary_cross_entropy_with_logits(binary_logit, torch.from_numpy(y).to(torch.float32)).item())
    if not (math.isfinite(ap) and math.isfinite(auroc) and math.isfinite(val_loss)):
        raise FloatingPointError("non-finite validation metric")
    return dict(val_average_precision=ap, val_auroc=auroc, val_loss=val_loss)


def select_best_epoch(rows):
    if not rows:
        raise ValueError("no epoch records to select from")
    return min(rows, key=lambda r: (-float(r["val_auroc"]), -float(r["val_average_precision"]), int(r["epoch"])))


def train_one_run(root, cfg, data, source, seed):
    root = Path(root)
    source, seed = str(source), int(seed)
    run_id = rid(source, seed)
    rd = run_dir(root, source, seed)
    if rd.exists():
        raise FileExistsError("refusing to overwrite completed/partial run: " + str(rd))
    set_tf32()
    ensure_cuda()
    device = torch.device("cuda")
    rd.mkdir(parents=True)
    epochs = int(cfg["optimization"]["epochs_per_config"])
    bs = int(cfg["optimization"]["batch_size"])
    eval_bs = int(cfg["optimization"]["eval_batch_size"])
    orders, ometa = order_info(seed, len(data["train_windows"]), epochs, cfg)
    seed_all(seed)
    nclasses = int(cfg["model"]["num_classes"])
    model = build_model(data["num_inputs"], nclasses).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["optimization"]["learning_rate"]),
        weight_decay=float(cfg["optimization"]["weight_decay"]),
        betas=tuple(cfg["optimization"]["adam_betas"]),
    )
    train_labels = data["train_labels"]
    if not np.isin(train_labels, np.arange(nclasses)).all():
        raise ValueError("training label outside class range")

    rows = []
    best_state = None
    best_epoch = None
    best_key = None
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = orders[epoch - 1].astype(np.int64, copy=False)
        if perm.shape[0] != len(data["train_windows"]):
            raise ValueError("bad batch permutation")
        total_loss = 0.0
        seen = 0
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            x = torch.from_numpy(np.ascontiguousarray(data["train_windows"][idx], dtype=np.float32)).to(device)
            y = torch.from_numpy(np.asarray(train_labels[idx], dtype=np.int64)).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            n = int(idx.shape[0])
            total_loss += float(loss.detach().item()) * n
            seen += n
        if seen != len(perm):
            raise RuntimeError("training did not visit every window exactly once")
        val_logits = predict_logits(model, data["val_windows"], data["val_labels"], device, eval_bs)
        m = metrics_from_logits(val_logits, data["val_labels"])
        row = dict(epoch=epoch, train_loss=float(total_loss / seen), **m, seconds=float(time.perf_counter() - t0))
        rows.append(row)
        key = (-m["val_auroc"], -m["val_average_precision"], epoch)
        if best_key is None or key < best_key:
            best_key = key
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print("%s epoch %02d/%02d train_loss=%.8f val_loss=%.8f AP=%.8f AUROC=%.8f%s" % (
            run_id, epoch, epochs, row["train_loss"], row["val_loss"], row["val_average_precision"], row["val_auroc"],
            " *best" if best_epoch == epoch else ""), flush=True)

    if best_state is None or best_epoch is None:
        raise RuntimeError("no best epoch")
    best = select_best_epoch(rows)
    if int(best["epoch"]) != int(best_epoch):
        raise RuntimeError("best epoch bookkeeping mismatch")
    epochs_path = rd / "epochs.json"
    write_json(epochs_path, rows)

    # Pure state_dict only: no wrapper dict, metadata, optimizer state, or order arrays.
    model_path = rd / "model.pt"
    tmp = rd / "model.pt.tmp"
    torch.save(best_state, tmp)
    os.replace(tmp, model_path)
    reloaded, reloaded_state = load_model_checkpoint(model_path, data["num_inputs"], nclasses)
    for k, v in best_state.items():
        if not torch.equal(v, reloaded.state_dict()[k].detach().cpu()) or not torch.equal(v, reloaded_state[k].detach().cpu()):
            raise RuntimeError("saved checkpoint does not round-trip: " + k)
    if state_dict_digest(best_state) != state_dict_digest(reloaded_state):
        raise RuntimeError("saved checkpoint state_dict digest mismatch")

    b = data["bounds"]
    cfg_path = root / "config.json"
    meta = dict(
        schema="ts18-s1-run-v1",
        experiment="TS18",
        run_id=run_id,
        source=source,
        stage=STAGE_S1,
        seed=seed,
        classes=int(nclasses),
        normal_class_count=int(nclasses - 1),
        anomaly_index=int(nclasses - 1),
        split_bounds_points=[int(x) for x in b],
        source_points=int(len(data["sequence"])),
        split_points={"train": int(b[1] - b[0]), "val": int(b[2] - b[1]), "test": int(b[3] - b[2])},
        window=int(cfg["data"]["window"]),
        train_windows=int(len(data["train_windows"])),
        val_windows=int(len(data["val_windows"])),
        train_class_counts=[int(x) for x in data["train_class_counts"]],
        val_class_counts=[int(x) for x in data["val_class_counts"]],
        epochs=epochs,
        selected_epoch=int(best_epoch),
        selection_rule="max val_auroc, then max val_average_precision, then earliest epoch",
        val_average_precision=float(best["val_average_precision"]),
        val_auroc=float(best["val_auroc"]),
        val_loss=float(best["val_loss"]),
        checkpoint_path=rel(root, model_path),
        checkpoint_format="pure_state_dict",
        checkpoint_bytes=int(model_path.stat().st_size),
        checkpoint_sha256=file_sha256(model_path),
        state_dict_digest=state_dict_digest(reloaded_state),
        epochs_path=rel(root, epochs_path),
        epochs_sha256=file_sha256(epochs_path),
        order_schedule=ometa["schedule"],
        order_per_epoch_sha256=ometa["per_epoch_sha256"],
        order_aggregate_sha256=ometa["aggregate_sha256"],
        batches_per_epoch=ometa["batches_per_epoch"],
        last_batch_size=ometa["last_batch_size"],
        initialization="scratch",
        encoder_parent=None,
        training_label_source="source_train_window_binary",
        optimizer=cfg["optimization"]["optimizer"],
        learning_rate=float(cfg["optimization"]["learning_rate"]),
        weight_decay=float(cfg["optimization"]["weight_decay"]),
        adam_betas=[float(x) for x in cfg["optimization"]["adam_betas"]],
        batch_size=bs,
        eval_batch_size=eval_bs,
        config_file_sha256=file_sha256(cfg_path),
        config_canonical_sha256=canonical_sha256(cfg),
        source_sequence_sha256=data["entry"]["sequence_sha256"],
        source_trainval_labels_sha256=data["entry"]["labels_sha256"],
        completed=True,
    )
    write_json(rd / "run.json", meta)
    print("saved " + str(model_path) + " sha256=" + meta["checkpoint_sha256"], flush=True)
    return meta


def cmd_s1(root, cfg, source, seed=None):
    source = str(source)
    if source not in cfg["sources"]:
        raise ValueError("unknown source: " + source)
    data = load_training_data(root, cfg, source)
    ensure_cuda()
    seeds = [int(seed)] if seed is not None else [int(s) for s in cfg["seeds"]]
    for s in seeds:
        if run_dir(root, source, s).exists():
            raise FileExistsError("refusing to overwrite completed/partial run: " + str(run_dir(root, source, s)))
    for s in seeds:
        train_one_run(root, cfg, data, source, s)


def main(argv=None):
    root = Path(__file__).resolve().parent
    cfg = load_config(root)
    ap = argparse.ArgumentParser(description="TS18 source-only S1 training (per source/seed)")
    ap.add_argument("phase", nargs="?", default="s1", choices=["s1"])
    ap.add_argument("--source", required=True, choices=[str(x) for x in cfg["source_order"]])
    ap.add_argument("--seed", type=int, default=None, choices=[int(x) for x in cfg["seeds"]])
    args = ap.parse_args(argv)
    try:
        cmd_s1(root, cfg, args.source, args.seed)
    except SourceIneligibleError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

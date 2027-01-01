#!/usr/bin/env python3
"""CPU-only independent validation of TS18 A selected-source preparation and
TS17/source protocol. Reads only the selected source and its train+val labels.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from model import build_model
from protocol import (canonical_sha256, file_sha256, load_config, load_pure_state_dict_file,
                      source_standardize, source_standardizer, source_trainval_eligibility,
                      state_dict_digest, verify_cloud_source, window_labels, window_view)
from screen import read_label_prefix, segment_stats, split_bounds
from train import (epoch_orders, load_training_data, metrics_from_logits, order_info, select_best_epoch)

ROOT = Path(__file__).resolve().parent
SMD = Path("D:/Datasets/DACAD/SMD")
LABEL = Path("D:/Datasets/DACAD/SMD_label")
CHECKS = []


def check(cond, label, detail=None):
    CHECKS.append({"check": label, "passed": bool(cond), "detail": detail})
    if not cond:
        raise AssertionError(label + ": " + repr(detail))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    cfg = load_config(ROOT)
    source = str(cfg["selected_source"])
    check(cfg["schema"] == "ts18-source-s1-config-v1", "config schema")
    check(cfg["source_order"] == [source] and list(cfg["sources"]) == [source], "single locked source")
    check([int(s) for s in cfg["seeds"]] == [42, 1234, 2026], "seed list")
    check(cfg["data"]["window"] == 100 and cfg["model"]["input_channels"] == 38, "window/channel constants")
    check(cfg["model"]["tcn_channels"] == [128, 256, 512] and cfg["model"]["kernel_size"] == 7
          and cfg["model"]["dilation_factor"] == 3 and cfg["model"]["stride"] == 1
          and cfg["model"]["dropout"] == 0.1, "model config equals TS1")
    check(cfg["optimization"]["learning_rate"] == 0.0001 and cfg["optimization"]["weight_decay"] == 0.0001
          and cfg["optimization"]["adam_betas"] == [0.5, 0.99]
          and cfg["optimization"]["batch_size"] == 128 and cfg["optimization"]["eval_batch_size"] == 256
          and cfg["optimization"]["epochs_per_config"] == 20 and cfg["optimization"]["drop_last"] is False,
          "optimization config equals TS17/source (TS1)")
    check(cfg["selection"]["fields"] == ["val_auroc", "val_average_precision", "epoch"]
          and "AUROC" in cfg["selection"]["within_run"], "configured AUROC-first selection metadata")
    check(file_sha256(ROOT / "tcn_no_norm.py") == "05db7a4c7004ad4ced610430b561b9325187ae248b0e2bd2965b58b4a826c092",
          "TCN byte-identical to TS1")
    for name in ["protocol.py", "model.py", "tcn_no_norm.py", "train.py", "screen.py", "select_source.py", "local_validate.py"]:
        compile((ROOT / name).read_text(encoding="utf-8"), str(ROOT / name), "exec")
    check(True, "source scripts parse")
    cloud = ROOT / "cloud_data"
    names = sorted(p.relative_to(cloud).as_posix() for p in cloud.rglob("*") if p.is_file())
    check(names == sorted(["manifest.json", source + "/source_sequence.npy", source + "/source_trainval_labels.npy"]),
          "cloud_data strict selected-source allowlist", names)
    check(not any("target" in n.lower() or "test" in n.lower() for n in names), "no target/test files in cloud_data")
    man = json.loads((cloud / "manifest.json").read_text(encoding="utf-8"))
    check(man["schema"] == "ts18-source-cloud-data-v1" and list(man["sources"]) == [source], "manifest schema/source")
    check(not (ROOT / "outputs").exists(), "no local training outputs")
    bounds = [int(x) for x in cfg["sources"][source]["split_bounds_points"]]
    raw_seq = np.asarray(np.loadtxt(SMD / (source + ".txt"), delimiter=","), dtype=np.float64)
    check(raw_seq.ndim == 2 and raw_seq.shape[1] == 38 and np.isfinite(raw_seq).all(), "selected source sequence valid")
    check(bounds == split_bounds(len(raw_seq)) == [0, int(len(raw_seq) * .70), int(len(raw_seq) * .85), len(raw_seq)],
          "TS1 70/85 chronological split bounds", bounds)
    raw_y = read_label_prefix(LABEL / (source + ".txt"), bounds[2])
    check(raw_y.shape == (bounds[2],) and np.isin(raw_y, (0, 1)).all(), "selected source trainval label prefix only")
    seq_cloud = np.load(cloud / source / "source_sequence.npy")
    y_cloud = np.load(cloud / source / "source_trainval_labels.npy")
    check(seq_cloud.shape == raw_seq.shape and seq_cloud.dtype == np.float64 and np.array_equal(seq_cloud, raw_seq),
          "cloud sequence equals raw selected source sequence")
    check(y_cloud.shape == (bounds[2],) and y_cloud.dtype == np.int64 and np.array_equal(y_cloud, raw_y),
          "cloud labels are exact train+val prefix [0,b2)")
    train = segment_stats(raw_y[:bounds[1]])
    val = segment_stats(raw_y[bounds[1]:bounds[2]])
    rec = json.loads((ROOT / "screening" / (source + ".json")).read_text(encoding="utf-8"))
    check(rec["split_bounds_points"] == bounds and rec["train"] == train and rec["val"] == val,
          "screening audit matches independent train/val window/event counts")
    entry = man["sources"][source]
    check(entry["train_window_counts"] == {"windows": train["windows"], "normal": train["window_normal"], "anomaly": train["window_anomaly"]}
          and entry["val_window_counts"] == {"windows": val["windows"], "normal": val["window_normal"], "anomaly": val["window_anomaly"]},
          "manifest window counts match")
    check(entry["train_anomaly_events"] == train["anomaly_events"] and entry["val_anomaly_events"] == val["anomaly_events"],
          "manifest anomaly event counts match")
    check(train["window_normal"] > 0 and train["window_anomaly"] > 0 and val["window_normal"] > 0 and val["window_anomaly"] > 0,
          "selected source train and val both classes")
    check(train["anomaly_events"] >= 1 and val["anomaly_events"] >= 1, "positive anomaly events in train and val")
    # Independent window/standardization recompute.
    for label, y in (("train", raw_y[:bounds[1]]), ("val", raw_y[bounds[1]:bounds[2]])):
        conv = (np.convolve(y, np.ones(100, dtype=np.int64), "valid")[:len(y) - 100] > 0).astype(np.int64)
        check(np.array_equal(conv, window_labels(y)), "independent %s window labels (convolve vs sliding)" % label)
        check(conv.size == len(y) - 100, "%s window count len-100" % label)
    mean, std = source_standardizer(raw_seq, bounds)
    emean = raw_seq[:bounds[1]].mean(axis=0)
    estd = raw_seq[:bounds[1]].std(axis=0)
    estd = np.where(estd == 0.0, 1.0, estd)
    check(np.array_equal(mean, emean) and np.array_equal(std, estd), "source standardizer train-only formula")
    z = source_standardize(raw_seq, mean, std)
    check(z.dtype == np.float32 and np.array_equal(z, ((raw_seq - emean) / estd).astype(np.float32)) and np.isfinite(z).all(),
          "source standardization independent recompute")
    v = window_view(z[:bounds[1]])
    check(v.shape == (bounds[1] - bounds[0] - 100, 100, 38), "train standardized window tensor shape")
    check(np.array_equal(v[0], z[0:100]) and np.array_equal(v[-1], z[bounds[1] - 101:bounds[1] - 1]), "window slice endpoints")
    verify_cloud_source(ROOT, cfg, source)
    data = load_training_data(ROOT, cfg, source)
    check(data["train_windows"].shape == (train["windows"], 100, 38) and data["val_windows"].shape == (val["windows"], 100, 38),
          "load_training_data train/val window shapes")
    check(data["train_class_counts"] == [train["window_normal"], train["window_anomaly"]]
          and data["val_class_counts"] == [val["window_normal"], val["window_anomaly"]], "loaded class counts")
    # Exact AUROC-first selection (the sole protocol change).
    rows = [
        {"epoch": 1, "val_auroc": 0.90, "val_average_precision": 0.70},
        {"epoch": 2, "val_auroc": 0.90, "val_average_precision": 0.80},
        {"epoch": 3, "val_auroc": 0.89, "val_average_precision": 0.99},
    ]
    check(int(select_best_epoch(rows)["epoch"]) == 2, "selection: AUROC first, AP tie-break (beats higher AP lower AUROC)")
    rows2 = [
        {"epoch": 5, "val_auroc": 0.80, "val_average_precision": 0.90},
        {"epoch": 2, "val_auroc": 0.80, "val_average_precision": 0.90},
        {"epoch": 1, "val_auroc": 0.79, "val_average_precision": 0.99},
    ]
    check(int(select_best_epoch(rows2)["epoch"]) == 2, "selection: exact AUROC/AP ties use earliest epoch")
    old_first = min(rows, key=lambda r: (-r["val_average_precision"], -r["val_auroc"], r["epoch"]))
    check(int(old_first["epoch"]) == 3 and int(select_best_epoch(rows)["epoch"]) == 2,
          "explicit change versus historical AP-first verified on same rows")
    # Training order protocol.
    for seed in cfg["seeds"]:
        orders, meta = order_info(int(seed), train["windows"], 20, cfg)
        check(orders.shape == (20, train["windows"]) and orders.dtype == np.int64, "seed%d order shape" % seed)
        check(all(len(np.unique(orders[i])) == train["windows"] and int(orders[i].min()) == 0 and int(orders[i].max()) == train["windows"] - 1 for i in range(20)),
              "seed%d each epoch visits every train window once" % seed)
        check(meta["batches_per_epoch"] == (train["windows"] + 127) // 128 and meta["last_batch_size"] == (train["windows"] % 128 or 128),
              "seed%d batch count keeps last short batch" % seed)
        if int(seed) == 42:
            check(np.array_equal(orders, epoch_orders(int(seed), train["windows"], 20)), "seed42 order deterministic")
    # Model forward and pure state_dict compatibility with TS5_v2 run5/TS3 model.
    torch.manual_seed(42)
    cpu_model = build_model(38, 2)
    cpu_model.eval()
    rng = np.random.RandomState(7)
    x = torch.from_numpy(rng.normal(size=(4, 100, 38)).astype(np.float32))
    with torch.no_grad():
        h = cpu_model.encode(x)
        logits = cpu_model(x)
    check(tuple(h.shape) == (4, 512) and tuple(logits.shape) == (4, 2), "model encode/logits shapes")
    check(float(torch.max(torch.abs(h.norm(dim=1) - 1.0))) <= 2e-5, "encoder L2 unit norm")
    check(bool(torch.isfinite(logits).all()) and torch.allclose(logits, cpu_model.classifier(h), atol=1e-6, rtol=0),
          "forward equals classifier on unit features")
    sd = {k: v.detach().cpu().clone() for k, v in cpu_model.state_dict().items()}
    ts3_model = load_module("ts18_ts3_model_ref", ROOT.parent / "bundle" / "ts3_model.py")
    ts3_protocol = load_module("ts18_ts3_protocol_ref", ROOT.parent / "bundle" / "ts3_protocol.py")
    run5 = load_module("ts18_run5_ref", ROOT.parent / "run5.py")
    proto = json.loads((ROOT.parent / "bundle" / "protocol_template.json").read_text(encoding="utf-8"))
    ref = ts3_model.build_model(proto)
    check(set(sd) == set(ref.state_dict()) and len(sd) == 32 and all(torch.is_tensor(v) for v in sd.values()),
          "pure tensor state_dict matches TS3/run5 architecture (32 keys)")
    run5.P = ts3_protocol
    run5.TS3Model = ts3_model
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model.pt"
        torch.save(sd, p)
        loaded = load_pure_state_dict_file(p)
        check(all(torch.is_tensor(v) for v in loaded.values()) and state_dict_digest(loaded) == state_dict_digest(sd),
              "pure model.pt round-trip digest")
        m2 = run5.make_s1_model(proto, loaded, "cpu")
        with torch.no_grad():
            out2 = m2(x)
        check(torch.allclose(out2, logits, atol=1e-6, rtol=0) and m2.training is False
              and all(not p.requires_grad for p in m2.parameters()), "run5.make_s1_model loads pure weights and reproduces forward")
        wrapped = Path(td) / "wrapped.pt"
        torch.save({"state_dict": sd}, wrapped)
        rejected = False
        try:
            load_pure_state_dict_file(wrapped)
        except ValueError:
            rejected = True
        check(rejected, "metadata wrapper checkpoint rejected")
    # Historical reuse audit: TS17 code unchanged except explicit selection rule.
    ts17 = ROOT.parents[2] / "TS17"
    if ts17.is_dir():
        same = ["model.py", "tcn_no_norm.py"]
        for f in same:
            check(file_sha256(ROOT / f) == file_sha256(ts17 / "source" / f), "byte-identical to TS17/source: " + f)
        for f in ["run5.py", "engine.py", "recovery.py", "base9.py", "protocol.py", "align/bank.py", "recover/ops.py"]:
            check(file_sha256(ROOT.parent / f) == file_sha256(ts17 / f), "byte-identical to TS17: " + f)
    report = {
        "schema": "ts18-source-local-validation-v1",
        "all_passed": True, "n_checks": len(CHECKS),
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__, "cuda_used": False, "device": "cpu"},
        "selected_source": source, "bounds": bounds,
        "window_counts": {"train": train, "val": val},
        "anomaly_events": {"train": train["anomaly_events"], "val": val["anomaly_events"]},
        "selection_rule": "max val_auroc, then max val_average_precision, then earliest epoch",
        "target_labels_read": False, "source_test_labels_read": False, "real_training_performed": False,
        "checks": CHECKS,
    }
    (ROOT / "local_validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print("SOURCE LOCAL VALIDATION PASSED n=%d source=%s" % (len(CHECKS), source), flush=True)


if __name__ == "__main__":
    main()

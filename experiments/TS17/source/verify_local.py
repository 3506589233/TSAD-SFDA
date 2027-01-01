#!/usr/bin/env python3
"""Independent CPU-only verification of TS17 source data construction and model forward.

This script reads only the two configured source sequences and labels, prepared
cloud/local data, and import-time model helpers. It never reads target labels.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import build_model, load_model_checkpoint
from protocol import (
    canonical_sha256, file_sha256, load_config, load_pure_state_dict_file,
    source_standardize, source_standardizer, source_trainval_eligibility,
    state_dict_digest, verify_cloud_source, window_labels, window_view, write_json,
)
from train import (
    SourceIneligibleError, epoch_orders, load_training_data, order_info,
    select_best_epoch,
)

ROOT = Path(__file__).resolve().parent
SMD = Path("D:/Datasets/DACAD/SMD")
LABEL = Path("D:/Datasets/DACAD/SMD_label")
TS5_RUN5 = ROOT.parents[1] / "TS5_v2" / "engine" / "run5.py"
TS6_BUNDLE = ROOT.parents[1] / "TS6" / "bundle"
CHECKS = []

EXPECTED = {
    "machine-2-1": {
        "points": 23694,
        "bounds": [0, 16585, 20139, 23694],
        "point_counts": {
            "train": {"points": 16585, "normal": 15980, "anomaly": 605},
            "val": {"points": 3554, "normal": 3410, "anomaly": 144},
            "test": {"points": 3555, "normal": 3134, "anomaly": 421},
        },
        "window_counts": {
            "train": {"windows": 16485, "normal": 15386, "anomaly": 1099},
            "val": {"windows": 3454, "normal": 2914, "anomaly": 540},
            "test": {"windows": 3455, "normal": 2737, "anomaly": 718},
        },
        "zero_std_channels": 5,
        "trainval_eligible": True,
        "last_batch_size": 101,
        "batches_per_epoch": 129,
    },
    "machine-3-1": {
        "points": 28700,
        "bounds": [0, 20090, 24395, 28700],
        "point_counts": {
            "train": {"points": 20090, "normal": 19907, "anomaly": 183},
            "val": {"points": 4305, "normal": 4305, "anomaly": 0},
            "test": {"points": 4305, "normal": 4180, "anomaly": 125},
        },
        "window_counts": {
            "train": {"windows": 19990, "normal": 19510, "anomaly": 480},
            "val": {"windows": 4205, "normal": 4205, "anomaly": 0},
            "test": {"windows": 4205, "normal": 3981, "anomaly": 224},
        },
        "zero_std_channels": 7,
        "trainval_eligible": False,
        "last_batch_size": 22,
        "batches_per_epoch": 157,
    },
}

REQUIRED_META_KEYS = {
    "classes", "normal_class_count", "anomaly_index", "split_bounds_points",
    "selected_epoch", "val_average_precision", "val_auroc", "val_loss",
    "checkpoint_sha256", "epochs_sha256", "state_dict_digest",
    "order_per_epoch_sha256", "order_aggregate_sha256", "completed",
}


def check(condition, label, detail=None):
    CHECKS.append({"check": label, "passed": bool(condition), "detail": detail})
    if not condition:
        raise AssertionError(label + ": " + repr(detail))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def direct_window_labels(y, window=100):
    y = np.asarray(y).reshape(-1)
    n = len(y) - window
    out = np.empty(n, dtype=np.int64)
    for s in range(n):
        out[s] = 1 if np.max(y[s:s + window]) == 1 else 0
    return out


def main():
    cfg = load_config(ROOT)
    check(cfg["source_order"] == ["machine-2-1", "machine-3-1"], "configured source order")
    check([int(s) for s in cfg["seeds"]] == [42, 1234, 2026], "configured seeds")
    check(cfg["data"]["window"] == 100 and cfg["model"]["input_channels"] == 38, "window/channel constants")
    check(cfg["model"]["tcn_channels"] == [128, 256, 512] and cfg["model"]["kernel_size"] == 7
          and cfg["model"]["dilation_factor"] == 3 and cfg["model"]["stride"] == 1
          and cfg["model"]["dropout"] == 0.1, "model config equals TS1")
    check(cfg["optimization"]["learning_rate"] == 0.0001 and cfg["optimization"]["weight_decay"] == 0.0001
          and cfg["optimization"]["adam_betas"] == [0.5, 0.99]
          and cfg["optimization"]["batch_size"] == 128 and cfg["optimization"]["eval_batch_size"] == 256
          and cfg["optimization"]["epochs_per_config"] == 20
          and cfg["optimization"]["drop_last"] is False, "optimization config equals TS1")
    check(cfg["outputs"]["files"] == ["model.pt", "run.json", "epochs.json"], "only pure weights plus metadata files configured")

    scripts = ["protocol.py", "model.py", "tcn_no_norm.py", "prepare_local.py", "train.py", "verify_local.py", "pack_cloud.py"]
    for name in scripts:
        compile((ROOT / name).read_text(encoding="utf-8"), str(ROOT / name), "exec")
    check(True, "all source scripts parse", scripts)
    check(file_sha256(ROOT / "tcn_no_norm.py") == cfg["model"]["tcn_sha256"]
          == "05db7a4c7004ad4ced610430b561b9325187ae248b0e2bd2965b58b4a826c092", "TCN source is byte-identical to TS1")

    cloud = ROOT / "cloud_data"
    private = ROOT / "local_private"
    expected_cloud = {"manifest.json"}
    for source in cfg["source_order"]:
        expected_cloud.add(source + "/source_sequence.npy")
        expected_cloud.add(source + "/source_trainval_labels.npy")
    cloud_names = sorted(p.relative_to(cloud).as_posix() for p in cloud.rglob("*") if p.is_file())
    check(cloud_names == sorted(expected_cloud), "cloud_data exact source-only allowlist", cloud_names)
    check(not any("target" in n.lower() for n in cloud_names), "no target files in cloud_data")
    private_names = sorted(p.relative_to(private).as_posix() for p in private.rglob("*") if p.is_file())
    check(private_names == ["source_test_labels/machine-2-1.npy", "source_test_labels/machine-3-1.npy"],
          "local_private holds only source test labels", private_names)
    check(not (ROOT / "outputs").exists(), "no training outputs produced locally")

    manifest = json.loads((cloud / "manifest.json").read_text(encoding="utf-8"))
    check(manifest["schema"] == "ts17-source-cloud-data-v1", "cloud manifest schema")
    prep = json.loads((ROOT / "local_prep_report.json").read_text(encoding="utf-8"))
    check(prep["config_canonical_sha256"] == canonical_sha256(cfg), "local report config hash")

    loaded_data = {}
    source_report = {}
    for source in cfg["source_order"]:
        exp = EXPECTED[source]
        scfg = cfg["sources"][source]
        raw_seq = np.asarray(np.loadtxt(SMD / scfg["sequence_file"], delimiter=","), dtype=np.float64)
        raw_y = np.asarray(np.loadtxt(LABEL / scfg["label_file"], dtype=np.int64), dtype=np.int64).reshape(-1)
        b = [int(x) for x in scfg["split_bounds_points"]]
        check(len(raw_seq) == exp["points"] and raw_y.shape == (exp["points"],), source + " raw source shapes")
        check(b == exp["bounds"] == [0, int(len(raw_seq) * 0.70), int(len(raw_seq) * 0.85), len(raw_seq)],
              source + " 70/85 chronological split bounds", b)
        cloud_seq = np.load(cloud / source / "source_sequence.npy", allow_pickle=False)
        cloud_y = np.load(cloud / source / "source_trainval_labels.npy", allow_pickle=False)
        private_y = np.load(private / "source_test_labels" / (source + ".npy"), allow_pickle=False)
        check(cloud_seq.shape == raw_seq.shape and cloud_seq.dtype == np.float64 and np.array_equal(cloud_seq, raw_seq),
              source + " cloud sequence equals raw source sequence")
        check(cloud_y.shape == (b[2],) and cloud_y.dtype == np.int64 and np.array_equal(cloud_y, raw_y[:b[2]]),
              source + " cloud labels are exact prefix [0,b2)")
        check(private_y.shape == (b[3] - b[2],) and private_y.dtype == np.int64 and np.array_equal(private_y, raw_y[b[2]:b[3]]),
              source + " local source test labels are exact suffix [b2,b3)")
        check(np.array_equal(np.concatenate([cloud_y, private_y]), raw_y), source + " trainval+local test labels reconstruct source labels")
        check(np.isin(raw_y, (0, 1)).all() and np.isfinite(raw_seq).all(), source + " finite source and binary source labels")

        pc, wc = {}, {}
        for i, name in enumerate(("train", "val", "test")):
            yp = raw_y[b[i]:b[i + 1]]
            ppos = int(yp.sum())
            pc[name] = {"points": int(yp.size), "normal": int(yp.size - ppos), "anomaly": ppos}
            direct = direct_window_labels(yp)
            protocol_l = window_labels(yp)
            wpos = int(direct.sum())
            wc[name] = {"windows": int(direct.size), "normal": int(direct.size - wpos), "anomaly": wpos}
            check(np.array_equal(direct, protocol_l) and protocol_l.dtype == np.int64,
                  source + " independent %s window labels match protocol" % name)
            check(int(direct.size) == (b[i + 1] - b[i]) - 100, source + " %s window count is segment_points-100" % name)
        check(pc == exp["point_counts"], source + " point class counts match independent reference", pc)
        check(wc == exp["window_counts"], source + " window class counts match independent reference", wc)
        check(cloud_y.shape == (b[2],) and not np.array_equal(cloud_y, raw_y), source + " cloud labels exclude source test suffix")

        mean, std = source_standardizer(raw_seq, b)
        raw_train = raw_seq[:b[1]]
        emean = raw_train.mean(axis=0)
        estd = raw_train.std(axis=0)
        estd = np.where(estd == 0.0, 1.0, estd)
        check(np.int64(np.sum(raw_train.std(axis=0) == 0.0)) == exp["zero_std_channels"], source + " zero-variance train channel count")
        check(np.array_equal(mean, emean) and np.array_equal(std, estd), source + " source standardizer independent formula")
        z = source_standardize(raw_seq, mean, std)
        ez = ((raw_seq - emean) / estd).astype(np.float32)
        check(z.dtype == np.float32 and z.shape == raw_seq.shape and np.isfinite(z).all() and np.array_equal(z, ez),
              source + " source standardization independent recompute")
        view = window_view(z)
        check(view.shape == (len(raw_seq) - 100, 100, 38), source + " standardized window tensor shape")
        for s in range(0, len(view), 2048):
            e = min(len(view), s + 2048)
            direct_x = np.stack([z[i:i + 100] for i in range(s, e)], axis=0)
            if not np.array_equal(view[s:e], direct_x):
                raise AssertionError(source + " window content mismatch at chunk " + str(s))
        check(True, source + " all standardized windows independently match direct slices")

        entry = verify_cloud_source(ROOT, cfg, source)
        check(all("test" not in k and "target" not in k for k in entry), source + " cloud manifest exposes no test/target fields")
        check(bool(entry["eligible"]) == exp["trainval_eligible"], source + " manifest eligibility flag")
        check(entry["val_window_counts"] == exp["window_counts"]["val"], source + " manifest val window counts")
        local = prep["sources"][source]
        check(local["window_counts"] == exp["window_counts"] and local["point_counts"] == exp["point_counts"],
              source + " local report independent counts")
        check(local["trainval_eligible"] == exp["trainval_eligible"], source + " local report train/val eligibility")
        if not exp["trainval_eligible"]:
            check(exp["window_counts"]["val"]["anomaly"] == 0 and exp["window_counts"]["val"]["normal"] == 4205,
                  "machine-3-1 original validation set is single-class (4205 normal, 0 anomaly)")
            check(any("val has 0 positive windows" in x for x in local["trainval_ineligible_reasons"]),
                  "machine-3-1 inability to select epoch explicitly recorded locally")
            check("val has 0 positive windows" in str(entry["ineligible_reason"]),
                  "machine-3-1 inability to select epoch explicitly recorded in cloud manifest")
            check(entry["eligible"] is False, "machine-3-1 marked ineligible in cloud manifest")

        try:
            data = load_training_data(ROOT, cfg, source)
            raised = False
            err = None
        except SourceIneligibleError as exc:
            data = None
            raised = True
            err = str(exc)
        if exp["trainval_eligible"]:
            check(not raised and data is not None, source + " passes train data load")
            loaded_data[source] = data
            check(data["train_windows"].shape == (exp["window_counts"]["train"]["windows"], 100, 38)
                  and data["val_windows"].shape == (exp["window_counts"]["val"]["windows"], 100, 38),
                  source + " loaded train/val window shapes")
            check(data["train_class_counts"] == [exp["window_counts"]["train"]["normal"], exp["window_counts"]["train"]["anomaly"]],
                  source + " loaded train class counts")
            check(data["val_class_counts"] == [exp["window_counts"]["val"]["normal"], exp["window_counts"]["val"]["anomaly"]],
                  source + " loaded val class counts")
            check(np.array_equal(data["train_labels"], direct_window_labels(raw_y[b[0]:b[1]]))
                  and np.array_equal(data["val_labels"], direct_window_labels(raw_y[b[1]:b[2]])),
                  source + " loaded train/val labels match independent construction")
        else:
            check(raised and "val has 0 positive windows" in err and "SOURCE INELIGIBLE" in err,
                  source + " training entry refuses before training", err)
        source_report[source] = {
            "points": int(len(raw_seq)), "bounds": b, "point_counts": pc, "window_counts": wc,
            "trainval_eligible": exp["trainval_eligible"],
            "ineligible_reason": entry.get("ineligible_reason"),
            "zero_std_train_channels": exp["zero_std_channels"],
        }

    schedule_report = {}
    for source in cfg["source_order"]:
        n = EXPECTED[source]["window_counts"]["train"]["windows"]
        for seed in cfg["seeds"]:
            orders, meta = order_info(int(seed), n, int(cfg["optimization"]["epochs_per_config"]), cfg)
            check(orders.shape == (20, n) and orders.dtype == np.int64, source + " seed%d order shape" % seed)
            check(all(len(np.unique(orders[i])) == n and int(orders[i].min()) == 0 and int(orders[i].max()) == n - 1
                      for i in range(20)), source + " seed%d orders visit every window once" % seed)
            check(meta["batches_per_epoch"] == EXPECTED[source]["batches_per_epoch"]
                  and meta["last_batch_size"] == EXPECTED[source]["last_batch_size"],
                  source + " seed%d batch counts keep last short batch" % seed)
            if seed == 42:
                orders2 = epoch_orders(int(seed), n, 20)
                check(np.array_equal(orders, orders2) and meta["aggregate_sha256"] == canonical_sha256({"per_epoch_sha256": meta["per_epoch_sha256"]}),
                      source + " seed42 order determinism and aggregate hash")
            schedule_report[source + "_seed" + str(seed)] = {
                "n": n, "epochs": 20, "aggregate_sha256": meta["aggregate_sha256"],
                "batches_per_epoch": meta["batches_per_epoch"], "last_batch_size": meta["last_batch_size"],
            }

    tie_rows = [
        {"epoch": 2, "val_average_precision": 0.8, "val_auroc": 0.9},
        {"epoch": 1, "val_average_precision": 0.8, "val_auroc": 0.9},
        {"epoch": 3, "val_average_precision": 0.8, "val_auroc": 0.8},
        {"epoch": 4, "val_average_precision": 0.9, "val_auroc": 0.7},
    ]
    check(int(select_best_epoch(tie_rows)["epoch"]) == 4, "selection prioritizes AP")
    tie_rows2 = [
        {"epoch": 5, "val_average_precision": 0.8, "val_auroc": 0.9},
        {"epoch": 2, "val_average_precision": 0.8, "val_auroc": 0.9},
        {"epoch": 1, "val_average_precision": 0.8, "val_auroc": 0.8},
    ]
    check(int(select_best_epoch(tie_rows2)["epoch"]) == 2, "selection breaks AP ties by AUROC then earliest epoch")

    ts3_protocol = load_module("ts17_ts3_protocol_ref", TS6_BUNDLE / "ts3_protocol.py")
    ts3_model = load_module("ts17_ts3_model_ref", TS6_BUNDLE / "ts3_model.py")
    run5 = load_module("ts17_ts5v2_run5_ref", TS5_RUN5)
    run5.TS3Model = ts3_model
    with (TS6_BUNDLE / "protocol.json").open("r", encoding="utf-8") as f:
        ts6_protocol = json.load(f)
    check(ts6_protocol["model"]["temporal_conv"]["num_inputs"] == 38
          and ts6_protocol["model"]["num_classes"] == 2, "TS6 reference protocol is 38-channel 2-class")

    torch.manual_seed(42)
    cpu_model = build_model(38, 2)
    cpu_model.eval()
    rng = np.random.RandomState(7)
    x = torch.from_numpy(rng.normal(size=(4, 100, 38)).astype(np.float32))
    with torch.no_grad():
        h = cpu_model.encode(x)
        logits = cpu_model(x)
        logits_from_h = cpu_model.classifier(h)
        real_x = torch.from_numpy(np.ascontiguousarray(loaded_data["machine-2-1"]["train_windows"][:4], dtype=np.float32))
        real_logits = cpu_model(real_x)
    norm_err = float(torch.max(torch.abs(h.norm(dim=1) - 1.0)).item())
    check(tuple(h.shape) == (4, 512) and tuple(logits.shape) == (4, 2), "model encode/logits shapes")
    check(norm_err <= 2e-5, "model encode is L2 unit norm", norm_err)
    check(bool(torch.isfinite(logits).all()) and bool(torch.isfinite(h).all()), "synthetic forward finite")
    check(torch.allclose(logits, logits_from_h, rtol=0, atol=1e-6), "forward equals linear classifier of unit features")
    check(tuple(real_logits.shape) == (4, 2) and bool(torch.isfinite(real_logits).all()), "forward on real standardized source windows finite")

    sd = {k: v.detach().cpu().clone() for k, v in cpu_model.state_dict().items()}
    ref_model = ts3_model.build_model(ts6_protocol)
    check(set(sd) == set(ref_model.state_dict()), "state_dict keys match TS3/run5 make_s1_model architecture")
    check(len(sd) == 32 and all(torch.is_tensor(v) for v in sd.values()), "state_dict is a pure tensor mapping with 32 keys")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "model.pt"
        torch.save(sd, path)
        loaded = load_pure_state_dict_file(path)
        check(all(torch.is_tensor(v) for v in loaded.values()) and state_dict_digest(loaded) == state_dict_digest(sd),
              "pure model.pt round-trips with tensor-only dict and matching digest")
        wrapped = Path(td) / "wrapped.pt"
        torch.save({"schema": "forbidden-wrapper", "state_dict": sd}, wrapped)
        rejected = False
        try:
            load_pure_state_dict_file(wrapped)
        except ValueError:
            rejected = True
        check(rejected, "metadata wrapper checkpoint is rejected")
        own_reload, own_sd = load_model_checkpoint(path, 38, 2)
        own_reload.eval()
        with torch.no_grad():
            own_out = own_reload(x)
        check(torch.allclose(own_out, logits, rtol=0, atol=1e-6), "pure checkpoint reload reproduces forward")
        ref_loaded = run5.make_s1_model(ts6_protocol, loaded, "cpu")
        with torch.no_grad():
            ref_out = ref_loaded(x)
        check(ref_out.shape == (4, 2) and torch.allclose(ref_out, logits, rtol=0, atol=1e-6),
              "TS5_v2 run5.make_s1_model loads pure weights and reproduces forward")
        check(ref_loaded.training is False and all(not p.requires_grad for p in ref_loaded.parameters()),
              "run5.make_s1_model returns frozen eval model")

    opt = torch.optim.Adam(cpu_model.parameters(), lr=1e-4, weight_decay=1e-4, betas=(0.5, 0.99))
    cpu_model.train()
    loss = F.cross_entropy(cpu_model(x), torch.tensor([0, 1, 0, 1], dtype=torch.long))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    check(bool(torch.isfinite(loss)) and all(bool(torch.isfinite(p).all()) for p in cpu_model.parameters()),
          "one synthetic Adam step finite (no real training)")

    report = {
        "schema": "ts17-source-local-validation-v1",
        "all_passed": True,
        "n_checks": len(CHECKS),
        "environment": {
            "python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
            "cuda_used": False, "device": "cpu",
        },
        "sources": source_report,
        "schedules": schedule_report,
        "metadata_required_fields": sorted(REQUIRED_META_KEYS),
        "target_labels_read": False,
        "real_training_performed": False,
        "run5_compat": "pure state_dict loaded by TS5_v2/engine/run5.py make_s1_model (TS6 bundle protocol, 38 inputs, 2 classes)",
        "checks": CHECKS,
        "note": "CPU synthetic/real-source forward checks only; no training and no target labels read.",
    }
    write_json(ROOT / "local_validation.json", report)
    print("LOCAL VALIDATION PASSED n=%d" % len(CHECKS), flush=True)


if __name__ == "__main__":
    main()

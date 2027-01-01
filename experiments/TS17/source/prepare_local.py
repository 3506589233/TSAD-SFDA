#!/usr/bin/env python3
"""Local-only TS17 source data preparation.

Creates cloud_data/ (strict source allowlist) and local_private/ (never upload).
Only configured source labels are read. No target sequence or target label is opened.
Existing output directories are never overwritten.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from protocol import (
    canonical_sha256, file_sha256, load_config, source_trainval_eligibility,
    split_bounds_for_length, window_labels, write_json,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_SMD = Path("D:/Datasets/DACAD/SMD")
DEFAULT_LABEL = Path("D:/Datasets/DACAD/SMD_label")
SPLITS = ("train", "val", "test")


def load_sequence(path):
    return np.asarray(np.loadtxt(path, delimiter=","), dtype=np.float64)


def load_labels(path):
    return np.asarray(np.loadtxt(path, dtype=np.int64), dtype=np.int64).reshape(-1)


def _split_stats(labels, bounds):
    points = {}
    windows = {}
    for i, name in enumerate(SPLITS):
        y = labels[bounds[i]:bounds[i + 1]]
        pos = int(y.sum())
        points[name] = {"points": int(y.size), "normal": int(y.size) - pos, "anomaly": pos}
        wl = window_labels(y)
        wp = int(wl.sum())
        windows[name] = {"windows": int(wl.size), "normal": int(wl.size) - wp, "anomaly": wp}
    return points, windows


def _file_meta(base, path):
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    return {
        "path": path.relative_to(base).as_posix(),
        "sha256": file_sha256(path),
        "bytes": path.stat().st_size,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="TS17 local source-only data preparation")
    ap.add_argument("--smd-dir", default=str(DEFAULT_SMD))
    ap.add_argument("--label-dir", default=str(DEFAULT_LABEL))
    ap.add_argument("--out", default=str(ROOT), help="parent for cloud_data and local_private")
    args = ap.parse_args(argv)
    cfg_path = ROOT / "config.json"
    cfg = load_config(ROOT)
    out = Path(args.out).resolve()
    cloud = out / "cloud_data"
    private = out / "local_private"
    if cloud.exists() or private.exists():
        raise FileExistsError("refusing to overwrite existing cloud_data/local_private under " + str(out))
    smd, lab = Path(args.smd_dir), Path(args.label_dir)
    channels = int(cfg["model"]["input_channels"])
    source_order = [str(s) for s in cfg["source_order"]]
    if set(source_order) != set(cfg["sources"]):
        raise ValueError("config source_order does not match config sources")

    prepared = []
    for source in source_order:
        scfg = cfg["sources"][source]
        bounds = [int(x) for x in scfg["split_bounds_points"]]
        sequence_path = smd / scfg["sequence_file"]
        label_path = lab / scfg["label_file"]
        seq = load_sequence(sequence_path)
        labels = load_labels(label_path)
        if seq.ndim != 2 or seq.shape[1] != channels:
            raise ValueError("bad source sequence shape for %s: %r" % (source, seq.shape))
        if not np.isfinite(seq).all():
            raise ValueError("non-finite source values: " + source)
        if labels.shape != (len(seq),) or not np.isin(labels, (0, 1)).all():
            raise ValueError("bad source labels: " + source)
        expected_bounds = split_bounds_for_length(len(seq))
        if bounds != expected_bounds:
            raise ValueError("source split bounds do not match 70/85%% chronological rule for %s: config=%r expected=%r" % (source, bounds, expected_bounds))
        if not (bounds[0] == 0 and bounds[1] < bounds[2] < bounds[3] == len(seq)):
            raise ValueError("bad source split bounds: " + source)
        trainval = source_trainval_eligibility(seq, labels[:bounds[2]], bounds, channels=channels)
        point_counts, window_counts = _split_stats(labels, bounds)
        test_ok = window_counts["test"]["anomaly"] > 0 and window_counts["test"]["normal"] > 0
        full_reasons = list(trainval["reasons"])
        if not test_ok:
            full_reasons.append("test has 0 %s windows" % ("positive" if window_counts["test"]["anomaly"] == 0 else "negative"))
        prepared.append({
            "source": source, "bounds": bounds, "seq": seq, "labels": labels,
            "trainval": trainval, "point_counts": point_counts, "window_counts": window_counts,
            "test_both_classes": bool(test_ok), "full_eligible": not full_reasons,
            "full_reasons": full_reasons,
        })

    cloud.mkdir(parents=True)
    private.mkdir(parents=True)
    (private / "source_test_labels").mkdir()
    cloud_files = []
    private_files = []
    source_entries = {}
    for item in prepared:
        source = item["source"]
        bounds = item["bounds"]
        sdir = cloud / source
        sdir.mkdir()
        seq_path = sdir / "source_sequence.npy"
        lab_path = sdir / "source_trainval_labels.npy"
        # Truncate BEFORE writing: source test point labels never enter cloud_data.
        np.save(seq_path, np.asarray(item["seq"], dtype=np.float64))
        np.save(lab_path, item["labels"][:bounds[2]].astype(np.int64, copy=True))
        cloud_files.extend([seq_path, lab_path])
        private_path = private / "source_test_labels" / (source + ".npy")
        np.save(private_path, item["labels"][bounds[2]:bounds[3]].astype(np.int64, copy=True))
        private_files.append(private_path)
        smeta = _file_meta(cloud, seq_path)
        lmeta = _file_meta(cloud, lab_path)
        entry = {
            "sequence_path": smeta["path"],
            "sequence_sha256": smeta["sha256"],
            "sequence_bytes": smeta["bytes"],
            "sequence_shape": smeta["shape"],
            "sequence_dtype": smeta["dtype"],
            "labels_path": lmeta["path"],
            "labels_sha256": lmeta["sha256"],
            "labels_bytes": lmeta["bytes"],
            "labels_shape": lmeta["shape"],
            "labels_dtype": lmeta["dtype"],
            "labels_length": int(bounds[2]),
            "split_bounds_points": list(bounds),
            "eligible": bool(item["trainval"]["eligible"]),
            "ineligible_reason": "; ".join(item["trainval"]["reasons"]) or None,
            "train_window_counts": item["trainval"]["window_counts"].get("train"),
            "val_window_counts": item["trainval"]["window_counts"].get("val"),
            "train_point_counts": item["trainval"]["point_counts"].get("train"),
            "val_point_counts": item["trainval"]["point_counts"].get("val"),
        }
        source_entries[source] = entry
        item["cloud_meta"] = [smeta, lmeta]

    manifest_files = [_file_meta(cloud, p) for p in cloud_files]
    manifest = {
        "schema": "ts17-source-cloud-data-v1",
        "allowlist": [
            "configured source full sequences",
            "configured source point labels for train+val only [0,bounds[2]))",
        ],
        "forbidden_not_present": ["source test point labels", "all target sequences and labels"],
        "sources": source_entries,
        "files": manifest_files,
    }
    write_json(cloud / "manifest.json", manifest)

    report_sources = {}
    for item in prepared:
        source = item["source"]
        bounds = item["bounds"]
        report_sources[source] = {
            "source_points": int(len(item["seq"])),
            "split_bounds_points": list(bounds),
            "segment_points": {SPLITS[i]: int(bounds[i + 1] - bounds[i]) for i in range(3)},
            "point_counts": item["point_counts"],
            "window_counts": item["window_counts"],
            "trainval_eligible": bool(item["trainval"]["eligible"]),
            "trainval_ineligible_reasons": list(item["trainval"]["reasons"]),
            "test_both_classes": item["test_both_classes"],
            "full_source_eligible": item["full_eligible"],
            "full_ineligible_reasons": item["full_reasons"],
            "cloud_files": [
                {"source": source, **m} for m in item["cloud_meta"]
            ],
            "private_test_labels": {
                "path": "source_test_labels/" + source + ".npy",
                "sha256": file_sha256(private / "source_test_labels" / (source + ".npy")),
                "bytes": (private / "source_test_labels" / (source + ".npy")).stat().st_size,
                "shape": list(item["labels"][bounds[2]:bounds[3]].shape),
            },
        }
    report = {
        "schema": "ts17-local-prep-report-v1",
        "config_file_sha256": file_sha256(cfg_path),
        "config_canonical_sha256": canonical_sha256(cfg),
        "smd_dir": str(smd),
        "label_dir": str(lab),
        "sources": report_sources,
        "private_files": [
            {"path": p.relative_to(private).as_posix(), "sha256": file_sha256(p),
             "bytes": p.stat().st_size, "shape": list(np.load(p, mmap_mode="r").shape)}
            for p in private_files
        ],
        "note": "cloud_data is the only data directory allowed in the cloud bundle; local_private and local_prep_report.json are never uploaded; no target label was read",
    }
    write_json(out / "local_prep_report.json", report)

    for item in prepared:
        source = item["source"]
        wc = item["window_counts"]
        status = "ELIGIBLE" if item["trainval"]["eligible"] else "INELIGIBLE"
        reason = "; ".join(item["trainval"]["reasons"]) if item["trainval"]["reasons"] else "none"
        print("SOURCE %s %s bounds=%r train_windows=%d val_windows=%d val_anomaly=%d reason=%s" % (
            source, status, item["bounds"], wc["train"]["windows"], wc["val"]["windows"],
            wc["val"]["anomaly"], reason), flush=True)
    print("LOCAL PREP DONE sources=%d cloud_files=%d private_files=%d out=%s" % (
        len(prepared), len(manifest_files), len(private_files), out), flush=True)


if __name__ == "__main__":
    main()

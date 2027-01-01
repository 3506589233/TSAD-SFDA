#!/usr/bin/env python3
"""Isolated source-candidate screen (TS18 A).

Only this script reads candidate point labels, and only the train+val prefix
[0, bounds[2]) needed for source eligibility. It never reads a test suffix or
any target label. Detailed counts go to a private audit JSON; the scheduler
only receives PASS/FAIL through the process exit code.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_SMD = Path("D:/Datasets/DACAD/SMD")
DEFAULT_LABEL = Path("D:/Datasets/DACAD/SMD_label")
WINDOW = 100
CHANNELS = 38


def canonical_json_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def split_bounds(n):
    n = int(n)
    if n <= WINDOW:
        raise ValueError("sequence too short for window 100")
    return [0, int(n * 0.70), int(n * 0.85), n]


def window_labels(segment):
    y = np.asarray(segment, dtype=np.int64).reshape(-1)
    if y.size < WINDOW:
        return np.zeros((0,), dtype=np.int64)
    v = np.lib.stride_tricks.sliding_window_view(y, WINDOW)[:-1].max(axis=1)
    if v.size != y.size - WINDOW:
        raise AssertionError("window count")
    return v.astype(np.int64)


def anomaly_events(y):
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    if y.size == 0:
        return 0
    starts = int(((y == 1) & (np.r_[0, y[:-1]] == 0)).sum())
    return starts


def read_label_prefix(path, length):
    """Read exactly the first `length` point labels; never touch the test suffix."""
    vals = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for _ in range(int(length)):
            line = f.readline()
            if line == "":
                break
            vals.append(int(line.strip()))
    a = np.asarray(vals, dtype=np.int64)
    if a.shape != (int(length),):
        raise ValueError("trainval label prefix too short: %s (%d < %d)" % (path, len(a), int(length)))
    if not np.isin(a, (0, 1)).all():
        raise ValueError("labels outside {0,1}: " + str(path))
    return a


def segment_stats(y):
    pos = int((y == 1).sum())
    wl = window_labels(y)
    wp = int(wl.sum())
    return {
        "points": int(y.size),
        "point_normal": int(y.size - pos),
        "point_anomaly": pos,
        "windows": int(wl.size),
        "window_normal": int(wl.size - wp),
        "window_anomaly": wp,
        "anomaly_events": anomaly_events(y),
    }


def screen(candidate, smd_dir, label_dir, report_path):
    machine = str(candidate)
    if not machine.startswith("machine-3-") or not machine[10:].isdigit():
        raise ValueError("candidate must be a machine-3-* name: " + machine)
    seq_path = Path(smd_dir) / (machine + ".txt")
    lab_path = Path(label_dir) / (machine + ".txt")
    if not seq_path.is_file() or not lab_path.is_file():
        raise FileNotFoundError("missing candidate data: %s / %s" % (seq_path, lab_path))
    seq = np.asarray(np.loadtxt(seq_path, delimiter=","), dtype=np.float64)
    if seq.ndim != 2 or seq.shape[1] != CHANNELS:
        raise ValueError("bad candidate sequence shape: %r" % (seq.shape,))
    if not np.isfinite(seq).all():
        raise ValueError("non-finite candidate sequence")
    bounds = split_bounds(len(seq))
    # Only train+val point labels are read; test suffix [bounds[2]:bounds[3]) stays unopened.
    y = read_label_prefix(lab_path, bounds[2])
    train = segment_stats(y[bounds[0]:bounds[1]])
    val = segment_stats(y[bounds[1]:bounds[2]])
    reasons = []
    if train["window_normal"] == 0 or train["window_anomaly"] == 0:
        reasons.append("train does not have both window classes")
    if val["window_normal"] == 0 or val["window_anomaly"] == 0:
        reasons.append("val does not have both window classes")
    passed = not reasons
    report = {
        "schema": "ts18-source-screen-v1",
        "candidate": machine,
        "points": int(len(seq)),
        "channels": int(seq.shape[1]),
        "split_bounds_points": bounds,
        "segment_points": {"train": bounds[1] - bounds[0], "val": bounds[2] - bounds[1], "test": bounds[3] - bounds[2]},
        "train": train,
        "val": val,
        "train_window_counts": [train["window_normal"], train["window_anomaly"]],
        "val_window_counts": [val["window_normal"], val["window_anomaly"]],
        "train_anomaly_events": train["anomaly_events"],
        "val_anomaly_events": val["anomaly_events"],
        "train_both_classes": bool(train["window_normal"] > 0 and train["window_anomaly"] > 0),
        "val_both_classes": bool(val["window_normal"] > 0 and val["window_anomaly"] > 0),
        "eligible": bool(passed),
        "reasons": reasons,
        "sequence_sha256": sha256_file(seq_path),
        "trainval_label_prefix_sha256": sha256_bytes(y.astype("<i8").tobytes()),
        "labels_read_range": [0, int(bounds[2])],
        "test_labels_read": False,
        "target_labels_read": False,
        "rule": "TS1 chronological split [0,int(.70N),int(.85N),N]; window 100 stride 1; 1 iff any point label in window is 1",
    }
    rp = Path(report_path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    tmp = rp.with_name(rp.name + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(rp)
    return passed, report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--smd-dir", default=str(DEFAULT_SMD))
    ap.add_argument("--label-dir", default=str(DEFAULT_LABEL))
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)
    report = Path(args.report) if args.report else ROOT / "screening" / (args.candidate + ".json")
    passed, rec = screen(args.candidate, args.smd_dir, args.label_dir, report)
    # The scheduler sees only this PASS/FAIL line and the exit code.
    print("PASS" if passed else "FAIL", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("ERROR " + str(exc), file=sys.stderr)
        sys.exit(2)

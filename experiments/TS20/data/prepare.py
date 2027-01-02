#!/usr/bin/env python3
"""TS20 local-only source-side isolation export (Boiler + MSL F-5).

Only the explicitly allowed source files are opened:
  * D:/Datasets/DACAD/_raw/SASA_Boiler/{1,2,3}/train.csv
  * D:/Datasets/DACAD/MSL_SMAP/test/F-5.npy
  * D:/Datasets/DACAD/MSL_SMAP/labeled_anomalies.csv (only the F-5 source row is used)

No target sequence, target label, raw/test Boiler CSV, or unrelated MSL channel
is read.  The exported tensors contain source train/validation segments only.
Outputs:
  * data/blind_src/<dataset>/<source>/{train_x,train_y,val_x,val_y}.npy
  * data/sources.json (a list of source entries; all counts/hashes included)

Run from the TS20 root (or anywhere):
  D:/Tools/venvs/ts6/Scripts/python.exe -B -X utf8 data/prepare.py
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # experiments/TS20
DATA_DIR = ROOT / "data"
DEFAULT_DACAD = Path("D:/Datasets/DACAD")
WINDOW = 100
STRIDE = 1
BOILER_FRACTION = (4, 5)  # closest to 80% of the complete source sequence
MSL_SOURCE = "F-5"
MSL_FIXED_CUT = 3625
MSL_EXPECTED_EVENT = [[3550, 3700]]
EXPECTED_CHANNELS = {"Boiler": 20, "MSL": 55}


def file_sha256(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def canonical_sha256(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def window_labels(segment, window=WINDOW):
    """TS17/TS19 window rule: label 1 iff any point in [start, start+100) is 1."""
    y = np.asarray(segment, dtype=np.int64).reshape(-1)
    if y.size <= int(window):
        return np.zeros((0,), dtype=np.int64)
    v = np.lib.stride_tricks.sliding_window_view(y, int(window))[:-1].max(axis=1)
    if v.shape[0] != y.size - int(window):
        raise AssertionError("unexpected window-label count")
    return v.astype(np.int64, copy=False)


def positive_intervals(y):
    """Return inclusive intervals [a, b] of maximal contiguous positive runs."""
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    d = np.diff(np.r_[0, y, 0].astype(np.int64))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0] - 1
    return [[int(a), int(b)] for a, b in zip(starts, ends)]


def point_counts(segment):
    y = np.asarray(segment, dtype=np.int64).reshape(-1)
    pos = int(y.sum())
    return {"points": int(y.size), "normal": int(y.size) - pos, "anomaly": pos}


def window_counts(segment, window=WINDOW):
    wl = window_labels(segment, window)
    pos = int(wl.sum())
    return {"windows": int(wl.size), "normal": int(wl.size) - pos, "anomaly": pos}


def eligibility_from_segments(train_y, val_y, window=WINDOW):
    reasons = []
    counts = {"train": window_counts(train_y, window), "val": window_counts(val_y, window)}
    for name in ("train", "val"):
        c = counts[name]
        if c["windows"] <= 0:
            reasons.append("%s has no windows" % name)
        elif c["anomaly"] == 0:
            reasons.append("%s has 0 positive windows" % name)
        elif c["normal"] == 0:
            reasons.append("%s has 0 negative windows" % name)
    return {
        "eligible": not reasons,
        "reasons": reasons,
        "train_both_classes": counts["train"]["anomaly"] > 0 and counts["train"]["normal"] > 0,
        "val_both_classes": counts["val"]["anomaly"] > 0 and counts["val"]["normal"] > 0,
        "window_counts": counts,
    }


def choose_boiler_boundary(y, window=WINDOW, fraction=BOILER_FRACTION):
    """Choose Boiler's source boundary by the requested eligibility rule.

    The cut c separates points [0, c) and [c, N); windows are built afterwards
    inside each segment.  Candidate requirements:
      1. c is closest to fraction*N (4/5 of the full source sequence); equal
         distances choose the earlier (smaller) c.
      2. The cut does not split an event: an event is forbidden to have points
         on both sides, i.e. c is rejected iff labels[c-1] and labels[c] are
         both positive (all label runs are contiguous).  A cut at an event's
         first point or immediately after its last point keeps the whole event
         on one side and is allowed.
      3. Both resulting segments have at least one normal and one anomaly
         window (split first, then build windows).
    """
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    n = int(y.size)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Boiler point labels must be binary {0,1}")
    full_wl = window_labels(y, window)
    nw = int(full_wl.size)
    if nw != n - int(window):
        raise AssertionError("full window count mismatch")
    ps = np.concatenate(([0], np.cumsum(full_wl, dtype=np.int64)))
    num, den = int(fraction[0]), int(fraction[1])
    target = float(n) * float(num) / float(den)
    best = None
    scanned = 0
    eligible = 0
    for c in range(int(window) + 1, n - int(window)):
        scanned += 1
        if y[c - 1] == 1 and y[c] == 1:
            continue
        nt = c - int(window)  # train windows: starts 0..c-window-1
        nv = nw - c          # val windows: starts c..n-window-1
        if nt <= 0 or nv <= 0:
            continue
        pt = int(ps[nt])
        pv = int(ps[nw] - ps[c])
        if pt <= 0 or pt >= nt or pv <= 0 or pv >= nv:
            continue
        eligible += 1
        key = (abs(c - target), c)
        if best is None or key < best[0]:
            best = (key, int(c), int(nt), int(pt), int(nv), int(pv))
    if best is None:
        raise ValueError("no Boiler boundary satisfies both-class and event rules")
    _, c, nt, pt, nv, pv = best
    if pt != int(window_labels(y[:c]).sum()) or pv != int(window_labels(y[c:]).sum()):
        raise AssertionError("Boiler prefix window counts disagree with direct counts")
    intervals = positive_intervals(y)
    split_events = [[a, b] for a, b in intervals if a < c <= b]
    overlap_events = [[a, b] for a, b in intervals if a < c and b >= c]
    if split_events or overlap_events:
        raise AssertionError("chosen Boiler boundary splits an event")
    return {
        "split": [0, c, n],
        "target_point": target,
        "chosen_point": c,
        "distance_points": float(abs(c - target)),
        "candidate_cuts_scanned": int(scanned),
        "eligible_cut_candidates": int(eligible),
        "splits_event": False,
        "inside_event": False,
        "event_disjoint": True,
        "shared_event_train_val": False,
        "train_window_counts": {"windows": nt, "normal": nt - pt, "anomaly": pt},
        "val_window_counts": {"windows": nv, "normal": nv - pv, "anomaly": pv},
        "event_count": len(intervals),
        "positive_intervals": intervals,
    }


def load_boiler_source(path, source, expected_channels=20):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if df.shape[1] < 4:
        raise ValueError("Boiler source CSV has too few columns: %s" % path)
    features = df.iloc[:, 2:-1].to_numpy(dtype=np.float64)
    last = pd.to_numeric(df.iloc[:, -1], errors="raise").to_numpy(dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != int(expected_channels):
        raise ValueError("Boiler %s expected %d features from columns 2:-1, got %r" % (
            source, expected_channels, features.shape))
    if not np.isfinite(features).all():
        raise ValueError("non-finite Boiler source features: " + str(path))
    if not np.isfinite(last).all() or not np.isin(last, (0.0, 1.0)).all():
        raise ValueError("Boiler last column must contain only 0/1 labels: " + str(path))
    y = (last == 1.0).astype(np.int64)
    meta = {
        "raw_path": path,
        "sha256": file_sha256(path),
        "bytes": path.stat().st_size,
        "feature_columns": [str(c) for c in df.columns[2:-1]],
        "n_columns": int(df.shape[1]),
        "n_rows": int(df.shape[0]),
    }
    return features, y, meta


def load_msl_f5(msl_root, source=MSL_SOURCE, expected_channels=55):
    msl_root = Path(msl_root)
    seq_path = msl_root / "test" / (source + ".npy")
    meta_path = msl_root / "labeled_anomalies.csv"
    if not seq_path.is_file():
        raise FileNotFoundError(seq_path)
    if not meta_path.is_file():
        raise FileNotFoundError(meta_path)
    x = np.asarray(np.load(seq_path, allow_pickle=False), dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != int(expected_channels):
        raise ValueError("MSL %s expected 2-D [N,%d], got %r" % (source, expected_channels, x.shape))
    if not np.isfinite(x).all():
        raise ValueError("non-finite MSL source values: " + str(seq_path))
    # Filter the CSV to the allowed source row only; never parse other rows as data.
    rows = []
    with meta_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = {name: i for i, name in enumerate(header)}
        for required in ("chan_id", "anomaly_sequences", "num_values"):
            if required not in idx:
                raise ValueError("MSL label CSV missing column %s" % required)
        for row in reader:
            if not row or len(row) <= idx["chan_id"]:
                continue
            if row[idx["chan_id"]] != str(source):
                continue
            item = {
                "chan_id": row[idx["chan_id"]],
                "spacecraft": row[idx["spacecraft"]] if "spacecraft" in idx and len(row) > idx["spacecraft"] else None,
                "anomaly_sequences": row[idx["anomaly_sequences"]],
                "num_values": row[idx["num_values"]],
            }
            if "class" in idx and len(row) > idx["class"]:
                item["class"] = row[idx["class"]]
            rows.append(item)
    if len(rows) != 1:
        raise ValueError("expected exactly one %s row in labeled_anomalies.csv, got %d" % (source, len(rows)))
    row = rows[0]
    anomalies = ast.literal_eval(row["anomaly_sequences"])
    if (not isinstance(anomalies, list) or len(anomalies) != 1
            or not isinstance(anomalies[0], (list, tuple)) or len(anomalies[0]) != 2):
        raise ValueError("unexpected MSL %s anomaly_sequences: %r" % (source, anomalies))
    a, b = int(anomalies[0][0]), int(anomalies[0][1])
    if [a, b] != MSL_EXPECTED_EVENT[0]:
        raise ValueError("MSL %s expected single closed event %r, got %r" % (
            source, MSL_EXPECTED_EVENT, [[a, b]]))
    num_values = int(float(row["num_values"]))
    if num_values != len(x) or len(x) != x.shape[0]:
        raise ValueError("MSL %s num_values/array length mismatch: %d vs %d" % (source, num_values, len(x)))
    if not (0 <= a <= b < len(x)):
        raise ValueError("MSL %s anomaly interval outside sequence" % source)
    y = np.zeros((len(x),), dtype=np.int64)
    # DACAD MSLDataset uses closed intervals: label[a:b+1] = True.
    y[a:b + 1] = 1
    if positive_intervals(y) != [[a, b]]:
        raise AssertionError("MSL closed interval construction failed")
    label_row = dict(row)
    label_row["anomaly_sequences"] = [[a, b]]
    meta = {
        "npy_path": seq_path,
        "npy_sha256": file_sha256(seq_path),
        "npy_bytes": seq_path.stat().st_size,
        "label_csv_path": meta_path,
        "label_row_filter": {"chan_id": str(source)},
        "label_row": label_row,
        "label_row_sha256": canonical_sha256(label_row),
        "anomaly_intervals_closed": [[a, b]],
        "anomaly_points_inclusive": int(y.sum()),
    }
    return x, y, meta


def tensor_meta(path, rel_path):
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    return {
        "path": rel_path,
        "sha256": file_sha256(path),
        "bytes": int(Path(path).stat().st_size),
        "shape": [int(v) for v in arr.shape],
        "dtype": str(arr.dtype),
    }


def prepare_source(dataset, source, x, y, split, boundary, source_files, source_format, out_dir):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    channels = int(x.shape[1])
    train_end, val_end = int(split[1]), int(split[2])
    if list(split) != [0, train_end, val_end] or not (0 < train_end < val_end == len(x)):
        raise ValueError("bad split for %s/%s: %r vs N=%d" % (dataset, source, split, len(x)))
    if y.shape != (len(x),) or not np.isin(y, (0, 1)).all():
        raise ValueError("bad source labels for %s/%s" % (dataset, source))
    train_x = np.ascontiguousarray(x[:train_end], dtype=np.float64)
    val_x = np.ascontiguousarray(x[train_end:val_end], dtype=np.float64)
    train_y = np.ascontiguousarray(y[:train_end], dtype=np.int64)
    val_y = np.ascontiguousarray(y[train_end:val_end], dtype=np.int64)
    elig = eligibility_from_segments(train_y, val_y, WINDOW)
    pc = {"train": point_counts(train_y), "val": point_counts(val_y)}
    wc = elig["window_counts"]
    # Internal consistency: boundary counts for Boiler agree with direct counts.
    for name in ("train", "val"):
        if boundary.get(name + "_window_counts") is not None and boundary[name + "_window_counts"] != wc[name]:
            raise AssertionError("boundary/direct window count mismatch for %s/%s %s" % (dataset, source, name))
    sdir = Path(out_dir) / dataset / str(source)
    sdir.mkdir(parents=True, exist_ok=True)
    files = {
        "train_x": (sdir / "train_x.npy", train_x),
        "train_y": (sdir / "train_y.npy", train_y),
        "val_x": (sdir / "val_x.npy", val_x),
        "val_y": (sdir / "val_y.npy", val_y),
    }
    for _, (p, arr) in files.items():
        np.save(p, arr, allow_pickle=False)
    tensors = {}
    for k, (p, _) in files.items():
        rel = "data/blind_src/%s/%s/%s" % (dataset, source, p.name)
        tensors[k] = tensor_meta(p, rel)
    entry = {
        "dataset": dataset,
        "source": str(source),
        "channels": channels,
        "split": [0, train_end, val_end],
        "split_bounds_points": [0, train_end, val_end],
        "window": WINDOW,
        "stride": STRIDE,
        "source_points": int(len(x)),
        "point_counts": pc,
        "window_counts": wc,
        "eligible": bool(elig["eligible"]),
        "eligibility": {
            "eligible": bool(elig["eligible"]),
            "reasons": list(elig["reasons"]),
            "requirements": [
                "finite features with expected channels",
                "binary point labels matching the source length",
                "split bounds [0, train_end, val_end] equal to the full source sequence",
                "train and validation each contain at least one normal AND one anomaly window",
                "split first, then build stride-1 length-100 windows within each segment",
                "window label is 1 iff any point label in the window is 1",
            ],
            "train_both_classes": bool(elig["train_both_classes"]),
            "val_both_classes": bool(elig["val_both_classes"]),
            "selection_requirement": "TS17 S1 validation AP and AUROC require both classes in train and validation",
        },
        "boundary": boundary,
        "standardization": {
            "fit": "source train segment only: points [0, split[1])",
            "mean_std_dtype": "float64",
            "std_ddof": 0,
            "zero_std_replacement": 1.0,
            "transform": "(raw - train_mean) / train_std -> float32; validation uses the same train stats",
            "clipping": None,
        },
        "tensors": tensors,
        "source_files": source_files,
        "source_format": source_format,
        "permissions": {
            "read_only_allowed_sources": ["Boiler raw train.csv", "MSL F-5 source npy and filtered label row"],
            "target_truth_read": False,
            "target_sequences_used": False,
            "source_test_labels_used": False,
        },
        "notes": (
            "Source train/validation only; target data and target labels were not read by prepare.py. "
            "blind_src contains raw source train/validation features and point labels; train.py fits standardization on train only."
        ),
    }
    return entry


def build_all(dacad_root):
    dacad_root = Path(dacad_root)
    boiler_entries = []
    msl_entries = []
    for source in ("1", "2", "3"):
        raw_path = dacad_root / "_raw" / "SASA_Boiler" / source / "train.csv"
        x, y, meta = load_boiler_source(raw_path, source, EXPECTED_CHANNELS["Boiler"])
        boundary = choose_boiler_boundary(y, WINDOW, BOILER_FRACTION)
        boundary.update({
            "kind": "boiler_nearest_80pct_not_splitting_event_both_class_windows",
            "fraction": [BOILER_FRACTION[0], BOILER_FRACTION[1]],
            "tie_break": "closest to fraction*N; equal distance selects the earlier (smaller) point index",
            "event_split_rule": "cut c between points c-1 and c is forbidden iff both are positive (a contiguous event has points on both sides); a cut at an event start/end boundary is allowed",
            "point_overlap_train_val": 0,
            "note": "Full raw train.csv sequence; cut chosen by source eligibility before windowing. No Boiler test/CSV target file was opened.",
        })
        split = boundary["split"]
        boiler_entries.append({
            "dataset": "Boiler", "source": source, "x": x, "y": y, "split": split,
            "boundary": boundary,
            "source_files": [{
                "role": "full_source_sequence_and_point_labels",
                "path": str(raw_path).replace("\\", "/"),
                "sha256": meta["sha256"],
                "bytes": meta["bytes"],
            }],
            "source_format": {
                "loader_compatibility": "DACAD BoilerDataset: pandas.read_csv, features=[:,2:-1], label=last column, positive iff label==1",
                "feature_slice": "2:-1",
                "label_column": -1,
                "positive_label": 1,
                "feature_columns": meta["feature_columns"],
                "raw_columns": int(meta["n_columns"]),
                "raw_rows": int(meta["n_rows"]),
                "note": "Only _raw/SASA_Boiler/<source>/train.csv was read; test.csv and DACAD/Boiler processed CSVs were not opened.",
            },
        })
    msl_root = dacad_root / "MSL_SMAP"
    x, y, meta = load_msl_f5(msl_root, MSL_SOURCE, EXPECTED_CHANNELS["MSL"])
    cut = MSL_FIXED_CUT
    if not (0 < cut < len(x)):
        raise ValueError("MSL fixed cut outside sequence: %d vs %d" % (cut, len(x)))
    a, b = meta["anomaly_intervals_closed"][0]
    split_events = [[a, b]] if a < cut <= b else []
    boundary = {
        "kind": "msl_f5_fixed_3625_same_event_boundary",
        "chosen_point": int(cut),
        "target_point": None,
        "distance_points": None,
        "splits_event": bool(split_events),
        "inside_event": bool(a < cut <= b),
        "event_disjoint": not bool(split_events),
        "shared_event_train_val": bool(split_events),
        "shared_events_train_val": split_events,
        "split_events": split_events,
        "point_overlap_train_val": 0,
        "train_anomaly_points": int(y[:cut].sum()),
        "val_anomaly_points": int(y[cut:].sum()),
        "note": (
            "Fixed cut 3625 inside the single closed anomaly event [3550,3700]. "
            "Train points [0,3625) and validation points [3625,N) share no point or window, "
            "but both contain parts of the SAME anomaly event; validation is therefore not event-independent. "
            "Window counts are computed after the cut."
        ),
    }
    wc = {"train": window_counts(y[:cut]), "val": window_counts(y[cut:])}
    boundary["train_window_counts"] = wc["train"]
    boundary["val_window_counts"] = wc["val"]
    msl_entries.append({
        "dataset": "MSL", "source": MSL_SOURCE, "x": x, "y": y, "split": [0, cut, len(x)],
        "boundary": boundary,
        "source_files": [
            {
                "role": "source_sequence",
                "path": str(meta["npy_path"]).replace("\\", "/"),
                "sha256": meta["npy_sha256"],
                "bytes": meta["npy_bytes"],
            },
            {
                "role": "source_label_row_only",
                "path": str(meta["label_csv_path"]).replace("\\", "/"),
                "filter": meta["label_row_filter"],
                "row": meta["label_row"],
                "row_sha256": meta["label_row_sha256"],
                "other_rows_used_as_data": False,
                "full_csv_hash": None,
            },
        ],
        "source_format": {
            "loader_compatibility": "DACAD MSLDataset: closed anomaly intervals label[a:b+1]=1",
            "anomaly_intervals_closed": meta["anomaly_intervals_closed"],
            "anomaly_points_inclusive": meta["anomaly_points_inclusive"],
            "only_filtered_source_row": MSL_SOURCE,
            "note": "Only MSL_SMAP/test/F-5.npy and the F-5 row in labeled_anomalies.csv were used; other channel rows were not parsed as data and no target file was opened.",
        },
    })
    return boiler_entries + msl_entries


def prepare(dacad_root=DEFAULT_DACAD, root=ROOT, overwrite=False):
    root = Path(root).resolve()
    data_dir = root / "data"
    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)
    items = build_all(dacad_root)
    final_dir = data_dir / "blind_src"
    final_json = data_dir / "sources.json"
    # Precheck all sources before writing any tensor or manifest.
    for item in items:
        if item["dataset"] == "Boiler":
            b = item["boundary"]
            if not (b["event_disjoint"] and not b["splits_event"]):
                raise AssertionError("Boiler boundary must be event-disjoint")
        elif item["dataset"] == "MSL":
            b = item["boundary"]
            if not (b["shared_event_train_val"] and not b["event_disjoint"]):
                raise AssertionError("MSL fixed cut must record its shared-event status")
        channels = int(item["x"].shape[1])
        if channels != EXPECTED_CHANNELS[item["dataset"]]:
            raise AssertionError("unexpected channels for %s/%s" % (item["dataset"], item["source"]))
        split = item["split"]
        local_elig = eligibility_from_segments(item["y"][:split[1]], item["y"][split[1]:split[2]], WINDOW)
        if local_elig["window_counts"] != {"train": item["boundary"]["train_window_counts"],
                                           "val": item["boundary"]["val_window_counts"]}:
            raise AssertionError("boundary/direct precheck window count mismatch for %s/%s" % (
                item["dataset"], item["source"]))
        if local_elig["window_counts"]["train"]["windows"] != split[1] - WINDOW:
            raise AssertionError("train window count mismatch")
        if local_elig["window_counts"]["val"]["windows"] != (split[2] - split[1]) - WINDOW:
            raise AssertionError("val window count mismatch")
    tmp_parent = data_dir
    tmp_dir = Path(tempfile.mkdtemp(prefix=".blind_src.tmp.", dir=str(tmp_parent)))
    entries = []
    try:
        for item in items:
            entry = prepare_source(
                item["dataset"], item["source"], item["x"], item["y"], item["split"],
                item["boundary"], item["source_files"], item["source_format"], tmp_dir,
            )
            entries.append(entry)
        expected_rel = set()
        for e in entries:
            for t in e["tensors"].values():
                expected_rel.add(t["path"])
        # Validate temporary files can be read back with the declared dtype/shape/hash.
        for e in entries:
            for key, t in e["tensors"].items():
                rel_in_tmp = t["path"].replace("data/blind_src/", "", 1)
                p = tmp_dir / rel_in_tmp
                arr = np.load(p, allow_pickle=False)
                if [int(v) for v in arr.shape] != t["shape"] or str(arr.dtype) != t["dtype"]:
                    raise AssertionError("temporary tensor readback mismatch: " + str(p))
                if file_sha256(p) != t["sha256"]:
                    raise AssertionError("temporary tensor hash mismatch: " + str(p))
        if final_json.exists():
            try:
                old = json.loads(final_json.read_text(encoding="utf-8-sig"))
            except Exception:
                old = None
        else:
            old = None
        if final_dir.exists() and not overwrite:
            existing = {p.relative_to(data_dir).as_posix() for p in final_dir.rglob("*") if p.is_file()}
            expected_under_data = {p[len("data/"):] for p in expected_rel}
            same = existing == expected_under_data
            if same:
                for e in entries:
                    for t in e["tensors"].values():
                        p = root / t["path"]
                        if not p.is_file() or file_sha256(p) != t["sha256"]:
                            same = False
                            break
                    if not same:
                        break
            if same and old == entries:
                shutil.rmtree(tmp_dir)
                print("ALREADY PREPARED: existing data/blind_src and data/sources.json verify exactly", flush=True)
                return entries
            raise FileExistsError(
                "refusing to overwrite existing %s or %s (pass --overwrite only after inspecting our outputs)"
                % (final_dir, final_json))
        if final_dir.exists() and overwrite:
            if final_dir.resolve() != (data_dir / "blind_src").resolve():
                raise AssertionError("unsafe overwrite target")
            shutil.rmtree(final_dir)
        os.replace(tmp_dir, final_dir)
        write_json_atomic(final_json, entries)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    for e in entries:
        wc = e["window_counts"]
        print("SOURCE %s/%s channels=%d split=%r train_windows=%d (normal=%d anomaly=%d) val_windows=%d (normal=%d anomaly=%d) eligible=%s" % (
            e["dataset"], e["source"], e["channels"], e["split"],
            wc["train"]["windows"], wc["train"]["normal"], wc["train"]["anomaly"],
            wc["val"]["windows"], wc["val"]["normal"], wc["val"]["anomaly"], e["eligible"]), flush=True)
    print("PREPARED %d sources -> %s and %s" % (len(entries), final_dir, final_json), flush=True)
    return entries


def main(argv=None):
    ap = argparse.ArgumentParser(description="TS20 local source-only isolation export (Boiler + MSL F-5)")
    ap.add_argument("--dacad-root", default=str(DEFAULT_DACAD), help="DACAD data root for allowed source files only")
    ap.add_argument("--overwrite", action="store_true", help="replace data/blind_src and data/sources.json if they already exist")
    args = ap.parse_args(argv)
    prepare(args.dacad_root, ROOT, overwrite=bool(args.overwrite))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

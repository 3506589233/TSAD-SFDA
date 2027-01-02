#!/usr/bin/env python3
"""TS21 isolated source-side preparation and source eligibility precheck.

Only source-side evidence is opened:
  * D:/Datasets/DACAD/_raw/SASA_Boiler/{1,2,3}/train.csv (audit only)
  * D:/Datasets/DACAD/MSL_SMAP/test/F-5.npy and only its row in labeled_anomalies.csv
  * MSL candidate test files in natural entity-ID order (F-5 excluded), one by
    one, stopping at the first eligible supervised source.  For each candidate
    only the matching labeled_anomalies.csv row is parsed; remaining target
    labels and all target performance are never inspected.

Outputs (relative to this source directory):
  * audit.json
  * plan.json
  * data/sources.json (the selected new supervised source only)
  * data/blind_src/MSL/<selected>/{train_x,train_y,val_x,val_y}.npy

Run:
  D:/Tools/venvs/ts6/Scripts/python.exe -B -X utf8 prepare21.py
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent  # experiments/TS21/source
DEFAULT_DACAD = Path("D:/Datasets/DACAD")
WINDOW = 100
STRIDE = 1
BOILER_FRACTION = (4, 5)
EXPECTED_CHANNELS = {"Boiler": 20, "MSL": 55}
MSL_SOURCE = "F-5"
MSL_FIXED_CUT = 3625
MSL_F5_EXPECTED_EVENT = [[3550, 3700]]
SEEDS = [42, 1234, 2026]

# TS20 protocol reference values (source-side metadata only, read-only audit target).
TS20_REFERENCE = {
    "Boiler/1": {
        "channels": 20, "split": [0, 52210, 72096],
        "point_counts": {"train": {"points": 52210, "normal": 45710, "anomaly": 6500},
                         "val": {"points": 19886, "normal": 19885, "anomaly": 1}},
        "window_counts": {"train": {"windows": 52110, "normal": 43076, "anomaly": 9034},
                          "val": {"windows": 19786, "normal": 19785, "anomaly": 1}},
        "raw_sha256": "3fbec337a83f9c8c510c611088b5c5872064586ac375c672101ba28164eaa1c1",
    },
    "Boiler/2": {
        "channels": 20, "split": [0, 56570, 70712],
        "point_counts": {"train": {"points": 56570, "normal": 55554, "anomaly": 1016},
                         "val": {"points": 14142, "normal": 14141, "anomaly": 1}},
        "window_counts": {"train": {"windows": 56470, "normal": 54644, "anomaly": 1826},
                          "val": {"windows": 14042, "normal": 13942, "anomaly": 100}},
        "raw_sha256": "a4ff02ce343546ced399ff7261b717de29d382bc066fa376dbb09c23f54ad1b6",
    },
    "Boiler/3": {
        "channels": 20, "split": [0, 8179, 17926],
        "point_counts": {"train": {"points": 8179, "normal": 2168, "anomaly": 6011},
                         "val": {"points": 9747, "normal": 9674, "anomaly": 73}},
        "window_counts": {"train": {"windows": 8079, "normal": 142, "anomaly": 7937},
                          "val": {"windows": 9647, "normal": 9574, "anomaly": 73}},
        "raw_sha256": "f6c49cbd5c9f425acb671017908f76021bc43d5a2f4af730201cac283696f961",
    },
    "MSL/F-5": {
        "channels": 55, "split": [0, 3625, 3922],
        "point_counts": {"train": {"points": 3625, "normal": 3550, "anomaly": 75},
                         "val": {"points": 297, "normal": 221, "anomaly": 76}},
        "window_counts": {"train": {"windows": 3525, "normal": 3451, "anomaly": 74},
                          "val": {"windows": 197, "normal": 121, "anomaly": 76}},
        "npy_sha256": "4ab308e3835547b8144acf8df136c9895ce759b30de0851fb23eca999877036e",
        "row_sha256": "4d05d67c4ac0ee7d783b988947f146c4a5cb140f4d95bcc23b3e3495cd6906f5",
    },
}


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


def natural_key(entity_id):
    """Natural entity order: numeric chunks compared as integers (e.g. T-4 < T-12)."""
    parts = re.split(r"(\d+)", str(entity_id))
    return tuple(int(p) if p.isdigit() else p for p in parts)


def window_labels(segment, window=WINDOW):
    """TS17/TS19/TS20 window rule: label 1 iff any point in [start, start+100) is 1."""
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


def choose_boundary(y, window=WINDOW, fraction=BOILER_FRACTION):
    """TS20 Boiler boundary rule, shared by audited Boiler sources and MSL candidates.

    A candidate cut c is admissible iff:
      1. c does not split any anomaly event (reject iff y[c-1] and y[c] are both 1);
      2. train points [0,c) and validation points [c,N) each produce at least one
         normal and one anomaly window after split-first, stride-1, length-100
         windowing with any-positive-point label semantics;
      3. among admissible cuts choose the one closest to fraction*N, ties -> smaller c.
    """
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    n = int(y.size)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("point labels must be binary {0,1}")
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
        raise ValueError("no boundary satisfies event-non-splitting and dual-class window rules")
    _, c, nt, pt, nv, pv = best
    if pt != int(window_labels(y[:c]).sum()) or pv != int(window_labels(y[c:]).sum()):
        raise AssertionError("prefix window counts disagree with direct counts")
    intervals = positive_intervals(y)
    split_events = [[a, b] for a, b in intervals if a < c <= b]
    overlap_events = [[a, b] for a, b in intervals if a < c and b >= c]
    if split_events or overlap_events:
        raise AssertionError("chosen boundary splits an event")
    train_events = [[a, b] for a, b in intervals if b < c]
    val_events = [[a, b] for a, b in intervals if a >= c]
    if len(train_events) + len(val_events) != len(intervals):
        raise AssertionError("event partition mismatch")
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
        "shared_events_train_val": [],
        "shared_events": [],
        "time_point_disjoint": True,
        "point_overlap_train_val": 0,
        "window_overlap_train_val": 0,
        "train_events": train_events,
        "val_events": val_events,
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
        "raw_path": str(path).replace("\\", "/"),
        "sha256": file_sha256(path),
        "bytes": path.stat().st_size,
        "feature_columns": [str(c) for c in df.columns[2:-1]],
        "n_columns": int(df.shape[1]),
        "n_rows": int(df.shape[0]),
    }
    return features, y, meta


def list_msl_entities(meta_path):
    """Read only chan_id/spacecraft columns; never parse anomaly label fields here."""
    meta_path = Path(meta_path)
    with meta_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = {name: i for i, name in enumerate(header)}
        for required in ("chan_id", "spacecraft"):
            if required not in idx:
                raise ValueError("MSL label CSV missing column %s" % required)
        ids = []
        for row in reader:
            if not row or len(row) <= max(idx["chan_id"], idx["spacecraft"]):
                continue
            if row[idx["spacecraft"]] != "MSL":
                continue
            ids.append(row[idx["chan_id"]])
    return sorted(ids, key=natural_key)


def load_msl_label_row(meta_path, source):
    """Filter the CSV to exactly one matching row; other rows' labels are not parsed."""
    rows = []
    with Path(meta_path).open("r", encoding="utf-8-sig", newline="") as f:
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
    return rows[0]


def parse_msl_intervals(row, n, require_msl_spacecraft=False):
    if require_msl_spacecraft and row.get("spacecraft") not in ("MSL", "SMAP"):
        raise ValueError("row spacecraft is not MSL/SMAP: %r" % (row.get("spacecraft"),))
    if require_msl_spacecraft and row.get("spacecraft") != "MSL":
        raise ValueError("candidate row spacecraft must be MSL, got %r" % (row.get("spacecraft"),))
    raw = row.get("anomaly_sequences")
    anomalies = ast.literal_eval(raw)
    if not isinstance(anomalies, (list, tuple)) or len(anomalies) == 0:
        raise ValueError("unexpected anomaly_sequences: %r" % (raw,))
    intervals = []
    for item in anomalies:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("unexpected anomaly interval: %r" % (item,))
        a, b = int(item[0]), int(item[1])
        if not (0 <= a <= b < int(n)):
            raise ValueError("anomaly interval outside sequence: %r vs N=%d" % ([a, b], int(n)))
        intervals.append([a, b])
    return intervals


def build_labels(n, intervals):
    y = np.zeros((int(n),), dtype=np.int64)
    for a, b in intervals:
        # DACAD MSLDataset uses closed intervals: label[a:b+1] = True.
        y[int(a):int(b) + 1] = 1
    return y


def load_msl_sequence(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    x = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    return x, {"path": str(path).replace("\\", "/"), "sha256": file_sha256(path),
               "bytes": path.stat().st_size}


def load_msl_known_f5(msl_root):
    msl_root = Path(msl_root)
    seq_path = msl_root / "test" / (MSL_SOURCE + ".npy")
    meta_path = msl_root / "labeled_anomalies.csv"
    x, seq_meta = load_msl_sequence(seq_path)
    if x.ndim != 2 or x.shape[1] != 55:
        raise ValueError("MSL F-5 expected 2-D [N,55], got %r" % (x.shape,))
    if not np.isfinite(x).all():
        raise ValueError("non-finite MSL F-5 source values: " + str(seq_path))
    row = load_msl_label_row(meta_path, MSL_SOURCE)
    intervals = parse_msl_intervals(row, len(x), require_msl_spacecraft=True)
    if intervals != MSL_F5_EXPECTED_EVENT:
        raise ValueError("MSL F-5 expected single closed event %r, got %r" % (
            MSL_F5_EXPECTED_EVENT, intervals))
    num_values = int(float(row["num_values"]))
    if num_values != len(x):
        raise ValueError("MSL F-5 num_values/array length mismatch: %d vs %d" % (num_values, len(x)))
    y = build_labels(len(x), intervals)
    if positive_intervals(y) != intervals:
        raise AssertionError("MSL F-5 closed interval construction failed")
    label_row = dict(row)
    label_row["anomaly_sequences"] = intervals
    meta = {
        "npy_path": seq_meta["path"],
        "npy_sha256": seq_meta["sha256"],
        "npy_bytes": seq_meta["bytes"],
        "label_csv_path": str(meta_path).replace("\\", "/"),
        "label_row_filter": {"chan_id": MSL_SOURCE},
        "label_row": label_row,
        "label_row_sha256": canonical_sha256(label_row),
        "anomaly_intervals_closed": intervals,
        "anomaly_points_inclusive": int(y.sum()),
        "num_values_matches": True,
    }
    return x, y, meta


def fixed_f5_boundary(y, cut=MSL_FIXED_CUT):
    y = np.asarray(y, dtype=np.int64)
    n = int(y.size)
    intervals = positive_intervals(y)
    if intervals != MSL_F5_EXPECTED_EVENT:
        raise AssertionError("unexpected F-5 events")
    if not (0 < cut < n):
        raise ValueError("fixed cut outside sequence")
    a, b = intervals[0]
    split_events = [[a, b]] if a < cut <= b else []
    wc = {"train": window_counts(y[:cut]), "val": window_counts(y[cut:])}
    return {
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
        "time_point_disjoint": True,
        "point_overlap_train_val": 0,
        "window_overlap_train_val": 0,
        "train_anomaly_points": int(y[:cut].sum()),
        "val_anomaly_points": int(y[cut:].sum()),
        "train_events": [],
        "val_events": [],
        "positive_intervals": intervals,
        "event_count": len(intervals),
        "note": (
            "Fixed cut 3625 inside the single closed anomaly event [3550,3700]. "
            "Train points [0,3625) and validation points [3625,N) share no point or window, "
            "but both contain parts of the SAME anomaly event; validation is therefore not event-independent. "
            "Window counts are computed after the cut."
        ),
        "train_window_counts": wc["train"],
        "val_window_counts": wc["val"],
    }


def data_str(x):
    return str(x)


def audit_boiler(dacad_root, template):
    entries = []
    feature_columns_seen = []
    for source in ("1", "2", "3"):
        raw_path = dacad_root / "_raw" / "SASA_Boiler" / source / "train.csv"
        x, y, meta = load_boiler_source(raw_path, source, EXPECTED_CHANNELS["Boiler"])
        boundary = choose_boundary(y, WINDOW, BOILER_FRACTION)
        boundary.update({
            "kind": "boiler_nearest_80pct_not_splitting_event_both_class_windows",
            "fraction": [BOILER_FRACTION[0], BOILER_FRACTION[1]],
            "tie_break": "closest to fraction*N; equal distance selects the earlier (smaller) point index",
            "event_split_rule": "cut c between points c-1 and c is forbidden iff both are positive; a cut at an event start/end boundary is allowed",
            "point_overlap_train_val": 0,
            "window_overlap_train_val": 0,
            "note": "Full raw train.csv sequence; cut chosen by source eligibility before windowing. No Boiler test/CSV target file was opened.",
        })
        split = boundary["split"]
        elig = eligibility_from_segments(y[:split[1]], y[split[1]:split[2]], WINDOW)
        entry = {
            "dataset": "Boiler", "source": source, "channels": int(x.shape[1]),
            "split": split, "source_points": int(len(x)),
            "point_counts": {"train": point_counts(y[:split[1]]), "val": point_counts(y[split[1]:split[2]])},
            "window_counts": elig["window_counts"],
            "eligible": bool(elig["eligible"]),
            "eligibility": {"eligible": bool(elig["eligible"]), "reasons": list(elig["reasons"]),
                            "train_both_classes": bool(elig["train_both_classes"]),
                            "val_both_classes": bool(elig["val_both_classes"])},
            "boundary": boundary,
            "event_disjoint": bool(boundary["event_disjoint"]),
            "shared_event_train_val": bool(boundary["shared_event_train_val"]),
            "time_point_disjoint": True,
            "point_overlap_train_val": 0,
            "window_overlap_train_val": 0,
            "channels_consistent_with_expected": int(x.shape[1]) == EXPECTED_CHANNELS["Boiler"],
            "source_files": [{
                "role": "full_source_sequence_and_point_labels",
                "path": meta["raw_path"], "sha256": meta["sha256"], "bytes": meta["bytes"],
            }],
            "source_format": {
                "loader_compatibility": "DACAD BoilerDataset: pandas.read_csv, features=[:,2:-1], label=last column, positive iff label==1",
                "feature_slice": "2:-1", "label_column": -1, "positive_label": 1,
                "feature_columns": meta["feature_columns"], "raw_columns": meta["n_columns"],
                "raw_rows": meta["n_rows"],
                "note": "Only _raw/SASA_Boiler/<source>/train.csv was read; test.csv and DACAD/Boiler processed CSVs were not opened.",
            },
        }
        ref = TS20_REFERENCE["Boiler/" + source]
        entry["ts20_reference"] = {
            "expected_channels": ref["channels"], "expected_split": ref["split"],
            "expected_point_counts": ref["point_counts"], "expected_window_counts": ref["window_counts"],
            "expected_raw_sha256": ref["raw_sha256"],
        }
        entry["matches_ts20_reference"] = bool(
            entry["channels"] == ref["channels"] and entry["split"] == ref["split"]
            and entry["point_counts"] == ref["point_counts"]
            and entry["window_counts"] == ref["window_counts"]
            and meta["sha256"] == ref["raw_sha256"])
        entry["audit_ok"] = bool(entry["matches_ts20_reference"] and entry["eligible"]
                                 and entry["event_disjoint"] and entry["time_point_disjoint"]
                                 and entry["point_overlap_train_val"] == 0
                                 and entry["window_overlap_train_val"] == 0
                                 and not entry["shared_event_train_val"])
        template["inspection_trace"].append({
            "order": len(template["inspection_trace"]) + 1,
            "action": "audit_boiler_source", "dataset": "Boiler", "source": source,
            "opened": [meta["raw_path"]], "result": "eligible" if entry["eligible"] else "ineligible",
        })
        feature_columns_seen.append(meta["feature_columns"])
        entries.append(entry)
    return entries, feature_columns_seen


def audit_msl_f5(dacad_root, template):
    msl_root = dacad_root / "MSL_SMAP"
    x, y, meta = load_msl_known_f5(msl_root)
    cut = MSL_FIXED_CUT
    boundary = fixed_f5_boundary(y, cut)
    split = [0, cut, len(x)]
    elig = eligibility_from_segments(y[:cut], y[cut:], WINDOW)
    entry = {
        "dataset": "MSL", "source": MSL_SOURCE, "channels": int(x.shape[1]),
        "split": split, "source_points": int(len(x)),
        "point_counts": {"train": point_counts(y[:cut]), "val": point_counts(y[cut:])},
        "window_counts": elig["window_counts"],
        "eligible": bool(elig["eligible"]),
        "eligibility": {"eligible": bool(elig["eligible"]), "reasons": list(elig["reasons"]),
                        "train_both_classes": bool(elig["train_both_classes"]),
                        "val_both_classes": bool(elig["val_both_classes"])},
        "boundary": boundary,
        "event_disjoint": bool(boundary["event_disjoint"]),
        "shared_event_train_val": bool(boundary["shared_event_train_val"]),
        "shared_events_train_val": boundary["shared_events_train_val"],
        "time_point_disjoint": True,
        "point_overlap_train_val": 0,
        "window_overlap_train_val": 0,
        "channels_consistent_with_expected": int(x.shape[1]) == EXPECTED_CHANNELS["MSL"],
        "source_files": [
            {"role": "source_sequence", "path": meta["npy_path"],
             "sha256": meta["npy_sha256"], "bytes": meta["npy_bytes"]},
            {"role": "source_label_row_only", "path": meta["label_csv_path"],
             "filter": meta["label_row_filter"], "row": meta["label_row"],
             "row_sha256": meta["label_row_sha256"], "other_rows_used_as_data": False,
             "full_csv_hash": None},
        ],
        "source_format": {
            "loader_compatibility": "DACAD MSLDataset: closed anomaly intervals label[a:b+1]=1",
            "anomaly_intervals_closed": meta["anomaly_intervals_closed"],
            "anomaly_points_inclusive": meta["anomaly_points_inclusive"],
            "num_values_matches": meta["num_values_matches"],
            "only_filtered_source_row": MSL_SOURCE,
            "note": "Only MSL_SMAP/test/F-5.npy and the F-5 row in labeled_anomalies.csv were used; other channel rows were not parsed as data and no target file was opened.",
        },
    }
    ref = TS20_REFERENCE["MSL/F-5"]
    entry["ts20_reference"] = {
        "expected_channels": ref["channels"], "expected_split": ref["split"],
        "expected_point_counts": ref["point_counts"], "expected_window_counts": ref["window_counts"],
        "expected_npy_sha256": ref["npy_sha256"], "expected_row_sha256": ref["row_sha256"],
    }
    entry["matches_ts20_reference"] = bool(
        entry["channels"] == ref["channels"] and entry["split"] == ref["split"]
        and entry["point_counts"] == ref["point_counts"]
        and entry["window_counts"] == ref["window_counts"]
        and meta["npy_sha256"] == ref["npy_sha256"]
        and meta["label_row_sha256"] == ref["row_sha256"])
    entry["audit_ok"] = bool(
        entry["matches_ts20_reference"] and entry["eligible"]
        and entry["event_disjoint"] is False and entry["shared_event_train_val"] is True
        and entry["shared_events_train_val"] == MSL_F5_EXPECTED_EVENT
        and entry["boundary"]["splits_event"] is True and entry["boundary"]["inside_event"] is True
        and entry["point_overlap_train_val"] == 0 and entry["window_overlap_train_val"] == 0
        and entry["time_point_disjoint"] is True)
    template["inspection_trace"].append({
        "order": len(template["inspection_trace"]) + 1,
        "action": "audit_msl_f5_shared_event", "dataset": "MSL", "source": MSL_SOURCE,
        "opened": [meta["npy_path"], meta["label_csv_path"] + " (F-5 row only)"],
        "result": "eligible_but_same_event_train_val",
    })
    return entry


def inspect_candidate(msl_root, source, rank, template):
    """Open one candidate only; return (trace_entry, arrays_or_None)."""
    msl_root = Path(msl_root)
    seq_path = msl_root / "test" / (source + ".npy")
    meta_path = msl_root / "labeled_anomalies.csv"
    trace = {
        "rank": int(rank), "source": str(source),
        "inspection": [],
        "npy_path": str(seq_path).replace("\\", "/"),
        "label_csv_path": str(meta_path).replace("\\", "/"),
        "selected": False,
    }
    reasons = []
    template["inspection_trace"].append({
        "order": len(template["inspection_trace"]) + 1,
        "action": "candidate_probe_start", "source": str(source), "rank": int(rank),
        "opened": [str(seq_path).replace("\\", "/")],
    })
    trace["inspection"].append("open candidate test npy (features/labels test array)")
    try:
        x, seq_meta = load_msl_sequence(seq_path)
    except Exception as exc:
        trace.update({"channels": None, "shape": None, "npy_sha256": None, "npy_bytes": None,
                      "eligible": False, "reasons": ["cannot load candidate sequence: %s" % exc],
                      "label_row_opened": False})
        template["inspection_trace"].append({
            "order": len(template["inspection_trace"]) + 1,
            "action": "candidate_probe_stop", "source": str(source), "rank": int(rank),
            "result": "ineligible", "reasons": trace["reasons"],
        })
        return trace, None
    trace.update({
        "npy_sha256": seq_meta["sha256"], "npy_bytes": seq_meta["bytes"],
        "shape": [int(v) for v in x.shape],
        "channels": int(x.shape[1]) if x.ndim == 2 else None,
        "npy_ndim": int(x.ndim),
        "finite": bool(np.isfinite(x).all()) if x.size else False,
        "label_row_opened": False,
    })
    trace["inspection"].append("npy shape/finite check")
    if x.ndim != 2:
        reasons.append("candidate sequence must be 2-D [N,55], got ndim=%d" % int(x.ndim))
    elif x.shape[1] != EXPECTED_CHANNELS["MSL"]:
        reasons.append("channels must be 55, got %d" % int(x.shape[1]))
    elif not trace["finite"]:
        reasons.append("non-finite feature values")
    if reasons:
        trace.update({"eligible": False, "reasons": reasons})
        template["inspection_trace"].append({
            "order": len(template["inspection_trace"]) + 1,
            "action": "candidate_probe_stop", "source": str(source), "rank": int(rank),
            "result": "ineligible", "reasons": reasons, "label_row_opened": False,
        })
        return trace, None
    # Only after the candidate passes the 55-channel/finite gate do we parse its
    # own labeled_anomalies.csv row (other rows' anomaly values are never parsed).
    trace["label_row_opened"] = True
    trace["inspection"].append("filter labeled_anomalies.csv to this candidate row only")
    try:
        row = load_msl_label_row(meta_path, source)
        if row.get("spacecraft") != "MSL":
            raise ValueError("candidate row spacecraft must be MSL, got %r" % (row.get("spacecraft"),))
        intervals = parse_msl_intervals(row, len(x), require_msl_spacecraft=True)
        num_values = int(float(row["num_values"]))
        if num_values != len(x):
            raise ValueError("num_values/array length mismatch: %d vs %d" % (num_values, len(x)))
        y = build_labels(len(x), intervals)
        label_row = dict(row)
        label_row["anomaly_sequences"] = intervals
        trace.update({
        "label_row_filter": {"chan_id": str(source), "spacecraft": "MSL"},
        "label_csv_path": str(meta_path).replace("\\", "/"),
        "label_row": label_row,
            "label_row_sha256": canonical_sha256(label_row),
            "anomaly_intervals_closed": intervals,
            "anomaly_points_inclusive": int(y.sum()),
            "num_values_matches": True,
        })
        trace["inspection"].append("closed interval label construction label[a:b+1]=1")
    except Exception as exc:
        trace.update({"eligible": False, "reasons": ["invalid candidate label row: %s" % exc]})
        template["inspection_trace"].append({
            "order": len(template["inspection_trace"]) + 1,
            "action": "candidate_probe_stop", "source": str(source), "rank": int(rank),
            "result": "ineligible", "reasons": trace["reasons"],
        })
        return trace, None
    try:
        boundary = choose_boundary(y, WINDOW, BOILER_FRACTION)
    except Exception as exc:
        trace.update({
            "eligible": False,
            "reasons": ["no admissible boundary: %s" % exc],
            "point_counts": {"train": point_counts(y), "val": point_counts(y)},
            "full_window_counts": window_counts(y),
        })
        template["inspection_trace"].append({
            "order": len(template["inspection_trace"]) + 1,
            "action": "candidate_boundary_scan", "source": str(source), "rank": int(rank),
            "result": "no_admissible_boundary", "reason": str(exc),
        })
        return trace, None
    split = boundary["split"]
    boundary.update({
        "kind": "msl_candidate_ts20_boiler_nearest_80pct_not_splitting_event_both_class_windows",
        "fraction": [BOILER_FRACTION[0], BOILER_FRACTION[1]],
        "tie_break": "closest to fraction*N; equal distance selects the earlier (smaller) point index",
        "event_split_rule": "cut c between points c-1 and c is forbidden iff both are positive; a cut at an event start/end boundary is allowed",
        "note": "Candidate full labeled test array; cut chosen by the TS20 Boiler eligibility rule before windowing. Closed anomaly intervals; no target performance read.",
    })
    c = boundary["chosen_point"]
    train_y, val_y = y[:split[1]], y[split[1]:split[2]]
    elig = eligibility_from_segments(train_y, val_y, WINDOW)
    pc = {"train": point_counts(train_y), "val": point_counts(val_y)}
    trace["inspection"].append("boundary scan: closest to 80% N, no event split, dual-class windows both sides")
    intervals_actual = positive_intervals(y)
    split_events = [[a, b] for a, b in intervals_actual if a < c <= b]
    shared_events = [[a, b] for a, b in intervals_actual if a < c and b >= c]
    train_events = [[a, b] for a, b in intervals_actual if b < c]
    val_events = [[a, b] for a, b in intervals_actual if a >= c]
    time_point_disjoint = bool(split[0] == 0 and split[1] == c and split[2] == len(x))
    point_overlap = int(max(0, min(split[1], split[2]) - max(split[0], split[1]))) if time_point_disjoint else None
    # Window ranges are [0, c-window) starts for train and [c, N-window) starts for val.
    train_starts = range(0, c - WINDOW)
    val_starts = range(c, len(x) - WINDOW)
    window_overlap = len(set(train_starts).intersection(val_starts))
    event_disjoint = (len(split_events) == 0 and len(shared_events) == 0)
    channels_ok = x.shape[1] == EXPECTED_CHANNELS["MSL"]
    reasons = []
    if not channels_ok:
        reasons.append("channels != 55")
    if not elig["eligible"]:
        reasons.extend(elig["reasons"])
    if not time_point_disjoint:
        reasons.append("train/validation time points not independent")
    if not event_disjoint:
        reasons.append("train/validation anomaly events not independent")
    if window_overlap != 0:
        reasons.append("train/validation windows overlap")
    trace.update({
        "boundary": boundary,
        "point_counts": pc,
        "window_counts": elig["window_counts"],
        "train_events": train_events,
        "val_events": val_events,
        "split_events": split_events,
        "shared_events": shared_events,
        "event_disjoint": bool(event_disjoint),
        "shared_event_train_val": bool(len(shared_events) > 0),
        "shared_events_train_val": shared_events,
        "splits_event": bool(len(split_events) > 0),
        "inside_event": bool(len(split_events) > 0),
        "time_point_disjoint": bool(time_point_disjoint),
        "point_overlap_train_val": point_overlap,
        "window_overlap_train_val": int(window_overlap),
        "train_both_classes": bool(elig["train_both_classes"]),
        "val_both_classes": bool(elig["val_both_classes"]),
        "channels_consistent": bool(channels_ok),
        "eligible": bool(not reasons),
        "reasons": reasons,
    })
    template["inspection_trace"].append({
        "order": len(template["inspection_trace"]) + 1,
        "action": "candidate_boundary_result", "source": str(source), "rank": int(rank),
        "split": split, "chosen_point": c, "window_counts": elig["window_counts"],
        "event_disjoint": bool(event_disjoint), "eligible": bool(not reasons),
    })
    if not trace["eligible"]:
        return trace, None
    return trace, {"x": x, "y": y, "split": split, "boundary": boundary, "elig": elig,
                   "point_counts": pc, "label_row": label_row, "seq_meta": seq_meta,
                   "intervals": intervals, "source": str(source),
                   "label_csv_path": str(meta_path).replace("\\", "/")}


def select_msl_candidate(dacad_root, template):
    msl_root = dacad_root / "MSL_SMAP"
    meta_path = msl_root / "labeled_anomalies.csv"
    # Entity IDs only (chan_id/spacecraft); anomaly label fields are not parsed here.
    entities = list_msl_entities(meta_path)
    template["inspection_trace"].append({
        "order": len(template["inspection_trace"]) + 1,
        "action": "list_msl_entity_ids", "opened": [str(meta_path).replace("\\", "/") + " (chan_id, spacecraft columns only)"],
        "msl_entity_count": len(entities),
    })
    order = [e for e in entities if e != MSL_SOURCE]
    template["inspection_trace"].append({
        "order": len(template["inspection_trace"]) + 1,
        "action": "exclude_known_source", "excluded": [MSL_SOURCE],
        "natural_order_rule": "natural entity ID ordering with numeric chunks as integers",
        "candidate_order": order,
    })
    checked = []
    selected_info = None
    for rank, entity in enumerate(order, start=1):
        trace, info = inspect_candidate(msl_root, entity, rank, template)
        checked.append(trace)
        if info is not None and trace.get("eligible") is True:
            trace["selected"] = True
            selected_info = info
            selected_info["rank"] = rank
            template["inspection_trace"].append({
                "order": len(template["inspection_trace"]) + 1,
                "action": "stop_selection", "selected": str(entity), "rank": int(rank),
                "note": "First eligible supervised candidate; no later candidate feature/label file or row was opened.",
            })
            break
    remaining = order[len(checked):]
    return {
        "rule": "MSL entity IDs natural order (numeric chunks as integers), exclude F-5; inspect candidates one by one as supervised candidate source; stop at first with 55 channels, event- and point-independent train/validation split and dual-class windows on both sides",
        "entity_id_source": str(meta_path).replace("\\", "/") + " (chan_id, spacecraft columns only)",
        "excluded": [MSL_SOURCE],
        "msl_entity_count": len(entities),
        "natural_order": order,
        "checked": checked,
        "checked_ids": [c["source"] for c in checked],
        "selected": str(selected_info["source"]) if selected_info is not None else None,
        "selected_rank": int(selected_info["rank"]) if selected_info is not None else None,
        "stopped_after_selection": selected_info is not None,
        "remaining_after_selection": remaining,
        "remaining_label_or_feature_files_opened": False,
        "note": "After the first eligible candidate the loop stops; remaining entity IDs come only from chan_id/spacecraft metadata and their test arrays and anomaly label rows are not opened or parsed.",
    }, selected_info


def tensor_meta(path, rel_path):
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    return {
        "path": rel_path,
        "sha256": file_sha256(path),
        "bytes": int(Path(path).stat().st_size),
        "shape": [int(v) for v in arr.shape],
        "dtype": str(arr.dtype),
    }


def prepare_source_entry(info, out_dir):
    x = np.asarray(info["x"], dtype=np.float64)
    y = np.asarray(info["y"], dtype=np.int64).reshape(-1)
    source = info["source"]
    split = [int(v) for v in info["split"]]
    train_end, val_end = split[1], split[2]
    channels = int(x.shape[1])
    if not (split[0] == 0 and 0 < train_end < val_end == len(x)):
        raise ValueError("bad split for MSL/%s" % source)
    if y.shape != (len(x),) or not np.isin(y, (0, 1)).all():
        raise ValueError("bad source labels for MSL/%s" % source)
    train_x = np.ascontiguousarray(x[:train_end], dtype=np.float64)
    val_x = np.ascontiguousarray(x[train_end:val_end], dtype=np.float64)
    train_y = np.ascontiguousarray(y[:train_end], dtype=np.int64)
    val_y = np.ascontiguousarray(y[train_end:val_end], dtype=np.int64)
    elig = eligibility_from_segments(train_y, val_y, WINDOW)
    pc = {"train": point_counts(train_y), "val": point_counts(val_y)}
    wc = elig["window_counts"]
    boundary = info["boundary"]
    for name in ("train", "val"):
        if boundary[name + "_window_counts"] != wc[name]:
            raise AssertionError("boundary/direct window count mismatch for MSL/%s %s" % (source, name))
    sdir = Path(out_dir) / "MSL" / source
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
        rel = "data/blind_src/MSL/%s/%s" % (source, p.name)
        tensors[k] = tensor_meta(p, rel)
    meta = info["seq_meta"]
    label_row = info["label_row"]
    entry = {
        "dataset": "MSL",
        "source": str(source),
        "channels": channels,
        "split": split,
        "split_bounds_points": split,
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
                "finite features with expected channels (55)",
                "closed anomaly intervals label[a:b+1]=1 from only the matched labeled_anomalies.csv row",
                "TS20 Boiler cut rule: closest to 0.8*N, no anomaly event split, both train/validation sides have normal and anomaly windows",
                "split first, then build stride-1 length-100 windows within each segment; window label is any-positive-point",
                "train and validation time points and anomaly events are independent",
            ],
            "train_both_classes": bool(elig["train_both_classes"]),
            "val_both_classes": bool(elig["val_both_classes"]),
            "selection_requirement": "TS17 S1 validation AP and AUROC require both classes in train and validation; first eligible natural-order candidate is selected",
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
        "source_files": [
            {"role": "source_sequence_candidate_supervised", "path": meta["path"],
             "sha256": meta["sha256"], "bytes": meta["bytes"]},
            {"role": "source_label_row_only", "path": info["label_csv_path"],
             "filter": {"chan_id": str(source), "spacecraft": "MSL"},
             "row": label_row, "row_sha256": canonical_sha256(label_row),
             "other_rows_used_as_data": False, "full_csv_hash": None},
        ],
        "source_format": {
            "loader_compatibility": "DACAD MSLDataset: closed anomaly intervals label[a:b+1]=1",
            "anomaly_intervals_closed": info["intervals"],
            "anomaly_points_inclusive": int(y.sum()),
            "only_filtered_source_row": str(source),
            "note": "Only this candidate's MSL_SMAP/test npy and its matching labeled_anomalies.csv row were used; no target performance was read and selection stopped at the first eligible candidate.",
        },
        "permissions": {
            "read_only_allowed_sources": ["MSL candidate test npy and matched label row as supervised source"],
            "target_truth_read": False,
            "target_sequences_used_for_evaluation": False,
            "target_performance_read": False,
            "remaining_target_labels_read": False,
        },
        "selection_rank": int(info["rank"]),
        "notes": "New supervised MSL source selected by prepared audit.json protocol; train/validation only exported for S1.",
    }
    return entry


def make_plan(entry, selection, dacad_root, root):
    parent = Path(root).parent / "plan.json"
    parent_present = parent.is_file()
    parent_sha = file_sha256(parent) if parent_present else None
    plan = {
        "schema": "ts21-source-plan-v1",
        "version": "TS21.1",
        "experiment": "TS21",
        "stage": "source",
        "parent_plan": "../plan.json",
        "parent_plan_present_at_prepare": bool(parent_present),
        "parent_plan_sha256_at_prepare": parent_sha,
        "seeds": list(SEEDS),
        "sources": [{
            "dataset": "MSL",
            "source": str(entry["source"]),
            "channels": int(entry["channels"]),
            "split": [int(v) for v in entry["split"]],
            "window": WINDOW,
            "stride": STRIDE,
            "point_counts": entry["point_counts"],
            "window_counts": entry["window_counts"],
            "eligible": bool(entry["eligible"]),
            "event_disjoint": bool(entry["boundary"]["event_disjoint"]),
            "shared_event_train_val": bool(entry["boundary"]["shared_event_train_val"]),
            "selection_rank": int(selection["selected_rank"]),
        }],
        "model": {
            "num_inputs": {"MSL": 55},
            "num_classes": 2,
            "channels": [128, 256, 512],
            "kernel_size": 7,
            "dilation_factor": 3,
            "stride": 1,
            "dropout": 0.1,
        },
        "training": {
            "protocol": "TS20/TS17 ordinary S1 source supervision, only input channels/split changed",
            "epochs": 20,
            "batch_size": 128,
            "eval_batch_size": 256,
            "optimizer": "Adam",
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "adam_betas": [0.5, 0.99],
            "loss": "cross_entropy mean, natural window frequencies, no class weights",
            "selection_rule": "max val_average_precision, then max val_auroc, then earliest epoch",
            "order_schedule": "torch.Generator(device='cpu').manual_seed(seed*1000+epoch); torch.randperm(n, dtype=int64)",
            "standardization": "source train segment only [0, split[1]); float64 mean/std ddof=0, zero std -> 1.0; float32 transform",
            "seeds": list(SEEDS),
            "runs_per_source": len(SEEDS),
            "cloud_command": "python train.py --lanes 3 --device cuda",
        },
        "selection": {
            "rule": selection["rule"],
            "selected": selection["selected"],
            "selected_rank": selection["selected_rank"],
            "checked_ids": selection["checked_ids"],
            "stopped_after_selection": selection["stopped_after_selection"],
        },
        "dacad_root": str(dacad_root).replace("\\", "/"),
        "protocol_note": "Source-side only; Boiler 1/2/3 and MSL F-5 were audited in audit.json; selected new MSL source is the only training-source entry in data/sources.json.",
    }
    return plan


def build_artifacts(dacad_root=DEFAULT_DACAD, root=ROOT):
    root = Path(root).resolve()
    dacad_root = Path(dacad_root)
    template = {"inspection_trace": []}
    boiler_audits, boiler_columns = audit_boiler(dacad_root, template)
    f5_audit = audit_msl_f5(dacad_root, template)
    selection, selected_info = select_msl_candidate(dacad_root, template)
    channels_consistent = {
        "expected_channels": {"Boiler": 20, "MSL": 55},
        "boiler_feature_columns": boiler_columns,
        "boiler_columns_identical_across_1_2_3": bool(
            boiler_columns[0] == boiler_columns[1] == boiler_columns[2]),
        "boiler_audited_channels": [b["channels"] for b in boiler_audits],
        "boiler_channels_all_20": all(b["channels"] == 20 for b in boiler_audits),
        "msl_f5_channels": f5_audit["channels"],
        "msl_f5_channels_55": f5_audit["channels"] == 55,
        "selected_channels": (selection["checked"][-1]["channels"] if selection["checked"] else None),
        "selected_channels_55": bool(selection["selected"] is not None and selection["checked"][-1]["channels"] == 55),
        "model_num_inputs": {"MSL": 55},
        "all_consistent": bool(
            boiler_columns[0] == boiler_columns[1] == boiler_columns[2]
            and all(b["channels"] == 20 for b in boiler_audits)
            and f5_audit["channels"] == 55
            and selection["selected"] is not None
            and selection["checked"][-1]["channels"] == 55),
    }
    known_ok = all(b["audit_ok"] for b in boiler_audits) and f5_audit["audit_ok"]
    if not known_ok:
        raise AssertionError("TS20 known-source audit mismatch: Boiler/F-5 counts or hashes changed")
    if not channels_consistent["all_consistent"]:
        raise AssertionError("channel consistency audit failed")
    selected = selection["selected"]
    tensors = None
    sources = []
    entry = None
    arrays = None
    if selected is not None:
        # Build entry metadata against a temporary directory first; final write later.
        tmp_root = Path(tempfile.mkdtemp(prefix=".prepare21.entry.", dir=str(root)))
        try:
            entry = prepare_source_entry(selected_info, tmp_root)
            # Recompute tensor metadata relative paths for final destination.
            for key, meta in entry["tensors"].items():
                meta["path"] = "data/blind_src/MSL/%s/%s" % (selected, Path(meta["path"]).name)
            if not entry["eligible"]:
                raise AssertionError("selected candidate entry is ineligible")
            if not entry["boundary"]["event_disjoint"] or entry["boundary"]["shared_event_train_val"]:
                raise AssertionError("selected candidate must be event-disjoint")
            sources = [entry]
            tensors = {
                key: meta for key, meta in entry["tensors"].items()
            }
            x = np.asarray(selected_info["x"], dtype=np.float64)
            y = np.asarray(selected_info["y"], dtype=np.int64).reshape(-1)
            train_end, val_end = entry["split"][1], entry["split"][2]
            arrays = {
                "train_x": np.ascontiguousarray(x[:train_end], dtype=np.float64),
                "train_y": np.ascontiguousarray(y[:train_end], dtype=np.int64),
                "val_x": np.ascontiguousarray(x[train_end:val_end], dtype=np.float64),
                "val_y": np.ascontiguousarray(y[train_end:val_end], dtype=np.int64),
            }
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
    plan = make_plan(entry, selection, dacad_root, root) if entry is not None else {
        "schema": "ts21-source-plan-v1", "version": "TS21.1", "experiment": "TS21",
        "stage": "source", "parent_plan": "../plan.json", "seeds": list(SEEDS),
        "sources": [], "model": {"num_inputs": {"MSL": 55}, "num_classes": 2,
                                 "channels": [128, 256, 512], "kernel_size": 7,
                                 "dilation_factor": 3, "stride": 1, "dropout": 0.1},
        "selection": {"rule": selection["rule"], "selected": None, "selected_rank": None,
                      "checked_ids": selection["checked_ids"], "stopped_after_selection": False},
        "note": "No eligible MSL candidate; no source tensors exported.",
    }
    audit = {
        "schema": "ts21-source-audit-v1",
        "experiment": "TS21",
        "stage": "source",
        "selected": selected,
        "selected_dataset": "MSL" if selected is not None else None,
        "selected_rank": selection["selected_rank"],
        "protocol": {
            "window": WINDOW,
            "stride": STRIDE,
            "window_label_rule": "1 iff any point in [start, start+window) is 1",
            "closed_intervals": True,
            "closed_interval_rule": "label[a:b+1]=1 for each anomaly_sequences [a,b]",
            "boiler_fraction": [BOILER_FRACTION[0], BOILER_FRACTION[1]],
            "boundary_rule": "TS20 Boiler: among cuts that do not split an event and yield normal+anomaly windows on both sides, choose closest to 0.8*N, tie -> smaller cut; split first, then build windows within each segment (N-100 windows per full segment)",
            "boiler_expected_ranges": {"Boiler": {"channels": 20}, "MSL": {"channels": 55}},
            "s1_protocol": "TS20 ordinary S1: standardize on train only (float64 mean/std ddof=0, zero->1, float32); Adam lr=1e-4 betas=(0.5,0.99) wd=1e-4; batch 128; 20 epochs; CE mean no class weights; order torch.Generator CPU manual_seed(seed*1000+epoch) randperm; selection max val AP, then max AUROC, then earliest epoch; seeds [42,1234,2026]",
        },
        "known_source_audit": boiler_audits + [f5_audit],
        "known_source_audit_all_ok": known_ok,
        "channel_consistency": channels_consistent,
        "msl_candidate_selection": selection,
        "inspection_trace": template["inspection_trace"],
        "permissions_evidence": {
            "only_source_side_data_used": True,
            "target_performance_read": False,
            "target_label_inspection_after_selection": False,
            "boiler_test_or_processed_target_csv_opened": False,
            "labeled_anomalies_full_csv_hashed": False,
            "note": "label CSV was filtered to F-5 and candidate rows; other rows' anomaly_sequences were not parsed; candidate loop stopped at first eligible source.",
        },
        "scripts": {},
        "outputs": {},
    }
    for name in ("prepare21.py", "train.py", "ts3_model.py"):
        p = root / name
        if p.is_file():
            audit["scripts"][name] = {"sha256": file_sha256(p), "bytes": p.stat().st_size}
    return {"audit": audit, "plan": plan, "sources": sources, "entry": entry,
            "selection": selection, "tensor_files": tensors, "arrays": arrays, "root": root}


def publish_artifacts(art, overwrite=False):
    root = Path(art["root"]).resolve()
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    final_dir = data_dir / "blind_src"
    final_sources = data_dir / "sources.json"
    final_plan = root / "plan.json"
    final_audit = root / "audit.json"
    selected = art["audit"]["selected"]
    # Compute publication metadata for audit (sources/plan hashes written first).
    existing = final_sources.is_file() and final_plan.is_file() and final_audit.is_file()
    if existing and not overwrite:
        # Verify existing selected artifacts against recomputation; idempotent skip.
        old_sources = json.loads(final_sources.read_text(encoding="utf-8-sig"))
        old_plan = json.loads(final_plan.read_text(encoding="utf-8-sig"))
        old_audit = json.loads(final_audit.read_text(encoding="utf-8-sig"))
        ok = (old_sources == art["sources"] and old_plan == art["plan"]
              and old_audit.get("selected") == selected
              and old_audit.get("msl_candidate_selection", {}).get("selected") == selected)
        if ok and selected is not None:
            for e in old_sources:
                for meta in e["tensors"].values():
                    p = root / meta["path"]
                    if not p.is_file() or file_sha256(p) != meta["sha256"] or p.stat().st_size != meta["bytes"]:
                        ok = False
        if ok:
            print("ALREADY PREPARED: existing data/blind_src, data/sources.json, plan.json and audit.json verify exactly", flush=True)
            return old_audit
        raise FileExistsError("refusing to overwrite existing TS21 source outputs (inspect then pass --overwrite)")
    tmp_dir = Path(tempfile.mkdtemp(prefix=".blind_src.tmp.", dir=str(data_dir)))
    try:
        if selected is not None and art.get("entry") is None:
            raise RuntimeError("missing selected entry for publication")
        if selected is not None:
            sdir = tmp_dir / "MSL" / selected
            sdir.mkdir(parents=True, exist_ok=True)
            for key, arr in art["arrays"].items():
                np.save(sdir / (key + ".npy"), arr, allow_pickle=False)
            # rewrite tensor metadata from temp files and verify against recomputed entry
            for key in ("train_x", "train_y", "val_x", "val_y"):
                p = sdir / (key + ".npy")
                rel = "data/blind_src/MSL/%s/%s.npy" % (selected, key)
                meta = tensor_meta(p, rel)
                if meta != art["entry"]["tensors"][key]:
                    raise AssertionError("tensor determinism check failed for " + key)
        if final_dir.exists() and selected is not None:
            if overwrite:
                if final_dir.resolve() != (data_dir / "blind_src").resolve():
                    raise AssertionError("unsafe overwrite target")
                shutil.rmtree(final_dir)
            else:
                # Existing dir without matching metadata was rejected above; do not merge silently.
                if any(final_dir.rglob("*")):
                    raise FileExistsError("data/blind_src exists; refusing to overwrite")
        if selected is not None:
            os.replace(tmp_dir, final_dir)
        else:
            shutil.rmtree(tmp_dir)
        # sources and plan first; audit includes their hashes.
        write_json_atomic(final_sources, art["sources"])
        write_json_atomic(final_plan, art["plan"])
        art["audit"]["outputs"] = {
            "sources_json": {"path": "data/sources.json", "sha256": file_sha256(final_sources),
                              "bytes": final_sources.stat().st_size},
            "plan_json": {"path": "plan.json", "sha256": file_sha256(final_plan),
                          "bytes": final_plan.stat().st_size},
            "blind_src": {"path": "data/blind_src", "selected": selected},
            "tensors": ({k: v for k, v in art["entry"]["tensors"].items()} if art["entry"] else {}),
            "weights_expected": "weights/MSL/%s/seed{seed}.pt (training not run here)" % selected if selected else None,
        }
        write_json_atomic(final_audit, art["audit"])
        return art["audit"]
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def prepare(dacad_root=DEFAULT_DACAD, root=ROOT, overwrite=False):
    root = Path(root).resolve()
    art = build_artifacts(dacad_root, root)
    selected = art["audit"]["selected"]
    # Save arrays of selected source for publication (from rebuilt entry data via selected_info)
    # build_artifacts stores arrays when selected.
    audit = publish_artifacts(art, overwrite=bool(overwrite))
    for b in audit["known_source_audit"]:
        wc = b["window_counts"]
        print("AUDIT %s/%s channels=%d split=%r train_windows=%d(n=%d,a=%d) val_windows=%d(n=%d,a=%d) event_disjoint=%s shared_event=%s ts20_match=%s" % (
            b["dataset"], b["source"], b["channels"], b["split"],
            wc["train"]["windows"], wc["train"]["normal"], wc["train"]["anomaly"],
            wc["val"]["windows"], wc["val"]["normal"], wc["val"]["anomaly"],
            b.get("event_disjoint"), b.get("shared_event_train_val"), b["matches_ts20_reference"]), flush=True)
    sel = audit["msl_candidate_selection"]
    for c in sel["checked"]:
        print("CANDIDATE rank=%d source=%s channels=%r eligible=%s reasons=%r split=%r window_counts=%r" % (
            c["rank"], c["source"], c.get("channels"), c.get("eligible"), c.get("reasons"),
            (c.get("boundary") or {}).get("split"), c.get("window_counts")), flush=True)
    print("SELECTED %r checked=%r stopped=%s remaining_not_opened=%d" % (
        audit["selected"], sel["checked_ids"], sel["stopped_after_selection"],
        len(sel["remaining_after_selection"])), flush=True)
    print("PREPARED source -> %s (audit.json, plan.json, data/sources.json%s)" % (
        root, ", data/blind_src" if selected is not None else ""), flush=True)
    return audit


def main(argv=None):
    ap = argparse.ArgumentParser(description="TS21 isolated source-side preparation and eligibility audit")
    ap.add_argument("--dacad-root", default=str(DEFAULT_DACAD), help="DACAD root for allowed source-side files only")
    ap.add_argument("--overwrite", action="store_true", help="replace our source outputs if they already exist")
    args = ap.parse_args(argv)
    prepare(args.dacad_root, ROOT, overwrite=bool(args.overwrite))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

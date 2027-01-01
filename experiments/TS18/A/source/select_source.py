#!/usr/bin/env python3
"""Source-selection scheduler for TS18 A.

Invokes the isolated screen script for each candidate in the fixed order and
consumes only its PASS/FAIL result (exit code / stdout token). It never opens
labels or detailed screening counts. The first passing candidate is locked.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CANDIDATE_ORDER = ["machine-3-%d" % i for i in (3, 4, 6, 7, 9, 10, 11, 2, 5, 8)]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smd-dir", default="D:/Datasets/DACAD/SMD")
    ap.add_argument("--label-dir", default="D:/Datasets/DACAD/SMD_label")
    ap.add_argument("--report-dir", default=str(ROOT / "screening"))
    ap.add_argument("--out", default=str(ROOT.parent / "selection.json"))
    args = ap.parse_args(argv)
    results = []
    selected = None
    for candidate in CANDIDATE_ORDER:
        report = Path(args.report_dir) / (candidate + ".json")
        cmd = [sys.executable, "-B", "-X", "utf8", str(ROOT / "screen.py"),
               "--candidate", candidate, "--smd-dir", args.smd_dir,
               "--label-dir", args.label_dir, "--report", str(report)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        token = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else ""
        if proc.returncode == 0 and token == "PASS":
            passed = True
        elif proc.returncode == 1 and token == "FAIL":
            passed = False
        else:
            raise RuntimeError("screen error for %s rc=%s out=%r err=%r" % (candidate, proc.returncode, proc.stdout, proc.stderr))
        results.append({"candidate": candidate, "passed": bool(passed)})
        if passed:
            selected = candidate
            break
    if selected is None:
        raise RuntimeError("no candidate passed train+val both-class screening")
    selection = {
        "schema": "ts18-source-selection-v1",
        "candidate_order": CANDIDATE_ORDER,
        "results": results,
        "selected_source": selected,
        "selected_index": len(results) - 1,
        "rule": "first candidate whose train and val windows both have normal and anomaly classes",
        "scheduler_input": "PASS/FAIL only (subprocess stdout token + exit code); no counts or labels read by scheduler",
        "detailed_records_dir": "screening",
    }
    write_json(args.out, selection)
    print("SELECTED " + selected, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

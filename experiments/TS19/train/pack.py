#!/usr/bin/env python3
"""TS19 sealing / segmented return archive utilities."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

from protocol19 import file_sha256, read_json, write_json
from verify import build_seal


def build_zip(root, out_path, members, compress=True):
    root = Path(root)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp.%d" % os.getpid())
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED,
                         compresslevel=6 if compress else None) as z:
        for rel in members:
            p = root / rel
            if not p.is_file():
                raise FileNotFoundError("zip member missing: " + str(p))
            z.write(p, arcname=rel)
    os.replace(tmp, out_path)
    return file_sha256(out_path)


def pack_segments(root, plan, seal_path=None, out_dir=None, segment_bytes=None):
    root = Path(root)
    if seal_path is None:
        seal_path = root / "seal.json"
    seal = read_json(seal_path)
    if out_dir is None:
        out_dir = root / "return"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if segment_bytes is None:
        segment_bytes = int(plan.get("pack", {}).get("segment_bytes", 134217728))
    result_files = sorted(k for k in seal["files"] if k.startswith("result/"))
    by_unit = {}
    for rel in result_files:
        parts = rel.split("/")
        unit = "/".join(parts[1:4])
        by_unit.setdefault(unit, []).append(rel)
    units = list(plan["units"])
    parts = []
    cur = []
    cur_bytes = 0
    cur_units = []
    def flush():
        nonlocal cur, cur_bytes, cur_units
        if not cur:
            return
        idx = len(parts)
        out = out_dir / ("part_%03d.zip" % idx)
        members = cur + ["seal.json"]
        h = build_zip(root, out, members)
        rec = {"part": out.name, "sha256": h, "bytes": int(out.stat().st_size),
               "members": members, "units": list(cur_units)}
        parts.append(rec)
        cur = []
        cur_bytes = 0
        cur_units = []
    for u in units:
        files = by_unit.get(u, [])
        if not files:
            continue
        sz = sum((root / f).stat().st_size for f in files)
        if cur and cur_bytes + sz > segment_bytes:
            flush()
        cur.extend(files)
        cur_bytes += sz
        cur_units.append(u)
    flush()
    manifest = {"schema": "ts19-return-manifest-v1", "utc": time.time(),
                "seal_sha256": file_sha256(seal_path), "segment_bytes": int(segment_bytes),
                "parts": parts, "units": len(units)}
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["seal", "segments", "zip"])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--segment-bytes", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    plan = read_json(root / "plan.json")
    if args.cmd == "seal":
        seal = build_seal(root, plan)
        print(json.dumps({"files": len(seal["files"])}))
    elif args.cmd == "segments":
        m = pack_segments(root, plan, segment_bytes=args.segment_bytes)
        print(json.dumps({"parts": len(m["parts"]), "units": m["units"]}))
    else:
        seal = read_json(root / "seal.json")
        out = Path(args.out) if args.out else root / "output.zip"
        h = build_zip(root, out, list(seal["files"]) + ["seal.json"])
        print(json.dumps({"out": str(out), "sha256": h}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

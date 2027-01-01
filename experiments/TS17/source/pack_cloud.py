#!/usr/bin/env python3
"""Build a deterministic upload-only archive for TS17 source S1 training."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from protocol import canonical_sha256, file_sha256, load_config, write_json

ROOT = Path(__file__).resolve().parent
CODE = [
    "config.json", "protocol.py", "tcn_no_norm.py", "model.py", "train.py",
    "requirements-cloud.txt", "README_CLOUD.md",
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "cloud_bundle" / "TS17_source_cloud.zip"))
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    try:
        out.relative_to(ROOT)
    except ValueError:
        raise ValueError("bundle must stay inside TS17/source")
    cloud = ROOT / "cloud_data"
    if not cloud.is_dir():
        raise FileNotFoundError(cloud)
    cfg = load_config(ROOT)
    allowed_data = {"manifest.json"}
    for source in cfg["source_order"]:
        allowed_data.add(source + "/source_sequence.npy")
        allowed_data.add(source + "/source_trainval_labels.npy")
    data_files = sorted(p for p in cloud.rglob("*") if p.is_file())
    rels = {p.relative_to(cloud).as_posix() for p in data_files}
    if rels != allowed_data:
        raise ValueError("cloud_data allowlist mismatch: " + repr(sorted(rels ^ allowed_data)))
    items = [(ROOT / name, "TS17/source/" + name) for name in CODE]
    items += [(p, "TS17/source/cloud_data/" + p.relative_to(cloud).as_posix()) for p in data_files]
    for p, arc in items:
        if not p.is_file():
            raise FileNotFoundError(p)
        low = arc.lower()
        if any(tok in low for tok in ("local_private", "test_label", "target_label", "targets/", "local_prep_report")):
            raise ValueError("forbidden archive member: " + arc)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p, arc in items:
            zi = zipfile.ZipInfo(arc, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, p.read_bytes())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("corrupt zip")
        members = z.namelist()
        if sorted(members) != sorted(arc for _, arc in items):
            raise AssertionError("zip member mismatch")
        for p, arc in items:
            if hashlib.sha256(z.read(arc)).hexdigest() != file_sha256(p):
                raise AssertionError("zip member hash mismatch: " + arc)
    tmp.replace(out)
    manifest = {
        "schema": "ts17-source-cloud-bundle-v1",
        "archive": out.name,
        "archive_bytes": out.stat().st_size,
        "archive_sha256": file_sha256(out),
        "member_count": len(items),
        "members": [{"path": arc, "sha256": file_sha256(p), "bytes": p.stat().st_size} for p, arc in items],
        "config_file_sha256": file_sha256(ROOT / "config.json"),
        "config_canonical_sha256": canonical_sha256(cfg),
        "forbidden_absent": ["local_private", "source test point labels", "all target sequences and labels", "local_prep_report.json"],
        "note": "Archive has top-level TS17/source/. Upload only this archive. local_private is never packed.",
    }
    write_json(out.parent / "TS17_source_cloud_manifest.json", manifest)
    print("CLOUD BUNDLE %s bytes=%d members=%d sha256=%s" % (out, out.stat().st_size, len(items), manifest["archive_sha256"]), flush=True)


if __name__ == "__main__":
    main()

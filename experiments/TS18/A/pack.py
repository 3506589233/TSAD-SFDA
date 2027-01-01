#!/usr/bin/env python3
"""Deterministic allowlist archiver used by job.py and local finalize.py."""
from __future__ import annotations
import hashlib, zipfile
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b: break
            h.update(b)
    return h.hexdigest()


def build_zip(root, out_path, members):
    root = Path(root)
    out = Path(out_path)
    members = sorted(set(members))
    for m in members:
        p = root / m
        if not p.is_file():
            raise FileNotFoundError(p)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for m in members:
            p = root / m
            zi = zipfile.ZipInfo(m, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, p.read_bytes())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("corrupt zip: " + str(out))
        if sorted(z.namelist()) != members:
            raise AssertionError("zip member set mismatch")
        for m in members:
            if hashlib.sha256(z.read(m)).hexdigest() != sha(root / m):
                raise AssertionError("zip member hash mismatch: " + m)
    tmp.replace(out)
    return sha(out)


def extract_verify(root, zip_path, target):
    root, target = Path(root), Path(target)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():
            p = target / m
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(z.read(m))
            if (root / m).is_file() and sha(root / m) != sha(p):
                raise AssertionError("extracted member differs: " + m)
    return True

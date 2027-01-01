#!/usr/bin/env python3
"""TS3 protocol utilities: hashing, windows, sampling, seals. No labels."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WINDOW = 100
TARGET_NAMES = [f"machine-1-{i}" for i in range(2, 9)]
SEEDS = [42, 1234, 2026]
GROUPS = ["A", "B", "C", "D", "E"]
ALIGN_GROUPS = ["B", "C", "D", "E"]


def canonical_json_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_sha256(obj):
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def file_sha256(path, chunk=4 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def bytes_sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_bytes_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path, obj):
    write_bytes_atomic(path, (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def write_jsonl_atomic(path, rows):
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in rows)
    write_bytes_atomic(path, text.encode("utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_protocol(root=ROOT):
    return read_json(Path(root) / "protocol.json")


def state_dict_digest(state_dict):
    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        a = t.numpy()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(a.shape)).encode("ascii"))
        h.update(str(a.dtype).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def partition_state_digest(state_dict, prefix):
    return state_dict_digest({k: v for k, v in state_dict.items() if k.startswith(prefix)})


def array_sha256(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()


def window_view(segment):
    x = np.asarray(segment)
    v = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0)[:-1].swapaxes(1, 2)
    if v.shape[0] != len(x) - WINDOW:
        raise AssertionError("unexpected window count")
    return v


def target_standardize(target_sequence):
    """TS1 DS2-K0 pure-target standardization, copied exactly."""
    x = np.asarray(target_sequence, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("target must be 2-D")
    lo = np.quantile(x, 0.01, axis=0)
    hi = np.quantile(x, 0.99, axis=0)
    clipped = np.clip(x, lo, hi)
    wm = clipped.mean(axis=0)
    ws = clipped.std(axis=0)
    rm = x.mean(axis=0)
    rs = x.std(axis=0)
    level1 = ws > 1e-8
    level2 = (~level1) & (rs > 1e-8)
    mean = np.where(level1, wm, rm).astype(np.float64)
    std = np.where(level1, ws, np.where(level2, rs, 0.0)).astype(np.float64)
    z = np.divide(x - mean, std, out=np.zeros_like(x, dtype=np.float64), where=std > 0.0).astype(np.float32)
    if not np.isfinite(z).all():
        raise FloatingPointError("non-finite target normalization")
    return z


def n_windows_for(sequence_length):
    return int(sequence_length) - WINDOW


def target_windows(root, protocol, machine):
    e = protocol["targets"][machine]
    seq = np.load(Path(root) / e["path"])
    if list(seq.shape) != list(e["shape"]) or str(seq.dtype) != e["dtype"]:
        raise ValueError("target array shape or dtype mismatch: " + machine)
    z = target_standardize(seq)
    w = np.ascontiguousarray(window_view(z), dtype=np.float32)
    if w.shape != (n_windows_for(e["shape"][0]), WINDOW, 38):
        raise AssertionError("unexpected TS3 window shape: " + str(w.shape))
    return w


def build_sampling(n_windows, machine, seed, protocol):
    rec = protocol["recovery"]
    ali = protocol["alignment"]
    R = int(rec["steps"])
    RB = int(rec["batch_size"])
    B = int(ali["batch_size"])
    A = int(ali["steps"])
    K = int(rec["n_blocks"])
    C = int(rec["mask_blocks"])
    h = hashlib.sha256(f"ts3-sampling-v1|{machine}|{seed}".encode("utf-8")).digest()
    seedseq = np.random.SeedSequence([int.from_bytes(h[i:i+4], "little") for i in range(0, 32, 4)])
    rng = np.random.default_rng(np.random.PCG64(seedseq))
    rec_idx = rng.integers(0, n_windows, size=(R, RB), dtype=np.int32)
    rec_keys = rng.random((R, RB, K), dtype=np.float32)
    rec_blocks = np.sort(np.argsort(rec_keys, axis=-1, kind="stable")[..., :C], axis=-1).astype(np.int8)
    ref_keys = rng.random((n_windows, K), dtype=np.float32)
    ref_blocks = np.sort(np.argsort(ref_keys, axis=-1, kind="stable")[..., :C], axis=-1).astype(np.int8)
    ali_orig = rng.integers(0, n_windows, size=(A, B), dtype=np.int32)
    ali_ref = rng.integers(0, n_windows, size=(A, B), dtype=np.int32)
    return {"recovery_orig_idx": rec_idx, "recovery_blocks": rec_blocks,
            "reference_blocks": ref_blocks, "alignment_orig_idx": ali_orig,
            "alignment_ref_idx": ali_ref}


def validate_sampling(s, n_windows, protocol):
    rec = protocol["recovery"]
    ali = protocol["alignment"]
    exp = {"recovery_orig_idx": (int(rec["steps"]), int(rec["batch_size"])),
           "recovery_blocks": (int(rec["steps"]), int(rec["batch_size"]), int(rec["mask_blocks"])),
           "reference_blocks": (n_windows, int(rec["mask_blocks"])),
           "alignment_orig_idx": (int(ali["steps"]), int(ali["batch_size"])),
           "alignment_ref_idx": (int(ali["steps"]), int(ali["batch_size"]))}
    if set(s.keys()) != set(exp.keys()):
        raise ValueError("unexpected sampling keys")
    for k, shp in exp.items():
        if tuple(s[k].shape) != shp:
            raise ValueError("sampling shape mismatch: " + k)
    for k in ("recovery_orig_idx", "alignment_orig_idx", "alignment_ref_idx"):
        if int(s[k].min()) < 0 or int(s[k].max()) >= n_windows:
            raise ValueError("window index out of range: " + k)
    for k in ("recovery_blocks", "reference_blocks"):
        b = s[k]
        if int(b.min()) < 0 or int(b.max()) >= int(rec["n_blocks"]):
            raise ValueError("block index out of range: " + k)
        if not np.all(np.diff(b.astype(np.int16), axis=-1) > 0):
            raise ValueError("duplicate block indices: " + k)


def block_mask_numpy(blocks, T=WINDOW, n_blocks=10):
    blocks = np.asarray(blocks)
    if T % n_blocks:
        raise ValueError("blocks must evenly split window")
    block_id = (np.arange(T, dtype=np.int16) * n_blocks) // T
    return (block_id[None, None, :] == blocks[:, :, None]).any(axis=1)


def load_state_dict_file(path):
    import torch
    obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict) or any(not hasattr(v, "detach") for v in obj.values()):
        raise ValueError("S1 cloud file must contain state_dict tensors only")
    return obj


def verify_cloud_data(root, protocol):
    root = Path(root)
    man = read_json(root / "cloud_data" / "manifest.json")
    if man.get("schema") != "ts3-cloud-data-v1":
        raise ValueError("bad TS3 cloud manifest schema")
    if man.get("protocol_sha256") != file_sha256(root / "protocol.json"):
        raise ValueError("cloud manifest protocol hash mismatch")
    expected = {}
    for m, e in protocol["targets"].items():
        expected[e["path"]] = (e["sha256"], int(e["bytes"]))
    for s, e in protocol["s1"].items():
        expected[e["state_dict_path"]] = (e["state_dict_sha256"], int(e["state_dict_bytes"]))
    got = {f["path"]: (f["sha256"], int(f["bytes"])) for f in man["files"]}
    if set(got) != set(expected):
        raise ValueError("cloud file allowlist mismatch")
    for p, (sha, size) in expected.items():
        fp = root / p
        if not fp.is_file() or fp.stat().st_size != size or file_sha256(fp) != sha:
            raise ValueError("cloud input hash/size mismatch: " + p)
    actual = set("cloud_data/" + x for x in list_relative_files(root / "cloud_data"))
    if actual != set(expected) | {"cloud_data/manifest.json"}:
        raise ValueError("cloud_data directory file set mismatch")
    for m, e in protocol["targets"].items():
        a = np.load(root / e["path"], mmap_mode="r")
        if list(a.shape) != list(e["shape"]) or str(a.dtype) != e["dtype"]:
            raise ValueError("target data contract mismatch: " + m)
    return man


def list_relative_files(base, excludes=()):
    base = Path(base)
    excludes = set(excludes)
    out = []
    for p in base.rglob("*"):
        if p.is_file():
            rel = p.relative_to(base).as_posix()
            if rel not in excludes:
                out.append(rel)
    return sorted(out)


def file_entries(base, relative_paths):
    out = []
    for rel in sorted(relative_paths):
        p = Path(base) / rel
        out.append({"path": rel, "sha256": file_sha256(p), "bytes": p.stat().st_size})
    return out


def write_sha_file(json_path):
    json_path = Path(json_path)
    sha_path = json_path.with_name(json_path.stem + ".sha256")
    text = file_sha256(json_path) + "  " + json_path.name + "\n"
    write_bytes_atomic(sha_path, text.encode("utf-8"))
    return sha_path


def check_sha_file(json_path):
    json_path = Path(json_path)
    sha_path = json_path.with_name(json_path.stem + ".sha256")
    parts = sha_path.read_text(encoding="utf-8").strip().split()
    if len(parts) < 2 or parts[0] != file_sha256(json_path) or parts[1] != json_path.name:
        raise ValueError("sidecar sha256 mismatch: " + str(sha_path))
    return parts[0]


def verify_run_seal(run_dir, hash_files=True):
    run_dir = Path(run_dir)
    seal_path = run_dir / "run_seal.json"
    got = check_sha_file(seal_path)
    seal = read_json(seal_path)
    if seal.get("schema") != "ts3-run-seal-v1":
        raise ValueError("bad run seal schema")
    if hash_files:
        expected = {e["path"] for e in seal["files"]}
        actual = set(list_relative_files(run_dir, ["run_seal.json", "run_seal.sha256"]))
        if actual != expected:
            raise ValueError("run seal file set mismatch")
        for e in seal["files"]:
            p = run_dir / e["path"]
            if p.stat().st_size != e["bytes"] or file_sha256(p) != e["sha256"]:
                raise ValueError("run seal file hash mismatch: " + e["path"])
    return seal, got


def verify_global_seal(root, hash_files=True):
    root = Path(root)
    seal_path = root / "outputs" / "FINAL_SEAL.json"
    got = check_sha_file(seal_path)
    seal = read_json(seal_path)
    if seal.get("schema") != "ts3-final-seal-v1":
        raise ValueError("bad final seal schema")
    if seal.get("protocol_sha256") != file_sha256(root / "protocol.json"):
        raise ValueError("final seal protocol hash mismatch")
    if hash_files:
        expected = {e["path"] for e in seal["files"]}
        out_actual = set("outputs/" + x for x in list_relative_files(root / "outputs", ["FINAL_SEAL.json", "FINAL_SEAL.sha256"]))
        extra = {"protocol.json", "cloud_data/manifest.json"}
        if not extra.issubset(expected):
            raise ValueError("final seal omits protocol/manifest anchors")
        actual = out_actual | extra
        if actual != expected:
            raise ValueError("global seal file set mismatch")
        for e in seal["files"]:
            p = root / e["path"]
            if p.stat().st_size != e["bytes"] or file_sha256(p) != e["sha256"]:
                raise ValueError("global seal file hash mismatch: " + e["path"])
    return seal, got

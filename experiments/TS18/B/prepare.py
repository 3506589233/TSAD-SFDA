#!/usr/bin/env python3
"""Local preparation for TS18-B: stage sealed inputs and build inputB.zip.

No target labels are read or packaged.  Only code, S1 weights, raw target
sequences, TS15/TS17 protocol metadata and TS17 sealed result arrays are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TS17 = HERE.parent.parent / "TS17"
SEEDS = (42, 1234, 2026)
SOURCES = ("machine-1-1", "machine-2-1")
TARGETS = ("machine-2-2", "machine-2-5", "machine-2-8")
REF_INPUTS = ("raw", "NH_P10")
ALIGNS = ("fixed", "shared")
POOLS = ("UU", "G60")
FORMAL_COMBOS = tuple(f"{r}_{a}_{p}" for r in REF_INPUTS for a in ALIGNS for p in POOLS)
ORACLE_POOLS = ("normal", "random1", "random2", "random3")
ORACLE_COMBOS = tuple(f"NH_P10_{a}_{p}" for a in ALIGNS for p in ORACLE_POOLS)
UNITS = tuple(f"{s}/{t}/seed{seed}" for s in SOURCES for t in TARGETS for seed in SEEDS)


def sha_file(path, chunk=4 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def canonical_sha(obj):
    return sha_bytes(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def copy_verified(src, dst, expected_sha=None, expected_bytes=None):
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        raise FileNotFoundError(str(src))
    if expected_bytes is not None and src.stat().st_size != int(expected_bytes):
        raise ValueError("source byte size mismatch: " + str(src))
    got = sha_file(src)
    if expected_sha is not None and got != expected_sha:
        raise ValueError("source hash mismatch: " + str(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    if sha_file(dst) != got:
        raise IOError("copy hash mismatch: " + str(dst))
    return {"path": dst.as_posix(), "sha256": got, "bytes": dst.stat().st_size}


def stage_inputs():
    if not (TS17 / "plan.json").is_file():
        raise FileNotFoundError("TS17 sibling workspace is required")
    plan17 = read_json(TS17 / "plan.json")
    proto17 = read_json(TS17 / "bundle" / "protocol.json")
    targets17 = read_json(TS17 / "targets.json")

    # 1) Vendored, unchanged TS17 adaptation primitives.
    vendor_sources = {
        "ref17/ts3_model.py": TS17 / "bundle" / "ts3_model.py",
        "ref17/ts3_protocol.py": TS17 / "bundle" / "ts3_protocol.py",
        "ref17/recovery.py": TS17 / "recovery.py",
        "ref17/ops.py": TS17 / "recover" / "ops.py",
        "ref17/bank.py": TS17 / "align" / "bank.py",
    }
    vendor_meta = {}
    for dst_rel, src in vendor_sources.items():
        e = copy_verified(src, HERE / dst_rel)
        vendor_meta[dst_rel] = {"source": src.as_posix(), "sha256": e["sha256"], "bytes": e["bytes"]}

    # 2) Exact TS17 protocol and plan anchors.
    inputs = HERE / "inputs"
    plan_copy = copy_verified(TS17 / "plan.json", inputs / "ts17_plan.json")
    proto_copy = copy_verified(TS17 / "bundle" / "protocol.json", inputs / "ts17_protocol.json")

    # 3) S1 weights for the two source machines (all three seeds).
    sources = {s: {} for s in SOURCES}
    for source in SOURCES:
        for seed in SEEDS:
            if source == "machine-1-1":
                src = TS17 / "bundle" / "cloud_data" / "s1" / f"seed{seed}_state_dict.pt"
            else:
                src = TS17 / "weights" / source / f"{seed}.pt"
            dst = inputs / "s1" / source / f"{seed}.pt"
            e = copy_verified(src, dst)
            sources[source][str(seed)] = {"path": dst.relative_to(HERE).as_posix(), "sha256": e["sha256"], "bytes": e["bytes"]}

    # 4) Raw target sequences only; no label paths or label arrays are opened.
    targets = {}
    for target in TARGETS:
        info = targets17[target]
        src = TS17 / "bundle" / info["path"]
        dst = inputs / "targets" / f"{target}.npy"
        e = copy_verified(src, dst, expected_sha=info["sha256"], expected_bytes=info["bytes"])
        a = np.load(dst, allow_pickle=False)
        if list(a.shape) != list(info["shape"]) or str(a.dtype) != str(info["dtype"]):
            raise ValueError("target array contract mismatch: " + target)
        if a.ndim != 2 or int(a.shape[0]) <= 100:
            raise ValueError("target sequence too short: " + target)
        targets[target] = {
            "path": dst.relative_to(HERE).as_posix(), "sha256": e["sha256"], "bytes": e["bytes"],
            "shape": list(info["shape"]), "dtype": str(info["dtype"]), "n_windows": int(a.shape[0]) - 100,
        }

    # 5) TS17 sealed indices/scores/state/done for the 18 units.
    sealed = {}
    for unit in UNITS:
        source, target, seed_s = unit.split("/")
        seed = int(seed_s[4:])
        src_dir = TS17 / "result" / unit
        done_src = read_json(src_dir / "done.json")
        state_src = read_json(src_dir / "state.json")
        expected_files = done_src.get("files", {})
        for fn in ("state.json", "index.npz", "scores.npz"):
            if fn not in expected_files:
                raise ValueError("TS17 done files missing " + fn + " in " + unit)
            got = sha_file(src_dir / fn)
            if got != expected_files[fn]:
                raise ValueError("TS17 sealed file hash mismatch: " + unit + "/" + fn)
        if state_src.get("route") != unit:
            raise ValueError("TS17 state route mismatch: " + unit)
        if state_src.get("source") != sources[source][str(seed)]["sha256"]:
            raise ValueError("TS17 state source hash mismatch: " + unit)
        if state_src.get("target") != targets[target]["sha256"]:
            raise ValueError("TS17 state target hash mismatch: " + unit)
        if state_src.get("plan") != plan_copy["sha256"]:
            raise ValueError("TS17 state plan hash mismatch: " + unit)
        dst_dir = inputs / "sealed" / source / target / seed_s
        sealed[unit] = {}
        for key, fn in (("index", "index.npz"), ("scores", "scores.npz"), ("state", "state.json"), ("done", "done.json")):
            dst = dst_dir / fn
            e = copy_verified(src_dir / fn, dst, expected_sha=expected_files.get(fn))
            sealed[unit][key] = {"path": dst.relative_to(HERE).as_posix(), "sha256": e["sha256"], "bytes": e["bytes"]}
        with np.load(src_dir / "index.npz", allow_pickle=False) as z:
            for k in ("ref", "f_UU", "f_G60", "p_UU", "p_G60", "Frozen"):
                if k not in z.files:
                    raise KeyError("TS17 sealed index missing " + k + " in " + unit)
            sealed[unit]["n_windows"] = int(z["Frozen"].shape[0])

    # 6) Locked protocol / configuration.
    nh = plan17["configs"]["NH"]
    rec_cfg = {
        "name": "TS15/TS17 chanFill_NH Fill P10 recomputed all-window",
        "kind": "conv", "steps": 500, "batch": 128, "segments": 10, "removed": 3,
        "sharing": "channel", "basis": "pool", "fraction": 0.1, "init": "prefill",
        "order": "write", "valid_only": bool(nh["valid_only"]), "anchor": nh["anchor"],
        "positive": bool(nh["positive"]), "weighted": bool(nh["weighted"]),
        "temp": float(nh["temp"]), "lr": float(nh["lr"]), "wd": float(nh["wd"]),
        "scale": float(nh["scale"]), "view": nh["view"], "rewrite": bool(nh["rewrite"]),
        "ab": nh["ab"], "family": "chanFill_NH", "rule": "Fill_P10",
    }
    align_cfg = {
        "steps": 200, "batch_size": 128, "optimizer": {
            "name": "Adam", "lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0,
        },
        "lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0,
        "sigmas": [0.25, 0.5, 1.0, 2.0],
        "mmd_impl": "TS2 biased MMD2 including diagonal; TS17 run5.mmd2_torch numeric order",
        "trainable": "encoder only", "head": "frozen", "source_model": "frozen source encoder for fixed reference; shared target encoder trains both sides",
        "reset": "fresh strict S1 reload and fresh Adam for every combo",
        "reference_pool": "always full N for reference sampling; sealed TS17 ref stream",
        "eval_batch_size": 512,
    }
    config = {
        "schema": "ts18-b-protocol-v1", "experiment": "TS18-B",
        "sources": list(SOURCES), "targets": list(TARGETS), "seeds": list(SEEDS),
        "units": list(UNITS), "snapshots": [0, 50, 100, 200],
        "formal": {
            "factors": {"reference_input": list(REF_INPUTS), "alignment": list(ALIGNS), "target_pool": list(POOLS)},
            "combos": list(FORMAL_COMBOS), "snapshots": [0, 50, 100, 200], "primary_step": 200,
            "reuse_endpoints": {"NH_P10_fixed_UU": "NH_UU", "NH_P10_fixed_G60": "NH_G60"},
            "reuse_tolerance_mae": 0.0005,
            "reuse_note": "sealed TS17 equivalent endpoints reused for step200; rerun kept as *_step200_rerun and deviation recorded",
            "raw_reference_note": "raw reference and target batches are independent sealed TS17 streams; gradient zero/tiny flags recorded per step",
            "oracle_note": "oracle uses NH_P10 full reference and swaps only the target pool among equal-size normal and random1..3 pools",
        },
        "oracle": {
            "reference_input": "NH_P10", "aligns": list(ALIGNS), "pools": list(ORACLE_POOLS),
            "combos": list(ORACLE_COMBOS), "pool_dir": "oracle_pools",
            "pool_file_pattern": "{target}.npy", "pool_dtype": "int64",
            "pool_rule": "strictly increasing normal window starts in [0,N); random1..3 target-level equal-size draws without replacement from full N",
            "requires_formal_seal": True,
        },
        "protocol": {
            "window": 100, "channels": 38, "stride": 1,
            "target_standardization": "TS17 bundle ts3_protocol.target_standardize/q_low=.01,q_high=.99,pure target",
            "alignment": align_cfg, "recovery": rec_cfg,
            "ts17_nh_config": nh,
            "label_access": "none; no target label file is read or packaged",
        },
        "inputs": {"sources": sources, "targets": targets, "sealed": sealed},
        "reference": {
            "ts17_plan_path": plan_copy["path"], "ts17_plan_sha256": plan_copy["sha256"],
            "ts17_protocol_path": proto_copy["path"], "ts17_protocol_sha256": proto_copy["sha256"],
            "ts17_nh_config": nh,
            "vendored_files": vendor_meta,
        },
    }
    # Code hashes are filled after all code files exist; callers run this after writing code.
    code_files = [
        "engine_b.py", "job.py", "prepare.py", "precheck.py", "verify_local.py", "test_synthetic.py", "test_pipeline.py",
        "ref17/ts3_model.py", "ref17/ts3_protocol.py", "ref17/recovery.py", "ref17/ops.py", "ref17/bank.py",
    ]
    config["code_sha256"] = {rel: sha_file(HERE / rel) for rel in code_files if (HERE / rel).is_file()}
    write_json(HERE / "config.json", config)
    side = {
        "schema": "ts18-b-config-hash-v1",
        "config_sha256": canonical_sha(config),
        "config_file_sha256": sha_file(HERE / "config.json"),
        "code_sha256": config["code_sha256"],
        "input_sha256": {
            "sources": {s: {k: v["sha256"] for k, v in d.items()} for s, d in sources.items()},
            "targets": {k: v["sha256"] for k, v in targets.items()},
            "sealed": {u: {k: v["sha256"] for k in ("index", "scores", "state", "done") for v in [sealed[u][k]]} for u in UNITS},
        },
    }
    write_json(HERE / "config_sha256.json", side)
    return config, side


def package_zip():
    """Build inputB.zip with paths relative to B; extract under B root."""
    excludes = {"inputB.zip", "inputB_manifest.json"}
    skip_dirs = {"formal", "oracle", "__pycache__", ".git"}
    files = []
    for p in sorted(HERE.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(HERE).as_posix()
        parts = set(rel.split("/"))
        if rel in excludes or parts & skip_dirs or p.name.startswith(".") or p.suffix == ".pyc":
            continue
        if rel.endswith(".zip") or rel.endswith(".tmp") or ".tmp." in p.name:
            continue
        files.append(rel)
    manifest = {
        "schema": "ts18-b-input-manifest-v1",
        "created_utc": time.time(),
        "config_sha256": read_json(HERE / "config_sha256.json")["config_sha256"],
        "files": [{"path": rel, "sha256": sha_file(HERE / rel), "bytes": (HERE / rel).stat().st_size} for rel in files],
    }
    write_json(HERE / "inputB_manifest.json", manifest)
    zip_path = HERE / "inputB.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=8, compresslevel=1) as z:
        for rel in files + ["inputB_manifest.json"]:
            z.write(HERE / rel, rel)
    return {"zip": str(zip_path), "sha256": sha_file(zip_path), "bytes": zip_path.stat().st_size, "n_files": len(files) + 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repackage", action="store_true", help="only rebuild manifest/zip from current B tree")
    args = ap.parse_args()
    if not args.repackage:
        cfg, side = stage_inputs()
        print("staged", len(UNITS), "units", "config", side["config_sha256"])
    out = package_zip()
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()

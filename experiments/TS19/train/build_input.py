#!/usr/bin/env python3
"""Assemble TS19 cloud input.zip from sealed TS17/TS18A artifacts (local only)."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TS17 = HERE.parent.parent / "TS17"
TS18A = HERE.parent.parent / "TS18" / "A"
sys.path.insert(0, str(HERE))

import plan19
from protocol19 import file_sha256, read_json, write_json, load_pure_state_dict, build_model_from_cfg
from pack import build_zip

CODE_FILES = ["job.py", "worker.py", "engine19.py", "nh19.py", "protocol19.py", "plan19.py",
              "verify.py", "pack.py"]
LIB_FILES = ["lib/__init__.py", "lib/ts3_model.py", "lib/ts3_protocol.py", "lib/recovery.py",
             "lib/recover/__init__.py", "lib/recover/ops.py", "lib/align/__init__.py",
             "lib/align/bank.py"]

SOURCES_META = {
    "machine-1-1": {"kind": "ts17_s1", "dir": TS17 / "bundle" / "cloud_data" / "s1",
                    "pattern": "seed{seed}_state_dict.pt"},
    "machine-2-1": {"kind": "ts17_weights", "dir": TS17 / "weights" / "machine-2-1",
                    "pattern": "{seed}.pt"},
    "machine-3-3": {"kind": "ts18a_weights", "dir": TS18A / "weights" / "machine-3-3",
                    "pattern": "{seed}.pt"},
}


def main():
    plan = plan19.real_plan()
    train = HERE
    for d in ("targets", "weights", "old", "precheck", "result", "work", "logs", "return"):
        p = train / d
        if p.exists():
            shutil.rmtree(p)
    for f in ("plan.json", "input_manifest.json", "input.zip", "seal.json", "verify_report.json",
              "return_report.json", "old_manifest.json", "old_meta.json", "README_CLOUD.md"):
        p = train / f
        if p.exists():
            p.unlink()
    write_json(train / "plan.json", plan)
    write_json(train / "old_manifest.json", {
        "schema": "ts19-old-sources-v1",
        "ts17_result": str(TS17 / "result").replace("\\", "/"),
        "ts18a_result": str(TS18A / "result").replace("\\", "/"),
        "units": len(plan["units"]),
    })
    target_files = {}
    for source, targets in plan["routes"].items():
        for target in targets:
            if target in target_files:
                continue
            p17 = TS17 / "bundle" / "cloud_data" / "targets" / (target + ".npy")
            p18 = TS18A / "bundle" / "cloud_data" / "targets" / (target + ".npy")
            src = p17 if p17.is_file() else p18
            if not src.is_file():
                raise FileNotFoundError("target sequence missing: " + target)
            if p17.is_file() and p18.is_file() and file_sha256(p17) != file_sha256(p18):
                raise AssertionError("TS17/TS18A target file mismatch: " + target)
            dst = train / "targets" / (target + ".npy")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            target_files[target] = {"sha256": file_sha256(dst), "bytes": dst.stat().st_size,
                                    "source": str(src).replace("\\", "/")}
    weight_meta = {}
    for source in plan["sources"]:
        meta = SOURCES_META[source]
        for seed in plan["seeds"]:
            src = meta["dir"] / meta["pattern"].format(seed=seed)
            if not src.is_file():
                raise FileNotFoundError("source weight missing: " + str(src))
            dst = train / "weights" / source / ("seed%d.pt" % int(seed))
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            sd = load_pure_state_dict(dst)
            build_model_from_cfg(plan["model"], sd)
            weight_meta["%s/seed%d.pt" % (source, seed)] = {
                "sha256": file_sha256(dst), "bytes": dst.stat().st_size,
                "source": str(src).replace("\\", "/"), "kind": meta["kind"], "keys": len(sd)}
    old_meta = {}
    for unit in plan["units"]:
        source, target, seed_s = unit.split("/")
        seed = int(seed_s[4:])
        if source in ("machine-1-1", "machine-2-1"):
            od = TS17 / "result" / source / target / seed_s
        else:
            od = TS18A / "result" / source / target / seed_s
        done = read_json(od / "done.json")
        for f in ("scores.npz", "index.npz", "state.json"):
            if f not in done.get("files", {}):
                raise AssertionError("old done missing file: %s/%s" % (od, f))
            if file_sha256(od / f) != done["files"][f]:
                raise AssertionError("old done hash mismatch: %s/%s" % (od, f))
        with np.load(od / "scores.npz", allow_pickle=False) as z:
            sc = {k: np.asarray(z[k]) for k in z.files}
        score_origin = str((od / "scores.npz")).replace("\\", "/")
        if not all(k in sc for k in ("Frozen", "NH_UU", "NH_G60")):
            # Old domain routes reused by TS17 keep their 21 sealed TS16 scores;
            # TS17 only added B10_G60 and the sealed index/streams.
            ts16 = TS17.parent / "TS16" / "results" / target / seed_s / "scores.npz"
            if not ts16.is_file():
                raise KeyError("old scores missing Frozen/NH_UU/NH_G60 and TS16 fallback absent: " + unit)
            with np.load(ts16, allow_pickle=False) as z:
                sc16 = {k: np.asarray(z[k]) for k in z.files}
            for k in ("Frozen", "NH_UU", "NH_G60"):
                if k not in sc16:
                    raise KeyError("TS16 old scores missing %s: %s" % (k, unit))
                sc[k] = sc16[k]
            score_origin = str(ts16).replace("\\", "/")
        with np.load(od / "index.npz", allow_pickle=False) as z:
            ix = {k: np.asarray(z[k]) for k in z.files}
        for src_k, dst_k in (("f_UU", "f_uu"), ("f_G60", "f_g60"), ("p_G60", "p_g60")):
            if src_k not in ix:
                raise KeyError("old index missing %s: %s" % (src_k, unit))
            ix[dst_k] = ix.pop(src_k)
        if "ref" not in ix:
            raise KeyError("old index missing ref: " + unit)
        raw = np.load(train / "targets" / (target + ".npy"), allow_pickle=False)
        n = int(raw.shape[0]) - 100
        steps, batch = int(plan["train"]["steps"]), int(plan["train"]["batch"])
        if ix["ref"].shape != (steps, batch):
            raise AssertionError("old ref shape %r in %s" % (ix["ref"].shape, unit))
        for k in ("f_uu", "f_g60"):
            if ix[k].shape != (steps, batch):
                raise AssertionError("old %s shape %r in %s" % (k, ix[k].shape, unit))
        p60 = np.asarray(ix["p_g60"], dtype=np.int64)
        if p60.ndim != 1 or len(p60) == 0 or len(np.unique(p60)) != len(p60) or p60.min() < 0 or p60.max() >= n:
            raise AssertionError("old p_g60 invalid shape/range %r in %s" % (p60.shape, unit))
        for k in ("Frozen", "NH_UU", "NH_G60"):
            if sc[k].shape != (n,) or sc[k].dtype != np.float32:
                raise AssertionError("old score %s bad shape/dtype %r/%s in %s" % (k, sc[k].shape, sc[k].dtype, unit))
        dst = train / "old" / source / target / (seed_s + ".npz")
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, frozen=sc["Frozen"].astype(np.float32, copy=False),
                            nh_uu=sc["NH_UU"].astype(np.float32, copy=False),
                            nh_g60=sc["NH_G60"].astype(np.float32, copy=False),
                            ref=ix["ref"].astype(np.int64), f_uu=ix["f_uu"].astype(np.int64),
                            f_g60=ix["f_g60"].astype(np.int64), p_g60=ix["p_g60"].astype(np.int64))
        old_meta[unit] = {"scores_sha256": file_sha256(score_origin),
                          "scores_origin": score_origin,
                          "index_sha256": done["files"]["index.npz"],
                          "old_npz_sha256": file_sha256(dst),
                          "old_npz_bytes": dst.stat().st_size,
                          "n": n, "origin": str(od).replace("\\", "/")}
    write_json(train / "old_meta.json", old_meta)
    readme = "\n".join([
        "# TS19 blind training input (standalone Linux train)",
        "",
        "Upload ../trip/trip19.py separately (build(x, anchors, seed); x raw float32 [N+100,38],",
        "anchors [S,B] int64 starts; returns pos int64 [S,B] starts with -1 invalid, neg float32",
        "[S,B,100,38] standardized injected windows, stats with valid_mask). No target labels included.",
        "",
        "unzip input.zip -d train && cd train",
        "python job.py --lanes 2",
        "",
        "Flow: verify input_manifest.json -> old-example equivalence (recompute Frozen/NH_UU/NH_G60",
        "for machine-1-1/machine-2-2/seed42, MAE<=0.0005) -> two lanes blind units (skip verified",
        "done units, per-group cache, one trip build per pool reused by all groups and large neg",
        "cache deleted after that pool finishes) -> verify.py -> seal.json -> return/part_*.zip.",
        ""])
    (train / "README_CLOUD.md").write_text(readme, encoding="utf-8")
    members = list(CODE_FILES) + list(LIB_FILES) + ["plan.json", "old_manifest.json", "old_meta.json", "README_CLOUD.md"]
    members += sorted(("targets/" + t + ".npy") for t in target_files)
    members += sorted(("weights/" + s) for s in weight_meta)
    members += sorted("old/" + s + "/" + t + "/seed%d.npz" % int(seed)
                      for s, ts in plan["routes"].items() for t in ts for seed in plan["seeds"])
    for rel in members:
        if not (train / rel).is_file():
            raise FileNotFoundError("member missing: " + rel)
        if "label" in rel.lower():
            raise AssertionError("label-like file in input: " + rel)
    manifest = {"schema": "ts19-input-manifest-v1", "experiment": "TS19",
                "files": {rel: file_sha256(train / rel) for rel in members},
                "targets": len(target_files), "weights": len(weight_meta),
                "old_units": len(old_meta), "units": len(plan["units"]),
                "trip19_external": "../trip/trip19.py"}
    write_json(train / "input_manifest.json", manifest)
    members = members + ["input_manifest.json"]
    out = train / "input.zip"
    h = build_zip(train, out, sorted(members))
    print(json.dumps({"input_zip": str(out), "sha256": h, "bytes": out.stat().st_size,
                      "members": len(members), "targets": len(target_files),
                      "weights": len(weight_meta), "old_units": len(old_meta),
                      "uncompressed_bytes": sum((train / m).stat().st_size for m in members)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

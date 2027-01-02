#!/usr/bin/env python3
"""TS20 plan normalization and group grammar."""
from __future__ import annotations

import re
from pathlib import Path

from proto20 import read_json, file_sha256, canonical_sha256

BASE_GROUPS = ("Frozen", "F_UU_0", "F_UU_S", "F_UU_A", "F_G60_0", "F_G60_S", "F_G60_A",
               "J_UU_0", "J_UU_S", "J_UU_A", "J_G60_0", "J_G60_S", "J_G60_A")
EXTRA_GROUPS = ("J_UU_A_top", "J_UU_A_stable", "J_UU_A_match1", "J_UU_A_match2", "J_UU_A_match3",
                "Only_A", "J_UU_0_raw", "J_UU_A_raw")
ALL_GROUPS = BASE_GROUPS + EXTRA_GROUPS
BASE_RE = re.compile(r"^([FJ])_(UU|G60)_(0|S|A)$")
PROT_RE = re.compile(r"^J_UU_A_(top|stable|match[123])$")

def parse_group(name):
    if name == "Frozen":
        return {"name": name, "kind": "frozen", "align": None, "ref_input": None,
                "facet": None, "target_pool": None, "protect": "0", "protect_pool": None}
    if name == "Only_A":
        return {"name": name, "kind": "only_a", "align": None, "ref_input": None,
                "facet": None, "target_pool": None, "protect": "A", "protect_pool": "H"}
    m = BASE_RE.match(name)
    if m:
        facet, target_pool, protect = m.groups()
        return {"name": name, "kind": "base",
                "align": "fixed" if facet == "F" else "shared",
                "ref_input": "nh", "facet": facet,
                "target_pool": target_pool, "protect": protect,
                "protect_pool": "H" if protect in ("S", "A") else None}
    m = PROT_RE.match(name)
    if m:
        return {"name": name, "kind": "protect_pool", "align": "shared",
                "ref_input": "nh", "facet": "J", "target_pool": "UU",
                "protect": "A", "protect_pool": m.group(1)}
    if name in ("J_UU_0_raw", "J_UU_A_raw"):
        protect = "0" if name == "J_UU_0_raw" else "A"
        return {"name": name, "kind": "raw", "align": "shared",
                "ref_input": "raw", "facet": "J", "target_pool": "UU",
                "protect": protect, "protect_pool": "H" if protect == "A" else None}
    raise ValueError("bad TS20 group name: " + str(name))

def _load_extra_sources(root):
    p = Path(root) / "data" / "sources.json"
    if not p.is_file():
        return []
    obj = read_json(p)
    if isinstance(obj, dict) and "sources" in obj:
        obj = obj["sources"]
    if not isinstance(obj, list):
        raise ValueError("data/sources.json must be a list or {sources:[...]}")
    return obj

def normalize_plan(root, plan_path=None):
    root = Path(root).resolve()
    plan_path = Path(plan_path) if plan_path is not None else root / "plan.json"
    if not plan_path.is_absolute():
        plan_path = (root / plan_path).resolve()
    raw = read_json(plan_path)
    seeds = raw.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError("plan.seeds must be a non-empty list of non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seeds in plan")
    sources_in = list(raw.get("sources", []))
    extras = _load_extra_sources(root)
    source_map = {}
    for e in sources_in + extras:
        if not isinstance(e, dict):
            raise ValueError("source entry must be an object")
        ds, src = str(e.get("dataset", "")), str(e.get("source", ""))
        if not ds or not src:
            raise ValueError("source entry requires dataset and source")
        key = (ds, src)
        old = source_map.get(key, {})
        merged = dict(old)
        for k, v in e.items():
            if k not in merged or merged[k] in (None, ""):
                merged[k] = v
        if "channels" in merged:
            merged["channels"] = int(merged["channels"])
            if merged["channels"] not in (38, 20, 55):
                raise ValueError("unsupported channels at source %s: %r" % ("/".join(key), merged["channels"]))
        source_map[key] = merged
    model_block = raw.get("model", {})
    num_inputs = model_block.get("num_inputs", {}) if isinstance(model_block, dict) else {}
    mapping = raw.get("mapping", {}) if isinstance(raw.get("mapping", {}), dict) else {}
    tasks = raw.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("plan.tasks must be a non-empty list")
    norm_tasks = []
    seen = set()
    for t in tasks:
        if not isinstance(t, dict):
            raise ValueError("task must be an object")
        ds, src, tgt = str(t.get("dataset", "")), str(t.get("source", "")), str(t.get("target", ""))
        if not ds or not src or not tgt:
            raise ValueError("task requires dataset/source/target")
        if src == tgt:
            raise ValueError("task source equals target: " + ds + "/" + src)
        key = (ds, src, tgt)
        if key in seen:
            raise ValueError("duplicate task: " + "/".join(key))
        seen.add(key)
        extra = bool(t.get("extra", False))
        groups = list(t.get("groups", []))
        if not groups:
            groups = list(BASE_GROUPS + (EXTRA_GROUPS if extra else ()))
        if len(set(groups)) != len(groups):
            raise ValueError("duplicate groups in task: " + "/".join(key))
        for g in groups:
            parse_group(g)
        missing_base = [g for g in BASE_GROUPS if g not in groups]
        if missing_base:
            raise ValueError("task %s missing base groups %r" % ("/".join(key), missing_base))
        if extra:
            missing_extra = [g for g in EXTRA_GROUPS if g not in groups]
            if missing_extra:
                raise ValueError("extra task %s missing extra groups %r" % ("/".join(key), missing_extra))
        else:
            bad_extra = [g for g in groups if g in EXTRA_GROUPS]
            if bad_extra:
                raise ValueError("non-extra task %s has extra groups %r" % ("/".join(key), bad_extra))
        sm = source_map.get((ds, src), {})
        ch = sm.get("channels")
        if ch is None:
            tgt_info = mapping.get(ds + "/" + tgt)
            if isinstance(tgt_info, dict) and "shape" in tgt_info:
                ch = int(tgt_info["shape"][1])
        if ch is None and isinstance(num_inputs, dict):
            ch = num_inputs.get(ds)
        if ch is None and isinstance(model_block, dict):
            ch = model_block.get("num_inputs")
        if ch is not None:
            ch = int(ch)
            if ch not in (38, 20, 55):
                raise ValueError("unsupported channels %r at task %s" % (ch, "/".join(key)))
        nt = {"dataset": ds, "source": src, "target": tgt, "extra": extra, "groups": groups,
              "channels": ch, "split": sm.get("split"), "source_meta": dict(sm)}
        norm_tasks.append(nt)
    norm = {"schema": "ts20-plan-v1", "raw_version": raw.get("version"), "seeds": list(seeds),
            "tasks": norm_tasks, "sources": list(source_map.values()),
            "model": dict(model_block) if isinstance(model_block, dict) else {},
            "mapping": mapping, "adaptation": raw.get("adaptation"), "pools": raw.get("pools"),
            "reuse": raw.get("reuse"), "emphasis": raw.get("emphasis"),
            "raw_plan_path": str(plan_path), "plan_file_sha256": file_sha256(plan_path),
            "source_meta_files": {"data/sources.json": file_sha256(Path(root) / "data" / "sources.json")} if (Path(root) / "data" / "sources.json").is_file() else {}}
    norm["plan_sha256"] = canonical_sha256({k: v for k, v in norm.items() if k not in ("raw_plan_path", "plan_file_sha256", "plan_sha256", "source_meta_files")})
    return norm, raw

def units_for(norm, dataset_filter=None, unit_filter=None):
    out = []
    ds_filter = None
    if dataset_filter:
        if isinstance(dataset_filter, str):
            ds_filter = set(x.strip() for x in dataset_filter.split(",") if x.strip())
        else:
            ds_filter = set(dataset_filter)
    for task in norm["tasks"]:
        if ds_filter is not None and task["dataset"] not in ds_filter:
            continue
        for seed in norm["seeds"]:
            uid = "%s/%s/%s/seed%d" % (task["dataset"], task["source"], task["target"], int(seed))
            if unit_filter and str(unit_filter) not in uid:
                continue
            out.append({"id": uid, "dataset": task["dataset"], "source": task["source"],
                        "target": task["target"], "seed": int(seed), "task": task,
                        "channels": task["channels"], "source_meta": task["source_meta"],
                        "split": task["split"]})
    return out

def task_sha256(task):
    return canonical_sha256({k: task.get(k) for k in ("dataset", "source", "target", "extra", "groups", "channels")})

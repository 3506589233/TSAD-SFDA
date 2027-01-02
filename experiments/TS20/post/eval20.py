#!/usr/bin/env python3
"""TS20 post-seal evaluator, synthetic-testable, and Chinese tables generator.

Default use from the TS20 root:
    python -B -X utf8 post/eval20.py --seal-only [--dataset SMD]
    python -B -X utf8 post/eval20.py [--dataset SMD]

The seal stage never opens target-label paths.  A dataset's labels can be
opened only after its seal file exists and matches a fresh hash verification.
All outputs default to the TS20 root; tables.md leaves the conclusion section
for the project owner to fill in.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

DATASETS = ("SMD", "Boiler", "MSL")
METRICS = ["best_f1", "macro_f1", "ap", "auroc"]
WIN = 100
TOL = 1e-12
SAT_EPS = 1e-6
SEED_DEFAULT = (42, 1234, 2026)
RNG = np.random.default_rng

GRID = [f"{path}_{protect}_{filt}" for path in ("F", "J")
        for protect in ("UU", "G60") for filt in ("0", "S", "A")]
BASE_GROUPS = ["Frozen"] + GRID
EXTRA_GROUPS = [
    "J_UU_A_top", "J_UU_A_stable",
    "J_UU_A_match1", "J_UU_A_match2", "J_UU_A_match3",
    "Only_A", "J_UU_0_raw", "J_UU_A_raw",
]
BASE_SET = set(BASE_GROUPS)
EXTRA_SET = set(BASE_GROUPS) | set(EXTRA_GROUPS)
EXTRA_METHODS = ["J_UU_A_top", "J_UU_A_stable", "J_UU_A_match",
                 "Only_A", "J_UU_0_raw", "J_UU_A_raw"]
ALL_METHODS = BASE_GROUPS + EXTRA_METHODS
IDX_SETS = ("H", "top", "stable", "match1", "match2", "match3", "G60")
IDX_REQUIRED = ("p", "stability") + IDX_SETS

SMD_MAIN7 = [("machine-1-1", f"machine-1-{i}") for i in range(2, 9)]
SMD_MAIN6 = [("machine-1-1", f"machine-1-{i}") for i in (2, 3, 4, 5, 6, 8)]
SMD_1_7 = [("machine-1-1", "machine-1-7")]
SMD_SUPP_M1 = [("machine-1-1", t) for t in ("machine-2-2", "machine-2-5", "machine-2-8")]
SMD_SUPP_M2 = [("machine-2-1", t) for t in ("machine-2-2", "machine-2-5", "machine-2-8")]
SMD_SUPP6 = SMD_SUPP_M1 + SMD_SUPP_M2
SMD_ALL13 = sorted(SMD_MAIN7 + SMD_SUPP6)
BOILER_ENTITIES = ("1", "2", "3")
BOILER_TASKS = [(s, t) for s in BOILER_ENTITIES for t in BOILER_ENTITIES if s != t]


class SealError(RuntimeError):
    """Configuration, seal, or integrity verification failure."""


class PlanError(SealError):
    """Invalid or incomplete plan.json."""


def is_int(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def safe_id(value, what):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise PlanError(f"{what} 不是安全的单级标识: {value!r}")
    return value


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1) + "\n")


def load_plan(root):
    path = Path(root) / "plan.json"
    if not path.is_file():
        raise PlanError(f"缺少计划文件: {path}")
    raw = path.read_bytes()
    try:
        obj = json.loads(raw.decode("utf-8-sig"))
    except Exception as e:
        raise PlanError(f"plan.json 无法解析: {e}")
    if not isinstance(obj, dict):
        raise PlanError("plan.json 顶层必须为对象")
    return obj, sha256_bytes(raw)


def expected_routes(dataset):
    if dataset == "SMD":
        return {tuple(x): (x in SMD_MAIN7) for x in SMD_ALL13}
    if dataset == "Boiler":
        return {tuple(x): True for x in BOILER_TASKS}
    if dataset == "MSL":
        return None  # check count/source/no-self; targets are supplied by the plan
    raise PlanError(f"未知数据集: {dataset}")


def validate_split(split, where):
    if isinstance(split, str):
        if not split.strip():
            raise PlanError(f"{where}: split 字符串为空")
        return
    if isinstance(split, (list, tuple)):
        if len(split) != 3 or not all(is_int(x) for x in split):
            raise PlanError(f"{where}: split 必须是三个整数或非空字符串")
        if int(split[0]) != 0 or not (0 < int(split[1]) <= int(split[2])):
            raise PlanError(f"{where}: split 应满足 [0, 训练结束, 验证结束] 且 0<结束1<=结束2")
        return
    raise PlanError(f"{where}: split 应为整数三元组或非空字符串")


def validate_plan(plan, selected_datasets=None, require_source_metadata=True):
    """Validate plan structure, routes, group lists and source metadata.

    Only the selected datasets require source metadata; this lets SMD be sealed
    while Boiler/MSL source metadata is still being appended to plan.json.
    """
    if selected_datasets is None:
        selected = list(DATASETS)
    else:
        selected = list(dict.fromkeys(selected_datasets))
        if not selected or any(d not in DATASETS for d in selected):
            raise PlanError(f"--dataset 只能取 {DATASETS}: {selected}")
    if not isinstance(plan, dict):
        raise PlanError("plan 必须为对象")
    seeds = plan.get("seeds")
    if (not isinstance(seeds, list) or not seeds or
            not all(is_int(s) and int(s) > 0 for s in seeds) or
            len(set(int(s) for s in seeds)) != len(seeds)):
        raise PlanError("plan.seeds 必须为非空、互异的正整数列表")
    seeds = [int(s) for s in seeds]
    tasks_raw = plan.get("tasks")
    if not isinstance(tasks_raw, list) or not tasks_raw:
        raise PlanError("plan.tasks 必须为非空列表")
    tasks_by_dataset = {d: [] for d in DATASETS}
    seen = set()
    for i, t in enumerate(tasks_raw):
        where = f"tasks[{i}]"
        if not isinstance(t, dict):
            raise PlanError(f"{where} 必须为对象")
        for key in ("dataset", "source", "target", "extra", "groups"):
            if key not in t:
                raise PlanError(f"{where} 缺少 {key}")
        ds = t["dataset"]
        if ds not in DATASETS:
            raise PlanError(f"{where}: 未知 dataset {ds!r}")
        src = safe_id(t["source"], f"{where}.source")
        tgt = safe_id(t["target"], f"{where}.target")
        if src == tgt:
            raise PlanError(f"{where}: source 与 target 不能相同: {src}")
        extra = t["extra"]
        if not isinstance(extra, bool):
            raise PlanError(f"{where}: extra 必须为 bool")
        groups = t["groups"]
        if not isinstance(groups, list) or not all(isinstance(g, str) for g in groups):
            raise PlanError(f"{where}: groups 必须为字符串列表")
        expected = EXTRA_SET if extra else BASE_SET
        if len(groups) != len(set(groups)) or set(groups) != expected:
            missing = sorted(expected - set(groups))
            extra_g = sorted(set(groups) - expected)
            raise PlanError(f"{where}: groups 不符 extra={extra} 缺少={missing[:5]} 多余={extra_g[:5]}")
        key = (ds, src, tgt)
        if key in seen:
            raise PlanError(f"{where}: 重复任务 {key}")
        seen.add(key)
        canonical_groups = BASE_GROUPS + (EXTRA_GROUPS if extra else [])
        tasks_by_dataset[ds].append({
            "dataset": ds, "source": src, "target": tgt, "extra": extra,
            "groups": canonical_groups,
        })
    # Dataset protocol route checks.
    if len(tasks_by_dataset["SMD"]) != 13:
        raise PlanError(f"SMD 应有 13 个任务，实际 {len(tasks_by_dataset['SMD'])}")
    smd_map = {(t["source"], t["target"]): t["extra"] for t in tasks_by_dataset["SMD"]}
    expected_smd = {tuple(x): (tuple(x) in [tuple(y) for y in SMD_MAIN7]) for x in SMD_ALL13}
    if set(smd_map) != set(expected_smd):
        raise PlanError("SMD 路线集合不符：应为 7 主机 + 1-1/2-1 各到 2-2/2-5/2-8")
    for route, need_extra in expected_smd.items():
        if smd_map[route] != need_extra:
            raise PlanError(f"SMD {route}: extra 应为 {need_extra}")
    if len(tasks_by_dataset["Boiler"]) != 6:
        raise PlanError(f"Boiler 应有 6 个方向，实际 {len(tasks_by_dataset['Boiler'])}")
    boiler_set = {(t["source"], t["target"]) for t in tasks_by_dataset["Boiler"]}
    if boiler_set != set(BOILER_TASKS):
        raise PlanError("Boiler 路线集合不符：应覆盖 1/2/3 之间六个有向方向")
    for t in tasks_by_dataset["Boiler"]:
        if t["extra"] is not True:
            raise PlanError(f"Boiler {t['source']}->{t['target']}: extra 应为 true")
    msl = tasks_by_dataset["MSL"]
    if len(msl) != 26:
        raise PlanError(f"MSL 应有 26 个目标实体任务，实际 {len(msl)}")
    if any(t["source"] != "F-5" for t in msl):
        raise PlanError("MSL source 必须为 F-5")
    msl_targets = [t["target"] for t in msl]
    if len(set(msl_targets)) != 26 or "F-5" in msl_targets:
        raise PlanError("MSL 目标应为除 F-5 外 26 个互异同维实体")
    if any(t["extra"] is not False for t in msl):
        raise PlanError("MSL extra 应为 false")

    sources_raw = plan.get("sources", [])
    if not isinstance(sources_raw, list):
        raise PlanError("plan.sources 必须为列表")
    sources = {}
    for i, s in enumerate(sources_raw):
        where = f"sources[{i}]"
        if not isinstance(s, dict):
            raise PlanError(f"{where} 必须为对象")
        for key in ("dataset", "source", "channels", "split"):
            if key not in s:
                raise PlanError(f"{where} 缺少 {key}")
        ds = s["dataset"]
        if ds not in DATASETS:
            raise PlanError(f"{where}: 未知 dataset {ds!r}")
        src = safe_id(s["source"], f"{where}.source")
        channels = s["channels"]
        if not is_int(channels) or int(channels) <= 0:
            raise PlanError(f"{where}: channels 必须为正整数")
        validate_split(s["split"], where)
        key = (ds, src)
        if key in sources:
            raise PlanError(f"{where}: 重复 sources 条目 {key}")
        sources[key] = {"dataset": ds, "source": src,
                        "channels": int(channels), "split": s["split"]}
    if require_source_metadata:
        for ds in selected:
            needed = sorted({t["source"] for t in tasks_by_dataset[ds]})
            missing = [(ds, src) for src in needed if (ds, src) not in sources]
            if missing:
                raise PlanError(f"plan.sources 缺少所选数据集的源元数据: {missing}")
    return {
        "seeds": seeds,
        "tasks_by_dataset": tasks_by_dataset,
        "tasks": [t for ds in DATASETS for t in tasks_by_dataset[ds]],
        "sources": sources,
        "selected_datasets": selected,
        "plan_sha256": None,
    }


def normalize_rel(rel):
    if not isinstance(rel, str) or not rel.strip():
        raise SealError(f"非法相对路径: {rel!r}")
    text = rel.replace("\\", "/")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise SealError(f"必须为相对路径: {rel!r}")
    pp = PurePosixPath(text)
    if any(part in ("", ".", "..") for part in text.split("/")):
        raise SealError(f"非法相对路径: {rel!r}")
    if pp.is_absolute() or ".." in pp.parts:
        raise SealError(f"非法相对路径: {rel!r}")
    return pp.as_posix()


def _as_start_array(arr, name, n):
    a = np.asarray(arr)
    if a.ndim != 1:
        raise SealError(f"{name}: 起点必须为 1D，实际 shape={a.shape}")
    if a.size == 0:
        raise SealError(f"{name}: 起点集合为空")
    if a.dtype.kind not in "iu":
        if a.dtype.kind == "f" and np.isfinite(a).all() and np.all(a == np.floor(a)):
            a = a.astype(np.int64)
        else:
            raise SealError(f"{name}: 起点不是整数数组 dtype={a.dtype}")
    a = a.astype(np.int64, copy=False)
    if int(a.min()) < 0 or int(a.max()) >= n:
        raise SealError(f"{name}: 起点越界 [0,{n - 1}] 实际 [{int(a.min())},{int(a.max())}]")
    return a


def validate_index(index_path):
    with np.load(index_path, allow_pickle=False) as z:
        keys = set(z.files)
        missing = sorted(set(IDX_REQUIRED) - keys)
        if missing:
            raise SealError(f"{index_path}: index.npz 缺少键 {missing}")
        p = np.asarray(z["p"])
        st = np.asarray(z["stability"])
        if p.ndim != 1 or st.ndim != 1 or len(p) != len(st) or len(p) < 1:
            raise SealError(f"{index_path}: p/stability 必须为同长 1D 非空")
        if p.dtype.kind not in "fiu" or st.dtype.kind not in "fiu":
            raise SealError(f"{index_path}: p/stability 必须为数值")
        p = p.astype(float, copy=True)
        st = st.astype(float, copy=True)
        if not np.isfinite(p).all() or not np.isfinite(st).all():
            raise SealError(f"{index_path}: p/stability 含非有限值")
        if float(p.min()) < -1e-6 or float(p.max()) > 1 + 1e-6:
            raise SealError(f"{index_path}: 冻结概率 p 超出 [0,1]")
        n = int(len(p))
        sets = {}
        for k in IDX_SETS:
            sets[k] = _as_start_array(z[k], f"{index_path}:{k}", n)
        extra = sorted(keys - set(IDX_REQUIRED))
    return {"n": n, "p": p, "stability": st, "sets": sets, "extra_keys": extra}


def validate_scores(scores_path, expected_groups, n_windows):
    expected = list(expected_groups)
    try:
        with np.load(scores_path, allow_pickle=False) as z:
            keys = list(z.files)
            if len(keys) != len(set(keys)):
                raise SealError(f"{scores_path}: scores.npz 存在重复键")
            if len(keys) != len(expected) or set(keys) != set(expected):
                missing = sorted(set(expected) - set(keys))
                extra = sorted(set(keys) - set(expected))
                raise SealError(f"{scores_path}: 组数不符 raw={len(keys)} expected={len(expected)} "
                                f"缺少={missing[:5]} 多余={extra[:5]}")
            for g in expected:
                arr = np.asarray(z[g])
                if arr.ndim != 1 or len(arr) != n_windows:
                    raise SealError(f"{scores_path}:{g}: 1D 长度 {arr.shape} != {n_windows}")
                if arr.dtype.kind not in "fiu":
                    raise SealError(f"{scores_path}:{g}: 非数值 dtype {arr.dtype}")
                x = arr.astype(float, copy=False)
                if not np.isfinite(x).all():
                    raise SealError(f"{scores_path}:{g}: 含非有限值")
                if float(x.min()) < -1e-6 or float(x.max()) > 1 + 1e-6:
                    raise SealError(f"{scores_path}:{g}: 概率越界 [{x.min()},{x.max()}]")
    except SealError:
        raise
    except Exception as e:
        raise SealError(f"读取 {scores_path} 失败: {e}")


def validate_meta(meta_path, dataset, source, target, seed, expected_groups, n_windows):
    try:
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8-sig"))
    except Exception as e:
        raise SealError(f"meta.json 无法解析: {meta_path}: {e}")
    if not isinstance(meta, dict):
        raise SealError(f"meta.json 顶层必须为对象: {meta_path}")
    checks = {"dataset": dataset, "source": source, "target": target}
    for key, want in checks.items():
        if key in meta and meta[key] != want:
            raise SealError(f"{meta_path}: meta.{key}={meta[key]!r} != {want!r}")
    if "seed" in meta and (not is_int(meta["seed"]) or int(meta["seed"]) != seed):
        raise SealError(f"{meta_path}: meta.seed 不符")
    if "groups" in meta:
        g = meta["groups"]
        if not isinstance(g, list) or len(g) != len(set(g)) or set(g) != set(expected_groups):
            raise SealError(f"{meta_path}: meta.groups 与计划组名不符")
    for key in ("n_windows", "windows"):
        if key in meta:
            v = meta[key]
            if not is_int(v) or int(v) != n_windows:
                raise SealError(f"{meta_path}: meta.{key} 不符: {v!r} != {n_windows}")
    return meta


def read_input_header(path):
    path = Path(path)
    if not path.is_file():
        raise SealError(f"缺少输入序列: {path}")
    try:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
    except Exception as e:
        raise SealError(f"无法读取输入数组头: {path}: {e}")
    try:
        shape = tuple(int(x) for x in arr.shape)
        dtype = str(arr.dtype)
        kind = arr.dtype.kind
    finally:
        del arr
    if len(shape) != 2:
        raise SealError(f"输入必须为 N×C 二维数组: {path} shape={shape}")
    n_points, channels = shape
    if kind not in "fiu" or channels <= 0 or n_points < WIN + 1:
        raise SealError(f"输入形状/类型无效: {path} shape={shape} dtype={dtype}")
    return {"n_points": n_points, "channels": channels, "dtype": dtype,
            "sha256": sha256_file(path)}


def validate_done_unit(unit_dir, dataset, source, target, seed, expected_groups, n_windows):
    unit_dir = Path(unit_dir)
    for name in ("scores.npz", "index.npz", "meta.json"):
        if not (unit_dir / name).is_file():
            raise SealError(f"缺少文件: {unit_dir / name}")
    done_path = unit_dir / "done.json"
    if not done_path.is_file():
        raise SealError(f"缺少 done.json: {unit_dir}")
    try:
        done = json.loads(done_path.read_text(encoding="utf-8-sig"))
    except Exception as e:
        raise SealError(f"done.json 无法解析: {done_path}: {e}")
    files = done.get("files") if isinstance(done, dict) else None
    if not isinstance(files, dict) or not files:
        raise SealError(f"done.json 缺少非空 files 字典: {done_path}")
    verified = {}
    raw_for_norm = {}
    for rel_name, expected_hash in files.items():
        norm = normalize_rel(rel_name)
        if norm in verified:
            raise SealError(f"{done_path}: files 归一化后重复 {rel_name!r}")
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash):
            raise SealError(f"{done_path}: {rel_name} 的 sha256 格式非法")
        fp = unit_dir / Path(*PurePosixPath(norm).parts)
        if not fp.is_file():
            raise SealError(f"{done_path}: 缺少文件 {rel_name}")
        actual = sha256_file(fp)
        if actual.lower() != expected_hash.lower():
            raise SealError(f"哈希不符: {done_path}:{rel_name} expected={expected_hash.lower()} actual={actual}")
        verified[norm] = actual
        raw_for_norm[norm] = rel_name
    for req in ("scores.npz", "index.npz", "meta.json"):
        if req not in verified:
            raise SealError(f"{done_path}: files 未记录 {req}")
    listed = set(verified)
    extras = []
    for fp in sorted(unit_dir.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(unit_dir).as_posix()
        if rel == "done.json":
            continue
        if rel not in listed:
            extras.append(rel)
    if extras:
        raise SealError(f"{done_path}: 存在未列入 done.json 的文件 {extras}")
    meta = validate_meta(unit_dir / "meta.json", dataset, source, target, seed,
                         expected_groups, n_windows)
    return {"done_sha256": sha256_file(done_path), "files": dict(sorted(verified.items())),
            "meta": meta}


def build_dataset_seal(root, plan_raw, plan_spec, dataset):
    """Verify one dataset's complete units, hashes, inputs, weights and config.

    This function never accesses any label path."""
    root = Path(root)
    if dataset not in DATASETS:
        raise SealError(f"未知数据集: {dataset}")
    tasks = plan_spec["tasks_by_dataset"][dataset]
    seeds = plan_spec["seeds"]
    if not tasks:
        raise SealError(f"计划中没有 {dataset} 任务")
    task_by_route = {(t["source"], t["target"]): t for t in tasks}
    result_ds = root / "result" / dataset
    if not result_ds.is_dir():
        raise SealError(f"结果目录不存在: {result_ds}")
    expected_units = {(t["source"], t["target"], s) for t in tasks for s in seeds}
    # Find declared seed units and reject unexpected ones.
    found = set()
    for sd in sorted(result_ds.glob("*/*/seed*")):
        if not sd.is_dir():
            continue
        rel = sd.relative_to(result_ds)
        if len(rel.parts) != 3 or not rel.parts[2].startswith("seed"):
            continue
        try:
            seed = int(rel.parts[2][4:])
        except ValueError:
            raise SealError(f"非法种子目录: {sd}")
        key = (rel.parts[0], rel.parts[1], seed)
        if key not in expected_units:
            raise SealError(f"存在计划外结果单元: {dataset}/{'/'.join(rel.parts)}")
        if key in found:
            raise SealError(f"重复结果单元: {key}")
        found.add(key)
    for sp in sorted(result_ds.rglob("scores.npz")):
        rel = sp.relative_to(result_ds)
        if len(rel.parts) != 4 or rel.parts[2] != "seed" + rel.parts[2][4:]:
            raise SealError(f"存在计划外 scores.npz 路径: {sp}")
        try:
            seed = int(rel.parts[2][4:])
        except ValueError:
            raise SealError(f"存在非法种子目录: {sp}")
        if (rel.parts[0], rel.parts[1], seed) not in expected_units:
            raise SealError(f"存在计划外结果单元: {sp}")
    missing = sorted(expected_units - found)
    if missing:
        raise SealError(f"{dataset} 单元集合不完整: 期望{len(expected_units)}，实际{len(found)}，"
                        f"缺少示例={missing[:5]}")
    # Source configs for selected dataset and their own source inputs.
    needed_sources = sorted({t["source"] for t in tasks})
    inputs_manifest = {}
    weights_manifest = {}
    input_cache = {}
    for src in needed_sources:
        cfg = plan_spec["sources"].get((dataset, src))
        if cfg is None:
            raise SealError(f"plan.sources 缺少 {dataset}/{src}")
        # Source samples never enter the blind input tree. Check the source
        # model against the actual training record and each sealed unit below.
        for seed in seeds:
            rel_w = f"weights/{dataset}/{src}/seed{seed}.pt"
            wp = root / rel_w
            if not wp.is_file():
                raise SealError(f"缺少源权重: {wp}")
            if wp.stat().st_size <= 0:
                raise SealError(f"源权重为空: {wp}")
            weights_manifest[rel_w] = sha256_file(wp)
    units = []
    target_dims = {}
    for src, tgt, seed in sorted(expected_units):
        task = task_by_route[(src, tgt)]
        unit_dir = result_ds / src / tgt / f"seed{seed}"
        # Input target header.
        if tgt not in input_cache:
            info = read_input_header(root / "inputs" / dataset / f"{tgt}.npy")
            input_cache[tgt] = info
            inputs_manifest[f"inputs/{dataset}/{tgt}.npy"] = info["sha256"]
        info = input_cache[tgt]
        cfg = plan_spec["sources"][(dataset, src)]
        if info["channels"] != cfg["channels"]:
            raise SealError(f"{dataset}/{src}->{tgt}: 目标通道 {info['channels']} != 源 channels {cfg['channels']}")
        if tgt in target_dims and target_dims[tgt] != (info["n_points"], info["channels"]):
            raise SealError(f"{dataset}/{tgt}: 不同任务间输入形状不一致")
        target_dims[tgt] = (info["n_points"], info["channels"])
        n_points = info["n_points"]
        n_windows = n_points - WIN
        # File listing / hashes first.
        du = validate_done_unit(unit_dir, dataset, src, tgt, seed, task["groups"], n_windows)
        idx = validate_index(unit_dir / "index.npz")
        if idx["n"] != n_windows:
            raise SealError(f"{unit_dir}: 窗口数不符 index p 长度={idx['n']} 应为 N-100={n_windows}")
        if (unit_dir/'meta.json').exists():
            meta=json.loads((unit_dir/'meta.json').read_text(encoding='utf-8-sig'))
            if meta.get('schema')=='ts20-unit-meta-v1':
                if (meta['source_weights']['sha256'] != weights_manifest[f"weights/{dataset}/{src}/seed{seed}.pt"]
                    or meta['target_input']['sha256'] != info['sha256']
                    or meta['plan_file_sha256'] != sha256_file(root/'plan.json')):
                    raise SealError(f"{unit_dir}: recorded training input mismatch")
        validate_scores(unit_dir / "scores.npz", task["groups"], n_windows)
        units.append({
            "dataset": dataset, "source": src, "target": tgt, "seed": int(seed),
            "extra": bool(task["extra"]), "done_sha256": du["done_sha256"],
            "files": du["files"], "n_points": int(n_points),
            "n_windows": int(n_windows), "channels": int(info["channels"]),
            "input_rel": f"inputs/{dataset}/{tgt}.npy",
            "input_sha256": info["sha256"],
            "weight_rel": f"weights/{dataset}/{src}/seed{seed}.pt",
            "weight_sha256": weights_manifest[f"weights/{dataset}/{src}/seed{seed}.pt"],
            "groups": list(task["groups"]),
            "index_keys": list(IDX_REQUIRED) + idx["extra_keys"],
            "index_extra_keys": idx["extra_keys"],
            "index_set_sizes": {k: int(len(np.unique(v))) for k, v in idx["sets"].items()},
            "index_set_raw_sizes": {k: int(len(v)) for k, v in idx["sets"].items()},
        })
    # Optional provenance hash manifests embedded in plan.json.
    mapping = plan_raw.get("mapping")
    if mapping is not None:
        if not isinstance(mapping, dict):
            raise SealError("plan.mapping 必须为对象")
        if mapping:
            for tgt, (n_pts, ch) in target_dims.items():
                key = f"{dataset}/{tgt}"
                if key not in mapping:
                    raise SealError(f"plan.mapping 缺少 {key}")
                rec = mapping[key]
                if not isinstance(rec, dict):
                    raise SealError(f"plan.mapping[{key}] 必须为对象")
                if "sha256" in rec and str(rec["sha256"]).lower() != input_cache[tgt]["sha256"].lower():
                    raise SealError(f"plan.mapping[{key}].sha256 与输入文件不符")
                if "shape" in rec and list(rec["shape"]) != [int(n_pts), int(ch)]:
                    raise SealError(f"plan.mapping[{key}].shape 不符")
                if "points" in rec and (not is_int(rec["points"]) or int(rec["points"]) != n_pts):
                    raise SealError(f"plan.mapping[{key}].points 不符")
                if "windows" in rec and (not is_int(rec["windows"]) or int(rec["windows"]) != n_pts - WIN):
                    raise SealError(f"plan.mapping[{key}].windows 不符")
    inputs_decl = plan_raw.get("inputs")
    if inputs_decl is not None:
        if not isinstance(inputs_decl, dict):
            raise SealError("plan.inputs 必须为对象")
        if inputs_decl:
            for rel, actual in {**inputs_manifest, **weights_manifest}.items():
                if rel not in inputs_decl and rel.startswith("weights/") and dataset != "SMD":
                    record = json.loads((root/rel).with_suffix('.json').read_text(encoding='utf-8-sig'))
                    if record['checkpoint_sha256'] != actual or record['plan_sha256'] != sha256_file(root/'plan.json'):
                        raise SealError(f"source training hash mismatch {rel}")
                    continue
                if rel not in inputs_decl:
                    raise SealError(f"plan.inputs 缺少哈希记录 {rel}")
                if str(inputs_decl[rel]).lower() != str(actual).lower():
                    raise SealError(f"plan.inputs[{rel}] 与当前文件哈希不符")
    expected_group_rows = sum(len(t["groups"]) for t in tasks) * len(seeds)
    group_rows = sum(len(u["groups"]) for u in units)
    if group_rows != expected_group_rows:
        raise SealError(f"{dataset}: 组记录数 {group_rows} != {expected_group_rows}")
    plan_datasets = [d for d in DATASETS if d in plan_spec["tasks_by_dataset"]]
    source_cfg_for_ds = {f"{k[0]}/{k[1]}": v for k, v in plan_spec["sources"].items()
                         if k[0] == dataset}
    canonical_units = json.dumps(units, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    seal = {
        "schema": "ts20-seal-v1",
        "dataset": dataset,
        "verified_utc": time.time(),
        "root": ".",
        "plan_sha256": plan_spec["plan_sha256"],
        "script": Path(__file__).name,
        "counts": {
            "tasks": len(tasks), "seeds": list(seeds), "units": len(units),
            "extra_tasks": sum(1 for t in tasks if t["extra"]),
            "base_tasks": sum(1 for t in tasks if not t["extra"]),
            "score_group_rows": int(group_rows),
            "expected_score_group_rows": int(expected_group_rows),
            "expected_groups_base": len(BASE_GROUPS),
            "expected_groups_extra": len(EXTRA_SET),
            "targets": len(target_dims),
        },
        "source_configs": dict(sorted(source_cfg_for_ds.items())),
        "inputs": dict(sorted(inputs_manifest.items())),
        "weights": dict(sorted(weights_manifest.items())),
        "units": units,
        "units_digest": sha256_bytes(canonical_units.encode("utf-8")),
    }
    payload = {k: v for k, v in seal.items() if k not in ("verified_utc", "content_digest")}
    seal["content_digest"] = sha256_bytes(canonical_json(payload))
    return seal


def seal_file_path(out_dir, dataset):
    return Path(out_dir) / f"seal_{dataset}.json"


def write_dataset_seal(out_dir, seal):
    path = seal_file_path(out_dir, seal["dataset"])
    atomic_write_json(path, seal)
    return path


# === PART2 ===
def safe_div(a, b):
    if b is None or b == 0:
        return float("nan")
    try:
        if not np.isfinite(a) or not np.isfinite(b):
            return float("nan")
    except Exception:
        pass
    return float(a) / float(b)


def label_events(y):
    y = np.asarray(y, dtype=np.int64)
    if len(y) == 0:
        return []
    d = np.diff(np.r_[0, y, 0])
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def window_labels_from_points(y):
    """Window length 100, stride 1, N-100 windows (last full window omitted)."""
    y = np.asarray(y, dtype=np.int64)
    if y.ndim != 1 or len(y) < WIN + 1:
        raise ValueError(f"标签长度不足以形成 N-100 个 100 步窗: {y.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("标签超出 {0,1}")
    w = np.lib.stride_tricks.sliding_window_view(y, WIN)[:-1].max(axis=1).astype(np.int64)
    c = np.r_[0, y.cumsum()]
    if not np.array_equal(w, (c[WIN:-1] > c[:-WIN - 1]).astype(np.int64)):
        raise AssertionError("窗口标签 cumsum 校验失败")
    if len(w) != len(y) - WIN:
        raise AssertionError("窗口数不是 N-100")
    return w


def _finish_label(y, n_points, source_path):
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != n_points:
        raise ValueError(f"标签长度 {y.shape} 与输入点数 {n_points} 不符: {source_path}")
    if not np.isfinite(y).all() or not np.isin(y, (0, 1)).all():
        raise ValueError(f"标签非 0/1 或含非有限值: {source_path}")
    y = y.astype(np.int64)
    yw = window_labels_from_points(y)
    if len(yw) != n_points - WIN:
        raise AssertionError("窗口标签长度不符")
    return {"missing": "", "y_point": y, "y_window": yw,
            "events": label_events(y), "source_path": str(source_path)}


def _missing_label(reason="missing label", source_path=""):
    return {"missing": reason, "y_point": None, "y_window": None,
            "events": None, "source_path": str(source_path)}


def _read_smd_points(path, n_points):
    try:
        arr = np.loadtxt(path, dtype=float)
    except Exception as e:
        raise ValueError(f"SMD 标签无法读取: {path}: {e}")
    arr = np.asarray(arr)
    if arr.ndim != 1 or len(arr) != n_points:
        raise ValueError(f"SMD 标签长度 {arr.shape} 与输入点数 {n_points} 不符: {path}")
    return arr


def _parse_bit_string(text):
    t = str(text).strip().lower()
    if t in ("0", "1"):
        return int(t)
    try:
        v = float(t)
    except Exception:
        raise ValueError(f"非法标签值 {text!r}")
    if not np.isfinite(v) or not np.isin(v, (0.0, 1.0)):
        raise ValueError(f"非法标签值 {text!r}")
    return int(v)


def _read_boiler_labels(path, n_points):
    labels = []
    seen_any = False
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not row or all(str(c).strip() == "" for c in row):
                continue
            last = row[-1]
            try:
                bit = _parse_bit_string(last)
            except ValueError:
                if not seen_any:
                    # Header line: the last column is the label name.
                    seen_any = True
                    continue
                raise ValueError(f"Boiler 标签列含非法值 {last!r}: {path}")
            seen_any = True
            labels.append(bit)
    if not labels:
        raise ValueError(f"Boiler 标签为空: {path}")
    if len(labels) != n_points:
        raise ValueError(f"Boiler 标签长度 {len(labels)} 与输入点数 {n_points} 不符: {path}")
    return np.asarray(labels, dtype=np.int64)


def _collect_intervals(obj, out):
    if isinstance(obj, (list, tuple)):
        if len(obj) == 2 and all(
                isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))
                for x in obj):
            a, b = obj
            if not (np.isfinite(a) and np.isfinite(b) and float(a).is_integer() and float(b).is_integer()):
                raise ValueError(f"MSL 区间端点非整数: {obj!r}")
            out.append((int(a), int(b)))
            return
        for item in obj:
            _collect_intervals(item, out)
        return
    if isinstance(obj, str):
        s = obj.strip()
        if s == "":
            return
        try:
            val = ast.literal_eval(s)
        except Exception as e:
            raise ValueError(f"MSL 区间字符串无法解析: {obj!r}: {e}")
        _collect_intervals(val, out)
        return
    raise ValueError(f"MSL 区间格式无法解析: {obj!r}")


def _parse_msl_intervals(value):
    s = str(value).strip()
    if s == "" or s.lower() in ("nan", "none", "null", "[]"):
        return []
    try:
        val = ast.literal_eval(s)
    except Exception:
        try:
            val = json.loads(s)
        except Exception as e:
            raise ValueError(f"MSL anomaly_sequences 无法解析: {value!r}: {e}")
    out = []
    _collect_intervals(val, out)
    return out


def load_dataset_labels(label_root, dataset, target_lengths, plan_spec):
    """Read one dataset's labels.  Called only after that dataset is unlocked."""
    label_root = Path(label_root)
    tasks = plan_spec["tasks_by_dataset"][dataset]
    targets = sorted({t["target"] for t in tasks})
    out = {}
    if dataset == "SMD":
        for target in targets:
            path = label_root / "SMD_label" / f"{target}.txt"
            if not path.is_file():
                out[target] = _missing_label("missing label", path)
                continue
            y = _read_smd_points(path, target_lengths[target])
            out[target] = _finish_label(y, target_lengths[target], path)
        return out
    if dataset == "Boiler":
        for target in targets:
            path = label_root / "Boiler" / f"{target}.csv"
            if not path.is_file():
                out[target] = _missing_label("missing label", path)
                continue
            y = _read_boiler_labels(path, target_lengths[target])
            out[target] = _finish_label(y, target_lengths[target], path)
        return out
    if dataset == "MSL":
        path = label_root / "MSL_SMAP" / "labeled_anomalies.csv"
        if not path.is_file():
            for target in targets:
                out[target] = _missing_label("missing label", path)
            return out
        try:
            with open(path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None:
                    raise ValueError("缺少表头")
                fields = [str(x).strip() for x in reader.fieldnames]
                if "chan_id" not in fields or "anomaly_sequences" not in fields:
                    raise ValueError(f"缺少 chan_id 或 anomaly_sequences 列: {fields}")
                rows_by_target = {t: [] for t in targets}
                for row in reader:
                    cid = str(row.get("chan_id", "")).strip()
                    if cid in rows_by_target:
                        rows_by_target[cid].append(row)
        except Exception as e:
            raise ValueError(f"MSL 标签 CSV 读取失败: {path}: {e}")
        for target in targets:
            rows = rows_by_target[target]
            if not rows:
                out[target] = _missing_label("missing label", path)
                continue
            # Duplicate chan_id across spacecraft: prefer MSL rows when spacecraft is present.
            if "spacecraft" in fields:
                preferred = [r for r in rows
                             if str(r.get("spacecraft", "")).strip().upper() in ("MSL", "")]
                if preferred:
                    rows = preferred
            n_points = int(target_lengths[target])
            intervals = []
            for row in rows:
                try:
                    intervals.extend(_parse_msl_intervals(row.get("anomaly_sequences", "")))
                except ValueError as e:
                    raise ValueError(f"MSL 标签解析失败 target={target} file={path}: {e}")
            y = np.zeros(n_points, dtype=np.int64)
            for a, b in intervals:
                if a < 0 or b < a or b >= n_points:
                    raise ValueError(
                        f"MSL 标签越界 target={target} interval=[{a},{b}] 输入点数={n_points} file={path}")
                y[a:b + 1] = 1
            out[target] = _finish_label(y, n_points, path)
        return out
    raise ValueError(f"未知 dataset: {dataset}")


def compute_metrics(y, x):
    y = np.asarray(y, dtype=np.int64)
    x = np.asarray(x, dtype=float)
    if y.ndim != 1 or x.ndim != 1 or len(y) != len(x):
        raise ValueError("y/x 长度或维度不一致")
    if not np.isfinite(x).all():
        raise ValueError("分数含非有限值")
    npos = int(y.sum())
    nneg = int(len(y) - npos)
    if npos == 0 or nneg == 0:
        return {"best_f1": float("nan"), "macro_f1": float("nan"),
                "ap": float("nan"), "auroc": float("nan"),
                "threshold": float("nan"), "missing": "single-class target"}
    order = np.argsort(-x, kind="stable")
    v = x[order]
    ys = y[order]
    bounds = np.r_[np.flatnonzero(v[:-1] != v[1:]), len(v) - 1]
    tp = np.cumsum(ys)[bounds]
    counts = (bounds + 1).astype(float)
    f1 = 2.0 * tp / (counts + npos)
    h_desc = v[bounds]
    f1_asc = f1[::-1]
    h_asc = h_desc[::-1]
    j = int(np.argmax(f1_asc))  # ascending thresholds, first maximum
    best_f1 = float(f1_asc[j])
    thr = float(h_asc[j])
    pred = x > thr  # Macro-F1 at recorded threshold: strict greater
    tp2 = int(np.sum(pred & (y == 1)))
    fp2 = int(np.sum(pred & (y == 0)))
    tn2 = nneg - fp2
    fn2 = npos - tp2
    den_pos = 2 * tp2 + fp2 + fn2
    den_neg = 2 * tn2 + fn2 + fp2
    f1_pos = (2.0 * tp2 / den_pos) if den_pos else 0.0
    f1_neg = (2.0 * tn2 / den_neg) if den_neg else 0.0
    macro = 0.5 * (f1_pos + f1_neg)
    ap = float(average_precision_score(y, x))
    auroc = float(roc_auc_score(y, x))
    return {"best_f1": best_f1, "macro_f1": float(macro),
            "ap": ap, "auroc": auroc, "threshold": thr, "missing": ""}


def reference_metrics(y, x):
    """Independent reference implementation used by synthetic tests."""
    y = np.asarray(y, dtype=np.int64)
    x = np.asarray(x, dtype=float)
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        return [float("nan")] * 5
    ix = np.argsort(-x, kind="stable")
    v = x[ix]
    j = np.flatnonzero(np.r_[v[:-1] != v[1:], True])
    tp = np.cumsum(y[ix])[j]
    fp = (j + 1) - tp
    p = tp / positives
    r = tp / (j + 1)
    f = 2 * p * r / np.maximum(p + r, 1e-30)
    k = len(j) - 1 - f[::-1].argmax()
    h = float(v[j[k]])
    pos = x > h
    macro = sum(
        np.count_nonzero((pos == c) & (y == c)) / ((pos == c).sum() + (y == c).sum())
        for c in (0, 1)
    )
    ap = np.dot(np.diff(np.r_[0, tp]) / positives, tp / (j + 1))
    auc = np.dot(np.diff(np.r_[0, fp]) / negatives, (np.r_[0, tp[:-1]] + tp) / 2 / positives)
    return [float(f[k]), float(macro), float(ap), float(auc), h]


def nan_metrics(reason):
    return {"best_f1": float("nan"), "macro_f1": float("nan"),
            "ap": float("nan"), "auroc": float("nan"),
            "threshold": float("nan"), "missing": reason}


def collapse_method(raw):
    m = re.fullmatch(r"(J_UU_A_match)([1-3])", raw)
    if m:
        return m.group(1), int(m.group(2))
    return raw, 1


def _mask_union(starts, n):
    mask = np.zeros(n, dtype=bool)
    s = np.asarray(starts, dtype=np.int64)
    if len(s):
        mask[np.unique(s)] = True
    return mask


def overlap_stats(a_mask, b_mask, prefix):
    inter = int(np.count_nonzero(a_mask & b_mask))
    na = int(a_mask.sum())
    nb = int(b_mask.sum())
    union = na + nb - inter
    return {
        prefix + "_overlap_count": inter,
        prefix + "_overlap_frac_a": safe_div(inter, na) if na else float("nan"),
        prefix + "_jaccard": safe_div(inter, union) if union else float("nan"),
        prefix + "_frac_b_in_a": safe_div(inter, nb) if nb else float("nan"),
    }


def index_diagnostics(idx, yw, has_label):
    n = int(idx["n"])
    masks = {k: _mask_union(idx["sets"][k], n) for k in IDX_SETS}
    H = masks["H"]
    stable = masks["stable"]
    G60 = masks["G60"]
    top = masks["top"]
    out = {
        "n_windows": n,
        "H_raw_count": int(len(idx["sets"]["H"])),
        "H_unique_count": int(H.sum()),
        "H_window_frac": safe_div(int(H.sum()), n),
        "G60_unique_count": int(G60.sum()),
        "stable_unique_count": int(stable.sum()),
        "top_unique_count": int(top.sum()),
    }
    out.update(overlap_stats(H, stable, "H_stable"))
    out.update(overlap_stats(H, G60, "H_G60"))
    out.update(overlap_stats(H, top, "H_top"))
    if has_label and yw is not None:
        yw = np.asarray(yw, dtype=np.int64)
        total_pos = int(yw.sum())
        nneg = int(len(yw) - total_pos)
        out.update({
            "total_positive_windows": total_pos,
            "total_negative_windows": nneg,
            "H_anomaly_count": int(yw[H].sum()),
            "H_purity": safe_div(int(yw[H].sum()), int(H.sum())) if H.any() else float("nan"),
            "H_recall": safe_div(int(yw[H].sum()), total_pos) if total_pos > 0 else float("nan"),
            "G60_anomaly_count": int(yw[G60].sum()),
            "G60_purity": safe_div(int(yw[G60].sum()), int(G60.sum())) if G60.any() else float("nan"),
            "G60_recall": safe_div(int(yw[G60].sum()), total_pos) if total_pos > 0 else float("nan"),
            "stable_purity": safe_div(int(yw[stable].sum()), int(stable.sum())) if stable.any() else float("nan"),
            "top_purity": safe_div(int(yw[top].sum()), int(top.sum())) if top.any() else float("nan"),
        })
    else:
        for k in ("total_positive_windows", "total_negative_windows", "H_anomaly_count",
                  "H_purity", "H_recall", "G60_anomaly_count", "G60_purity", "G60_recall",
                  "stable_purity", "top_purity"):
            out[k] = float("nan")
    return out


INDEX_DIAG_FIELDS = [
    "n_windows", "H_raw_count", "H_unique_count", "H_window_frac",
    "G60_unique_count", "stable_unique_count", "top_unique_count",
    "H_stable_overlap_count", "H_stable_overlap_frac_a", "H_stable_jaccard", "H_stable_frac_b_in_a",
    "H_G60_overlap_count", "H_G60_overlap_frac_a", "H_G60_jaccard", "H_G60_frac_b_in_a",
    "H_top_overlap_count", "H_top_overlap_frac_a", "H_top_jaccard", "H_top_frac_b_in_a",
    "total_positive_windows", "total_negative_windows", "H_anomaly_count",
    "H_purity", "H_recall", "G60_anomaly_count", "G60_purity", "G60_recall",
    "stable_purity", "top_purity",
]

SCORE_DIAG_FIELDS = [
    "mean_score", "std_score", "min_score", "max_score",
    "shift_mean", "shift_median", "shift_std",
    "normal_count", "normal_mean_score", "normal_shift_mean", "normal_shift_median",
    "anomaly_count", "anomaly_mean_score", "anomaly_shift_mean", "anomaly_shift_median",
    "fp_frozen_thr_count", "fp_frozen_thr_shift_mean", "fp_frozen_thr_shift_median",
    "fp_frozen_top10_count", "fp_frozen_top10_shift_mean",
    "fp_current_thr_count", "new_fp_count", "new_fp_shift_mean",
    "cleared_fp_count", "cleared_fp_shift_mean",
    "tp_frozen_thr_count", "tp_current_thr_count",
    "rank_shift_mean", "rank_shift_median", "rank_movement_mean_abs",
    "rank_spearman_frozen",
    "normal_rank_mean", "normal_rank_shift",
    "anomaly_rank_mean", "anomaly_rank_shift",
    "frozen_top10_exit_rate",
]


def score_diagnostics(f, x, yw, frozen_threshold, has_label):
    f = np.asarray(f, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(x)
    if len(f) != n:
        raise ValueError("score diagnostics length mismatch")
    diff = x - f
    rx = (rankdata(x, method="average") - 0.5) / n
    rf = (rankdata(f, method="average") - 0.5) / n
    if np.std(rx) > 0 and np.std(rf) > 0:
        spearman = float(np.corrcoef(rx, rf)[0, 1])
    else:
        spearman = float("nan")
    out = {
        "mean_score": float(x.mean()), "std_score": float(np.std(x)),
        "min_score": float(x.min()), "max_score": float(x.max()),
        "shift_mean": float(diff.mean()), "shift_median": float(np.median(diff)),
        "shift_std": float(np.std(diff)),
        "rank_shift_mean": float((rx - rf).mean()),
        "rank_shift_median": float(np.median(rx - rf)),
        "rank_movement_mean_abs": float(np.mean(np.abs(rx - rf))),
        "rank_spearman_frozen": spearman,
    }
    if has_label and yw is not None:
        yw = np.asarray(yw, dtype=np.int64)
        normal = yw == 0
        anomaly = yw == 1
        out["normal_count"] = int(normal.sum())
        out["anomaly_count"] = int(anomaly.sum())
        for name, mask in (("normal", normal), ("anomaly", anomaly)):
            if mask.any():
                out[f"{name}_mean_score"] = float(x[mask].mean())
                out[f"{name}_shift_mean"] = float(diff[mask].mean())
                out[f"{name}_shift_median"] = float(np.median(diff[mask]))
            else:
                out[f"{name}_mean_score"] = float("nan")
                out[f"{name}_shift_mean"] = float("nan")
                out[f"{name}_shift_median"] = float("nan")
        thr_ok = bool(np.isfinite(frozen_threshold))
        k = max(1, int(n // 10))
        frozen_top = np.zeros(n, dtype=bool)
        frozen_top[np.argsort(-f, kind="stable")[:k]] = True
        fp_top = normal & frozen_top
        out["fp_frozen_top10_count"] = int(fp_top.sum())
        out["fp_frozen_top10_shift_mean"] = float(diff[fp_top].mean()) if fp_top.any() else float("nan")
        if thr_ok:
            fp_fixed = normal & (f > frozen_threshold)
            fp_curr = normal & (x > frozen_threshold)
            new_fp = normal & (f <= frozen_threshold) & (x > frozen_threshold)
            cleared_fp = normal & (f > frozen_threshold) & (x <= frozen_threshold)
            tp_fixed = anomaly & (f > frozen_threshold)
            tp_curr = anomaly & (x > frozen_threshold)
            out["fp_frozen_thr_count"] = int(fp_fixed.sum())
            out["fp_frozen_thr_shift_mean"] = float(diff[fp_fixed].mean()) if fp_fixed.any() else float("nan")
            out["fp_frozen_thr_shift_median"] = float(np.median(diff[fp_fixed])) if fp_fixed.any() else float("nan")
            out["fp_current_thr_count"] = int(fp_curr.sum())
            out["new_fp_count"] = int(new_fp.sum())
            out["new_fp_shift_mean"] = float(diff[new_fp].mean()) if new_fp.any() else float("nan")
            out["cleared_fp_count"] = int(cleared_fp.sum())
            out["cleared_fp_shift_mean"] = float(diff[cleared_fp].mean()) if cleared_fp.any() else float("nan")
            out["tp_frozen_thr_count"] = int(tp_fixed.sum())
            out["tp_current_thr_count"] = int(tp_curr.sum())
        else:
            for key in ("fp_frozen_thr_count", "fp_frozen_thr_shift_mean", "fp_frozen_thr_shift_median",
                        "fp_current_thr_count", "new_fp_count", "new_fp_shift_mean",
                        "cleared_fp_count", "cleared_fp_shift_mean",
                        "tp_frozen_thr_count", "tp_current_thr_count"):
                out[key] = float("nan")
        for name, mask in (("normal", normal), ("anomaly", anomaly)):
            out[f"{name}_rank_mean"] = float(rx[mask].mean()) if mask.any() else float("nan")
            out[f"{name}_rank_shift"] = float((rx - rf)[mask].mean()) if mask.any() else float("nan")
        x_top = np.zeros(n, dtype=bool)
        x_top[np.argsort(-x, kind="stable")[:k]] = True
        det = frozen_top & anomaly
        out["frozen_top10_exit_rate"] = float(np.mean(~x_top[det])) if det.any() else float("nan")
    else:
        for key in ("normal_count", "anomaly_count", "normal_mean_score", "normal_shift_mean",
                    "normal_shift_median", "anomaly_mean_score", "anomaly_shift_mean",
                    "anomaly_shift_median", "fp_frozen_top10_count", "fp_frozen_top10_shift_mean",
                    "fp_frozen_thr_count", "fp_frozen_thr_shift_mean", "fp_frozen_thr_shift_median",
                    "fp_current_thr_count", "new_fp_count", "new_fp_shift_mean",
                    "cleared_fp_count", "cleared_fp_shift_mean", "tp_frozen_thr_count",
                    "tp_current_thr_count", "normal_rank_mean", "normal_rank_shift",
                    "anomaly_rank_mean", "anomaly_rank_shift", "frozen_top10_exit_rate"):
            out[key] = float("nan")
    return out


def iter_raw_units(root, seal, plan_spec):
    root = Path(root)
    dataset = seal["dataset"]
    task_map = {(t["source"], t["target"]): t for t in plan_spec["tasks_by_dataset"][dataset]}
    for u in seal["units"]:
        src, tgt, seed = u["source"], u["target"], int(u["seed"])
        unit_dir = root / "result" / dataset / src / tgt / f"seed{seed}"
        task = task_map[(src, tgt)]
        scores = {}
        with np.load(unit_dir / "scores.npz", allow_pickle=False) as z:
            for g in task["groups"]:
                scores[g] = np.asarray(z[g], dtype=float)
        idx = validate_index(unit_dir / "index.npz")
        yield u, scores, idx


def _combine_reasons(values):
    reasons = sorted({str(v) for v in values if isinstance(v, str) and v})
    return "; ".join(reasons)


def evaluate_dataset(root, seal, plan_spec, labels):
    dataset = seal["dataset"]
    tasks = plan_spec["tasks_by_dataset"][dataset]
    seeds = plan_spec["seeds"]
    targets = sorted({t["target"] for t in tasks})
    counts_rows = []
    for target in targets:
        info = labels[target]
        if info["missing"]:
            counts_rows.append({"dataset": dataset, "target": target, "missing": info["missing"],
                                "n_points": np.nan, "n_windows": np.nan,
                                "point_positive": np.nan, "positive_windows": np.nan,
                                "negative_windows": np.nan, "n_events": np.nan})
        else:
            yp, yw = info["y_point"], info["y_window"]
            counts_rows.append({"dataset": dataset, "target": target, "missing": "",
                                "n_points": int(len(yp)), "n_windows": int(len(yw)),
                                "point_positive": int(yp.sum()),
                                "positive_windows": int(yw.sum()),
                                "negative_windows": int(len(yw) - yw.sum()),
                                "n_events": int(len(info["events"]))})
    counts = pd.DataFrame(counts_rows)
    task_by_route = {(t["source"], t["target"]): t for t in tasks}
    raw_rows, index_rows, score_raw_rows = [], [], []
    for u, scores, idx in iter_raw_units(root, seal, plan_spec):
        src, tgt, seed = u["source"], u["target"], int(u["seed"])
        info = labels[tgt]
        missing = bool(info["missing"])
        yw = info["y_window"]
        n = int(u["n_windows"])
        if not missing and len(yw) != n:
            raise ValueError(f"{dataset}/{src}/{tgt}/seed{seed}: 窗口标签数 {len(yw)} != 分数长度 {n}")
        if missing:
            m_frozen = nan_metrics("missing label")
        else:
            m_frozen = compute_metrics(yw, scores["Frozen"])
        frozen_thr = float(m_frozen["threshold"])
        yw_arg = None if missing else yw
        task = task_by_route[(src, tgt)]
        for raw in task["groups"]:
            x = scores[raw]
            if missing:
                m = nan_metrics("missing label")
            else:
                m = compute_metrics(yw, x)
            method, rep = collapse_method(raw)
            raw_rows.append({
                "dataset": dataset, "source": src, "target": tgt, "seed": seed,
                "group": raw, "method": method, "replicate": int(rep),
                "best_f1": m["best_f1"], "macro_f1": m["macro_f1"],
                "ap": m["ap"], "auroc": m["auroc"], "threshold": m["threshold"],
                "missing": m["missing"], "n_windows": n,
                "n_positive": int(yw.sum()) if not missing else np.nan,
                "n_negative": int(n - yw.sum()) if not missing else np.nan,
            })
            sd = score_diagnostics(scores["Frozen"], x, yw_arg, frozen_thr, not missing)
            score_raw_rows.append({
                "dataset": dataset, "source": src, "target": tgt, "seed": seed,
                "group": raw, "method": method, "replicate": int(rep), **sd,
            })
        idg = index_diagnostics(idx, yw_arg, not missing)
        index_rows.append({"dataset": dataset, "source": src, "target": tgt,
                           "seed": seed, "missing": info["missing"], **idg})
    runs = pd.DataFrame(raw_rows)
    score_raw = pd.DataFrame(score_raw_rows)
    index_diag = pd.DataFrame(index_rows)
    # 1) average repeated raw keys (match1..3) within unit.
    cell_rows = []
    for (ds, src, tgt, seed, method), d in runs.groupby(
            ["dataset", "source", "target", "seed", "method"], sort=False):
        row = {"dataset": ds, "source": src, "target": tgt, "seed": int(seed),
               "method": method, "n_reps": int(len(d)),
               "n_valid_reps": int(d["ap"].notna().sum())}
        for col in METRICS:
            row[col] = float(d[col].mean()) if d[col].notna().any() else float("nan")
        row["threshold_mean"] = float(d["threshold"].mean()) if d["threshold"].notna().any() else float("nan")
        row["missing"] = _combine_reasons(d["missing"])
        row["n_windows"] = int(d["n_windows"].iloc[0])
        row["n_positive"] = d["n_positive"].iloc[0]
        row["n_negative"] = d["n_negative"].iloc[0]
        cell_rows.append(row)
    cells = pd.DataFrame(cell_rows)
    # Score diagnostics per cell = mean over repeated raw keys.
    score_cells = score_raw.groupby(
        ["dataset", "source", "target", "seed", "method"], as_index=False
    )[SCORE_DIAG_FIELDS].mean()
    # 2) average seeds within each task.
    machine_rows = []
    for (ds, src, tgt, method), d in cells.groupby(
            ["dataset", "source", "target", "method"], sort=False):
        row = {"dataset": ds, "source": src, "target": tgt, "method": method,
               "n_expected_seeds": int(len(seeds)),
               "n_valid_seeds": int(d["ap"].notna().sum()),
               "seeds": ";".join(str(int(s)) for s in sorted(d.loc[d["ap"].notna(), "seed"].unique()))}
        for col in METRICS:
            row[col] = float(d[col].mean()) if d[col].notna().any() else float("nan")
        row["threshold_mean"] = float(d["threshold_mean"].mean()) if d["threshold_mean"].notna().any() else float("nan")
        row["missing"] = _combine_reasons(d["missing"])
        machine_rows.append(row)
    machines = pd.DataFrame(machine_rows)
    # Diagnostics: one row per cell = index diagnostics + averaged score diagnostics.
    diag = score_cells.merge(index_diag.drop(columns=["missing"]),
                             on=["dataset", "source", "target", "seed"], how="left")
    diag = diag.merge(cells[["dataset", "source", "target", "seed", "method", "missing"]],
                      on=["dataset", "source", "target", "seed", "method"], how="left")
    first_cols = ["dataset", "source", "target", "seed", "method", "missing"]
    diag = diag[first_cols + INDEX_DIAG_FIELDS + SCORE_DIAG_FIELDS]
    score_cells = score_cells.merge(
        cells[["dataset", "source", "target", "seed", "method", "missing"]],
        on=["dataset", "source", "target", "seed", "method"], how="left")
    return {"counts": counts, "runs": runs, "cells": cells, "machines": machines,
            "diagnostics": diag, "index_diagnostics": index_diag,
            "score_diagnostics": score_cells}


def build_scopes(plan_spec, dataset):
    tasks = plan_spec["tasks_by_dataset"][dataset]
    route_set = {(t["source"], t["target"]) for t in tasks}
    out = []
    def add(scope, label, routes, primary=False):
        rs = [tuple(r) for r in routes]
        if set(rs) - route_set:
            raise SealError(f"{dataset} scope {scope} 引用了计划外路线: {sorted(set(rs) - route_set)}")
        out.append({"dataset": dataset, "scope": scope, "scope_label": label,
                    "is_primary": bool(primary), "tasks": sorted(rs),
                    "n_tasks": len(rs)})
    if dataset == "SMD":
        add("smd_main7", "SMD 七机主结果（machine-1-1 → machine-1-2..8）", SMD_MAIN7, True)
        add("smd_main6", "SMD 六机（machine-1-1 → 1-2..1-6,1-8，不含 1-7）", SMD_MAIN6)
        add("smd_1_7", "SMD 1-7 单列（machine-1-1 → machine-1-7）", SMD_1_7)
        add("smd_supp6", "SMD 六补充任务（1-1/2-1 → 2-2/2-5/2-8）", SMD_SUPP6)
        add("smd_supp_m1", "SMD 六补充任务按源：machine-1-1", SMD_SUPP_M1)
        add("smd_supp_m2", "SMD 六补充任务按源：machine-2-1", SMD_SUPP_M2)
        add("smd_all13", "SMD 全部 13 任务等权（诊断用）", tasks and [(t["source"], t["target"]) for t in tasks])
    elif dataset == "Boiler":
        all_routes = [(t["source"], t["target"]) for t in tasks]
        add("boiler_all6", "Boiler 六方向等权", all_routes, True)
        for src in sorted({t["source"] for t in tasks}):
            routes = [(t["source"], t["target"]) for t in tasks if t["source"] == src]
            add(f"boiler_source_{src}", f"Boiler 按源：源 {src}", routes)
    elif dataset == "MSL":
        add("msl_all26", "MSL F-5 → 其余 26 个同维实体等权",
            [(t["source"], t["target"]) for t in tasks], True)
    else:
        raise SealError(f"未知 dataset: {dataset}")
    return out


def make_scope_table(scopes_dict):
    rows = []
    for ds in DATASETS:
        for sc in scopes_dict.get(ds, []):
            rows.append({"dataset": ds, "scope": sc["scope"], "scope_label": sc["scope_label"],
                         "is_primary": bool(sc["is_primary"]), "n_tasks": int(sc["n_tasks"]),
                         "tasks": ";".join(f"{s}->{t}" for s, t in sc["tasks"])})
    return pd.DataFrame(rows)


def summarize_dataset_scope(machines_df, scope_rec, methods):
    ds = scope_rec["dataset"]
    ds_machine = machines_df[machines_df.dataset == ds]
    route_set = set(scope_rec["tasks"])
    # machine rows keyed by source/target; seed-averaged already.
    sub = ds_machine[[((r.source, r.target) in route_set) for r in ds_machine.itertuples()]]
    rows = []
    for method in methods:
        sm = sub[sub.method == method]
        row = {"dataset": ds, "scope": scope_rec["scope"],
               "scope_label": scope_rec["scope_label"],
               "is_primary": bool(scope_rec["is_primary"]),
               "method": method, "n_expected_tasks": int(scope_rec["n_tasks"]),
               "n_expected_machines": int(scope_rec["n_tasks"])}
        for col in METRICS:
            vals = sm[col].dropna()
            row[col] = float(vals.mean()) if len(vals) else float("nan")
            row["n_valid_tasks_" + col] = int(len(vals))
        # Generic valid task count: a machine is valid when all metrics are non-NA.
        valid_any = sm[METRICS].notna().all(axis=1)
        row["n_valid_tasks"] = int(valid_any.sum())
        row["n_valid_machines"] = int(valid_any.sum())
        rows.append(row)
    return rows


def build_summary(machines_df, scopes_by_ds):
    rows = []
    for ds in DATASETS:
        if ds not in scopes_by_ds:
            continue
        methods = [m for m in ALL_METHODS if m in set(machines_df.loc[machines_df.dataset == ds, "method"])]
        for sc in scopes_by_ds[ds]:
            rows.extend(summarize_dataset_scope(machines_df, sc, methods))
    return pd.DataFrame(rows)


def summarize_diagnostics(diag_df, scopes_by_ds):
    value_cols = INDEX_DIAG_FIELDS + SCORE_DIAG_FIELDS
    seed_avg = diag_df.groupby(
        ["dataset", "source", "target", "method"], as_index=False)[value_cols].mean(numeric_only=True)
    lookup = {}
    methods_by_ds = {}
    for rec in seed_avg.to_dict("records"):
        ds, method = rec["dataset"], rec["method"]
        lookup.setdefault((ds, method), {})[(rec["source"], rec["target"])] = rec
        methods_by_ds.setdefault(ds, set()).add(method)
    rows = []
    validity_cols = ("H_purity", "H_recall", "anomaly_shift_mean", "rank_shift_mean")
    for ds in DATASETS:
        if ds not in scopes_by_ds:
            continue
        methods = [m for m in ALL_METHODS if m in methods_by_ds.get(ds, set())]
        for sc in scopes_by_ds[ds]:
            for method in methods:
                mp = lookup.get((ds, method), {})
                recs = [mp[r] for r in sc["tasks"] if r in mp]
                row = {"dataset": ds, "scope": sc["scope"], "scope_label": sc["scope_label"],
                       "is_primary": bool(sc["is_primary"]), "method": method,
                       "n_expected_tasks": int(sc["n_tasks"]),
                       "n_tasks_present": int(len(recs))}
                for col in value_cols:
                    vals = np.array([rec[col] for rec in recs], dtype=float)
                    good = np.isfinite(vals)
                    row[col] = float(vals[good].mean()) if good.any() else float("nan")
                row["n_valid_tasks"] = int(sum(
                    1 for rec in recs if any(np.isfinite(rec[c]) for c in validity_cols)))
                rows.append(row)
    return pd.DataFrame(rows)


def comparison_defs(available_methods):
    available = set(available_methods) | {"Frozen"}
    defs = []
    def add(comparison_id, family, contrast_type, baseline_type, treatment, reference, terms):
        terms = [(float(c), m) for c, m in terms]
        formula = " ".join(("+" if c > 0 else "-") + f"{abs(c):g}*{m}" for c, m in terms)
        defs.append({
            "comparison_id": comparison_id, "family": family,
            "contrast_type": contrast_type, "baseline_type": baseline_type,
            "treatment": treatment, "reference": reference,
            "terms": terms, "formula": formula,
        })
    for m in ALL_METHODS:
        if m != "Frozen" and m in available:
            add(f"vs_Frozen::{m}", "vs_frozen", "vs_frozen", "Frozen", m, "Frozen",
                [(1, m), (-1, "Frozen")])
    # J - F, all protection x filter backgrounds.
    for protect in ("UU", "G60"):
        for filt in ("0", "S", "A"):
            t, r = f"J_{protect}_{filt}", f"F_{protect}_{filt}"
            if t in available and r in available:
                add(f"simple::J_minus_F::{protect}_{filt}", "J-F", "simple",
                    "same_background", t, r, [(1, t), (-1, r)])
    # G60 - UU, all path x filter backgrounds.
    for path in ("F", "J"):
        for filt in ("0", "S", "A"):
            t, r = f"{path}_G60_{filt}", f"{path}_UU_{filt}"
            if t in available and r in available:
                add(f"simple::G60_minus_UU::{path}_{filt}", "G60-UU", "simple",
                    "same_background", t, r, [(1, t), (-1, r)])
    # S - 0 and A - 0, all path x protection backgrounds.
    for filt in ("S", "A"):
        for path in ("F", "J"):
            for protect in ("UU", "G60"):
                t, r = f"{path}_{protect}_{filt}", f"{path}_{protect}_0"
                if t in available and r in available:
                    add(f"simple::{filt}_minus_0::{path}_{protect}", f"{filt}-0", "simple",
                        "same_background", t, r, [(1, t), (-1, r)])
    # Difference in protection effects between J and F within the same pool.
    for pool in ("UU", "G60"):
        for prot in ("S", "A"):
            methods = [f"J_{pool}_{prot}", f"F_{pool}_{prot}", f"J_{pool}_0", f"F_{pool}_0"]
            if all(m in available for m in methods):
                add(f"interaction::path_x_protect::{pool}_{prot}", "path_x_protect",
                    "interaction", "zero_interaction", "interaction", "zero",
                    list(zip((1, -1, -1, 1), methods)))
    # Path x pool and pool x protection.
    for r in ("0", "S", "A"):
        methods = [f"J_G60_{r}", f"F_G60_{r}", f"J_UU_{r}", f"F_UU_{r}"]
        if all(m in available for m in methods):
            add(f"interaction::path_x_pool::{r}", "path_x_pool", "interaction",
                "zero_interaction", "interaction", "zero",
                [(1, methods[0]), (-1, methods[1]), (-1, methods[2]), (1, methods[3])])
    for filt in ("S", "A"):
        for path in ("F", "J"):
            methods = [f"{path}_G60_{filt}", f"{path}_UU_{filt}",
                       f"{path}_G60_0", f"{path}_UU_0"]
            if all(m in available for m in methods):
                add(f"interaction::pool_x_{filt}::{path}", f"pool_x_{filt}", "interaction",
                    "zero_interaction", "interaction", "zero",
                    [(1, methods[0]), (-1, methods[1]), (-1, methods[2]), (1, methods[3])])
    if "J_UU_0_raw" in available and "J_UU_0" in available:
        add("simple::NH_minus_raw::J_UU_0", "NH-raw", "simple", "same_background",
            "J_UU_0", "J_UU_0_raw", [(1, "J_UU_0"), (-1, "J_UU_0_raw")])
    # Focus: J_UU_A against matched / raw-window controls.
    if "J_UU_A" in available:
        for ctrl in EXTRA_METHODS:
            if ctrl != "J_UU_A" and ctrl in available:
                add(f"focus::J_UU_A_minus_{ctrl}", "J_UU_A_vs_controls", "focus",
                    "matched_or_raw_control", "J_UU_A", ctrl, [(1, "J_UU_A"), (-1, ctrl)])
    return defs


def _linear_delta(piv, terms):
    out = pd.Series(0.0, index=piv.index, dtype=float)
    for coef, method in terms:
        if method not in piv.columns:
            return pd.Series(np.nan, index=piv.index, dtype=float)
        out = out + float(coef) * piv[method].astype(float)
    return out


def _paired_stats_for_scope(delta_matrix, sc, defn, metric, dataset, seeds, route_to_idx):
    scope_routes = [tuple(r) for r in sorted(sc["tasks"])]
    idx = np.array([route_to_idx[r] for r in scope_routes], dtype=int)
    mat = (np.asarray(delta_matrix, dtype=float)[idx, :] if len(idx)
           else np.empty((0, len(seeds)), dtype=float))
    finite = np.isfinite(mat)
    n_pairs = int(finite.sum())
    n_expected = len(scope_routes) * len(seeds)
    row = {
        "dataset": dataset, "scope": sc["scope"], "scope_label": sc["scope_label"],
        "is_primary": bool(sc["is_primary"]), "metric": metric,
        "comparison_id": defn["comparison_id"], "family": defn["family"],
        "contrast_type": defn["contrast_type"], "baseline_type": defn["baseline_type"],
        "treatment": defn["treatment"], "reference": defn["reference"],
        "terms": defn["formula"], "n_pairs": n_pairs,
        "n_expected_pairs": int(n_expected), "n_missing_pairs": int(n_expected - n_pairs),
        "n_machines_expected": int(len(scope_routes)), "n_machines_valid": 0,
        "mean_delta": float("nan"), "median_delta": float("nan"),
        "wins_machines": 0, "ties_machines": 0, "losses_machines": 0,
        "wins_pairs": 0, "ties_pairs": 0, "losses_pairs": 0,
        "seed_flip": False, "seed_positive_count": 0, "seed_negative_count": 0,
        "seed_zero_count": 0,
        "worst_machine_delta": float("nan"), "worst_machine_source": "",
        "worst_machine_target": "", "worst_machine_degradation": float("nan"),
        "worst_pair_delta": float("nan"), "worst_pair_source": "",
        "worst_pair_target": "", "worst_pair_seed": np.nan,
        "loo_min_mean": float("nan"), "loo_max_mean": float("nan"), "loo_n": 0,
    }
    for s in seeds:
        row[f"seed_{s}_mean"] = float("nan")
        row[f"seed_{s}_n"] = 0
    pairs, loos = [], []
    if n_pairs == 0:
        return row, pairs, loos
    counts = finite.sum(axis=1)
    sums = np.where(finite, mat, 0.0).sum(axis=1)
    valid_local = np.flatnonzero(counts > 0)
    task_means = np.full(len(scope_routes), np.nan, dtype=float)
    task_means[valid_local] = sums[valid_local] / counts[valid_local]
    machine = task_means[valid_local]
    mean_delta = float(machine.mean())
    row["n_machines_valid"] = int(len(machine))
    row["mean_delta"] = mean_delta
    row["median_delta"] = float(np.median(mat[finite]))
    row["wins_machines"] = int((machine > TOL).sum())
    row["ties_machines"] = int((np.abs(machine) <= TOL).sum())
    row["losses_machines"] = int((machine < -TOL).sum())
    vals = mat[finite]
    row["wins_pairs"] = int((vals > TOL).sum())
    row["ties_pairs"] = int((np.abs(vals) <= TOL).sum())
    row["losses_pairs"] = int((vals < -TOL).sum())
    col_counts = finite.sum(axis=0)
    col_sums = np.where(finite, mat, 0.0).sum(axis=0)
    seed_means = []
    for j, seed in enumerate(seeds):
        if col_counts[j] > 0:
            row[f"seed_{seed}_mean"] = float(col_sums[j] / col_counts[j])
            row[f"seed_{seed}_n"] = int(col_counts[j])
            seed_means.append(row[f"seed_{seed}_mean"])
    row["seed_positive_count"] = int(sum(v > TOL for v in seed_means))
    row["seed_negative_count"] = int(sum(v < -TOL for v in seed_means))
    row["seed_zero_count"] = int(sum(abs(v) <= TOL for v in seed_means))
    row["seed_flip"] = bool(row["seed_positive_count"] > 0 and row["seed_negative_count"] > 0)
    worst_pos = int(np.argmin(machine))
    worst_local = int(valid_local[worst_pos])
    wsrc, wtgt = scope_routes[worst_local]
    row["worst_machine_delta"] = float(machine[worst_pos])
    row["worst_machine_source"], row["worst_machine_target"] = wsrc, wtgt
    row["worst_machine_degradation"] = min(0.0, float(machine[worst_pos]))
    masked = np.where(finite, mat, np.inf)
    flat = int(np.argmin(masked))
    ti, si = np.unravel_index(flat, mat.shape)
    psrc, ptgt = scope_routes[int(ti)]
    row["worst_pair_delta"] = float(mat[ti, si])
    row["worst_pair_source"], row["worst_pair_target"] = psrc, ptgt
    row["worst_pair_seed"] = int(seeds[int(si)])
    valid_pos = {int(local): i for i, local in enumerate(valid_local)}
    loo_vals = []
    total_sum = float(machine.sum())
    for local, route in enumerate(scope_routes):
        if local in valid_pos:
            pos = valid_pos[local]
            rem_n = len(machine) - 1
            ex_mean = float((total_sum - float(machine[pos])) / rem_n) if rem_n > 0 else float("nan")
        else:
            rem_n = len(machine)
            ex_mean = mean_delta if rem_n > 0 else float("nan")
        loo_vals.append(ex_mean)
        loos.append({
            "dataset": dataset, "scope": sc["scope"], "metric": metric,
            "comparison_id": defn["comparison_id"], "family": defn["family"],
            "contrast_type": defn["contrast_type"], "treatment": defn["treatment"],
            "reference": defn["reference"], "excluded_source": route[0],
            "excluded_target": route[1], "n_remaining_machines": int(rem_n),
            "mean_delta_without": ex_mean,
            "delta_from_full": ex_mean - mean_delta if np.isfinite(ex_mean) else float("nan"),
        })
    finite_loo = [v for v in loo_vals if np.isfinite(v)]
    row["loo_min_mean"] = float(np.min(finite_loo)) if finite_loo else float("nan")
    row["loo_max_mean"] = float(np.max(finite_loo)) if finite_loo else float("nan")
    row["loo_n"] = int(len(finite_loo))
    for ti, si in zip(*np.nonzero(finite)):
        src, tgt = scope_routes[int(ti)]
        pairs.append({
            "dataset": dataset, "scope": sc["scope"], "metric": metric,
            "comparison_id": defn["comparison_id"], "family": defn["family"],
            "contrast_type": defn["contrast_type"], "treatment": defn["treatment"],
            "reference": defn["reference"], "source": src, "target": tgt,
            "seed": int(seeds[int(si)]), "delta": float(mat[ti, si]),
        })
    return row, pairs, loos


def build_paired(cells, plan_spec, scopes_by_ds, selected):
    stats_rows, pair_rows, loo_rows = [], [], []
    for dataset in selected:
        if dataset not in scopes_by_ds:
            continue
        tasks = plan_spec["tasks_by_dataset"][dataset]
        seeds = plan_spec["seeds"]
        ds_cells = cells[cells.dataset == dataset]
        available = [m for m in ALL_METHODS if m in set(ds_cells.method)]
        defs = comparison_defs(available)
        ds_routes = sorted({(t["source"], t["target"]) for t in tasks})
        route_to_idx = {r: i for i, r in enumerate(ds_routes)}
        full_index = pd.MultiIndex.from_tuples(
            [(s, t, int(seed)) for s, t in ds_routes for seed in seeds],
            names=["source", "target", "seed"])
        for metric in METRICS:
            piv = ds_cells[ds_cells.method.isin(available)].pivot_table(
                index=["source", "target", "seed"], columns="method",
                values=metric, aggfunc="first")
            piv = piv.reindex(full_index)
            arrays = {m: piv[m].to_numpy(dtype=float).reshape(len(ds_routes), len(seeds))
                      for m in piv.columns}
            for defn in defs:
                if all(m in arrays for _, m in defn["terms"]):
                    delta = np.zeros((len(ds_routes), len(seeds)), dtype=float)
                    for coef, method in defn["terms"]:
                        delta = delta + float(coef) * arrays[method]
                else:
                    delta = np.full((len(ds_routes), len(seeds)), np.nan, dtype=float)
                for sc in scopes_by_ds[dataset]:
                    row, pairs, loos = _paired_stats_for_scope(
                        delta, sc, defn, metric, dataset, seeds, route_to_idx)
                    stats_rows.append(row)
                    pair_rows.extend(pairs)
                    loo_rows.extend(loos)
    paired = pd.DataFrame(stats_rows)
    pairs = pd.DataFrame(pair_rows)
    loos = pd.DataFrame(loo_rows)
    if pairs.empty:
        pairs = pd.DataFrame(columns=["dataset", "scope", "metric", "comparison_id", "family",
                                      "contrast_type", "treatment", "reference", "source",
                                      "target", "seed", "delta"])
    if loos.empty:
        loos = pd.DataFrame(columns=["dataset", "scope", "metric", "comparison_id", "family",
                                     "contrast_type", "treatment", "reference", "excluded_source",
                                     "excluded_target", "n_remaining_machines",
                                     "mean_delta_without", "delta_from_full"])
    return paired, pairs, loos


def build_reversals(paired):
    cols = ["dataset", "comparison_id", "family", "contrast_type", "baseline_type",
            "treatment", "reference", "metric", "delta_supp_machine_1_1",
            "delta_supp_machine_2_1", "difference", "sign_reversal",
            "seed_flip_machine_1_1", "seed_flip_machine_2_1",
            "worst_machine_delta_machine_1_1", "worst_machine_delta_machine_2_1"]
    if paired.empty:
        return pd.DataFrame(columns=cols)
    p = paired[(paired.dataset == "SMD") & paired.scope.isin(["smd_supp_m1", "smd_supp_m2"])]
    if p.empty:
        return pd.DataFrame(columns=cols)
    key = ["dataset", "comparison_id", "family", "contrast_type", "baseline_type",
           "treatment", "reference", "metric"]
    val_cols = ["mean_delta", "seed_flip", "worst_machine_delta"]
    a = p[p.scope == "smd_supp_m1"].set_index(key)[val_cols]
    b = p[p.scope == "smd_supp_m2"].set_index(key)[val_cols]
    j = a.join(b, lsuffix="_m1", rsuffix="_m2", how="outer").reset_index()
    out = pd.DataFrame({
        "dataset": j["dataset"], "comparison_id": j["comparison_id"],
        "family": j["family"], "contrast_type": j["contrast_type"],
        "baseline_type": j["baseline_type"], "treatment": j["treatment"],
        "reference": j["reference"], "metric": j["metric"],
        "delta_supp_machine_1_1": j["mean_delta_m1"],
        "delta_supp_machine_2_1": j["mean_delta_m2"],
        "difference": j["mean_delta_m1"] - j["mean_delta_m2"],
        "sign_reversal": ((j["mean_delta_m1"] > TOL) & (j["mean_delta_m2"] < -TOL)) |
                         ((j["mean_delta_m1"] < -TOL) & (j["mean_delta_m2"] > TOL)),
        "seed_flip_machine_1_1": j["seed_flip_m1"],
        "seed_flip_machine_2_1": j["seed_flip_m2"],
        "worst_machine_delta_machine_1_1": j["worst_machine_delta_m1"],
        "worst_machine_delta_machine_2_1": j["worst_machine_delta_m2"],
    })
    return out[cols]


def build_failures(machines, scopes_by_ds, selected):
    rows = []
    for dataset in selected:
        if dataset not in scopes_by_ds:
            continue
        primary = [s for s in scopes_by_ds[dataset] if s["is_primary"]][0]
        route_set = set(primary["tasks"])
        dm = machines[machines.dataset == dataset]
        methods = set(dm.method)
        if "J_UU_A" not in methods:
            continue
        pairs = [("J_UU_A", "Frozen", "J_UU_A_vs_Frozen")]
        for ctrl in ["F_UU_A", "J_UU_0", "J_G60_A"] + EXTRA_METHODS:
            if ctrl != "J_UU_A" and ctrl in methods:
                pairs.append(("J_UU_A", ctrl, f"J_UU_A_vs_{ctrl}"))
        for metric in METRICS:
            piv = dm.pivot_table(index=["source", "target"], columns="method",
                                 values=metric, aggfunc="first")
            for treatment, reference, cname in pairs:
                if treatment not in piv.columns or reference not in piv.columns:
                    continue
                for (src, tgt) in sorted(route_set):
                    if (src, tgt) not in piv.index:
                        continue
                    tv = piv.at[(src, tgt), treatment]
                    rv = piv.at[(src, tgt), reference]
                    if not (np.isfinite(tv) and np.isfinite(rv)):
                        continue
                    delta = float(tv - rv)
                    rows.append({
                        "dataset": dataset, "scope": primary["scope"],
                        "comparison": cname, "treatment": treatment, "reference": reference,
                        "source": src, "target": tgt, "metric": metric,
                        "delta": delta, "treatment_value": float(tv),
                        "reference_value": float(rv), "degraded": bool(delta < -TOL),
                    })
    cols = ["dataset", "scope", "comparison", "treatment", "reference", "source", "target",
            "metric", "delta", "treatment_value", "reference_value", "degraded"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    df["_ds_order"] = df.dataset.map({d: i for i, d in enumerate(DATASETS)})
    df["_metric_order"] = df.metric.map({m: i for i, m in enumerate(METRICS)})
    df = df.sort_values(["_ds_order", "comparison", "metric", "_metric_order", "delta"],
                        kind="stable").drop(columns=["_ds_order", "_metric_order"])
    return df[cols]


def _as_bool_ref(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return False
    return str(v).strip().lower() in ("true", "1", "yes", "y", "t")


def _float_or_nan(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else float("nan")
    except Exception:
        return float("nan")


def build_dacadr(dacadr_path, plan_spec, selected):
    path = Path(dacadr_path)
    ref = None
    if path.is_file():
        try:
            ref = pd.read_csv(path)
        except Exception as e:
            raise ValueError(f"DACAD-R 参考表无法读取: {path}: {e}")
    diff_note = ("协议差异：DACAD-R 使用联合训练、目标真值选轮且有截尾，"
                 "TS20 为冻结源、目标无标签适配的本地协议，仅作参照，不能直接等同。")
    rows = []
    for dataset in selected:
        for task in plan_spec["tasks_by_dataset"][dataset]:
            src, tgt = task["source"], task["target"]
            matched = None
            if ref is not None and not ref.empty:
                if "source" in ref.columns and "target" in ref.columns:
                    mask = (ref["source"].astype(str) == src) & (ref["target"].astype(str) == tgt)
                    if "dataset" in ref.columns:
                        mask = mask & (ref["dataset"].astype(str) == dataset)
                    else:
                        mask = mask & (dataset == "SMD")
                    cand = ref[mask]
                    if len(cand):
                        avail = cand["available"].map(_as_bool_ref) if "available" in cand.columns else pd.Series([False] * len(cand))
                        matched = cand[avail].iloc[0] if avail.any() else cand.iloc[0]
            if matched is None:
                if dataset == "SMD":
                    note = f"无同任务官方选轮结果，NA；{diff_note}"
                else:
                    note = ("DACAD-R 参考表仅覆盖 TS19 的 SMD 路线，本数据集无同任务官方选轮结果，NA；"
                            "与 TS20 协议不同，未补造数值。")
                rows.append({"dataset": dataset, "source": src, "target": tgt,
                             "protocol": "DACAD-R (absent)", "available": False,
                             "best_f1": float("nan"), "macro_f1": float("nan"),
                             "ap": float("nan"), "auroc": float("nan"), "note": note})
                continue
            available = _as_bool_ref(matched.get("available", False))
            protocol = str(matched.get("protocol", "")) if pd.notna(matched.get("protocol", "")) else "DACAD-R"
            base_note = str(matched.get("note", "")) if pd.notna(matched.get("note", "")) else ""
            base_note = base_note.strip()
            if available:
                note = (base_note + "；" if base_note else "") + diff_note
                rows.append({"dataset": dataset, "source": src, "target": tgt,
                             "protocol": protocol, "available": True,
                             "best_f1": _float_or_nan(matched.get("best_f1", np.nan)),
                             "macro_f1": _float_or_nan(matched.get("macro_f1", np.nan)),
                             "ap": _float_or_nan(matched.get("ap", np.nan)),
                             "auroc": _float_or_nan(matched.get("auroc", np.nan)),
                             "note": note})
            else:
                note = (base_note + "；" if base_note else "") + "结果缺失记 NA；" + diff_note
                rows.append({"dataset": dataset, "source": src, "target": tgt,
                             "protocol": protocol, "available": False,
                             "best_f1": float("nan"), "macro_f1": float("nan"),
                             "ap": float("nan"), "auroc": float("nan"), "note": note})
    return pd.DataFrame(rows, columns=["dataset", "source", "target", "protocol", "available",
                                       "best_f1", "macro_f1", "ap", "auroc", "note"])


def _md_cell(v):
    if isinstance(v, (bool, np.bool_)):
        return "是" if bool(v) else "否"
    if v is None:
        return "NA"
    try:
        if pd.isna(v):
            return "NA"
    except Exception:
        pass
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        x = float(v)
        return "NA" if not np.isfinite(x) else f"{x:.5f}"
    return str(v).replace("|", "\\|").replace("\n", "<br>")


def md_table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(_md_cell(v) for v in row) + " |")
    return "\n".join(out)


def _summary_rows(df):
    rows = []
    for r in df.itertuples():
        rows.append([r.dataset, r.scope, r.scope_label, r.method,
                     r.best_f1, r.macro_f1, r.ap, r.auroc,
                     f"{int(r.n_valid_tasks)}/{int(r.n_expected_tasks)}"])
    return rows


def build_report(ctx, existing_text=None):
    selected = ctx["selected_datasets"]
    summary = ctx["summary"]
    main = ctx["main_table"]
    scopes = ctx["scopes"]
    counts = ctx["counts"]
    machines = ctx["machines"]
    paired = ctx["paired"]
    runs = ctx["runs"]
    diagnostics_summary = ctx["diagnostics_summary"]
    reversals = ctx["reversals"]
    failures = ctx["failures"]
    dacadr = ctx["dacadr"]
    conclusion = "详见[实验报告](report.md)。"
    if existing_text:
        m = re.search(r"<!-- CONCLUSION_START -->(.*?)<!-- CONCLUSION_END -->", existing_text, re.S)
        if m and m.group(1).strip():
            conclusion = m.group(1).strip()
    lines = []
    lines.append("# TS20 自动数据表")
    lines.append("")
    lines.append("> 本文件由 post/eval20.py 自动生成，只包含封存审计、统计表与诊断表；"
                 "研究结论见主报告。"
                 "NA 表示缺失标签、单类目标、未配置该对照/方法或无官方参照；"
                 "平均顺序为重复→种子→任务等权。")
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    lines.append("<!-- CONCLUSION_START -->")
    lines.append(conclusion)
    lines.append("<!-- CONCLUSION_END -->")
    lines.append("")
    lines.append("计划 SHA-256：" + str(ctx.get("plan_sha256", "")))
    lines.append("")
    lines.append("## 1. 封存与标签概览")
    lines.append("")
    rows = []
    seals = ctx["seals_by_dataset"]
    for ds in selected:
        seal = seals[ds]
        c = counts[counts.dataset == ds]
        n_missing = int((c["missing"].astype(str) != "").sum()) if len(c) else 0
        okc = c[c["missing"].astype(str) == ""]
        n_single = int(((okc["positive_windows"] == 0) |
                        (okc["negative_windows"] == 0)).sum()) if len(okc) else 0
        posw = int(okc["positive_windows"].sum()) if len(okc) else 0
        totw = int(okc["n_windows"].sum()) if len(okc) else 0
        sc = seal["counts"]
        rows.append([ds, "通过", sc["tasks"], len(sc["seeds"]),
                     sc["units"], sc["score_group_rows"], sc["targets"],
                     n_missing, n_single, f"{posw}/{totw}"])
    lines.append(md_table(
        ["数据集", "封存验证", "任务", "种子", "单元", "组记录", "标签目标",
         "缺失标签", "单类目标", "正窗口/总窗口"], rows))
    lines.append("")
    lines.append("## 2. 各数据集主均值")
    lines.append("")
    lines.append("主范围：SMD 七机主结果、Boiler 六方向、MSL 26 条跨实体任务；各任务等权。")
    lines.append("")
    lines.append(md_table(
        ["数据集", "范围", "方法", "Best F1", "Macro-F1", "AUPR", "AUROC", "有效/期望任务"],
        _summary_rows(main)))
    lines.append("")
    lines.append("完整数值见 [main_table.csv](main_table.csv) 与 [summary.csv](summary.csv)。")
    lines.append("")
    lines.append("## 3. SMD 分范围结果")
    lines.append("")
    lines.append("七机主结果、六机（不含 1-7）、1-7 单列，以及六补充任务及按源拆分；全部方法均按任务等权。")
    lines.append("")
    lines.append(md_table(
        ["数据集", "范围", "方法", "Best F1", "Macro-F1", "AUPR", "AUROC", "有效/期望任务"],
        _summary_rows(summary[summary.dataset == "SMD"])))
    lines.append("")
    lines.append("## 4. Boiler 六方向及按源结果")
    lines.append("")
    lines.append(md_table(
        ["数据集", "范围", "方法", "Best F1", "Macro-F1", "AUPR", "AUROC", "有效/期望任务"],
        _summary_rows(summary[summary.dataset == "Boiler"])))
    lines.append("")
    lines.append("## 5. MSL 单列结果")
    lines.append("")
    lines.append(md_table(
        ["数据集", "范围", "方法", "Best F1", "Macro-F1", "AUPR", "AUROC", "有效/期望任务"],
        _summary_rows(summary[summary.dataset == "MSL"])))
    lines.append("")
    lines.append("## 6. 逐机收益（J_UU_A 相对 Frozen）")
    lines.append("")
    lines.append("按任务列出 J_UU_A 的四项指标及相对 Frozen 的配对差（先种子平均再逐机）；NA 不计入均值。")
    lines.append("")
    rows = []
    for ds in selected:
        ps = scopes[(scopes.dataset == ds) & scopes.is_primary]
        if ps.empty:
            continue
        routes = []
        for pair_text in str(ps.iloc[0]["tasks"]).split(";"):
            if "->" in pair_text:
                a, b = pair_text.split("->", 1)
                routes.append((a, b))
        dm = machines[machines.dataset == ds]
        for src, tgt in routes:
            vals = {}
            for m in ("J_UU_A", "Frozen"):
                rec = dm[(dm.source == src) & (dm.target == tgt) & (dm.method == m)]
                vals[m] = rec.iloc[0] if len(rec) else None
            j = vals["J_UU_A"]
            f = vals["Frozen"]
            row = [ds, src, tgt]
            for metric in METRICS:
                row.append(float(j[metric]) if j is not None else float("nan"))
            for metric in METRICS:
                if j is not None and f is not None:
                    row.append(float(j[metric] - f[metric]))
                else:
                    row.append(float("nan"))
            rows.append(row)
    lines.append(md_table(
        ["数据集", "源", "目标", "J_BestF1", "J_MacroF1", "J_AUPR", "J_AUROC",
         "ΔBestF1", "ΔMacroF1", "ΔAUPR", "ΔAUROC"], rows))
    lines.append("")
    lines.append("任务级均值见 [machines.csv](machines.csv)。")
    lines.append("")
    lines.append("## 7. SMD 六补充任务按源拆分与增量反转")
    lines.append("")
    lines.append("六补充任务按源拆为 machine-1-1 与 machine-2-1；"
                 "下表列出非空配对差及两源符号是否反转。完整见 [reversals.csv](reversals.csv)。")
    lines.append("")
    for metric in METRICS:
        sub = reversals[reversals.metric == metric] if len(reversals) else reversals
        if len(sub):
            sub = sub[sub["delta_supp_machine_1_1"].notna() | sub["delta_supp_machine_2_1"].notna()]
        rows = []
        if len(sub):
            for r in sub.itertuples():
                rows.append([r.contrast_type, r.comparison_id, r.treatment, r.reference,
                             r.delta_supp_machine_1_1, r.delta_supp_machine_2_1,
                             r.difference, r.sign_reversal])
        lines.append("### 7." + str(METRICS.index(metric) + 1) + " " + metric)
        lines.append("")
        lines.append(md_table(
            ["类型", "对照", "处理", "参照", "源 m1-1 Δ", "源 m2-1 Δ", "源间差", "符号翻转"], rows))
        lines.append("")
    lines.append("## 8. 配对消融与全对照")
    lines.append("")
    lines.append("所有配对行的完整范围、逐对差值、逐任务剔除见 "
                 "[paired.csv](paired.csv)、[paired_pairs.csv](paired_pairs.csv)、"
                 "[paired_leaveout.csv](paired_leaveout.csv)。以下展示主范围的逐机胜负、"
                 "种子翻转、最差机退化与留一范围。")
    lines.append("")
    primary_scopes = set(scopes.loc[scopes.is_primary, "scope"])
    pp = paired[paired.scope.isin(primary_scopes)] if len(paired) else paired
    lines.append("### 8.1 对 Frozen 基线")
    lines.append("")
    sub = pp[pp.baseline_type == "Frozen"] if len(pp) else pp
    rows = []
    if len(sub):
        for r in sub.itertuples():
            rows.append([r.dataset, r.treatment, r.metric, r.mean_delta,
                         f"{int(r.wins_machines)}/{int(r.ties_machines)}/{int(r.losses_machines)}",
                         r.seed_flip, r.worst_machine_delta, r.loo_min_mean, r.loo_max_mean])
    lines.append(md_table(
        ["数据集", "方法", "指标", "Δ均值", "胜/平/负(机)", "种子翻转", "最差机Δ",
         "留一最小", "留一最大"], rows))
    lines.append("")
    lines.append("### 8.2 同背景基线、交互与重点对照")
    lines.append("")
    sub = pp[pp.contrast_type.isin(["simple", "interaction", "focus"])] if len(pp) else pp
    rows = []
    if len(sub):
        for r in sub.itertuples():
            rows.append([r.dataset, r.contrast_type, r.comparison_id, r.treatment, r.reference,
                         r.metric, r.mean_delta,
                         f"{int(r.wins_machines)}/{int(r.ties_machines)}/{int(r.losses_machines)}",
                         r.seed_flip, r.worst_machine_delta, r.loo_min_mean, r.loo_max_mean])
    lines.append(md_table(
        ["数据集", "类型", "对照", "处理", "参照", "指标", "Δ均值", "胜/平/负(机)",
         "种子翻转", "最差机Δ", "留一最小", "留一最大"], rows))
    lines.append("")
    lines.append("## 9. 重点 J_UU_A：匹配、筛选与原窗对照")
    lines.append("")
    focus_methods = ["Frozen", "F_UU_A", "J_UU_A", "J_UU_A_top", "J_UU_A_stable",
                     "J_UU_A_match", "Only_A", "J_UU_0_raw", "J_UU_A_raw"]
    sub = summary[summary.scope.isin(primary_scopes) & summary.method.isin(focus_methods)]
    lines.append("### 9.1 主范围重点方法均值")
    lines.append("")
    lines.append(md_table(
        ["数据集", "范围", "方法", "Best F1", "Macro-F1", "AUPR", "AUROC", "有效/期望任务"],
        _summary_rows(sub)))
    lines.append("")
    lines.append("### 9.2 match1/2/3 原始重复")
    lines.append("")
    rows = []
    for ds in selected:
        ps = scopes[(scopes.dataset == ds) & scopes.is_primary]
        if ps.empty:
            continue
        routes = set()
        for pair_text in str(ps.iloc[0]["tasks"]).split(";"):
            if "->" in pair_text:
                routes.add(tuple(pair_text.split("->", 1)))
        subr = runs[(runs.dataset == ds) & runs.group.isin(["J_UU_A_match1", "J_UU_A_match2", "J_UU_A_match3"])]
        if len(subr):
            subr = subr[[((r.source, r.target) in routes) for r in subr.itertuples()]]
        for g in ("J_UU_A_match1", "J_UU_A_match2", "J_UU_A_match3"):
            d = subr[subr.group == g]
            if len(d):
                rows.append([ds, g] + [float(d[m].mean()) if d[m].notna().any() else float("nan")
                                        for m in METRICS] + [str(int(len(d)))])
    lines.append(md_table(
        ["数据集", "原始重复键", "Best F1", "Macro-F1", "AUPR", "AUROC", "原始单元数"], rows))
    lines.append("")
    lines.append("### 9.3 J_UU_A 对匹配/原窗/筛选对照的配对差")
    lines.append("")
    sub = pp[pp.contrast_type == "focus"] if len(pp) else pp
    rows = []
    if len(sub):
        for r in sub.itertuples():
            rows.append([r.dataset, r.comparison_id, r.reference, r.metric, r.mean_delta,
                         f"{int(r.wins_machines)}/{int(r.ties_machines)}/{int(r.losses_machines)}",
                         r.seed_flip, r.worst_machine_delta, r.loo_min_mean, r.loo_max_mean])
    lines.append(md_table(
        ["数据集", "对照", "参照", "指标", "Δ均值", "胜/平/负(机)", "种子翻转",
         "最差机Δ", "留一最小", "留一最大"], rows))
    lines.append("")
    lines.append("## 10. 集合与分数诊断")
    lines.append("")
    lines.append("集合诊断按主范围列出 H 的纯度/召回、H 与纯稳定集合重合、H∩G60；"
                 "分数诊断相对 Frozen，列出真异常、正常窗、旧阈值误报与新误报的分数漂移及排序变化。")
    lines.append("")
    ds_diag = diagnostics_summary[diagnostics_summary.scope.isin(primary_scopes)]
    rows = []
    for ds in selected:
        d = ds_diag[(ds_diag.dataset == ds) & (ds_diag.method == "Frozen")]
        if len(d):
            r = d.iloc[0]
            rows.append([ds, r["H_purity"], r["H_recall"], r["H_stable_overlap_frac_a"],
                         r["H_stable_jaccard"], r["H_G60_overlap_frac_a"],
                         r["H_G60_jaccard"], r["G60_purity"], r["G60_recall"]])
    lines.append("### 10.1 H/G60 集合诊断")
    lines.append("")
    lines.append(md_table(
        ["数据集", "H纯度", "H召回", "H与stable重合/H", "H与stable Jaccard",
         "H∩G60/H", "H与G60 Jaccard", "G60纯度", "G60召回"], rows))
    lines.append("")
    rows = []
    if len(ds_diag):
        for r in ds_diag.itertuples():
            rows.append([r.dataset, r.method, r.anomaly_shift_mean, r.normal_shift_mean,
                         r.fp_frozen_thr_shift_mean, r.new_fp_shift_mean,
                         r.normal_rank_shift, r.anomaly_rank_shift, r.rank_spearman_frozen])
    lines.append("### 10.2 分数漂移与排序")
    lines.append("")
    lines.append(md_table(
        ["数据集", "方法", "真异常漂移", "正常漂移", "旧阈值误报漂移", "新误报漂移",
         "正常排序漂移", "真异常排序漂移", "Spearman"], rows))
    lines.append("")
    lines.append("完整明细见 [diagnostics.csv](diagnostics.csv)、"
                 "[diagnostics_summary.csv](diagnostics_summary.csv)、"
                 "[index_diagnostics.csv](index_diagnostics.csv)、"
                 "[score_diagnostics.csv](score_diagnostics.csv)。")
    lines.append("")
    lines.append("## 11. 失败案例（自动筛选）")
    lines.append("")
    lines.append("仅按 J_UU_A 对 Frozen、同背景基线和重点控制的逐机分数差 delta < -1e-12 自动列出；"
                 "每个数据集最多显示最差的 20 行，完整见 [failures.csv](failures.csv)。")
    lines.append("")
    rows = []
    if len(failures):
        deg = failures[failures.degraded == True]
        for ds in selected:
            d = deg[deg.dataset == ds].sort_values("delta").head(20)
            for r in d.itertuples():
                rows.append([r.dataset, r.comparison, r.source, r.target, r.metric,
                             r.delta, r.treatment_value, r.reference_value])
    lines.append(md_table(
        ["数据集", "对照", "源", "目标", "指标", "Δ(处理−参照)", "处理值", "参照值"], rows))
    lines.append("")
    lines.append("## 12. DACAD-R 官方选轮参照")
    lines.append("")
    lines.append("仅取自 ../TS19/analysis/dacadr.csv 已有同任务行；其余任务记 NA，"
                 "并注明 DACAD-R 与 TS20 冻结源适配协议的差异。")
    lines.append("")
    rows = []
    if len(dacadr):
        d = dacadr[dacadr.dataset == "SMD"] if "SMD" in set(dacadr.dataset) else dacadr
        for r in d.itertuples():
            rows.append([r.dataset, r.source, r.target, bool(r.available),
                         r.best_f1, r.macro_f1, r.ap, r.auroc, r.note])
    lines.append(md_table(
        ["数据集", "源", "目标", "可用", "Best F1", "Macro-F1", "AUPR", "AUROC", "说明"], rows))
    lines.append("")
    lines.append("## 13. 输出文件")
    lines.append("")
    file_rows = [
        ["counts.csv", "逐数据集逐目标标签点数/窗口数/正负窗/事件数及缺失状态"],
        ["runs.csv", "逐任务逐种子逐原始组（含 match1..3）指标"],
        ["cells.csv", "逐任务逐种子方法级指标（先平均重复）"],
        ["machines.csv", "逐任务方法均值（再平均种子）"],
        ["summary.csv", "分范围方法均值（再按任务等权）"],
        ["main_table.csv", "各数据集主范围均值"],
        ["paired.csv", "全部配对统计（对 Frozen、同背景基线、交互、重点对照）"],
        ["paired_pairs.csv", "配对逐任务逐种子差值"],
        ["paired_leaveout.csv", "逐任务剔除配对均值"],
        ["reversals.csv", "SMD 六补充任务按源拆分与符号反转"],
        ["diagnostics.csv", "逐任务逐种子方法级集合与分数诊断"],
        ["diagnostics_summary.csv", "分范围诊断汇总"],
        ["index_diagnostics.csv", "逐单元集合诊断"],
        ["score_diagnostics.csv", "逐任务逐种子方法级分数诊断"],
        ["failures.csv", "J_UU_A 负增量失败案例明细"],
        ["dacadr.csv", "DACAD-R 同任务参照与 NA 说明"],
        ["seal_SMD.json / seal_Boiler.json / seal_MSL.json", "按数据集封存记录"],
        ["unlock.json / validation.json", "解锁审计与运行校验记录"],
    ]
    lines.append(md_table(["文件", "内容"], file_rows))
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, na_rep="NA", lineterminator="\n", encoding="utf-8")
    return path


def verify_dataset_seal(root, plan_raw, plan_spec, dataset, out_dir):
    path = seal_file_path(out_dir, dataset)
    if not path.is_file():
        raise SealError(f"缺少 {dataset} 封存文件: {path}；请先运行 --seal-only --dataset {dataset}")
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise SealError(f"{dataset} 封存文件无法解析: {path}: {e}")
    if not isinstance(saved, dict) or saved.get("schema") != "ts20-seal-v1" or saved.get("dataset") != dataset:
        raise SealError(f"{dataset} 封存文件 schema/dataset 不符: {path}")
    payload = {k: v for k, v in saved.items() if k not in ("verified_utc", "content_digest")}
    calc = sha256_bytes(canonical_json(payload))
    if calc != saved.get("content_digest"):
        raise SealError(f"{dataset} 封存文件自身摘要不符，可能被篡改: {path}")
    current = build_dataset_seal(root, plan_raw, plan_spec, dataset)
    if current["content_digest"] != saved.get("content_digest"):
        raise SealError(f"{dataset} 封存与当前结果/计划/输入/权重不一致；"
                        f"请重新运行 --seal-only --dataset {dataset}")
    return current, sha256_file(path)


def label_paths_for_dataset(label_root, dataset, targets):
    label_root = Path(label_root)
    if dataset == "SMD":
        return {t: str(label_root / "SMD_label" / f"{t}.txt") for t in sorted(targets)}
    if dataset == "Boiler":
        return {t: str(label_root / "Boiler" / f"{t}.csv") for t in sorted(targets)}
    if dataset == "MSL":
        p = str(label_root / "MSL_SMAP" / "labeled_anomalies.csv")
        return {t: p for t in sorted(targets)}
    raise ValueError(dataset)


def target_lengths_from_seal(seal):
    out = {}
    for u in seal["units"]:
        t, n = u["target"], int(u["n_points"])
        if t in out and out[t] != n:
            raise SealError(f"{seal['dataset']}/{t}: 单元间输入点数不一致")
        out[t] = n
    return out


def _concat_frames(items, columns=None):
    if items:
        return pd.concat(items, ignore_index=True)
    return pd.DataFrame(columns=columns or [])


def run(root, out=None, report=None, label_root=None, dacadr_path=None,
        datasets=None, seal_only=False, quiet=False):
    root = Path(root).resolve()
    out = Path(out).resolve() if out is not None else root
    report = Path(report).resolve() if report is not None else out / "tables.md"
    label_root = Path(label_root) if label_root is not None else Path("D:/Datasets/DACAD")
    if dacadr_path is None:
        dacadr_path = root.parent / "TS19" / "analysis" / "dacadr.csv"
    else:
        dacadr_path = Path(dacadr_path)
    if datasets is None:
        selected = list(DATASETS)
    else:
        requested = set(datasets)
        if not requested or not requested <= set(DATASETS):
            raise PlanError(f"未知数据集选择: {datasets}")
        selected = [d for d in DATASETS if d in requested]
    plan_raw, plan_sha = load_plan(root)
    plan_spec = validate_plan(plan_raw, selected_datasets=selected, require_source_metadata=True)
    plan_spec["plan_sha256"] = plan_sha
    if seal_only:
        built = []
        for ds in selected:
            built.append(build_dataset_seal(root, plan_raw, plan_spec, ds))
        out.mkdir(parents=True, exist_ok=True)
        seals_by_ds = {}
        paths = {}
        for seal in built:
            ds = seal["dataset"]
            paths[ds] = write_dataset_seal(out, seal)
            seals_by_ds[ds] = seal
        if not quiet:
            for ds in selected:
                sc = seals_by_ds[ds]["counts"]
                print(f"SEAL OK {ds}: tasks={sc['tasks']} seeds={len(sc['seeds'])} "
                      f"units={sc['units']} group_rows={sc['score_group_rows']} -> {paths[ds]}")
        return {"seal_only": True, "seals_by_dataset": seals_by_ds, "seal_paths": paths}
    # Full evaluation: verify all selected seals before touching any label file.
    seals = []
    seal_hashes = {}
    for ds in selected:
        seal, sh = verify_dataset_seal(root, plan_raw, plan_spec, ds, out)
        seals.append(seal)
        seal_hashes[ds] = sh
    out.mkdir(parents=True, exist_ok=True)
    unlock = {
        "schema": "ts20-unlock-v1", "unlocked_utc": time.time(),
        "plan_sha256": plan_sha, "datasets": {},
    }
    for seal in seals:
        ds = seal["dataset"]
        targets = sorted({t["target"] for t in plan_spec["tasks_by_dataset"][ds]})
        unlock["datasets"][ds] = {
            "seal_file": seal_file_path(out, ds).name,
            "seal_sha256": seal_hashes[ds],
            "content_digest": seal["content_digest"],
            "label_files": label_paths_for_dataset(label_root, ds, targets),
        }
    # The unlock manifest is written only after all selected seals verify;
    # label files are opened for the first time after this point.
    atomic_write_json(out / "unlock.json", unlock)
    labels_by_ds = {}
    for seal in seals:
        ds = seal["dataset"]
        tls = target_lengths_from_seal(seal)
        labels_by_ds[ds] = load_dataset_labels(label_root, ds, tls, plan_spec)
    counts_list, runs_list, cells_list, machines_list = [], [], [], []
    diag_list, index_list, score_list = [], [], []
    for seal in seals:
        ds = seal["dataset"]
        res = evaluate_dataset(root, seal, plan_spec, labels_by_ds[ds])
        counts_list.append(res["counts"])
        runs_list.append(res["runs"])
        cells_list.append(res["cells"])
        machines_list.append(res["machines"])
        diag_list.append(res["diagnostics"])
        index_list.append(res["index_diagnostics"])
        score_list.append(res["score_diagnostics"])
    counts = _concat_frames(counts_list)
    runs = _concat_frames(runs_list)
    cells = _concat_frames(cells_list)
    machines = _concat_frames(machines_list)
    diagnostics = _concat_frames(diag_list)
    index_diag = _concat_frames(index_list)
    score_diag = _concat_frames(score_list)
    scopes_by_ds = {ds: build_scopes(plan_spec, ds) for ds in selected}
    scopes = make_scope_table(scopes_by_ds)
    summary = build_summary(machines, scopes_by_ds)
    main_table = summary[summary.is_primary].copy() if len(summary) else summary.copy()
    diagnostics_summary = summarize_diagnostics(diagnostics, scopes_by_ds)
    paired, paired_pairs, paired_leaveout = build_paired(cells, plan_spec, scopes_by_ds, selected)
    reversals = build_reversals(paired)
    failures = build_failures(machines, scopes_by_ds, selected)
    dacadr = build_dacadr(dacadr_path, plan_spec, selected)
    frames = {
        "counts.csv": counts,
        "runs.csv": runs,
        "cells.csv": cells,
        "machines.csv": machines,
        "summary.csv": summary,
        "main_table.csv": main_table,
        "scopes.csv": scopes,
        "paired.csv": paired,
        "paired_pairs.csv": paired_pairs,
        "paired_leaveout.csv": paired_leaveout,
        "reversals.csv": reversals,
        "diagnostics.csv": diagnostics,
        "diagnostics_summary.csv": diagnostics_summary,
        "index_diagnostics.csv": index_diag,
        "score_diagnostics.csv": score_diag,
        "failures.csv": failures,
        "dacadr.csv": dacadr,
    }
    for name, df in frames.items():
        write_csv(df, out / name)
    ctx = {
        "root": str(root), "out": str(out), "report": str(report),
        "selected_datasets": selected, "plan_sha256": plan_sha, "plan_spec": plan_spec,
        "seals_by_dataset": {s["dataset"]: s for s in seals},
        "seal_hashes": seal_hashes, "labels_by_dataset": labels_by_ds,
        "counts": counts, "runs": runs, "cells": cells, "machines": machines,
        "summary": summary, "main_table": main_table, "scopes": scopes,
        "paired": paired, "paired_pairs": paired_pairs, "paired_leaveout": paired_leaveout,
        "reversals": reversals, "diagnostics": diagnostics,
        "diagnostics_summary": diagnostics_summary, "index_diagnostics": index_diag,
        "score_diagnostics": score_diag, "failures": failures, "dacadr": dacadr,
    }
    existing_text = report.read_text(encoding="utf-8") if report.is_file() else None
    report_text = build_report(ctx, existing_text)
    atomic_write_text(report, report_text)
    outputs = list(frames.keys()) + ["tables.md", "unlock.json", "validation.json"]
    validation = {
        "schema": "ts20-validation-v1", "generated_utc": time.time(),
        "root": ".", "plan_sha256": plan_sha,
        "selected_datasets": selected,
        "datasets": {ds: {"seal_file": seal_file_path(out, ds).name,
                          "seal_sha256": seal_hashes[ds],
                          "content_digest": ctx["seals_by_dataset"][ds]["content_digest"],
                          "counts": ctx["seals_by_dataset"][ds]["counts"]} for ds in selected},
        "labels_loaded_after_unlock": True,
        "unlock_file": "unlock.json",
        "label_root": str(label_root),
        "dacadr_reference": str(dacadr_path),
        "row_counts": {name: int(len(df)) for name, df in frames.items()},
        "outputs": outputs,
        "report": report.name,
    }
    atomic_write_json(out / "validation.json", validation)
    ctx["validation"] = validation
    if not quiet:
        for ds in selected:
            sc = ctx["seals_by_dataset"][ds]["counts"]
            print(f"EVAL {ds}: units={sc['units']} runs={int((runs.dataset == ds).sum())} "
                  f"cells={int((cells.dataset == ds).sum())} summary_rows={int((summary.dataset == ds).sum())}")
        print(f"WROTE {len(frames)} CSV files + {report} + validation.json")
    return ctx


def build_arg_parser():
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="TS20 封存校验、封存后评价、配对诊断与中文自动数据表")
    parser.add_argument("--root", default=str(default_root),
                        help="TS20 根目录（默认脚本上一级，即 experiments/TS20）")
    parser.add_argument("--out", default=None, help="输出目录（默认等于 --root）")
    parser.add_argument("--report", default=None, help="中文数据表路径（默认 <out>/tables.md）")
    parser.add_argument("--label-root", default="D:/Datasets/DACAD",
                        help="本地标签根目录（仅在封存通过后读取）")
    parser.add_argument("--dacadr", default=None,
                        help="DACAD-R 参照 CSV 路径（默认 <root>/../TS19/analysis/dacadr.csv）")
    parser.add_argument("--dataset", action="append", choices=DATASETS, default=None,
                        help="只处理指定数据集，可重复；缺省处理 SMD/Boiler/MSL")
    parser.add_argument("--seal-only", action="store_true",
                        help="只做无标签封存验证并写按数据集 seal 文件")
    parser.add_argument("--quiet", action="store_true", help="减少标准输出")
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    root = Path(args.root).resolve()
    out = Path(args.out).resolve() if args.out else root
    report = Path(args.report).resolve() if args.report else out / "tables.md"
    dacadr = Path(args.dacadr).resolve() if args.dacadr else root.parent / "TS19" / "analysis" / "dacadr.csv"
    try:
        run(root=root, out=out, report=report, label_root=args.label_root,
            dacadr_path=dacadr, datasets=args.dataset, seal_only=args.seal_only,
            quiet=args.quiet)
    except (SealError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

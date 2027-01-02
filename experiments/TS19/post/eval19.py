#!/usr/bin/env python3
"""TS19 post-seal evaluation and Chinese report generator.

Usage (run only after the 93 formal TS19 result units are complete):
    python -B -X utf8 eval19.py --root .. --out ../analysis --report ../report.md

The script verifies all 93 result units, every SHA-256 listed in each unit's
done.json, and the exact score-group counts before writing seal.json.  Target
labels are loaded only after seal.json has been written.  Use --seal-only to
perform just the label-free seal stage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

SEEDS = (42, 1234, 2026)
METRICS = ("best_f1", "macro_f1", "ap", "auroc")
TOL = 1e-12
SAT_EPS = 1e-6
WIN = 100

M1_TARGETS = [f"machine-1-{i}" for i in range(2, 9)]
M2_TARGETS = [f"machine-2-{i}" for i in range(2, 10)]
M3_TARGETS = [f"machine-3-{i}" for i in [1, 2, 4, 5, 6, 7, 8, 9, 10, 11]]

TASKS = (
    [("machine-1-1", t) for t in M1_TARGETS]
    + [("machine-1-1", t) for t in ["machine-2-2", "machine-2-5", "machine-2-8"]]
    + [("machine-1-1", t) for t in ["machine-3-2", "machine-3-5", "machine-3-8"]]
    + [("machine-2-1", t) for t in M2_TARGETS]
    + [("machine-3-3", t) for t in M3_TARGETS]
)
TASKS = sorted(set(TASKS))
assert len(TASKS) == 31, len(TASKS)
CORE_TASKS = [
    (s, t)
    for s in ("machine-1-1", "machine-2-1")
    for t in ("machine-2-2", "machine-2-5", "machine-2-8")
]
CORE_TASKS = sorted(CORE_TASKS)
assert len(CORE_TASKS) == 6

# Unit = source/target/seed.  31 routes x 3 seeds = 93 sealed units.
EXPECTED_UNITS = sorted((s, t, int(seed)) for s, t in TASKS for seed in SEEDS)
assert len(EXPECTED_UNITS) == 93
TARGETS = sorted({t for _, t in TASKS})
assert len(TARGETS) == 25

M1_GRID = [f"M1P{p}T{t}" for p in ("0", "S", "A") for t in ("0", "U", "G")]
M0_GRID = [f"M0P{p}T{t}" for p in ("0", "S", "A") for t in ("0", "U", "G")]
PRIMARY = ["Frozen", "NH_UU"] + M1_GRID + [g for g in M0_GRID if g != "M0P0T0"]
assert len(PRIMARY) == 19, len(PRIMARY)
CONTROL_BASES = [f"M1P{p}T{t}" for p in ("S", "A") for t in ("0", "G")]
CONTROL_SUFFIXES = ("top", "stable", "match1", "match2", "match3")
P_CONTROL_RAW = [f"{b}_{c}" for b in CONTROL_BASES for c in CONTROL_SUFFIXES]
P_CONTROL_METHODS = [f"{b}_{c}" for b in CONTROL_BASES for c in ("top", "stable", "match")]
RANDOM_RAW = ["M1P0TR1", "M1P0TR2", "M1P0TR3"]
ALL_METHODS = PRIMARY + P_CONTROL_METHODS + ["M1P0TR"]
assert len(ALL_METHODS) == 32, len(ALL_METHODS)
CORE_GROUP_SET = set(PRIMARY) | set(P_CONTROL_RAW) | set(RANDOM_RAW)
EXT_GROUP_SET = set(["Frozen", "NH_UU"] + M1_GRID)
assert len(CORE_GROUP_SET) == 42, len(CORE_GROUP_SET)
assert len(EXT_GROUP_SET) == 11, len(EXT_GROUP_SET)

SCOPE_ROUTES = {
    "m1_main_six": [("machine-1-1", f"machine-1-{i}") for i in (2, 3, 4, 5, 6, 8)],
    "m1_7": [("machine-1-1", "machine-1-7")],
    "m1_seven": [("machine-1-1", f"machine-1-{i}") for i in range(2, 9)],
    "m2_within": [("machine-2-1", f"machine-2-{i}") for i in range(2, 10)],
    "m3_within": [("machine-3-3", t) for t in M3_TARGETS],
    "cross_m1_m2": [("machine-1-1", t) for t in ("machine-2-2", "machine-2-5", "machine-2-8")],
    "cross_m1_m3": [("machine-1-1", t) for t in ("machine-3-2", "machine-3-5", "machine-3-8")],
    "cross_all": [
        ("machine-1-1", t)
        for t in ("machine-2-2", "machine-2-5", "machine-2-8", "machine-3-2", "machine-3-5", "machine-3-8")
    ],
    "core_six": CORE_TASKS,
    "core_2_1_m2": [("machine-2-1", t) for t in ("machine-2-2", "machine-2-5", "machine-2-8")],
    "all_machines": TASKS,
}
SCOPE_ROUTES["within_all_machines"] = (
    SCOPE_ROUTES["m1_seven"] + SCOPE_ROUTES["m2_within"] + SCOPE_ROUTES["m3_within"]
)
assert len(SCOPE_ROUTES["within_all_machines"]) == 25
COMPOSITES = {
    "within_group_equal": {"m1_seven": 1 / 3, "m2_within": 1 / 3, "m3_within": 1 / 3},
}
SCOPE_ORDER = [
    "m1_main_six",
    "m1_7",
    "m1_seven",
    "m2_within",
    "m3_within",
    "within_all_machines",
    "within_group_equal",
    "cross_m1_m2",
    "cross_m1_m3",
    "cross_all",
    "core_six",
    "core_2_1_m2",
]
DIAG_SCOPES = ["core_six", "within_all_machines", "cross_all", "all_machines"]
SCOPE_DESCRIPTIONS = {
    "m1_main_six": "m1 主六机（目标 1-2,1-3,1-4,1-5,1-6,1-8，排除 1-7）",
    "m1_7": "目标 1-7 单机",
    "m1_seven": "m1 七机（目标 1-2 至 1-8）",
    "m2_within": "m2 组内八目标机（源 2-1，目标 2-2 至 2-9）",
    "m3_within": "m3 组内十目标机（源 3-3，目标 3-1..3-11 除 3-3）",
    "within_all_machines": "组内 25 机等权（m1 七机 + m2 八机 + m3 十机）",
    "within_group_equal": "组内三个组别各占 1/3，某组全空时在有效组间重新归一化",
    "cross_m1_m2": "跨组 1-1 -> m2 的 2-2/2-5/2-8 三机",
    "cross_m1_m3": "跨组 1-1 -> m3 的 3-2/3-5/3-8 三机",
    "cross_all": "跨组六机等权（不并入组内）",
    "core_six": "核心六任务（1-1/2-1 -> 2-2/2-5/2-8）；含全部 M0、P 对照与随机锚",
    "core_2_1_m2": "核心六任务中源 2-1 的三机（2-1 -> 2-2/2-5/2-8）",
    "all_machines": "全部 31 条路线机等权（仅诊断汇总用）",
}


def safe_div(a, b):
    return float(a) / float(b) if b else float("nan")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class SealError(RuntimeError):
    pass


def canonical_raw_group(raw: str) -> str:
    """Map a scores.npz key to the canonical raw group name."""
    if not isinstance(raw, str):
        raise SealError(f"非字符串组名: {raw!r}")
    if raw == "Frozen":
        return "Frozen"
    if raw == "NH_UU":
        return "NH_UU"
    if raw == "M0P0T0":
        raise SealError("M0P0T0 仅记 Frozen，不允许作为独立组名")
    if raw == "NH_G60":
        return "M1P0T0"
    m = re.fullmatch(r"M([01])P([0SA])T([0UG])", raw)
    if m:
        if raw == "M0P0T0":
            raise SealError("M0P0T0 仅记 Frozen")
        return raw
    m = re.fullmatch(r"(M1P[SA]T[0G])_(top|stable|match[1-3])", raw)
    if m:
        return raw
    m = re.fullmatch(r"M1P([SA])_(top|stable|match[1-3])T([0G])", raw)
    if m:
        return f"M1P{m.group(1)}T{m.group(3)}_{m.group(2)}"
    if re.fullmatch(r"M1P0TR[1-3]", raw):
        return raw
    raise SealError(f"未知组名: {raw}")


def collapse_method(raw: str):
    m = re.fullmatch(r"(.+_match)([1-3])", raw)
    if m:
        return m.group(1), int(m.group(2))
    m = re.fullmatch(r"M1P0TR([1-3])", raw)
    if m:
        return "M1P0TR", int(m.group(1))
    return raw, 1


def collapse_set(raw: str):
    m = re.fullmatch(r"match([1-3])", raw)
    return ("match", int(m.group(1))) if m else (raw, 1)


def _as_int_array(a, name, ndim, hi):
    arr = np.asarray(a)
    if arr.ndim != ndim:
        raise SealError(f"{name} 维度 {arr.ndim} != {ndim}")
    if arr.dtype.kind not in "iu":
        if arr.dtype.kind == "f" and np.isfinite(arr).all() and np.all(arr == np.floor(arr)):
            arr = arr.astype(np.int64)
        else:
            raise SealError(f"{name} 不是整数数组")
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= hi):
        raise SealError(f"{name} 起点越界 [0,{hi - 1}]")
    return arr.astype(np.int64, copy=False)


def validate_index(index_path: Path, kind: str):
    with np.load(index_path, allow_pickle=False) as z:
        keys = set(z.files)
        need = {"H", "G60", "p", "stability", "anchor_U", "positive_U", "anchor_G", "positive_G"}
        if kind == "core":
            need |= {"top", "stable", "match1", "match2", "match3"}
            for x in ("R1", "R2", "R3"):
                need |= {f"anchor_{x}", f"positive_{x}"}
        missing = sorted(need - keys)
        if missing:
            raise SealError(f"{index_path}: index.npz 缺少键 {missing}")
        p = np.asarray(z["p"], dtype=float)
        st = np.asarray(z["stability"], dtype=float)
        if p.ndim != 1 or st.ndim != 1 or len(p) != len(st) or len(p) < 1:
            raise SealError(f"{index_path}: p/stability 必须为同长 1D 非空")
        if not np.isfinite(p).all() or not np.isfinite(st).all():
            raise SealError(f"{index_path}: p/stability 含非有限值")
        if float(p.min()) < -1e-6 or float(p.max()) > 1 + 1e-6:
            raise SealError(f"{index_path}: 冻结概率 p 超出 [0,1]")
        n = len(p)
        set_keys = ["H", "G60"] + (["top", "stable", "match1", "match2", "match3"] if kind == "core" else [])
        sets = {}
        for k in set_keys:
            arr = _as_int_array(z[k], f"{index_path}:{k}", 1, n)
            if len(arr) == 0:
                raise SealError(f"{index_path}:{k} 为空")
            sets[k] = arr
        variants = ["U", "G"] + (["R1", "R2", "R3"] if kind == "core" else [])
        anchors = {}
        for v in variants:
            for pf in ("anchor", "positive"):
                key = f"{pf}_{v}"
                arr = _as_int_array(z[key], f"{index_path}:{key}", 2, n)
                if arr.shape != (200, 128):
                    raise SealError(f"{index_path}:{key} 形状 {arr.shape} != (200,128)")
                anchors[key] = arr
        extra = sorted(keys - need)
    return {
        "n": int(n),
        "p": p.astype(float, copy=True),
        "stability": st.astype(float, copy=True),
        "sets": sets,
        "anchors": anchors,
        "extra_keys": extra,
    }


def build_seal(root: Path):
    """Verify 93 units, every done.json hash, and exact group counts.
    This function never reads labels.
    """
    result_root = Path(root) / "result"
    if not result_root.is_dir():
        raise SealError(f"结果目录不存在: {result_root}")
    expected = set(EXPECTED_UNITS)
    found = []
    for sp in result_root.glob("*/*/seed*/scores.npz"):
        rel = sp.relative_to(result_root).parts
        if len(rel) == 4:
            source, target, seed_dir, _ = rel
            try:
                seed = int(str(seed_dir).removeprefix("seed"))
            except ValueError:
                continue
            found.append((source, target, seed))
    found_set = set(found)
    if len(found) != len(found_set):
        raise SealError("存在重复的单元路径")
    missing = sorted(expected - found_set)
    unexpected = sorted(found_set - expected)
    if missing or unexpected:
        raise SealError(f"单元集合不完整: 期望93，实际{len(found_set)}，缺少{len(missing)}，多余{len(unexpected)}; 缺少示例={missing[:5]}, 多余示例={unexpected[:5]}")
    units = []
    total_group_rows = 0
    core_units = 0
    ext_units = 0
    for source, target, seed in EXPECTED_UNITS:
        unit_dir = result_root / source / target / f"seed{seed}"
        if not unit_dir.is_dir():
            raise SealError(f"单元目录不存在: {unit_dir}")
        kind = "core" if (source, target) in CORE_TASKS else "ext"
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
        for req in ("scores.npz", "index.npz"):
            if req not in files:
                raise SealError(f"{done_path}: files 未记录 {req}")
        verified = {}
        for rel_name, expected_hash in files.items():
            if not isinstance(rel_name, str) or not isinstance(expected_hash, str):
                raise SealError(f"{done_path}: files 条目不是字符串")
            if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash):
                raise SealError(f"{done_path}: {rel_name} 的 sha256 格式非法")
            rp = Path(rel_name)
            if rp.is_absolute() or ".." in rp.parts:
                raise SealError(f"{done_path}: 非法相对路径 {rel_name}")
            fp = unit_dir / rp
            if not fp.is_file():
                raise SealError(f"{done_path}: 缺少文件 {rel_name}")
            actual = sha256_file(fp)
            if actual.lower() != expected_hash.lower():
                raise SealError(f"哈希不符: {done_path}:{rel_name} expected={expected_hash.lower()} actual={actual}")
            verified[rel_name.replace("\\", "/")] = actual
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
        # Scores keys and shapes.
        scores_path = unit_dir / "scores.npz"
        try:
            with np.load(scores_path, allow_pickle=False) as z:
                raw_keys = list(z.files)
                seen = {}
                for raw in raw_keys:
                    canon = canonical_raw_group(raw)
                    if canon in seen:
                        raise SealError(f"{scores_path}: 组名归一化后重复 {raw} / {seen[canon]} -> {canon}")
                    seen[canon] = raw
                expected_groups = CORE_GROUP_SET if kind == "core" else EXT_GROUP_SET
                missing_g = sorted(expected_groups - set(seen))
                extra_g = sorted(set(seen) - expected_groups)
                if missing_g or extra_g or len(raw_keys) != len(expected_groups):
                    raise SealError(
                        f"{scores_path}: 组数不符 kind={kind} raw={len(raw_keys)} expected={len(expected_groups)} "
                        f"缺少={missing_g[:5]} 多余={extra_g[:5]}"
                    )
                idx = validate_index(unit_dir / "index.npz", kind)
                n = idx["n"]
                for raw in raw_keys:
                    arr = np.asarray(z[raw])
                    if arr.ndim != 1 or len(arr) != n:
                        raise SealError(f"{scores_path}:{raw}: 1D 长度 {arr.shape} != {n}")
                    if arr.dtype.kind not in "fiu":
                        raise SealError(f"{scores_path}:{raw}: 非数值 dtype {arr.dtype}")
                    x = arr.astype(float, copy=False)
                    if not np.isfinite(x).all():
                        raise SealError(f"{scores_path}:{raw}: 含非有限值")
                    if float(x.min()) < -1e-6 or float(x.max()) > 1 + 1e-6:
                        raise SealError(f"{scores_path}:{raw}: 概率越界 [{x.min()},{x.max()}]")
        except SealError:
            raise
        except Exception as e:
            raise SealError(f"读取 {unit_dir} 的 npz 失败: {e}")
        unit_entry = {
            "source": source,
            "target": target,
            "seed": int(seed),
            "kind": kind,
            "done_sha256": sha256_file(done_path),
            "files": verified,
            "n_windows": int(n),
            "n_groups": int(len(raw_keys)),
            "groups": sorted(seen),
            "raw_group_map": {k: seen[k] for k in sorted(seen)},
            "index_keys": sorted(idx["sets"].keys()) + sorted(idx["anchors"].keys()),
            "index_extra_keys": idx["extra_keys"],
        }
        units.append(unit_entry)
        total_group_rows += len(raw_keys)
        if kind == "core":
            core_units += 1
        else:
            ext_units += 1
    expected_rows = 18 * 42 + 75 * 11
    if len(units) != 93 or core_units != 18 or ext_units != 75 or total_group_rows != expected_rows:
        raise SealError(
            f"封存计数异常: units={len(units)} core={core_units} ext={ext_units} group_rows={total_group_rows} expected_rows={expected_rows}"
        )
    canonical_units = json.dumps(units, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    seal = {
        "schema": "ts19-seal-v1",
        "verified_utc": time.time(),
        "root": ".",
        "plan_sha256": sha256_file(Path(root) / "plan.json") if (Path(root) / "plan.json").is_file() else None,
        "script": Path(__file__).name,
        "counts": {
            "units": len(units),
            "tasks": len(TASKS),
            "seeds": list(SEEDS),
            "core_units": core_units,
            "ext_units": ext_units,
            "score_group_rows": total_group_rows,
            "expected_core_groups": 42,
            "expected_ext_groups": 11,
            "expected_group_rows": expected_rows,
        },
        "units": units,
        "units_digest": hashlib.sha256(canonical_units.encode("utf-8")).hexdigest(),
    }
    return seal


def write_seal(out_dir: Path, seal: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "seal.json"
    tmp = out_dir / ".seal.json.tmp"
    tmp.write_text(json.dumps(seal, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with open(tmp, "r+b") as f:
        os.fsync(f.fileno())
    os.replace(tmp, target)
    return target


def window_labels_from_points(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    if y.ndim != 1 or len(y) < WIN + 1:
        raise ValueError(f"标签长度不足以形成 N-100 窗口: {y.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("标签超出 {0,1}")
    w = np.lib.stride_tricks.sliding_window_view(y, WIN)[:-1].max(axis=1).astype(np.int64)
    c = np.r_[0, y.cumsum()]
    if not np.array_equal(w, (c[WIN:-1] > c[:-WIN - 1]).astype(np.int64)):
        raise AssertionError("窗口标签 cumsum 校验失败")
    return w


def label_events(y: np.ndarray):
    y = np.asarray(y, dtype=np.int64)
    if len(y) == 0:
        return []
    d = np.diff(np.r_[0, y, 0])
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def load_all_labels(label_dir: Path, targets):
    """Called only after seal.json has been written."""
    label_dir = Path(label_dir)
    out = {}
    for target in targets:
        path = label_dir / f"{target}.txt"
        if not path.is_file():
            out[target] = {"missing": "missing label", "y_point": None, "y_window": None, "events": None}
            continue
        arr = np.loadtxt(path)
        arr = np.asarray(arr)
        if arr.ndim != 1:
            raise ValueError(f"{path}: 标签应为一维数组")
        if not np.isfinite(arr).all() or not np.isin(arr, (0, 1)).all():
            raise ValueError(f"{path}: 标签非 0/1 或有非有限值")
        y = arr.astype(np.int64)
        w = window_labels_from_points(y)
        out[target] = {"missing": "", "y_point": y, "y_window": w, "events": label_events(y)}
    return out


def compute_metrics(y: np.ndarray, x: np.ndarray):
    y = np.asarray(y, dtype=np.int64)
    x = np.asarray(x, dtype=float)
    if y.ndim != 1 or x.ndim != 1 or len(y) != len(x):
        raise ValueError("y/x 长度或维度不一致")
    if not np.isfinite(x).all():
        raise ValueError("分数含非有限值")
    npos = int(y.sum())
    nneg = int(len(y) - npos)
    if npos == 0 or nneg == 0:
        return {
            "best_f1": float("nan"),
            "macro_f1": float("nan"),
            "ap": float("nan"),
            "auroc": float("nan"),
            "threshold": float("nan"),
            "missing": "single-class target",
        }
    order = np.argsort(-x, kind="stable")
    v = x[order]
    ys = y[order]
    bounds = np.r_[np.flatnonzero(v[:-1] != v[1:]), len(v) - 1]
    tp = np.cumsum(ys)[bounds]
    counts = (bounds + 1).astype(float)
    # anomaly F1 at threshold h: predict positive for x >= h (PR curve convention)
    f1 = 2.0 * tp / (counts + npos)
    h_desc = v[bounds]
    f1_asc = f1[::-1]
    h_asc = h_desc[::-1]
    j = int(np.argmax(f1_asc))  # first maximum over ascending thresholds
    best_f1 = float(f1_asc[j])
    thr = float(h_asc[j])
    pred = x > thr  # Macro-F1 uses strictly greater than the recorded threshold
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
    return {
        "best_f1": best_f1,
        "macro_f1": float(macro),
        "ap": ap,
        "auroc": auroc,
        "threshold": thr,
        "missing": "",
    }


def reference_metrics(y: np.ndarray, x: np.ndarray):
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


def metric_row(y, x):
    m = compute_metrics(y, x)
    if m["missing"]:
        return m, float("nan")
    ref = reference_metrics(y, x)
    vals = [m["best_f1"], m["macro_f1"], m["ap"], m["auroc"], m["threshold"]]
    err = max(abs(a - b) for a, b in zip(vals, ref))
    if not np.isfinite(err) or err > 1e-9:
        raise AssertionError(f"双实现指标不一致: {vals} vs {ref} err={err}")
    return m, float(err)


def event_hit_counts(starts, events, n_windows):
    if not events:
        return np.zeros(0, dtype=np.int64)
    s = np.sort(np.asarray(starts, dtype=np.int64))
    lo = np.array([max(0, a - (WIN - 1)) for a, _ in events], dtype=np.int64)
    hi = np.array([min(n_windows - 1, b - 1) for _, b in events], dtype=np.int64)
    return np.searchsorted(s, hi + 1, side="left") - np.searchsorted(s, lo, side="left")


def set_diagnostics(starts, yw, p, stability, events, H_mask, G60_mask):
    n = len(yw)
    s = np.asarray(starts, dtype=np.int64)
    raw_n = int(len(s))
    u = np.unique(s)
    k = int(len(u))
    mask = np.zeros(n, dtype=bool)
    mask[u] = True
    sel_pos = int(yw[u].sum()) if k else 0
    total_pos = int(yw.sum())
    hits = event_hit_counts(u, events, n)
    total_events = len(events)
    sum_hits = int(hits.sum())
    inter_H = int(np.count_nonzero(mask & H_mask))
    inter_G = int(np.count_nonzero(mask & G60_mask))
    union_H = k + int(H_mask.sum()) - inter_H
    union_G = k + int(G60_mask.sum()) - inter_G
    pv = p[u] if k else np.zeros(0)
    sv = stability[u] if k else np.zeros(0)
    p_sat = np.mean((pv <= SAT_EPS) | (pv >= 1 - SAT_EPS)) if k else float("nan")
    return {
        "n_raw": raw_n,
        "n_unique": k,
        "duplicate_extra": raw_n - k,
        "frac_windows": safe_div(k, n),
        "anomaly_purity": safe_div(sel_pos, k),
        "anomaly_recall": safe_div(sel_pos, total_pos),
        "anomaly_selected": sel_pos,
        "total_positive_windows": total_pos,
        "covered_events": int(np.sum(hits > 0)) if total_events else 0,
        "total_events": total_events,
        "event_coverage": safe_div(int(np.sum(hits > 0)), total_events),
        "event_max_share": safe_div(int(hits.max()), sum_hits) if sum_hits else float("nan"),
        "event_hhi": float(np.sum((hits / sum_hits) ** 2)) if sum_hits else float("nan"),
        "p_mean": float(pv.mean()) if k else float("nan"),
        "p_median": float(np.median(pv)) if k else float("nan"),
        "p_std": float(pv.std()) if k else float("nan"),
        "p_min": float(pv.min()) if k else float("nan"),
        "p_max": float(pv.max()) if k else float("nan"),
        "p_at_zero_frac": float(np.mean(pv <= SAT_EPS)) if k else float("nan"),
        "p_at_one_frac": float(np.mean(pv >= 1 - SAT_EPS)) if k else float("nan"),
        "p_sat_frac": float(p_sat),
        "stability_mean": float(sv.mean()) if k else float("nan"),
        "stability_median": float(np.median(sv)) if k else float("nan"),
        "stability_min": float(sv.min()) if k else float("nan"),
        "stability_max": float(sv.max()) if k else float("nan"),
        "in_H_frac": safe_div(inter_H, k),
        "H_in_set_frac": safe_div(inter_H, int(H_mask.sum())),
        "jaccard_H": safe_div(inter_H, union_H),
        "in_G60_frac": safe_div(inter_G, k),
        "G60_in_set_frac": safe_div(inter_G, int(G60_mask.sum())),
        "jaccard_G60": safe_div(inter_G, union_G),
    }


def boundary_diagnostics(p, stability, H):
    n = len(p)
    ncand = max(1, int(math.floor(0.4 * n)))
    nH_expected = max(1, int(math.floor(0.1 * ncand)))
    idx = np.arange(n)
    cand_order = np.lexsort((idx, -p))[:ncand]
    h_local = np.lexsort((cand_order, -stability[cand_order]))[:nH_expected]
    H_recalc = np.sort(cand_order[h_local])
    H_actual = np.sort(np.unique(np.asarray(H, dtype=np.int64)))
    recalc_match = bool(len(H_recalc) == len(H_actual) and np.array_equal(H_recalc, H_actual))
    missing = int(len(np.setdiff1d(H_recalc, H_actual)))
    extra = int(len(np.setdiff1d(H_actual, H_recalc)))
    cand_boundary = float(p[cand_order[-1]]) if ncand else float("nan")
    stab_boundary = float(stability[cand_order[h_local[-1]]]) if nH_expected else float("nan")
    _, p_counts = np.unique(p, return_counts=True)
    _, st_counts = np.unique(stability, return_counts=True)
    H_set = H_actual
    return {
        "n_windows": int(n),
        "n_candidates_expected": ncand,
        "n_H_expected": nH_expected,
        "n_H_actual_unique": int(len(H_set)),
        "n_H_actual_raw": int(len(H)),
        "H_size_error": int(len(H_set) - nH_expected),
        "H_duplicate_extra": int(len(H) - len(H_set)),
        "H_recalc_match": recalc_match,
        "H_recalc_missing": missing,
        "H_recalc_extra": extra,
        "candidate_p_boundary": cand_boundary,
        "candidate_boundary_p_ties": int(np.sum(p == cand_boundary)),
        "candidate_selected_at_boundary": int(np.sum(p[cand_order] == cand_boundary)),
        "candidate_p_min": float(p[cand_order].min()),
        "candidate_p_max": float(p[cand_order].max()),
        "H_stability_boundary": stab_boundary,
        "stability_boundary_ties_in_candidates": int(np.sum(stability[cand_order] == stab_boundary)),
        "H_at_stability_boundary": int(np.sum(stability[H_set] == stab_boundary)) if len(H_set) else 0,
        "H_p_min": float(p[H_set].min()) if len(H_set) else float("nan"),
        "H_p_max": float(p[H_set].max()) if len(H_set) else float("nan"),
        "H_stability_min": float(stability[H_set].min()) if len(H_set) else float("nan"),
        "H_stability_max": float(stability[H_set].max()) if len(H_set) else float("nan"),
        "p_unique_count": int(len(np.unique(p))),
        "p_constant": bool(len(np.unique(p)) == 1),
        "p_max_tie_frac": float(p_counts.max() / n),
        "p_at_zero_frac": float(np.mean(p <= SAT_EPS)),
        "p_at_one_frac": float(np.mean(p >= 1 - SAT_EPS)),
        "stability_unique_count": int(len(np.unique(stability))),
        "stability_constant": bool(len(np.unique(stability)) == 1),
        "stability_max_tie_frac": float(st_counts.max() / n),
    }


def anchor_diagnostics(anchor, positive, yw, H_mask, G60_mask):
    n = len(yw)
    a = np.asarray(anchor, dtype=np.int64).ravel()
    q = np.asarray(positive, dtype=np.int64).ravel()
    ua, ca = np.unique(a, return_counts=True)
    uq = np.unique(q)
    n_a = len(a)
    n_q = len(q)
    inter_H_anchor = int(np.count_nonzero(H_mask[ua]))
    inter_H_pos = int(np.count_nonzero(H_mask[uq]))
    union_H_pos = len(uq) + int(H_mask.sum()) - inter_H_pos
    return {
        "anchor_draws": n_a,
        "positive_draws": n_q,
        "anchor_unique": int(len(ua)),
        "positive_unique": int(len(uq)),
        "anchor_unique_frac": safe_div(len(ua), n),
        "positive_unique_frac": safe_div(len(uq), n),
        "anchor_duplicate_frac": 1.0 - safe_div(len(ua), n_a),
        "positive_duplicate_frac": 1.0 - safe_div(len(uq), n_q),
        "anchor_anomaly_draw": float(yw[a].mean()),
        "anchor_anomaly_unique": float(yw[ua].mean()) if len(ua) else float("nan"),
        "positive_anomaly_draw": float(yw[q].mean()),
        "positive_anomaly_unique": float(yw[uq].mean()) if len(uq) else float("nan"),
        "anchor_in_H_draw_frac": float(H_mask[a].mean()),
        "anchor_in_H_unique_frac": safe_div(inter_H_anchor, len(ua)),
        "positive_in_H_draw_frac": float(H_mask[q].mean()),
        "positive_in_H_unique_frac": safe_div(inter_H_pos, len(uq)),
        "positive_H_jaccard": safe_div(inter_H_pos, union_H_pos),
        "anchor_in_G60_draw_frac": float(G60_mask[a].mean()),
        "anchor_in_G60_unique_frac": safe_div(int(np.count_nonzero(G60_mask[ua])), len(ua)),
        "positive_in_G60_draw_frac": float(G60_mask[q].mean()),
        "positive_in_G60_unique_frac": safe_div(int(np.count_nonzero(G60_mask[uq])), len(uq)),
        "non_self_draw_frac": float(np.mean(a != q)),
        "mean_abs_neighbor_gap": float(np.mean(np.abs(a - q))),
        "median_abs_neighbor_gap": float(np.median(np.abs(a - q))),
    }


def score_diagnostics(yw, f, x, frozen_threshold):
    n = len(x)
    if len(f) != n or len(yw) != n:
        raise ValueError("分数诊断长度不一致")
    diff = x - f
    normal = yw == 0
    anomaly = yw == 1
    k = max(1, int(n // 10))
    frozen_top = np.zeros(n, dtype=bool)
    frozen_top[np.argsort(-f, kind="stable")[:k]] = True
    x_top = np.zeros(n, dtype=bool)
    x_top[np.argsort(-x, kind="stable")[:k]] = True
    rx = (rankdata(x, method="average") - 0.5) / n
    rf = (rankdata(f, method="average") - 0.5) / n
    if np.std(rx) > 0 and np.std(rf) > 0:
        spearman = float(np.corrcoef(rx, rf)[0, 1])
    else:
        spearman = float("nan")
    fp_top_mask = normal & frozen_top
    if np.isfinite(frozen_threshold):
        fp_thr_mask = normal & (f > frozen_threshold)
    else:
        fp_thr_mask = np.zeros(n, dtype=bool)
    e = frozen_top & anomaly
    exit_rate = float(np.mean(~x_top[e])) if e.any() else float("nan")
    uniq = len(np.unique(x))
    std = float(np.std(x))
    return {
        "mean_score": float(x.mean()),
        "std_score": std,
        "score_shift_mean": float(diff.mean()),
        "normal_mean_score": float(x[normal].mean()) if normal.any() else float("nan"),
        "anomaly_mean_score": float(x[anomaly].mean()) if anomaly.any() else float("nan"),
        "normal_shift_mean": float(diff[normal].mean()) if normal.any() else float("nan"),
        "anomaly_shift_mean": float(diff[anomaly].mean()) if anomaly.any() else float("nan"),
        "normal_shift_median": float(np.median(diff[normal])) if normal.any() else float("nan"),
        "anomaly_shift_median": float(np.median(diff[anomaly])) if anomaly.any() else float("nan"),
        "fp_frozen_thr_count": int(fp_thr_mask.sum()),
        "fp_frozen_thr_shift_mean": float(diff[fp_thr_mask].mean()) if fp_thr_mask.any() else float("nan"),
        "fp_frozen_top10_count": int(fp_top_mask.sum()),
        "fp_frozen_top10_shift_mean": float(diff[fp_top_mask].mean()) if fp_top_mask.any() else float("nan"),
        "normal_above_frozen_top10_frac": float(np.mean(x[normal] > np.quantile(f, 0.9))) if normal.any() else float("nan"),
        "spearman_frozen": spearman,
        "rank_movement_mean_abs": float(np.mean(np.abs(rx - rf))),
        "normal_rank_mean": float(rx[normal].mean()) if normal.any() else float("nan"),
        "anomaly_rank_mean": float(rx[anomaly].mean()) if anomaly.any() else float("nan"),
        "normal_rank_shift": float((rx - rf)[normal].mean()) if normal.any() else float("nan"),
        "anomaly_rank_shift": float((rx - rf)[anomaly].mean()) if anomaly.any() else float("nan"),
        "frozen_top10_exit_rate": exit_rate,
        "at_zero_frac": float(np.mean(x <= SAT_EPS)),
        "at_one_frac": float(np.mean(x >= 1 - SAT_EPS)),
        "saturated_frac": float(np.mean((x <= SAT_EPS) | (x >= 1 - SAT_EPS))),
        "unique_count": int(uniq),
        "unique_frac": float(uniq / n),
        "constant_score": bool(std < 1e-12),
        "min_score": float(x.min()),
        "max_score": float(x.max()),
    }


def iter_raw_units(root: Path, seal: dict):
    for u in seal["units"]:
        source, target, seed = u["source"], u["target"], int(u["seed"])
        unit_dir = Path(root) / "result" / source / target / f"seed{seed}"
        scores = {}
        with np.load(unit_dir / "scores.npz", allow_pickle=False) as z:
            for raw in z.files:
                canon = canonical_raw_group(raw)
                scores[canon] = np.asarray(z[raw], dtype=float)
        idx = validate_index(unit_dir / "index.npz", u["kind"])
        yield u, scores, idx


def scope_components(scope):
    if scope in COMPOSITES:
        return dict(COMPOSITES[scope])
    return {scope: 1.0}


def scope_routes(scope):
    out = []
    for comp in scope_components(scope):
        out.extend(SCOPE_ROUTES[comp])
    return sorted(set(out))


def summarize_scopes(df, value_cols, scopes, group_col="group", group_order=None, count_cols=True):
    if group_order is None:
        group_order = sorted(df[group_col].unique())
    m = df.groupby(["source", "target", group_col], as_index=False)[list(value_cols)].mean()
    lookup = {}
    for rec in m.to_dict("records"):
        lookup[(rec[group_col], rec["source"], rec["target"])] = rec
    rows = []
    for scope in scopes:
        comps = scope_components(scope)
        expected = sum(len(SCOPE_ROUTES[c]) for c in comps)
        for g in group_order:
            out = {"scope": scope, group_col: g, "n_expected_machines": int(expected)}
            for col in value_cols:
                comp_vals, comp_ws, total_n = [], [], 0
                for comp, w in comps.items():
                    vals = []
                    for route in SCOPE_ROUTES[comp]:
                        rec = lookup.get((g, route[0], route[1]))
                        if rec is not None:
                            v = rec.get(col, np.nan)
                            if pd.notna(v):
                                vals.append(float(v))
                    total_n += len(vals)
                    if vals:
                        comp_vals.append(float(np.mean(vals)))
                        comp_ws.append(float(w))
                if comp_vals:
                    wsum = float(np.sum(comp_ws))
                    out[col] = float(np.sum(np.array(comp_vals) * np.array(comp_ws)) / wsum) if wsum else float("nan")
                else:
                    out[col] = float("nan")
                if count_cols:
                    out["n_valid_" + col] = int(total_n)
            rows.append(out)
    return pd.DataFrame(rows)


def machine_table(cells, value_cols):
    rows = []
    for (source, target, group), d in cells.groupby(["source", "target", "group"], sort=False):
        row = {
            "source": source,
            "target": target,
            "group": group,
            "n_valid_seeds": int(d["ap"].notna().sum()),
            "seeds": ";".join(str(int(s)) for s in sorted(d.loc[d["ap"].notna(), "seed"].unique())),
        }
        for col in value_cols:
            row[col] = float(d[col].mean()) if d[col].notna().any() else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def nan_label_fields(row, fields):
    for f in fields:
        row[f] = float("nan")
    return row


INDEX_LABEL_FIELDS = [
    "anomaly_purity",
    "anomaly_recall",
    "anomaly_selected",
    "total_positive_windows",
    "covered_events",
    "total_events",
    "event_coverage",
    "event_max_share",
    "event_hhi",
]
ANCHOR_LABEL_FIELDS = [
    "anchor_anomaly_draw",
    "anchor_anomaly_unique",
    "positive_anomaly_draw",
    "positive_anomaly_unique",
]
SCORE_LABEL_FIELDS = [
    "normal_mean_score",
    "anomaly_mean_score",
    "normal_shift_mean",
    "anomaly_shift_mean",
    "normal_shift_median",
    "anomaly_shift_median",
    "fp_frozen_thr_count",
    "fp_frozen_thr_shift_mean",
    "fp_frozen_top10_count",
    "fp_frozen_top10_shift_mean",
    "normal_above_frozen_top10_frac",
    "normal_rank_mean",
    "anomaly_rank_mean",
    "normal_rank_shift",
    "anomaly_rank_shift",
    "frozen_top10_exit_rate",
]


def evaluate_base(root: Path, seal: dict, label_dir: Path):
    """Load labels ONLY HERE, after seal.json has been written."""
    labels = load_all_labels(label_dir, TARGETS)
    counts_rows = []
    for target in TARGETS:
        info = labels[target]
        if info["missing"]:
            counts_rows.append(
                {
                    "target": target,
                    "missing": info["missing"],
                    "n_points": np.nan,
                    "n_windows": np.nan,
                    "point_positive": np.nan,
                    "positive_windows": np.nan,
                    "negative_windows": np.nan,
                    "n_events": np.nan,
                }
            )
        else:
            yp = info["y_point"]
            yw = info["y_window"]
            counts_rows.append(
                {
                    "target": target,
                    "missing": "",
                    "n_points": int(len(yp)),
                    "n_windows": int(len(yw)),
                    "point_positive": int(yp.sum()),
                    "positive_windows": int(yw.sum()),
                    "negative_windows": int(len(yw) - yw.sum()),
                    "n_events": int(len(info["events"])),
                }
            )
    counts = pd.DataFrame(counts_rows)
    raw_rows = []
    score_rows = []
    index_rows = []
    boundary_rows = []
    anchor_rows = []
    for u, scores, idx in iter_raw_units(root, seal):
        source, target, seed = u["source"], u["target"], int(u["seed"])
        info = labels[target]
        missing_label = bool(info["missing"])
        yw = info["y_window"]
        yp = info["y_point"]
        events = info["events"]
        n = int(len(next(iter(scores.values()))))
        if yw is not None and len(yw) != n:
            raise ValueError(f"{source}/{target}/seed{seed}: 窗口标签数 {len(yw)} != 分数长度 {n}")
        if missing_label:
            m_frozen = {"best_f1": np.nan, "macro_f1": np.nan, "ap": np.nan, "auroc": np.nan, "threshold": np.nan, "missing": "missing label"}
        else:
            m_frozen, _ = metric_row(yw, scores["Frozen"])
        frozen_thr = m_frozen["threshold"]
        yw_or_zero = yw if yw is not None else np.zeros(n, dtype=np.int64)
        f = scores["Frozen"]
        for canon in sorted(scores):
            x = scores[canon]
            if missing_label:
                m = {"best_f1": np.nan, "macro_f1": np.nan, "ap": np.nan, "auroc": np.nan, "threshold": np.nan, "missing": "missing label"}
                err = float("nan")
            else:
                m, err = metric_row(yw, x)
            method, rep = collapse_method(canon)
            raw_rows.append(
                {
                    "source": source,
                    "target": target,
                    "seed": seed,
                    "kind": u["kind"],
                    "group": canon,
                    "method": method,
                    "replicate": int(rep),
                    "best_f1": m["best_f1"],
                    "macro_f1": m["macro_f1"],
                    "ap": m["ap"],
                    "auroc": m["auroc"],
                    "threshold": m["threshold"],
                    "missing": m["missing"],
                    "metric_error": err,
                    "n_windows": n,
                    "n_positive": int(yw_or_zero.sum()) if not missing_label else np.nan,
                    "n_negative": int(n - yw_or_zero.sum()) if not missing_label else np.nan,
                }
            )
            sd = score_diagnostics(yw_or_zero, f, x, frozen_thr)
            if missing_label:
                sd = nan_label_fields(sd, SCORE_LABEL_FIELDS)
            score_rows.append(
                {
                    "source": source,
                    "target": target,
                    "seed": seed,
                    "group": canon,
                    "method": method,
                    "replicate": int(rep),
                    **sd,
                }
            )
        # Index / protection-set diagnostics
        H_mask = np.zeros(n, dtype=bool)
        H_mask[np.unique(idx["sets"]["H"])] = True
        G60_mask = np.zeros(n, dtype=bool)
        G60_mask[np.unique(idx["sets"]["G60"])] = True
        for set_name, starts in idx["sets"].items():
            diag = set_diagnostics(starts, yw_or_zero, idx["p"], idx["stability"], events or [], H_mask, G60_mask)
            if missing_label:
                diag = nan_label_fields(diag, INDEX_LABEL_FIELDS)
            index_rows.append(
                {"source": source, "target": target, "seed": seed, "set": set_name, **diag}
            )
        bd = boundary_diagnostics(idx["p"], idx["stability"], idx["sets"]["H"])
        boundary_rows.append(
            {
                "source": source,
                "target": target,
                "seed": seed,
                "kind": u["kind"],
                **bd,
            }
        )
        for v in ("U", "G", "R1", "R2", "R3"):
            if f"anchor_{v}" not in idx["anchors"]:
                continue
            ad = anchor_diagnostics(
                idx["anchors"][f"anchor_{v}"],
                idx["anchors"][f"positive_{v}"],
                yw_or_zero,
                H_mask,
                G60_mask,
            )
            if missing_label:
                ad = nan_label_fields(ad, ANCHOR_LABEL_FIELDS)
            anchor_rows.append(
                {
                    "source": source,
                    "target": target,
                    "seed": seed,
                    "variant": v,
                    "variant_group": "R" if v.startswith("R") else v,
                    "replicate": int(v[1:]) if v.startswith("R") else 1,
                    **ad,
                }
            )
    runs = pd.DataFrame(raw_rows)
    # Average matched repetitions first (match1..3 and random anchors R1..3).
    cell_rows = []
    for (source, target, seed, method), d in runs.groupby(["source", "target", "seed", "method"], sort=False):
        row = {
            "source": source,
            "target": target,
            "seed": int(seed),
            "group": method,
            "n_reps": int(len(d)),
            "n_valid_reps": int(d["ap"].notna().sum()),
        }
        for col in METRICS:
            row[col] = float(d[col].mean()) if d[col].notna().any() else float("nan")
        row["threshold_mean"] = float(d["threshold"].mean()) if d["threshold"].notna().any() else float("nan")
        cell_rows.append(row)
    cells = pd.DataFrame(cell_rows)
    score_raw = pd.DataFrame(score_rows)
    score_cells = score_raw.groupby(["source", "target", "seed", "method"], as_index=False).mean(numeric_only=True)
    score_cells = score_cells.rename(columns={"method": "group"})
    index_cells = pd.DataFrame(index_rows)
    boundary = pd.DataFrame(boundary_rows)
    anchor_cells = pd.DataFrame(anchor_rows)
    return {
        "labels": labels,
        "counts": counts,
        "runs": runs,
        "cells": cells,
        "score_cells": score_cells,
        "index_cells": index_cells,
        "boundary": boundary,
        "anchor_cells": anchor_cells,
    }


def weighted_route_mean(series: pd.Series, scope: str):
    comps = scope_components(scope)
    vals, ws = [], []
    for comp, w in comps.items():
        arr = []
        for route in SCOPE_ROUTES[comp]:
            try:
                v = series.loc[route] if route in series.index else np.nan
            except Exception:
                v = np.nan
            if pd.notna(v):
                arr.append(float(v))
        if arr:
            vals.append(float(np.mean(arr)))
            ws.append(float(w))
    if not vals:
        return float("nan")
    ws = np.array(ws)
    return float(np.sum(np.array(vals) * ws) / ws.sum())


def paired_analysis(cells: pd.DataFrame):
    full_index = pd.MultiIndex.from_tuples(
        [(s, t, int(seed)) for s, t in TASKS for seed in SEEDS],
        names=["source", "target", "seed"],
    )
    route_keys = np.array([(s, t) for s, t, _ in full_index], dtype=object)
    masks = {}
    for scope in SCOPE_ORDER:
        rs = set(scope_routes(scope))
        masks[scope] = np.array([(s, t) in rs for s, t in route_keys], dtype=bool)
    pair_rows, stats_rows, loo_rows = [], [], []
    groups_in_cells = set(cells["group"].unique())
    for metric in METRICS:
        piv = cells.pivot(index=["source", "target", "seed"], columns="group", values=metric)
        piv = piv.reindex(full_index)
        for base in ("Frozen", "M1P0T0"):
            if base not in piv.columns:
                continue
            for group in ALL_METHODS:
                if group == base or group not in groups_in_cells or group not in piv.columns:
                    continue
                delta = piv[group] - piv[base]
                for scope in SCOPE_ORDER:
                    vals = delta[masks[scope]].dropna()
                    if len(vals) == 0:
                        continue
                    routes_in_s = scope_routes(scope)
                    n_expected = len(routes_in_s) * len(SEEDS)
                    machine = vals.groupby(level=["source", "target"]).mean()
                    mean_delta = weighted_route_mean(machine, scope)
                    median_delta = float(np.median(vals.values))
                    wins = int((vals.values > TOL).sum())
                    ties = int((np.abs(vals.values) <= TOL).sum())
                    losses = int((vals.values < -TOL).sum())
                    worst = vals.idxmin()
                    seed_means, seed_ns = {}, {}
                    for seed in SEEDS:
                        try:
                            vs = vals.xs(seed, level="seed")
                        except KeyError:
                            seed_means[seed] = float("nan")
                            seed_ns[seed] = 0
                            continue
                        seed_means[seed] = weighted_route_mean(vs, scope)
                        seed_ns[seed] = int(len(vs))
                    loo_vals = []
                    for route in routes_in_s:
                        keep = ~np.array(
                            [(s, t) == route for s, t, _ in vals.index], dtype=bool
                        )
                        ex = vals[keep]
                        if len(ex):
                            exm = ex.groupby(level=["source", "target"]).mean()
                            ex_mean = weighted_route_mean(exm, scope)
                        else:
                            ex_mean = float("nan")
                        loo_vals.append(ex_mean)
                        loo_rows.append(
                            {
                                "scope": scope,
                                "reference": base,
                                "group": group,
                                "base": base,
                                "metric": metric,
                                "excluded_source": route[0],
                                "excluded_target": route[1],
                                "mean_delta": ex_mean,
                            }
                        )
                    loo_finite = [v for v in loo_vals if pd.notna(v)]
                    stats_rows.append(
                        {
                            "scope": scope,
                            "reference": base,
                            "group": group,
                            "base": base,
                            "metric": metric,
                            "n_pairs": int(len(vals)),
                            "n_expected_pairs": int(n_expected),
                            "n_missing_pairs": int(n_expected - len(vals)),
                            "mean_delta": mean_delta,
                            "median_delta": median_delta,
                            "wins": wins,
                            "ties": ties,
                            "losses": losses,
                            "worst_delta": float(vals.loc[worst]),
                            "worst_source": worst[0],
                            "worst_target": worst[1],
                            "worst_seed": int(worst[2]),
                            "seed_42_mean": seed_means[42],
                            "seed_1234_mean": seed_means[1234],
                            "seed_2026_mean": seed_means[2026],
                            "seed_42_n": seed_ns[42],
                            "seed_1234_n": seed_ns[1234],
                            "seed_2026_n": seed_ns[2026],
                            "loo_min_mean": float(np.min(loo_finite)) if loo_finite else float("nan"),
                            "loo_max_mean": float(np.max(loo_finite)) if loo_finite else float("nan"),
                            "loo_n": int(len(loo_finite)),
                        }
                    )
                    for (s, t, seed), d in vals.items():
                        pair_rows.append(
                            {
                                "scope": scope,
                                "reference": base,
                                "group": group,
                                "base": base,
                                "metric": metric,
                                "source": s,
                                "target": t,
                                "seed": int(seed),
                                "delta": float(d),
                            }
                        )
    return pd.DataFrame(pair_rows), pd.DataFrame(stats_rows), pd.DataFrame(loo_rows)


def cell_col(M, P, T):
    if M == "0" and P == "0" and T == "0":
        return "Frozen"
    return f"M{M}P{P}T{T}"


def factorial_contrast_defs():
    defs = {}
    def add(name, terms):
        d = defs.setdefault(name, {})
        for col, w in terms.items():
            d[col] = d.get(col, 0.0) + float(w)
    Ms, Ps, Ts = ("0", "1"), ("0", "S", "A"), ("0", "U", "G")
    # Main effects (average over the other two factors, equal levels).
    for pname, p in (("S", "S"), ("A", "A")):
        for M in Ms:
            for T in Ts:
                w = 1.0 / (len(Ms) * len(Ts))
                add(f"{pname}-0", {cell_col(M, p, T): w, cell_col(M, "0", T): -w})
    for M in Ms:
        for P in Ps:
            w = 1.0 / (len(Ms) * len(Ps))
            add("G-U", {cell_col(M, P, "G"): w, cell_col(M, P, "U"): -w})
            add("U-0", {cell_col(M, P, "U"): w, cell_col(M, P, "0"): -w})
            add("G-0", {cell_col(M, P, "G"): w, cell_col(M, P, "0"): -w})
            add(
                "T_on-0",
                {
                    cell_col(M, P, "U"): 0.5 * w,
                    cell_col(M, P, "G"): 0.5 * w,
                    cell_col(M, P, "0"): -w,
                },
            )
    for P in Ps:
        for T in Ts:
            w = 1.0 / (len(Ps) * len(Ts))
            add("M_on-off", {cell_col("1", P, T): w, cell_col("0", P, T): -w})
    # Simple effects within each M.
    for M in Ms:
        for pname, p in (("S", "S"), ("A", "A")):
            for T in Ts:
                w = 1.0 / len(Ts)
                add(f"{pname}-0@M{M}", {cell_col(M, p, T): w, cell_col(M, "0", T): -w})
        for P in Ps:
            w = 1.0 / len(Ps)
            add(f"G-U@M{M}", {cell_col(M, P, "G"): w, cell_col(M, P, "U"): -w})
            add(f"U-0@M{M}", {cell_col(M, P, "U"): w, cell_col(M, P, "0"): -w})
            add(f"G-0@M{M}", {cell_col(M, P, "G"): w, cell_col(M, P, "0"): -w})
            add(
                f"T_on-0@M{M}",
                {
                    cell_col(M, P, "U"): 0.25,
                    cell_col(M, P, "G"): 0.25,
                    cell_col(M, P, "0"): -0.5,
                },
            )
    # Two-way interaction P x T within each M; 3-way interaction across M.
    for M in Ms:
        for pname, p in (("S", "S"), ("A", "A")):
            for tname in ("U", "G"):
                add(
                    f"{pname}x{tname}@M{M}",
                    {
                        cell_col(M, p, tname): 1.0,
                        cell_col(M, "0", tname): -1.0,
                        cell_col(M, p, "0"): -1.0,
                        cell_col(M, "0", "0"): 1.0,
                    },
                )
    # M x P and M x T interactions averaged over remaining factor.
    for pname, p in (("S", "S"), ("A", "A")):
        for T in Ts:
            w = 1.0 / len(Ts)
            add(
                f"Mx{pname}",
                {
                    cell_col("1", p, T): w,
                    cell_col("1", "0", T): -w,
                    cell_col("0", p, T): -w,
                    cell_col("0", "0", T): w,
                },
            )
    for tname in ("U", "G"):
        for P in Ps:
            w = 1.0 / len(Ps)
            add(
                f"Mx{tname}",
                {
                    cell_col("1", P, tname): w,
                    cell_col("1", P, "0"): -w,
                    cell_col("0", P, tname): -w,
                    cell_col("0", P, "0"): w,
                },
            )
    for pname, p in (("S", "S"), ("A", "A")):
        for tname in ("U", "G"):
            for M, sign in (("1", 1.0), ("0", -1.0)):
                add(
                    f"Mx{pname}x{tname}",
                    {
                        cell_col(M, p, tname): sign,
                        cell_col(M, "0", tname): -sign,
                        cell_col(M, p, "0"): -sign,
                        cell_col(M, "0", "0"): sign,
                    },
                )
    return {k: {c: w for c, w in v.items() if abs(w) > 1e-15} for k, v in defs.items()}


def control_contrast_defs():
    defs = {}
    for base in CONTROL_BASES:
        for ctrl in ("top", "stable", "match"):
            defs[f"{base}_{ctrl} - H"] = {f"{base}_{ctrl}": 1.0, base: -1.0}
        defs[f"{base}_top - {base}_match"] = {f"{base}_top": 1.0, f"{base}_match": -1.0}
        defs[f"{base}_stable - {base}_match"] = {f"{base}_stable": 1.0, f"{base}_match": -1.0}
    defs["M1P0TR - M1P0TG"] = {"M1P0TR": 1.0, "M1P0TG": -1.0}
    defs["M1P0TR - M1P0TU"] = {"M1P0TR": 1.0, "M1P0TU": -1.0}
    defs["M1P0TR - M1P0T0"] = {"M1P0TR": 1.0, "M1P0T0": -1.0}
    defs["M1P0TG - M1P0TU"] = {"M1P0TG": 1.0, "M1P0TU": -1.0}
    defs["M1P0TG - M1P0T0"] = {"M1P0TG": 1.0, "M1P0T0": -1.0}
    defs["M1P0TU - M1P0T0"] = {"M1P0TU": 1.0, "M1P0T0": -1.0}
    return defs


def contrast_units(cells: pd.DataFrame, defs: dict):
    full_index = pd.MultiIndex.from_tuples(
        [(s, t, int(seed)) for s, t in CORE_TASKS for seed in SEEDS],
        names=["source", "target", "seed"],
    )
    full_all = pd.MultiIndex.from_tuples(
        [(s, t, int(seed)) for s, t in TASKS for seed in SEEDS],
        names=["source", "target", "seed"],
    )
    rows = []
    for metric in METRICS:
        piv = cells.pivot(index=["source", "target", "seed"], columns="group", values=metric)
        piv = piv.reindex(full_all).loc[full_index]
        for idx in full_index:
            row = piv.loc[idx]
            for name, coeffs in defs.items():
                ok = True
                val = 0.0
                for col, w in coeffs.items():
                    if col not in piv.columns or pd.isna(row.get(col, np.nan)):
                        ok = False
                        break
                    val += w * float(row[col])
                rows.append(
                    {
                        "source": idx[0],
                        "target": idx[1],
                        "seed": int(idx[2]),
                        "contrast": name,
                        "metric": metric,
                        "value": val if ok else float("nan"),
                    }
                )
    return pd.DataFrame(rows)


def summarize_contrast_units(units: pd.DataFrame, contrast_order, scope="core_six"):
    stats, loo_rows = [], []
    routes = scope_routes(scope)
    for (contrast, metric), d in units.groupby(["contrast", "metric"], sort=False):
        vals = d.dropna(subset=["value"])
        if len(vals) == 0:
            continue
        series = vals.set_index(["source", "target", "seed"])["value"]
        machine = series.groupby(level=["source", "target"]).mean()
        mean_v = weighted_route_mean(machine, scope)
        vals_arr = series.values
        worst = series.idxmin()
        seed_means = {}
        for seed in SEEDS:
            try:
                vs = series.xs(seed, level="seed")
                seed_means[seed] = weighted_route_mean(vs, scope)
            except KeyError:
                seed_means[seed] = float("nan")
        loo = []
        for route in routes:
            keep = ~np.array([(s, t) == route for s, t, _ in series.index], dtype=bool)
            ex = series[keep]
            if len(ex):
                exm = ex.groupby(level=["source", "target"]).mean()
                em = weighted_route_mean(exm, scope)
            else:
                em = float("nan")
            loo.append(em)
            loo_rows.append(
                {
                    "scope": scope,
                    "contrast": contrast,
                    "metric": metric,
                    "excluded_source": route[0],
                    "excluded_target": route[1],
                    "mean": em,
                }
            )
        loo_finite = [v for v in loo if pd.notna(v)]
        stats.append(
            {
                "scope": scope,
                "contrast": contrast,
                "metric": metric,
                "n_units": int(len(series)),
                "n_expected_units": int(len(routes) * len(SEEDS)),
                "mean": mean_v,
                "median": float(np.median(vals_arr)),
                "wins": int((vals_arr > TOL).sum()),
                "ties": int((np.abs(vals_arr) <= TOL).sum()),
                "losses": int((vals_arr < -TOL).sum()),
                "worst": float(series.loc[worst]),
                "worst_source": worst[0],
                "worst_target": worst[1],
                "worst_seed": int(worst[2]),
                "seed_42_mean": seed_means[42],
                "seed_1234_mean": seed_means[1234],
                "seed_2026_mean": seed_means[2026],
                "loo_min_mean": float(np.min(loo_finite)) if loo_finite else float("nan"),
                "loo_max_mean": float(np.max(loo_finite)) if loo_finite else float("nan"),
            }
        )
    cols = ["scope", "contrast", "metric", "n_units", "n_expected_units", "mean", "median", "wins", "ties", "losses", "worst", "worst_source", "worst_target", "worst_seed", "seed_42_mean", "seed_1234_mean", "seed_2026_mean", "loo_min_mean", "loo_max_mean"]
    return pd.DataFrame(stats, columns=cols), pd.DataFrame(loo_rows)


def dual_source_analysis(cells: pd.DataFrame):
    a_src, b_src = "machine-1-1", "machine-2-1"
    targets = ["machine-2-2", "machine-2-5", "machine-2-8"]
    pair_rows, stats, loo_rows = [], [], []
    for metric in METRICS:
        piv = cells.pivot(index=["source", "target", "seed"], columns="group", values=metric)
        for group in ALL_METHODS:
            if group not in piv.columns:
                continue
            deltas = []
            for target in targets:
                for seed in SEEDS:
                    ka = (a_src, target, seed)
                    kb = (b_src, target, seed)
                    if ka not in piv.index or kb not in piv.index:
                        continue
                    va = piv.loc[ka, group]
                    vb = piv.loc[kb, group]
                    if pd.isna(va) or pd.isna(vb):
                        continue
                    delta = float(va) - float(vb)
                    deltas.append((target, seed, delta))
                    pair_rows.append(
                        {
                            "source_a": a_src,
                            "source_b": b_src,
                            "target": target,
                            "seed": int(seed),
                            "group": group,
                            "metric": metric,
                            "value_a": float(va),
                            "value_b": float(vb),
                            "delta": delta,
                        }
                    )
            if not deltas:
                continue
            d = pd.Series({(t, s): v for t, s, v in deltas})
            vals = d.values.astype(float)
            worst_idx = d.idxmin()
            seed_means = {}
            for seed in SEEDS:
                sv = [v for t, s, v in deltas if s == seed]
                seed_means[seed] = float(np.mean(sv)) if sv else float("nan")
            loo_machine = {}
            for t in targets:
                sv = [v for tt, s, v in deltas if tt != t]
                loo_machine[t] = float(np.mean(sv)) if sv else float("nan")
                loo_rows.append(
                    {
                        "group": group,
                        "metric": metric,
                        "exclude_type": "target",
                        "exclude": t,
                        "mean_delta": loo_machine[t],
                    }
                )
            loo_seed = {}
            for seed in SEEDS:
                sv = [v for t, s, v in deltas if s != seed]
                loo_seed[seed] = float(np.mean(sv)) if sv else float("nan")
                loo_rows.append(
                    {
                        "group": group,
                        "metric": metric,
                        "exclude_type": "seed",
                        "exclude": str(seed),
                        "mean_delta": loo_seed[seed],
                    }
                )
            lm = [v for v in loo_machine.values() if pd.notna(v)]
            ls = [v for v in loo_seed.values() if pd.notna(v)]
            stats.append(
                {
                    "group": group,
                    "metric": metric,
                    "n_pairs": int(len(vals)),
                    "mean_delta": float(np.mean(vals)),
                    "median_delta": float(np.median(vals)),
                    "wins": int((vals > TOL).sum()),
                    "ties": int((np.abs(vals) <= TOL).sum()),
                    "losses": int((vals < -TOL).sum()),
                    "worst_delta": float(vals.min()),
                    "worst_target": worst_idx[0],
                    "worst_seed": int(worst_idx[1]),
                    "seed_42_mean": seed_means[42],
                    "seed_1234_mean": seed_means[1234],
                    "seed_2026_mean": seed_means[2026],
                    "loo_target_min": float(np.min(lm)) if lm else float("nan"),
                    "loo_target_max": float(np.max(lm)) if lm else float("nan"),
                    "loo_seed_min": float(np.min(ls)) if ls else float("nan"),
                    "loo_seed_max": float(np.max(ls)) if ls else float("nan"),
                }
            )
    return pd.DataFrame(pair_rows), pd.DataFrame(stats), pd.DataFrame(loo_rows)


def build_dacadr(dacadr_path: Path):
    src = {}
    if dacadr_path and Path(dacadr_path).is_file():
        df = pd.read_csv(dacadr_path)
        for rec in df.to_dict("records"):
            if "source" in rec and "target" in rec:
                key = (str(rec["source"]), str(rec["target"]))
            elif "target" in rec:
                t = str(rec["target"])
                key = ("machine-1-1", t if t.startswith("machine-") else "machine-" + t)
            else:
                continue
            avail = rec.get("available", np.nan)
            if isinstance(avail, str):
                avail = avail.strip().lower() in ("true", "1", "yes")
            vals = [rec.get(m, np.nan) for m in METRICS]
            ok = bool(avail) if pd.notna(avail) else all(pd.notna(v) for v in vals)
            src[key] = (ok, vals, rec.get("protocol", "code-margin2 Best"))
    rows = []
    for source, target in TASKS:
        ok, vals, protocol = src.get((source, target), (False, [np.nan] * 4, "code-margin2 Best"))
        row = {
            "source": source,
            "target": target,
            "protocol": protocol,
            "available": bool(ok),
            "best_f1": float(vals[0]) if ok else np.nan,
            "macro_f1": float(vals[1]) if ok else np.nan,
            "ap": float(vals[2]) if ok else np.nan,
            "auroc": float(vals[3]) if ok else np.nan,
            "note": "联合训练、使用目标真值选轮且有截尾；与 TS19 冻结源适配协议不同，仅作参照。" if ok else "同任务官方选轮结果缺失，按协议记 NA。",
        }
        rows.append(row)
    return pd.DataFrame(rows)


def scopes_table():
    rows = []
    for scope in SCOPE_ORDER + ["all_machines"]:
        routes = scope_routes(scope)
        rows.append(
            {
                "scope": scope,
                "description": SCOPE_DESCRIPTIONS.get(scope, scope),
                "n_machines": len(routes),
                "n_seeds": len(SEEDS),
                "n_expected_units_per_available_group": len(routes) * len(SEEDS),
                "components": ";".join(f"{k}={v:.6f}" for k, v in scope_components(scope).items()),
                "routes": ";".join(f"{s}->{t}" for s, t in routes),
            }
        )
    return pd.DataFrame(rows)


def boundary_summary(boundary: pd.DataFrame):
    rows = []
    numeric_cols = [c for c in boundary.columns if c not in ("source", "target", "seed", "kind") and boundary[c].dtype.kind in "biuf"]
    for scope in ("core_six", "all_machines"):
        rs = set(scope_routes(scope))
        sub = boundary[[(s, t) in rs for s, t in zip(boundary["source"], boundary["target"])]]
        row = {"scope": scope, "n_units": int(len(sub))}
        for col in numeric_cols:
            vals = pd.to_numeric(sub[col], errors="coerce")
            row[col + "_mean"] = float(vals.mean()) if vals.notna().any() else float("nan")
            row[col + "_min"] = float(vals.min()) if vals.notna().any() else float("nan")
            row[col + "_max"] = float(vals.max()) if vals.notna().any() else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_and_write(root: Path, out: Path, label_dir: Path, dacadr_path: Path, seal: dict):
    out.mkdir(parents=True, exist_ok=True)
    # This call is the first place target labels are opened.
    base = evaluate_base(root, seal, label_dir)
    counts = base["counts"]
    runs = base["runs"]
    cells = base["cells"]
    score_cells = base["score_cells"]
    index_cells = base["index_cells"]
    boundary = base["boundary"]
    anchor_cells = base["anchor_cells"]

    machines = machine_table(cells, list(METRICS))
    summary = summarize_scopes(cells, list(METRICS), SCOPE_ORDER, group_col="group", group_order=ALL_METHODS)
    summary["n_valid_machines"] = summary["n_valid_ap"].astype(int)
    main_cols = [
        "scope",
        "group",
        "n_expected_machines",
        "n_valid_machines",
        "best_f1",
        "macro_f1",
        "ap",
        "auroc",
        "n_valid_best_f1",
        "n_valid_macro_f1",
        "n_valid_ap",
        "n_valid_auroc",
    ]
    main_table = summary[summary["group"].isin(PRIMARY)][main_cols].reset_index(drop=True)

    paired_pairs, paired_stats, paired_loo = paired_analysis(cells)
    fdefs = factorial_contrast_defs()
    funits = contrast_units(cells, fdefs)
    fstats, floo = summarize_contrast_units(funits, list(fdefs), "core_six")
    cdefs = control_contrast_defs()
    cunits = contrast_units(cells, cdefs)
    cstats, cloo = summarize_contrast_units(cunits, list(cdefs), "core_six")
    dual_pairs, dual_stats, dual_loo = dual_source_analysis(cells)
    dacadr = build_dacadr(dacadr_path)

    score_cols = [c for c in score_cells.columns if c not in ("source", "target", "seed", "group", "replicate")]
    score_summary = summarize_scopes(
        score_cells, score_cols, DIAG_SCOPES, group_col="group", group_order=ALL_METHODS
    )

    index_cells = index_cells.copy()
    index_cells["set_group"] = index_cells["set"].map(lambda s: "match" if s.startswith("match") else s)
    index_cells["replicate"] = index_cells["set"].map(lambda s: int(s[-1]) if s.startswith("match") else 1)
    index_value_cols = [
        c
        for c in index_cells.columns
        if c not in ("source", "target", "seed", "set", "set_group", "replicate")
        and index_cells[c].dtype.kind in "biuf"
    ]
    index_units = index_cells.groupby(["source", "target", "seed", "set_group"], as_index=False)[index_value_cols].mean()
    index_summary = summarize_scopes(
        index_units,
        index_value_cols,
        DIAG_SCOPES,
        group_col="set_group",
        group_order=["H", "top", "stable", "match", "G60"],
    )

    anchor_value_cols = [
        c
        for c in anchor_cells.columns
        if c not in ("source", "target", "seed", "variant", "variant_group", "replicate")
        and anchor_cells[c].dtype.kind in "biuf"
    ]
    anchor_units = anchor_cells.groupby(["source", "target", "seed", "variant_group"], as_index=False)[anchor_value_cols].mean()
    anchor_summary = summarize_scopes(
        anchor_units,
        anchor_value_cols,
        DIAG_SCOPES,
        group_col="variant_group",
        group_order=["U", "G", "R"],
    )
    bsum = boundary_summary(boundary)

    # Write every deliverable CSV.
    counts.to_csv(out / "counts.csv", index=False)
    runs.to_csv(out / "runs.csv", index=False)
    cells.to_csv(out / "cells.csv", index=False)
    machines.to_csv(out / "machines.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    main_table.to_csv(out / "main_table.csv", index=False)
    scopes_table().to_csv(out / "scopes.csv", index=False)
    paired_pairs.to_csv(out / "paired_pairs.csv", index=False)
    paired_stats.to_csv(out / "paired_stats.csv", index=False)
    paired_loo.to_csv(out / "paired_leaveout.csv", index=False)
    funits.to_csv(out / "factorial_units.csv", index=False)
    fstats.to_csv(out / "factorial_contrasts.csv", index=False)
    floo.to_csv(out / "factorial_leaveout.csv", index=False)
    cunits.to_csv(out / "control_units.csv", index=False)
    cstats.to_csv(out / "control_contrasts.csv", index=False)
    cloo.to_csv(out / "control_leaveout.csv", index=False)
    dual_pairs.to_csv(out / "dual_source_pairs.csv", index=False)
    dual_stats.to_csv(out / "dual_source_stats.csv", index=False)
    dual_loo.to_csv(out / "dual_source_leaveout.csv", index=False)
    dacadr.to_csv(out / "dacadr.csv", index=False)
    score_cells.to_csv(out / "score_cells.csv", index=False)
    score_summary.to_csv(out / "score_summary.csv", index=False)
    index_cells.to_csv(out / "index_cells.csv", index=False)
    index_summary.to_csv(out / "index_summary.csv", index=False)
    boundary.to_csv(out / "boundary.csv", index=False)
    bsum.to_csv(out / "boundary_summary.csv", index=False)
    anchor_cells.to_csv(out / "anchor_cells.csv", index=False)
    anchor_summary.to_csv(out / "anchor_summary.csv", index=False)

    valid_metric_rows = int(runs["ap"].notna().sum())
    missing_rows = int(runs["ap"].isna().sum())
    errs = runs["metric_error"].dropna()
    validation = {
        "schema": "ts19-validation-v1",
        "seal_schema": seal.get("schema"),
        "seal_units_digest": seal.get("units_digest"),
        "seal_counts": seal.get("counts"),
        "labels_loaded_after_seal": True,
        "label_dir": str(label_dir),
        "metric_audit": {
            "n_runs": int(len(runs)),
            "n_valid_metric_rows": valid_metric_rows,
            "n_missing_metric_rows": missing_rows,
            "max_abs_error_vs_independent": float(errs.max()) if len(errs) else None,
            "all_finite_error_max_lt_1e-9": bool((errs <= 1e-9).all()) if len(errs) else True,
        },
        "counts": {
            "tasks": len(TASKS),
            "targets": len(TARGETS),
            "seeds": list(SEEDS),
            "units": len(EXPECTED_UNITS),
            "score_group_rows": int(len(runs)),
            "method_cells": int(len(cells)),
            "paired_stat_rows": int(len(paired_stats)),
            "factorial_rows": int(len(fstats)),
            "control_rows": int(len(cstats)),
            "dual_source_rows": int(len(dual_stats)),
        },
        "outputs": [
            "seal.json",
            "validation.json",
            "counts.csv",
            "runs.csv",
            "cells.csv",
            "machines.csv",
            "summary.csv",
            "main_table.csv",
            "scopes.csv",
            "paired_pairs.csv",
            "paired_stats.csv",
            "paired_leaveout.csv",
            "factorial_units.csv",
            "factorial_contrasts.csv",
            "factorial_leaveout.csv",
            "control_units.csv",
            "control_contrasts.csv",
            "control_leaveout.csv",
            "dual_source_pairs.csv",
            "dual_source_stats.csv",
            "dual_source_leaveout.csv",
            "dacadr.csv",
            "score_cells.csv",
            "score_summary.csv",
            "index_cells.csv",
            "index_summary.csv",
            "boundary.csv",
            "boundary_summary.csv",
            "anchor_cells.csv",
            "anchor_summary.csv",
        ],
    }
    (out / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    context = {
        "seal": seal,
        "counts": counts,
        "runs": runs,
        "cells": cells,
        "machines": machines,
        "summary": summary,
        "main_table": main_table,
        "scopes": scopes_table(),
        "paired_pairs": paired_pairs,
        "paired_stats": paired_stats,
        "paired_leaveout": paired_loo,
        "factorial_units": funits,
        "factorial_contrasts": fstats,
        "factorial_leaveout": floo,
        "control_units": cunits,
        "control_contrasts": cstats,
        "control_leaveout": cloo,
        "dual_source_pairs": dual_pairs,
        "dual_source_stats": dual_stats,
        "dual_source_leaveout": dual_loo,
        "dacadr": dacadr,
        "score_cells": score_cells,
        "score_summary": score_summary,
        "index_cells": index_cells,
        "index_summary": index_summary,
        "boundary": boundary,
        "boundary_summary": bsum,
        "anchor_cells": anchor_cells,
        "anchor_summary": anchor_summary,
        "validation": validation,
    }
    return context


def f5(v, digits=5):
    if v is None:
        return "NA"
    try:
        if pd.isna(v):
            return "NA"
    except Exception:
        pass
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return str(v)


def fs(v, digits=5):
    try:
        if v is None or pd.isna(v):
            return "NA"
    except Exception:
        return "NA"
    try:
        return f"{float(v):+.{digits}f}"
    except Exception:
        return str(v)


def md_table(headers, rows):
    def clean(x):
        return str(x).replace("|", "/").replace("\n", " ")
    out = ["|" + "|".join(clean(h) for h in headers) + "|", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("|" + "|".join(clean(x) for x in r) + "|")
    return "\n".join(out)


def find_row(df, **conds):
    if df is None or len(df) == 0:
        return None
    mask = pd.Series(True, index=df.index)
    for k, v in conds.items():
        if k not in df.columns:
            return None
        mask &= df[k] == v
    sub = df[mask]
    return sub.iloc[0] if len(sub) else None


def row_val(row, key, default=float("nan")):
    if row is None:
        return default
    return row.get(key, default)


def build_report(ctx: dict):
    seal = ctx["seal"]
    summary = ctx["summary"]
    main_table = ctx["main_table"]
    paired_stats = ctx["paired_stats"]
    paired_pairs = ctx["paired_pairs"]
    fstats = ctx["factorial_contrasts"]
    cstats = ctx["control_contrasts"]
    index_summary = ctx["index_summary"]
    boundary = ctx["boundary"]
    anchor_summary = ctx["anchor_summary"]
    score_summary = ctx["score_summary"]
    dual_stats = ctx["dual_source_stats"]
    dacadr = ctx["dacadr"]
    counts = ctx["counts"]
    validation = ctx["validation"]
    lines = []
    lines.append("# TS19｜稳定异常保护 × 注入三元组 × 对齐消融") 
    lines.append("")
    lines.append("## 结论与均值")
    lines.append("")
    lines.append(
        f"**封存与均值口径：** 已验证全部 {seal['counts']['units']} 个单元、{seal['counts']['tasks']} 条源→目标路线、{seal['counts']['score_group_rows']} 条组记录（核心单元每组 42 个 score 键，扩域每组 11 个）后才解锁标签并写出 seal.json。全表先平均匹配重复（match1..3、随机锚 R1..R3），再平均 42/1234/2026，最后机器等权；阈值按 PR 阈值升序首个最大异常 F1，Macro-F1 按严格大于该阈值计算。以下均值均为 AUPR（average_precision_score），括号内为相对同源 Frozen 的配对均值差；无有效项显示 NA。"
    )
    lines.append("")
    fr = find_row(summary, scope="within_all_machines", group="Frozen")
    g0 = find_row(summary, scope="within_all_machines", group="M1P0T0")
    nu = find_row(summary, scope="within_all_machines", group="NH_UU")
    lines.append(
        f"**组内 25 机主均值：** Frozen Best F1 {f5(row_val(fr, 'best_f1'))}、Macro-F1 {f5(row_val(fr, 'macro_f1'))}、AUPR {f5(row_val(fr, 'ap'))}、AUROC {f5(row_val(fr, 'auroc'))}；M1P0T0（NH_G60）分别为 {f5(row_val(g0, 'best_f1'))}、{f5(row_val(g0, 'macro_f1'))}、{f5(row_val(g0, 'ap'))}、{f5(row_val(g0, 'auroc'))}；NH_UU 为 {f5(row_val(nu, 'best_f1'))}、{f5(row_val(nu, 'macro_f1'))}、{f5(row_val(nu, 'ap'))}、{f5(row_val(nu, 'auroc'))}。有效机数分别为 {f5(row_val(fr, 'n_valid_machines'))}/{f5(row_val(fr, 'n_expected_machines'))}、{f5(row_val(g0, 'n_valid_machines'))}/{f5(row_val(g0, 'n_expected_machines'))}、{f5(row_val(nu, 'n_valid_machines'))}/{f5(row_val(nu, 'n_expected_machines'))}。"
    )
    lines.append("")
    grid_ap = []
    for g in M1_GRID:
        r = find_row(summary, scope="within_all_machines", group=g)
        if r is not None and pd.notna(r.get("ap")):
            grid_ap.append((g, float(r["ap"]), float(r["ap"]) - float(row_val(fr, "ap")) if pd.notna(row_val(fr, "ap")) else float("nan")))
    if grid_ap:
        best_g = max(grid_ap, key=lambda z: z[1])
        worst_g = min(grid_ap, key=lambda z: z[1])
        key_txt = []
        for g in ("M1PSTU", "M1PATU", "M1PSTG", "M1PATG"):
            rk = find_row(summary, scope="within_all_machines", group=g)
            if rk is not None:
                apk = row_val(rk, "ap")
                dk = float(apk) - float(row_val(fr, "ap")) if pd.notna(apk) and pd.notna(row_val(fr, "ap")) else float("nan")
                key_txt.append(f"{g} {f5(apk)}（相对 Frozen {fs(dk)}）")
        lines.append(
            f"**M1 开 3×3 网格：** 组内 25 机 AUPR 最高为 {best_g[0]}（{f5(best_g[1])}，相对 Frozen {fs(best_g[2])}），最低为 {worst_g[0]}（{f5(worst_g[1])}，相对 Frozen {fs(worst_g[2])}）。重点组："
            + "；".join(key_txt)
            + "。"
        )
        lines.append("")
    lines.append(
        f"**核心六机与跨组：** 核心六机 Frozen AUPR {f5(row_val(find_row(summary, scope='core_six', group='Frozen'), 'ap'))}、M1P0T0 {f5(row_val(find_row(summary, scope='core_six', group='M1P0T0'), 'ap'))}；跨组六机 Frozen {f5(row_val(find_row(summary, scope='cross_all', group='Frozen'), 'ap'))}、M1P0T0 {f5(row_val(find_row(summary, scope='cross_all', group='M1P0T0'), 'ap'))}。M0 关、P 对照与随机锚只在核心六机运行，扩域仅固定 M1 开的 3×3 网格及 Frozen/NH_UU。"
    )
    lines.append("")
    main_names = ["S-0", "A-0", "G-U", "U-0", "G-0", "T_on-0", "M_on-off"]
    eff_txt = []
    for name in main_names:
        r = find_row(fstats, contrast=name, metric="ap")
        if r is not None:
            eff_txt.append(f"{name} {fs(r.get('mean'))}（W/T/L {int(r.get('wins'))}/{int(r.get('ties'))}/{int(r.get('losses'))}）")
    if eff_txt:
        lines.append("**因子主效应（核心六机 AUPR 均值差）：** " + "；".join(eff_txt) + "。")
        lines.append("")
    inter_names = ["SxU@M0", "SxG@M0", "AxU@M0", "AxG@M0", "SxU@M1", "SxG@M1", "AxU@M1", "AxG@M1"]
    inter_txt = []
    for name in inter_names:
        r = find_row(fstats, contrast=name, metric="ap")
        if r is not None:
            inter_txt.append(f"{name} {fs(r.get('mean'))}")
    if inter_txt:
        lines.append("**同 M 下 P×T 交互（AUPR）：** " + "；".join(inter_txt) + "。完整主效应、三阶交互及逐机剔除见 CSV。")
        lines.append("")
    idx_txt = []
    for sname in ("H", "top", "stable", "match", "G60"):
        r = find_row(index_summary, scope="core_six", set_group=sname)
        if r is not None:
            idx_txt.append(
                f"{sname} 纯度 {f5(r.get('anomaly_purity'))}、召回 {f5(r.get('anomaly_recall'))}、事件覆盖 {f5(r.get('event_coverage'))}、平均 p {f5(r.get('p_mean'))}"
            )
    if idx_txt:
        lines.append("**保护集/对照集（核心六机，按机器等权平均）：** " + "；".join(idx_txt) + "。")
        lines.append("")
    recalc = int(boundary.get("H_recalc_match", pd.Series(dtype=bool)).astype(bool).sum()) if len(boundary) else 0
    n_unit = int(len(boundary))
    if n_unit:
        lines.append(
            f"**边界与饱和审计：** 93 单元脚本按冻结概率前 40% 取候选、候选内按稳定性前 10%（向下取整至少 1、平分按索引）重算 H，与 index.npz 的 H 完全一致 {recalc}/{n_unit}；H 数量误差最大值 {int(boundary['H_size_error'].abs().max())}；候选概率边界平均并列数 {f5(boundary['candidate_boundary_p_ties'].mean())}，稳定性边界候选内平均并列数 {f5(boundary['stability_boundary_ties_in_candidates'].mean())}；p 为常数的单元 {int(boundary['p_constant'].sum())}/{n_unit}，稳定性为常数的单元 {int(boundary['stability_constant'].sum())}/{n_unit}。"
        )
        lines.append("")
    anchor_txt = []
    for v in ("U", "G", "R"):
        r = find_row(anchor_summary, scope="core_six", variant_group=v)
        if r is not None:
            anchor_txt.append(
                f"{v} 锚点异常率 {f5(r.get('anchor_anomaly_unique'))}、正例异常率 {f5(r.get('positive_anomaly_unique'))}、正例与 H 重合 {f5(r.get('positive_in_H_unique_frac'))}、正例在 G60 内 {f5(r.get('positive_in_G60_unique_frac'))}"
            )
    if anchor_txt:
        lines.append("**注入锚点与邻窗污染（核心六机，唯一窗口口径）：** " + "；".join(anchor_txt) + "。")
        lines.append("")
    sat_rows = score_summary[(score_summary["scope"] == "core_six") & score_summary["group"].isin(ALL_METHODS)]
    if len(sat_rows) and "saturated_frac" in sat_rows.columns:
        sat_rows = sat_rows[pd.notna(sat_rows["saturated_frac"])]
    if len(sat_rows):
        smax = sat_rows.loc[sat_rows["saturated_frac"].idxmax()]
        lines.append(
            f"**分数饱和与排序负迁移：** 核心六机中平均饱和比例（<=1e-6 或 >=1-1e-6）最高的组为 {smax['group']}（{f5(smax['saturated_frac'])}），常数分数标记组数 {int((sat_rows['constant_score'] > 0.5).sum()) if 'constant_score' in sat_rows.columns else 0}。组内 25 机中各主组 AUPR/AUROC 相对 Frozen 的均值与逐机逐种子负向差见下文配对表；不能仅凭单项均值判断稳定性有贡献。"
        )
        lines.append("")
    ds_txt = []
    for g in ("Frozen", "NH_UU", "M1P0T0"):
        r = find_row(dual_stats, group=g, metric="ap")
        if r is not None:
            ds_txt.append(
                f"{g} AUPR 源差 {fs(r.get('mean_delta'))}（中位数 {fs(r.get('median_delta'))}，W/T/L {int(r.get('wins'))}/{int(r.get('ties'))}/{int(r.get('losses'))}，逐目标剔除范围 {fs(r.get('loo_target_min'))} 至 {fs(r.get('loo_target_max'))}，逐种子剔除范围 {fs(r.get('loo_seed_min'))} 至 {fs(r.get('loo_seed_max'))}）"
            )
    if ds_txt:
        lines.append("**双源对比（共同目标 2-2/2-5/2-8，1-1 减 2-1，AUPR）：** " + "；".join(ds_txt) + "。三种子与逐机/逐种子剔除均单列，不能拼最优或称为独立确认。")
        lines.append("")
    lines.append("## 主表")
    lines.append("")
    lines.append("主表列定义：Best F1 为升序 PR 阈值中首个最大异常 F1 并记录该阈值；Macro-F1 为在该阈值上严格大于的宏平均 F1；AUPR 为 average_precision_score（异常为正类）；AUROC；NA 为单类/缺项，有效机数逐指标列在 CSV。")
    lines.append("")
    def summary_table(scope, groups):
        rows = []
        for g in groups:
            r = find_row(summary, scope=scope, group=g)
            if r is None:
                rows.append([g, "0/NA", "NA", "NA", "NA", "NA"])
            else:
                rows.append(
                    [
                        g,
                        f"{int(r.get('n_valid_machines'))}/{int(r.get('n_expected_machines'))}",
                        f5(r.get("best_f1")),
                        f5(r.get("macro_f1")),
                        f5(r.get("ap")),
                        f5(r.get("auroc")),
                    ]
                )
        return md_table(["方法", "有效机/期望机", "Best F1", "Macro-F1", "AUPR", "AUROC"], rows)
    lines.append("### 组内 25 机（M1 开 3×3 + Frozen/NH_UU）")
    lines.append("")
    lines.append(summary_table("within_all_machines", ["Frozen", "NH_UU"] + M1_GRID))
    lines.append("")
    lines.append("### 跨组六机（M1 开 3×3 + Frozen/NH_UU）")
    lines.append("")
    lines.append(summary_table("cross_all", ["Frozen", "NH_UU"] + M1_GRID))
    lines.append("")
    lines.append("### 核心六机全因子主表（M0/M1 网格 + Frozen/NH_UU，全部 19 个主组）")
    lines.append("")
    lines.append(summary_table("core_six", PRIMARY))
    lines.append("")
    lines.append("### 按范围拆开看（AUPR；NA 表示该范围未运行该组；Frozen/NH_UU 与 M1 网格均覆盖 31 条路线）")
    lines.append("")
    range_scopes = [s for s in SCOPE_ORDER]
    def range_aupr(groups):
        rows = []
        for scope in range_scopes:
            r0 = find_row(summary, scope=scope, group="Frozen")
            n_valid = int(row_val(r0, "n_valid_machines", 0)) if r0 is not None else 0
            row = [scope, str(n_valid)]
            for g in groups:
                r = find_row(summary, scope=scope, group=g)
                row.append(f5(row_val(r, "ap")))
            rows.append(row)
        return md_table(["范围", "有效机"] + groups, rows)
    lines.append(range_aupr(["Frozen", "NH_UU", "M1P0T0", "M1P0TU", "M1P0TG"]))
    lines.append("")
    lines.append(range_aupr(["M1PST0", "M1PSTU", "M1PSTG", "M1PAT0", "M1PATU", "M1PATG"]))
    lines.append("")
    lines.append("### M0/P 对照/随机锚汇总（核心六机）")
    lines.append("")
    lines.append(summary_table("core_six", P_CONTROL_METHODS + ["M1P0TR"]))
    lines.append("")
    lines.append("### 核心六机因子差异与交互（均值；均值来自 units，按机器与种子层级聚合）")
    lines.append("")
    sel_contrasts = ["S-0", "A-0", "G-U", "U-0", "G-0", "T_on-0", "M_on-off"] + [
        f"{p}x{t}@M{m}" for m in ("0", "1") for p in ("S", "A") for t in ("U", "G")
    ] + ["MxS", "MxA", "MxU", "MxG", "MxSxU", "MxSxG", "MxAxU", "MxAxG"]
    frowmap = {}
    for r in fstats.to_dict("records"):
        frowmap[(r["contrast"], r["metric"])] = r
    rows = []
    for name in sel_contrasts:
        row = [name]
        for m in METRICS:
            r = frowmap.get((name, m))
            row.append(f5(r.get("mean")) if r else "NA")
        r = frowmap.get((name, "ap"))
        if r:
            row += [f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}", fs(r.get("worst")), fs(r.get("loo_min_mean")) + " 至 " + fs(r.get("loo_max_mean"))]
        else:
            row += ["NA", "NA", "NA"]
        rows.append(row)
    lines.append(md_table(["对比", "Best F1", "Macro-F1", "AUPR", "AUROC", "W/T/L", "最差单元", "逐机剔除范围(AUPR)"], rows))
    lines.append("")
    lines.append("图例：S/A-0 为 P=S/A 相对 P=0；G-U 为 T=G 相对 T=U；U-0/G-0/T_on-0 为对应 T 相对关闭（T_on 为 U 与 G 各半）；M_on-off 为 M 开相对关；名字末尾 @Mm 表示在固定 M=m 下；例如 SxG@M1 即 (S,G)-(0,G)-(S,0)+(0,0)（M=1），AxU@M0 同理；MxS、MxU 为 M 与 P/T 的交互，MxPxT 为三阶交互。正负号均由左组减右组。")
    lines.append("")
    lines.append("### 相对 Frozen 与共同 M1P0T0 的配对差（AUPR；逐机逐种子）")
    lines.append("")
    pair_groups = ["NH_UU", "M1P0TU", "M1P0TG", "M1PST0", "M1PSTU", "M1PSTG", "M1PAT0", "M1PATU", "M1PATG"]
    rows = []
    for scope in ("within_all_machines", "cross_all"):
        for base in ("Frozen", "M1P0T0"):
            for g in pair_groups:
                r = find_row(paired_stats, scope=scope, reference=base, group=g, metric="ap")
                if r is None:
                    continue
                rows.append(
                    [
                        scope,
                        base,
                        g,
                        fs(r.get("mean_delta")),
                        fs(r.get("median_delta")),
                        f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}",
                        fs(r.get("worst_delta")) + "（" + str(r.get("worst_source")).replace("machine-", "") + "/" + str(r.get("worst_target")).replace("machine-", "") + "/" + str(int(r.get("worst_seed"))) + "）",
                        fs(r.get("loo_min_mean")) + " 至 " + fs(r.get("loo_max_mean")),
                    ]
                )
    lines.append(md_table(["范围", "基准", "组", "均差", "中位数", "胜/平/负", "最差退化（源/目标/种子）", "逐机剔除均差范围"], rows))
    lines.append("")
    lines.append("完整四指标配对、逐机逐种子明细与逐机剔除见 [paired_stats.csv](analysis/paired_stats.csv)、[paired_pairs.csv](analysis/paired_pairs.csv)、[paired_leaveout.csv](analysis/paired_leaveout.csv)；核心 M0/对照的配对数在 CSV 内。")
    lines.append("")
    lines.append("### 保护集对照与随机锚（核心六机 AUPR 配对统计）")
    lines.append("")
    rows = []
    cshow = [k for k in cstats["contrast"].unique() if ("- H" in k or " - M1P0T" in k or k.startswith("M1P0T"))]
    for contrast in cshow:
        r = find_row(cstats, contrast=contrast, metric="ap")
        if r is None:
            continue
        rows.append(
            [
                contrast,
                fs(r.get("mean")),
                fs(r.get("median")),
                f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}",
                fs(r.get("worst")),
                fs(r.get("loo_min_mean")) + " 至 " + fs(r.get("loo_max_mean")),
            ]
        )
    lines.append(md_table(["对比", "均差", "中位数", "胜/平/负", "最差单元", "逐机剔除范围"], rows))
    lines.append("说明：H 为主保护集，top/stable/match 分别为纯高分/纯稳定/分层匹配随机，后缀 _match 已先平均 match1..3；M1P0TR 已先平均 R1..R3。完整四指标与 top/stable 相对 match 的差见 [control_contrasts.csv](analysis/control_contrasts.csv)。")
    lines.append("")
    lines.append("## 名称解释")
    lines.append("")
    lines.append("- Frozen：S1 冻结源编码器直接给出的异常概率；M0P0T0 不单独记组，统一写 Frozen。NH_UU：TS17 全量 UU 对齐基线。M1P0T0：TS17 NH_G60，即 M 开、保护关、G60 锚点，本报告与 CSV 中保留规范名 M1P0T0。")
    lines.append("- M1/M0：是否启用固定参照 MMD 对齐项；P 的 0/S/A：关闭保护、S=单侧平方 hinge 保护（只惩罚目标分数相对冻结下降）、A=异常标签 1 的交叉熵保护；T 的 0/U/G：关闭注入三元组、全量窗锚点 U、仅 G60 池锚点 G。M1 x P x T 的九格构成主因子网格；M0 x P x T 的九格只在核心六机运行，其中 M0P0T0=Frozen。")
    lines.append("- 受保护主集 H：冻结概率最高 40% 候选中，稳定性最高 10%（数量向下取整、至少 1、平分按索引）；G60 为冻结模型全局近邻距离较小 60% 的锚点池。P 对照后缀：_top 为冻结概率最高的同量窗，_stable 为全体按稳定性最高同量窗，_match1..3 为按冻结分数 2% 分层随机同量窗；分析先平均 match1..3。随机锚 M1P0TR1..3 为等量随机 60% 锚点池，分析先平均 R1..R3 为 M1P0TR。")
    lines.append("- 指标：Best F1 在 PR 阈值升序中取首个最大异常类 F1 并记录该阈值；Macro-F1 在同一阈值上按严格大于判定后计算宏平均；AUPR 即 average_precision_score（异常为正类），AUROC 为 ROC 曲线下面积。窗内任一点异常即正，无 PA（不做逐点调整）。单类目标或缺失项四指标与阈值记 NA，主表同时报告每指标有效机数。")
    lines.append("- 范围：m1_main_six 为 m1 主六机（排除目标 1-7）；m1_7 为 1-7 单机；m1_seven 为 m1 七机；m2_within 为源 2-1 的 m2 八机；m3_within 为源 3-3 的 m3 十机；within_all_machines 为三组组内 25 机等权；within_group_equal 为 m1/m2/m3 三个组别各 1/3；cross_m1_m2、cross_m1_m3、cross_all 为跨组三/三/六机，不并入组内；core_six 为 1-1/2-1 -> 2-2/2-5/2-8 六任务，拥有 M0、P 对照与随机锚。")
    lines.append("- DACAD-R：表中仅列已有同任务官方选轮（code-margin2 Best）结果，其余为 NA；其协议为联合训练、使用目标真值选轮且有截尾，与 TS19 冻结源无标签适配不同，仅作背景参照，不用于选方法或当作独立确认。")
    lines.append("")
    lines.append("## 保护集、锚点与分数诊断")
    lines.append("")
    lines.append("### 保护集与对照集（核心六机，平均机等权；H/G60 在扩域也有，top/stable/match 仅核心六机有）")
    lines.append("")
    rows = []
    for sname in ("H", "top", "stable", "match", "G60"):
        r = find_row(index_summary, scope="core_six", set_group=sname)
        if r is None:
            continue
        rows.append(
            [
                sname,
                f5(r.get("n_unique")),
                f5(r.get("anomaly_purity")),
                f5(r.get("anomaly_recall")),
                f5(r.get("event_coverage")),
                f5(r.get("event_max_share")),
                f5(r.get("event_hhi")),
                f5(r.get("p_mean")),
                f5(r.get("stability_mean")),
                f5(r.get("in_H_frac")),
                f5(r.get("in_G60_frac")),
            ]
        )
    lines.append(md_table(["集合", "唯一窗数", "异常纯度", "异常召回", "事件覆盖", "最大事件份额", "事件HHI", "平均p", "平均稳定性", "集合在H比例", "集合在G60比例"], rows))
    lines.append("")
    lines.append("列表外请查 [index_cells.csv](analysis/index_cells.csv) 与 [index_summary.csv](analysis/index_summary.csv)：包括与 H/G60 的交并比、p 的均值/中位数/分位边界、稳定性分位、重复抽取与重叠；边界逐单元见 [boundary.csv](analysis/boundary.csv)。边界并列和常数概率会使排名不再有信息，必须结合上表的分数/稳定性分布阅读。")
    lines.append("")
    lines.append("### 锚点、邻窗污染与 H 重合（核心六机，唯一窗口口径）")
    lines.append("")
    rows = []
    for v in ("U", "G", "R"):
        r = find_row(anchor_summary, scope="core_six", variant_group=v)
        if r is None:
            continue
        rows.append(
            [
                v,
                f5(r.get("anchor_unique")),
                f5(r.get("anchor_unique_frac")),
                f5(r.get("anchor_anomaly_unique")),
                f5(r.get("positive_anomaly_unique")),
                f5(r.get("positive_in_H_unique_frac")),
                f5(r.get("anchor_in_H_unique_frac")),
                f5(r.get("positive_in_G60_unique_frac")),
                f5(r.get("non_self_draw_frac")),
                f5(r.get("mean_abs_neighbor_gap")),
            ]
        )
    lines.append(md_table(["锚点变体", "锚点唯一窗", "覆盖全窗比例", "锚点异常率", "正例异常率", "正例在H比例", "锚点在H比例", "正例在G60比例", "非自身比例", "平均邻窗距离"], rows))
    lines.append("")
    lines.append("R 行是 R1..R3 先平均的结果。正例均来自完整目标序列的时间邻窗且 G 不筛邻窗，因此正例异常率与正例 H 重合率直接量化邻窗污染；锚点异常率也显示 G60/随机池是否本身含异常。逐次与扩域见 [anchor_cells.csv](analysis/anchor_cells.csv)、[anchor_summary.csv](analysis/anchor_summary.csv)。")
    lines.append("")
    lines.append("### 真实异常/误报分数变化、饱和与全窗排序")
    lines.append("")
    rows = []
    for g in ["NH_UU"] + M1_GRID:
        rs = find_row(score_summary, scope="core_six", group=g)
        if rs is None:
            continue
        rs0 = find_row(summary, scope="core_six", group=g)
        rf0 = find_row(summary, scope="core_six", group="Frozen")
        d_ap = row_val(rs0, "ap") - row_val(rf0, "ap") if rs0 is not None and rf0 is not None else float("nan")
        d_auc = row_val(rs0, "auroc") - row_val(rf0, "auroc") if rs0 is not None and rf0 is not None else float("nan")
        rows.append(
            [
                g,
                fs(d_ap),
                fs(d_auc),
                fs(rs.get("normal_shift_mean")),
                fs(rs.get("anomaly_shift_mean")),
                fs(rs.get("fp_frozen_top10_shift_mean")),
                f5(rs.get("saturated_frac")),
                f5(rs.get("spearman_frozen")),
                fs(rs.get("anomaly_rank_shift")),
                f5(rs.get("frozen_top10_exit_rate")),
            ]
        )
    lines.append(md_table(["组", "ΔAUPR", "ΔAUROC", "正常均分漂移", "异常均分漂移", "冻结FP均分漂移", "饱和比例", "Spearman", "异常均秩漂移", "冻结前10%异常跌出率"], rows))
    lines.append("")
    lines.append("分数变化与排序均在核心六机平均；Δ 为相对同机 Frozen。饱和比例按概率 <=1e-6 或 >=1-1e-6；排序负迁移结合 AUPR/AUROC 差与跌出率阅读。完整组（含 M0/P 对照/随机锚）见 [score_cells.csv](analysis/score_cells.csv)、[score_summary.csv](analysis/score_summary.csv)。")
    lines.append("")
    lines.append("## 反例与边界情形")
    lines.append("")
    worse = paired_pairs[(paired_pairs["metric"] == "ap") & (paired_pairs["base"] == "Frozen") & paired_pairs["group"].isin(PRIMARY)].sort_values("delta")
    if len(worse):
        rows = []
        for r in worse.head(8).to_dict("records"):
            rows.append([r["scope"], r["source"], r["target"], int(r["seed"]), r["group"], fs(r["delta"])])
        lines.append("**最差配对退化（AUPR，相对 Frozen，所有范围中最小单元差）：**")
        lines.append("")
        lines.append(md_table(["范围", "源", "目标", "种子", "组", "差值"], rows))
        lines.append("")
    if len(paired_stats):
        ps = paired_stats[(paired_stats["metric"] == "ap") & (paired_stats["scope"] == "within_all_machines") & paired_stats["group"].isin(PRIMARY) & (paired_stats["group"] != "Frozen")]
        flips = []
        for base in ("Frozen", "M1P0T0"):
            sub = ps[ps["reference"] == base]
            for r in sub.to_dict("records"):
                seeds = [r.get("seed_42_mean", np.nan), r.get("seed_1234_mean", np.nan), r.get("seed_2026_mean", np.nan)]
                seeds = [s for s in seeds if pd.notna(s)]
                mix = any(s > TOL for s in seeds) and any(s < -TOL for s in seeds)
                loo_mix = pd.notna(r.get("loo_min_mean")) and pd.notna(r.get("loo_max_mean")) and r["loo_min_mean"] < -TOL and r["loo_max_mean"] > TOL
                if mix or loo_mix:
                    flips.append((base, r["group"], mix, loo_mix))
        if flips:
            lines.append("**方向不稳定：** 组内 25 机 AUPR 相对基准出现种子方向翻转或逐机剔除范围跨零的组合：" + "；".join(f"{b}/{g}（种子翻转={m}，剔除跨零={l}）" for b, g, m, l in flips[:18]) + "。")
        else:
            lines.append("**方向不稳定：** 在组内 25 机相对 Frozen/M1P0T0 的 AUPR 中未发现种子方向翻转或逐机剔除跨零的组合；仍应结合最差退化与有效数阅读。")
        lines.append("")
    if len(cstats):
        cs = cstats[(cstats["metric"] == "ap") & cstats["contrast"].str.endswith("- H")].sort_values("mean", ascending=False)
        better = cs[cs["mean"] > TOL]
        if len(better):
            lines.append("**对照胜过 H 的情形（核心六机 AUPR，对照减 H 为正）：** " + "；".join(f"{r['contrast']} {fs(r['mean'])}（W/T/L {int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}）" for r in better.to_dict("records")) + "。")
        else:
            lines.append("**对照胜过 H 的情形：** 核心六机平均 AUPR 中 top/stable/match 对照减 H 均为非正；逐机与逐种子仍见 CSV，不能据此宣称稳定性必然有贡献。")
        lines.append("")
    if len(dacadr):
        av = dacadr[dacadr["available"] == True]
        lines.append("**锚点与概率边界反例提示：** 若上表 G 的正例异常率或正例 H 重合率高于 U，G 筛选并不等于更干净的邻窗；若 H 与 match 的纯度/分数均值接近，H 的增益更可能来自分数保护本身而非稳定性。分数饱和列高于 0 时，排序与阈值结论需降级解读，不能把饱和常数当作稳定。")
        lines.append("")
    lines.append("## DACAD-R 官方选轮参照")
    lines.append("")
    lines.append("只列本地已有同任务官方选轮结果；其余任务保持 NA。联合训练、目标真值选轮与截尾差异使其与 TS19 无标签适配不可直接等同，仅作背景参照。")
    lines.append("")
    if len(dacadr):
        av = dacadr[dacadr["available"] == True]
        if len(av):
            lines.append(md_table(["源", "目标", "Best F1", "Macro-F1", "AUPR", "AUROC"], [[r["source"], r["target"], f5(r["best_f1"]), f5(r["macro_f1"]), f5(r["ap"]), f5(r["auroc"])] for r in av.to_dict("records")]))
        else:
            lines.append("当前没有可用的 DACAD-R 官方选轮行。")
    lines.append("")
    lines.append(f"共 {int(dacadr['available'].sum()) if len(dacadr) else 0}/{len(dacadr)} 条行为可用，其余 NA。逐任务明细与说明见 [dacadr.csv](analysis/dacadr.csv)。")
    lines.append("")
    lines.append("## 未覆盖项、限制与复现")
    lines.append("")
    lines.append(f"- 覆盖与缺口：封存成功 {seal['counts']['units']} 个单元（31 条路线 × 3 种子），score 组记录 {seal['counts']['score_group_rows']} 条；核心六机之外只有 M1 开 3×3 网格与 Frozen/NH_UU，因此 M0 开关交互、P 对照（top/stable/match）和随机锚 R 只在核心六机有定义，不能外推到扩域 25 机。目标标签缺失/单类在该目标所有行记 NA，有效机数见 summary.csv 与 main_table.csv。")
    lines.append("- 无 PA：窗内任一点异常即正；Best F1/Macro-F1 使用同一记录阈值但 PR 曲线的 >= 与 Macro 的严格 > 有意不同，逐行阈值见 runs.csv。所有结果仅为本地封存集评价，扩展域仍是开发域，不能称为独立确认；不得按逐机最优拼接或挑选单一种子。")
    lines.append("- 统计不确定性：主表机器等权，配对给出胜平负、中位数、最差退化、三种子均值及逐机剔除；within_group_equal 是三个组别各 1/3 的补充口径。DACAD-R 仅有 7 条旧 m1 任务官方可用值，其余 NA，且联合训练/真值选轮/截尾与 TS19 不同，未做完整 DACAD 复现。")
    lines.append("- 机制诊断：H/纯稳定/纯高分/分层随机和 G60 均由冻结模型一次产生，未用目标真值调保护集；纯度、召回、事件覆盖、集中度、重合与分数匹配在封存后计算。分数饱和、边界并列、邻窗污染与 H 重合列在诊断表；若仅保护分数而不改善排序、或不胜匹配随机，报告不主张稳定性有贡献；若 G 不胜 U 与随机锚，不主张筛选有效。")
    lines.append(f"- 复现命令：python -B -X utf8 eval19.py --root .. --out ../analysis --report ../report.md；仅校验封存时加 --seal-only（不读标签）。本地 Python 使用 D:/Tools/venvs/ts6/Scripts/python.exe。封存摘要 units_digest={seal.get('units_digest')}；指标双实现最大误差={validation['metric_audit']['max_abs_error_vs_independent']}。")
    lines.append("")
    lines.append("## 产物索引")
    lines.append("")
    lines.append("- 封存与审计：[seal.json](analysis/seal.json)、[validation.json](analysis/validation.json)、[counts.csv](analysis/counts.csv)、[scopes.csv](analysis/scopes.csv)")
    lines.append("- 逐次/逐机/汇总：[runs.csv](analysis/runs.csv)、[cells.csv](analysis/cells.csv)、[machines.csv](analysis/machines.csv)、[summary.csv](analysis/summary.csv)、[main_table.csv](analysis/main_table.csv)")
    lines.append("- 配对与剔除：[paired_pairs.csv](analysis/paired_pairs.csv)、[paired_stats.csv](analysis/paired_stats.csv)、[paired_leaveout.csv](analysis/paired_leaveout.csv)、[factorial_contrasts.csv](analysis/factorial_contrasts.csv)、[control_contrasts.csv](analysis/control_contrasts.csv)、[dual_source_stats.csv](analysis/dual_source_stats.csv)")
    lines.append("- 机制诊断：[index_cells.csv](analysis/index_cells.csv)、[index_summary.csv](analysis/index_summary.csv)、[boundary.csv](analysis/boundary.csv)、[anchor_cells.csv](analysis/anchor_cells.csv)、[anchor_summary.csv](analysis/anchor_summary.csv)、[score_cells.csv](analysis/score_cells.csv)、[score_summary.csv](analysis/score_summary.csv)")
    lines.append("- 参照：[dacadr.csv](analysis/dacadr.csv)")
    lines.append("")
    return "\n".join(lines)


def run(root: Path, out: Path, report: Path, label_dir: Path, dacadr_path: Path = None, seal_only: bool = False, quiet: bool = False):
    root = Path(root)
    out = Path(out)
    report = Path(report)
    # Phase 1: label-free seal verification and atomic seal.json write.
    seal = build_seal(root)
    seal_path = write_seal(out, seal)
    if not quiet:
        c = seal["counts"]
        print(
            f"SEAL PASS: units={c['units']} tasks={c['tasks']} group_rows={c['score_group_rows']} "
            f"core_units={c['core_units']} ext_units={c['ext_units']} seal={seal_path}",
            flush=True,
        )
    if seal_only:
        return {"seal": seal, "seal_path": str(seal_path)}
    if dacadr_path is None:
        dacadr_path = root.parent / "TS17" / "analysis" / "dacadr.csv"
    # Phase 2 only after seal.json exists: unlock labels and evaluate.
    ctx = analyze_and_write(root, out, Path(label_dir), Path(dacadr_path), seal)
    report.parent.mkdir(parents=True, exist_ok=True)
    report_text = build_report(ctx)
    report.write_text(report_text + "\n", encoding="utf-8")
    if not quiet:
        v = ctx["validation"]
        print(
            f"EVAL PASS: runs={v['metric_audit']['n_runs']} valid={v['metric_audit']['n_valid_metric_rows']} "
            f"missing={v['metric_audit']['n_missing_metric_rows']} "
            f"metric_error={v['metric_audit']['max_abs_error_vs_independent']} report={report}",
            flush=True,
        )
    return ctx


def main(argv=None):
    here = Path(__file__).resolve().parent
    default_root = here.parent
    ap = argparse.ArgumentParser(description="TS19 post-seal evaluation and Chinese report generator")
    ap.add_argument("--root", default=str(default_root), help="TS19 experiment directory (contains result/ and plan.json)")
    ap.add_argument("--out", default=None, help="analysis output directory (default: <root>/analysis)")
    ap.add_argument("--report", default=None, help="report markdown path (default: <root>/report.md)")
    ap.add_argument("--labels", default="D:/Datasets/DACAD/SMD_label", help="target label directory (read only after seal)")
    ap.add_argument("--dacadr", default=None, help="DACAD-R official best reference CSV (default: ../TS17/analysis/dacadr.csv relative to root)")
    ap.add_argument("--seal-only", action="store_true", help="only verify and write seal.json; never open labels")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    out = Path(args.out) if args.out else root / "analysis"
    report = Path(args.report) if args.report else root / "report.md"
    dacadr = Path(args.dacadr) if args.dacadr else root.parent / "TS17" / "analysis" / "dacadr.csv"
    run(root, out, report, Path(args.labels), dacadr, seal_only=args.seal_only, quiet=args.quiet)


if __name__ == "__main__":
    main()

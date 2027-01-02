#!/usr/bin/env python3
"""TS21 post-seal statistical evaluation.

Default use from the TS21 root:
    python -B -X utf8 post/eval21.py

All hashes listed in seal.json are verified before any target-label path is
opened. The evaluator only reads sealed scores/index files and labels from
the configured label root. It writes CSV tables under <root>/analysis by
default and does not write a research report.

Diagnostic conventions: the frozen full-window q95 and best-F1 thresholds use
strict greater-than; the fixed-recall diagnostic is explicitly recall >= 80%
with minimum FPR. Optional per-unit 00r/A0r/S0r score keys are never emitted
as standalone runs/summary methods and are used only inside branch paired
contrasts (metrics and diagnostics). H is the anomaly-pool index (H_purity =
anomaly fraction); N is the normal-pool index (N_purity = normal fraction).
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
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
RECALL_TARGET = 0.8
SEEDS = (42, 1234, 2026)

MAIN_OLD = ["Frozen", "F0", "00", "S0", "A0"]
MAIN_NEW_MSL = ["Frozen", "00", "A0"]
BRANCH_GROUPS = ["0C", "0R", "AC", "AR", "SC", "SR", "Ah", "Sh"]
R_GROUPS = ["00r", "A0r", "S0r"]
CONTROL_MAP = {"00": "00r", "A0": "A0r", "S0": "S0r"}

SMD_MAIN7 = [("machine-1-1", f"machine-1-{i}") for i in range(2, 9)]
SMD_MAIN6 = [("machine-1-1", f"machine-1-{i}") for i in (2, 3, 4, 5, 6, 8)]
SMD_1_7 = [("machine-1-1", "machine-1-7")]
SMD_SUPP_M1 = [("machine-1-1", t) for t in ("machine-2-2", "machine-2-5", "machine-2-8")]
SMD_SUPP_M2 = [("machine-2-1", t) for t in ("machine-2-2", "machine-2-5", "machine-2-8")]
SMD_M2_8 = [("machine-2-1", f"machine-2-{i}") for i in range(2, 10)]
SMD_ALL_ROUTES = set(SMD_MAIN7) | set(SMD_SUPP_M1) | set(SMD_M2_8)
BOILER_ENTITIES = ("1", "2", "3")
BOILER_TASKS = [(s, t) for s in BOILER_ENTITIES for t in BOILER_ENTITIES if s != t]
BRANCH_ROUTES = set(SMD_MAIN7) | set(SMD_SUPP_M1) | set(SMD_SUPP_M2) | set(BOILER_TASKS)

INDEX_DIAG_FIELDS = [
    "n_windows", "frozen_q95_threshold",
    "total_positive_windows", "total_negative_windows",
    "H_raw_count", "H_unique_count", "H_window_frac", "H_normal_count", "H_anomaly_count",
    "H_purity", "H_anomaly_rate", "H_recall",
    "N_raw_count", "N_unique_count", "N_window_frac", "N_normal_count", "N_anomaly_count",
    "N_purity", "N_anomaly_rate", "N_recall",
    "H_N_overlap_count", "H_N_jaccard", "H_N_overlap_frac_H", "H_N_overlap_frac_N",
]

SCORE_DIAG_FIELDS = [
    "normal_all_count", "normal_all_mean", "normal_all_q95", "normal_all_q99",
    "normal_outN_count", "normal_outN_mean", "normal_outN_q95", "normal_outN_q99",
    "anomaly_count", "anomaly_mean_score", "anomaly_mean_percentile",
    "frozen_top10_count", "frozen_top10_anomaly_count",
    "frozen_top10_anomaly_precision", "frozen_top10_anomaly_recall",
    "frozen_top10_anomaly_retention",
    "frozen_q95_fpr", "frozen_q95_recall", "frozen_q95_tp_count", "frozen_q95_fp_count",
    "recall80_min_fpr", "recall80_recall", "recall80_cutoff",
    "N_anomaly_detected_frozen_q95_count", "N_anomaly_missed_frozen_q95_count",
    "N_anomaly_missed_frozen_q95_rate",
    "N_anomaly_detected_best_f1_count", "N_anomaly_missed_best_f1_count",
    "N_anomaly_missed_best_f1_rate",
]
DIAG_VALUE_FIELDS = INDEX_DIAG_FIELDS + SCORE_DIAG_FIELDS
DIAG_PAIR_FIELDS = [
    "normal_all_mean", "normal_all_q95", "normal_all_q99",
    "normal_outN_mean", "normal_outN_q95", "normal_outN_q99",
    "anomaly_mean_percentile", "frozen_top10_anomaly_retention",
    "frozen_q95_fpr", "frozen_q95_recall", "recall80_min_fpr", "recall80_recall",
    "N_purity", "N_anomaly_rate", "H_purity", "H_N_jaccard",
    "N_anomaly_missed_frozen_q95_rate", "N_anomaly_missed_best_f1_rate",
]


class SealError(RuntimeError):
    """Seal, integrity, or sealed-data structure failure."""


class PlanError(SealError):
    """Invalid plan.json."""


def is_int(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def safe_id(value, what):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise PlanError(f"{what} 不是安全的单级标识: {value!r}")
    return value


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


def write_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, na_rep="NA", lineterminator="\n", encoding="utf-8")
    return path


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


def _is_branch_route(dataset, source, target):
    if dataset == "Boiler":
        return (source, target) in set(BOILER_TASKS)
    if dataset == "SMD":
        return (source, target) in BRANCH_ROUTES
    return False


def validate_plan(plan):
    if not isinstance(plan, dict):
        raise PlanError("plan 顶层必须为对象")
    seeds_raw = plan.get("seeds")
    if (not isinstance(seeds_raw, list) or
            not all(is_int(s) and int(s) > 0 for s in seeds_raw) or
            [int(s) for s in seeds_raw] != list(SEEDS)):
        raise PlanError(f"plan.seeds 必须为 {list(SEEDS)}")
    seeds = [int(s) for s in seeds_raw]
    tasks_raw = plan.get("tasks")
    if not isinstance(tasks_raw, list) or not tasks_raw:
        raise PlanError("plan.tasks 必须为非空列表")
    parsed = []
    seen = set()
    for i, t in enumerate(tasks_raw):
        where = f"tasks[{i}]"
        if not isinstance(t, dict):
            raise PlanError(f"{where} 必须为对象")
        for key in ("dataset", "source", "target", "groups"):
            if key not in t:
                raise PlanError(f"{where} 缺少 {key}")
        ds = t["dataset"]
        if ds not in DATASETS:
            raise PlanError(f"{where}: 未知 dataset {ds!r}")
        src = safe_id(t["source"], f"{where}.source")
        tgt = safe_id(t["target"], f"{where}.target")
        if src == tgt:
            raise PlanError(f"{where}: source 与 target 不能相同: {src}")
        groups = t["groups"]
        if not isinstance(groups, list) or not all(isinstance(g, str) for g in groups):
            raise PlanError(f"{where}: groups 必须为字符串列表")
        if len(groups) != len(set(groups)):
            raise PlanError(f"{where}: groups 存在重复组名")
        key = (ds, src, tgt)
        if key in seen:
            raise PlanError(f"{where}: 重复任务 {key}")
        seen.add(key)
        parsed.append({"dataset": ds, "source": src, "target": tgt, "groups": list(groups)})
    by_ds = {ds: [] for ds in DATASETS}
    for t in parsed:
        by_ds[t["dataset"]].append(t)
    smd_routes = {(t["source"], t["target"]) for t in by_ds["SMD"]}
    if len(by_ds["SMD"]) != len(SMD_ALL_ROUTES) or smd_routes != SMD_ALL_ROUTES:
        raise PlanError("SMD 任务集合不符：应为七机主机、1-1 换源3、2-1 八机")
    boiler_routes = {(t["source"], t["target"]) for t in by_ds["Boiler"]}
    if len(by_ds["Boiler"]) != 6 or boiler_routes != set(BOILER_TASKS):
        raise PlanError("Boiler 任务集合不符：应为 1/2/3 的六个有向方向")
    msl = by_ds["MSL"]
    if not msl:
        raise PlanError("MSL 任务为空")
    msl_sources = {t["source"] for t in msl}
    if "F-5" not in msl_sources:
        raise PlanError("MSL 必须包含旧源 F-5")
    entities = set(msl_sources) | {t["target"] for t in msl}
    if len(entities) != 27:
        raise PlanError(f"MSL 实体总数应为 27，实际 {len(entities)}")
    for src in sorted(msl_sources):
        ts = [t for t in msl if t["source"] == src]
        tgts = [t["target"] for t in ts]
        if len(ts) != 26 or len(set(tgts)) != 26:
            raise PlanError(f"MSL source {src}: 应有 26 个互异目标，实际 {len(ts)}")
        if set(tgts) != entities - {src}:
            raise PlanError(f"MSL source {src}: 目标应覆盖除自身外全部 26 个实体")
    for t in parsed:
        ds, src, tgt = t["dataset"], t["source"], t["target"]
        is_new_msl = (ds == "MSL" and src != "F-5")
        base = list(MAIN_NEW_MSL if is_new_msl else MAIN_OLD)
        branch_here = _is_branch_route(ds, src, tgt)
        required = set(base)
        if branch_here:
            required |= set(BRANCH_GROUPS)
        present = set(t["groups"])
        extra = present - required
        missing = required - present
        if extra:
            raise PlanError(f"{ds}/{src}->{tgt}: groups 含计划外组 {sorted(extra)}")
        if missing:
            raise PlanError(f"{ds}/{src}->{tgt}: groups 缺少 {sorted(missing)}")
        t["groups"] = base + (list(BRANCH_GROUPS) if branch_here else [])
        t["is_branch_route"] = bool(branch_here)
    tasks = [t for ds in DATASETS for t in by_ds[ds]]
    return {"seeds": seeds, "tasks_by_dataset": by_ds, "tasks": tasks}


def load_and_verify_seal(root):
    """Verify every seal.json hash before the plan is used for evaluation."""
    root = Path(root).resolve()
    seal_path = root / "seal.json"
    if not seal_path.is_file():
        raise SealError(f"缺少封存清单: {seal_path}")
    try:
        seal = json.loads(seal_path.read_text(encoding="utf-8-sig"))
    except Exception as e:
        raise SealError(f"seal.json 无法解析: {e}")
    if not isinstance(seal, dict):
        raise SealError("seal.json 顶层必须为对象")
    files = seal.get("files")
    if not isinstance(files, dict) or not files:
        raise SealError("seal.json 缺少非空 files 字典")
    verified = {}
    for rel, expected in files.items():
        norm = normalize_rel(rel)
        if norm in verified:
            raise SealError(f"seal.json files 归一化后重复: {rel!r}")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise SealError(f"seal.json: {rel} 的 sha256 格式非法")
        fp = root / Path(*PurePosixPath(norm).parts)
        if not fp.is_file():
            raise SealError(f"封存文件不存在: {rel}")
        actual = sha256_file(fp)
        if actual.lower() != expected.lower():
            raise SealError(f"封存哈希不符: {rel} expected={expected.lower()} actual={actual}")
        verified[norm] = actual.lower()
    if "plan.json" not in verified:
        raise SealError("seal.json 必须列入 plan.json")
    plan_path = root / "plan.json"
    try:
        plan_raw = plan_path.read_bytes()
    except Exception as e:
        raise SealError(f"plan.json 无法读取: {e}")
    if sha256_bytes(plan_raw) != verified["plan.json"]:
        raise SealError("plan.json 哈希与 seal.json 不符")
    try:
        plan_obj = json.loads(plan_raw.decode("utf-8-sig"))
    except Exception as e:
        raise SealError(f"plan.json 无法解析: {e}")
    spec = validate_plan(plan_obj)
    for task in spec["tasks"]:
        ds, src, tgt = task["dataset"], task["source"], task["target"]
        for seed in spec["seeds"]:
            base = f"sealed/{ds}/{src}/{tgt}/seed{seed}"
            for name in ("scores.npz", "index.npz"):
                rel = f"{base}/{name}"
                if rel not in verified:
                    raise SealError(f"seal.json 缺少计划内封存文件: {rel}")
    return spec, verified, verified["plan.json"]

def _as_index_array(arr, name, n):
    a = np.asarray(arr)
    if a.ndim != 1:
        raise SealError(f"{name}: 索引必须为 1D，实际 shape={a.shape}")
    if a.size == 0:
        return np.empty(0, dtype=np.int64)
    if a.dtype.kind not in "iu":
        if a.dtype.kind == "f" and np.isfinite(a).all() and np.all(a == np.floor(a)):
            a = a.astype(np.int64)
        else:
            raise SealError(f"{name}: 索引不是整数数组 dtype={a.dtype}")
    a = a.astype(np.int64, copy=False)
    if int(a.min()) < 0 or int(a.max()) >= n:
        raise SealError(f"{name}: 索引越界 [0,{n - 1}] 实际 [{int(a.min())},{int(a.max())}]")
    return a


def validate_index_file(index_path):
    try:
        with np.load(index_path, allow_pickle=False) as z:
            keys = set(z.files)
            missing = sorted({"p", "H", "N"} - keys)
            if missing:
                raise SealError(f"{index_path}: index.npz 缺少键 {missing}")
            p = np.asarray(z["p"])
            if p.ndim != 1 or len(p) < 1:
                raise SealError(f"{index_path}: p 必须为 1D 非空")
            if p.dtype.kind not in "fiu":
                raise SealError(f"{index_path}: p 必须为数值")
            p = p.astype(float, copy=True)
            if not np.isfinite(p).all():
                raise SealError(f"{index_path}: p 含非有限值")
            if float(p.min()) < -1e-6 or float(p.max()) > 1 + 1e-6:
                raise SealError(f"{index_path}: p 超出 [0,1]")
            n = int(len(p))
            H = _as_index_array(z["H"], f"{index_path}:H", n)
            N = _as_index_array(z["N"], f"{index_path}:N", n)
            return {"n": n, "p": p, "sets": {"H": H, "N": N}}
    except SealError:
        raise
    except Exception as e:
        raise SealError(f"读取 {index_path} 失败: {e}")


def validate_scores_file(scores_path, expected_groups, n):
    required = list(expected_groups)
    if len(required) != len(set(required)):
        raise SealError(f"{scores_path}: 计划 groups 含重复组名")
    try:
        with np.load(scores_path, allow_pickle=False) as z:
            keys = list(z.files)
            if len(keys) != len(set(keys)):
                raise SealError(f"{scores_path}: scores.npz 存在重复键")
            key_set = set(keys)
            allowed = set(required) | set(R_GROUPS)
            missing = sorted(set(required) - key_set)
            extra = sorted(key_set - allowed)
            if missing or extra:
                raise SealError(f"{scores_path}: 组集合不符 raw={len(keys)} required={len(required)} "
                                f"缺少={missing[:5]} 多余={extra[:5]}")
            eval_groups = required + [r for r in R_GROUPS if r in key_set]
            for g in eval_groups:
                arr = np.asarray(z[g])
                if arr.ndim != 1 or len(arr) != n:
                    raise SealError(f"{scores_path}:{g}: 1D 长度 {arr.shape} != {n}")
                if arr.dtype.kind not in "fiu":
                    raise SealError(f"{scores_path}:{g}: 非数值 dtype {arr.dtype}")
                x = arr.astype(float, copy=False)
                if not np.isfinite(x).all():
                    raise SealError(f"{scores_path}:{g}: 含非有限值")
    except SealError:
        raise
    except Exception as e:
        raise SealError(f"读取 {scores_path} 失败: {e}")


def inspect_sealed_units(root, spec):
    """Structural validation of every sealed unit before labels are opened."""
    root = Path(root).resolve()
    target_n = {}
    for task in spec["tasks"]:
        ds, src, tgt = task["dataset"], task["source"], task["target"]
        for seed in spec["seeds"]:
            unit = root / "sealed" / ds / src / tgt / f"seed{seed}"
            idx = validate_index_file(unit / "index.npz")
            n = int(idx["n"])
            validate_scores_file(unit / "scores.npz", task["groups"], n)
            key = (ds, tgt)
            if key in target_n and target_n[key] != n:
                raise SealError(f"{ds}/{tgt}: 单元间窗口数不一致 {target_n[key]} != {n}")
            target_n[key] = n
    return target_n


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
    """Window length 100, stride 1, N-100 complete windows (last full omitted)."""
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
    """Read one dataset labels; called only after all seal hashes pass."""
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
    j = int(np.argmax(f1_asc))
    best_f1 = float(f1_asc[j])
    thr = float(h_asc[j])
    pred = x > thr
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


def nan_metrics(reason):
    return {"best_f1": float("nan"), "macro_f1": float("nan"),
            "ap": float("nan"), "auroc": float("nan"),
            "threshold": float("nan"), "missing": reason}


def mask_union(starts, n):
    mask = np.zeros(n, dtype=bool)
    s = np.asarray(starts, dtype=np.int64)
    if len(s):
        mask[np.unique(s)] = True
    return mask


def _mask_mean(vals, mask):
    return float(np.asarray(vals, dtype=float)[mask].mean()) if bool(mask.any()) else float("nan")


def _mask_quantile(vals, mask, q):
    if not bool(mask.any()):
        return float("nan")
    return float(np.quantile(np.asarray(vals, dtype=float)[mask], q))


def recall80_min_fpr(x, y):
    """Minimum FPR at fixed recall >= 80% (criterion explicitly recall >= 0.8).

    Ties at the inclusive score cutoff are kept as one block; this equals the
    minimum FPR over all strict-greater thresholds.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=np.int64)
    npos = int(y.sum())
    nneg = int(len(y) - npos)
    if npos == 0 or nneg == 0:
        return float("nan"), float("nan"), float("nan")
    order = np.argsort(-x, kind="stable")
    v = x[order]
    ys = y[order]
    bounds = np.r_[np.flatnonzero(v[:-1] != v[1:]), len(v) - 1]
    tp = np.cumsum(ys)[bounds]
    fp = (bounds + 1) - tp
    ok = np.flatnonzero(tp + 1e-12 >= RECALL_TARGET * npos)
    if len(ok) == 0:
        return float("nan"), float("nan"), float("nan")
    j = int(ok[0])
    return float(fp[j] / nneg), float(tp[j] / npos), float(v[bounds[j]])


def index_diagnostics(idx, yw, has_label):
    n = int(idx["n"])
    p = np.asarray(idx["p"], dtype=float)
    H = mask_union(idx["sets"]["H"], n)
    N = mask_union(idx["sets"]["N"], n)
    out = {k: float("nan") for k in INDEX_DIAG_FIELDS}
    out["n_windows"] = n
    out["frozen_q95_threshold"] = float(np.quantile(p, 0.95))
    out["H_raw_count"] = int(len(idx["sets"]["H"]))
    out["H_unique_count"] = int(H.sum())
    out["H_window_frac"] = safe_div(int(H.sum()), n)
    out["N_raw_count"] = int(len(idx["sets"]["N"]))
    out["N_unique_count"] = int(N.sum())
    out["N_window_frac"] = safe_div(int(N.sum()), n)
    if has_label and yw is not None:
        yw = np.asarray(yw, dtype=np.int64)
        total_pos = int(yw.sum())
        total_neg = int(len(yw) - total_pos)
        out["total_positive_windows"] = total_pos
        out["total_negative_windows"] = total_neg
        for name, mask in (("H", H), ("N", N)):
            cnt = int(mask.sum())
            anom = int(yw[mask].sum()) if cnt else 0
            norm = cnt - anom
            out[f"{name}_normal_count"] = norm
            out[f"{name}_anomaly_count"] = anom
            purity_num = anom if name == "H" else norm
            out[f"{name}_purity"] = safe_div(purity_num, cnt) if cnt else float("nan")
            out[f"{name}_anomaly_rate"] = safe_div(anom, cnt) if cnt else float("nan")
            out[f"{name}_recall"] = safe_div(anom, total_pos) if total_pos else float("nan")
        inter = int(np.count_nonzero(H & N))
        union = int(np.count_nonzero(H | N))
        out["H_N_overlap_count"] = inter
        out["H_N_jaccard"] = safe_div(inter, union) if union else float("nan")
        out["H_N_overlap_frac_H"] = safe_div(inter, int(H.sum())) if H.any() else float("nan")
        out["H_N_overlap_frac_N"] = safe_div(inter, int(N.sum())) if N.any() else float("nan")
    return out


def score_diagnostics(x, p, yw, frozen_thr, n_mask, best_thr, has_label):
    x = np.asarray(x, dtype=float)
    p = np.asarray(p, dtype=float)
    n = len(x)
    out = {k: float("nan") for k in SCORE_DIAG_FIELDS}
    if not (has_label and yw is not None):
        return out
    yw = np.asarray(yw, dtype=np.int64)
    normal = yw == 0
    anomaly = yw == 1
    n_anom = int(anomaly.sum())
    out["normal_all_count"] = int(normal.sum())
    out["normal_all_mean"] = _mask_mean(x, normal)
    out["normal_all_q95"] = _mask_quantile(x, normal, 0.95)
    out["normal_all_q99"] = _mask_quantile(x, normal, 0.99)
    outside = normal & ~n_mask
    out["normal_outN_count"] = int(outside.sum())
    out["normal_outN_mean"] = _mask_mean(x, outside)
    out["normal_outN_q95"] = _mask_quantile(x, outside, 0.95)
    out["normal_outN_q99"] = _mask_quantile(x, outside, 0.99)
    out["anomaly_count"] = n_anom
    out["anomaly_mean_score"] = _mask_mean(x, anomaly)
    if n and n_anom:
        ranks = (rankdata(x, method="average") - 0.5) / n
        out["anomaly_mean_percentile"] = float(ranks[anomaly].mean())
    k = max(1, int(n // 10))
    frozen_top = np.zeros(n, dtype=bool)
    frozen_top[np.argsort(-p, kind="stable")[:k]] = True
    x_top = np.zeros(n, dtype=bool)
    x_top[np.argsort(-x, kind="stable")[:k]] = True
    det = anomaly & frozen_top
    det_count = int(det.sum())
    out["frozen_top10_count"] = int(k)
    out["frozen_top10_anomaly_count"] = det_count
    out["frozen_top10_anomaly_precision"] = safe_div(det_count, k)
    out["frozen_top10_anomaly_recall"] = safe_div(det_count, n_anom)
    out["frozen_top10_anomaly_retention"] = float(x_top[det].mean()) if det_count else float("nan")
    thr_ok = bool(np.isfinite(frozen_thr))
    if thr_ok:
        pred = x > float(frozen_thr)
        fp = int(np.count_nonzero(pred & normal))
        tp = int(np.count_nonzero(pred & anomaly))
        out["frozen_q95_fpr"] = safe_div(fp, int(normal.sum())) if normal.any() else float("nan")
        out["frozen_q95_recall"] = safe_div(tp, n_anom) if n_anom else float("nan")
        out["frozen_q95_tp_count"] = tp
        out["frozen_q95_fp_count"] = fp
    mfpr, rr, cutoff = recall80_min_fpr(x, yw)
    out["recall80_min_fpr"] = mfpr
    out["recall80_recall"] = rr
    out["recall80_cutoff"] = cutoff
    n_anom_mask = anomaly & n_mask
    n_anom_count = int(n_anom_mask.sum())
    if thr_ok:
        pred = x > float(frozen_thr)
        detected = int(np.count_nonzero(pred & n_anom_mask))
        missed = n_anom_count - detected
        out["N_anomaly_detected_frozen_q95_count"] = detected
        out["N_anomaly_missed_frozen_q95_count"] = missed
        out["N_anomaly_missed_frozen_q95_rate"] = safe_div(missed, n_anom_count) if n_anom_count else float("nan")
    if np.isfinite(best_thr):
        pred_best = x > float(best_thr)
        detected = int(np.count_nonzero(pred_best & n_anom_mask))
        missed = n_anom_count - detected
        out["N_anomaly_detected_best_f1_count"] = detected
        out["N_anomaly_missed_best_f1_count"] = missed
        out["N_anomaly_missed_best_f1_rate"] = safe_div(missed, n_anom_count) if n_anom_count else float("nan")
    return out


def evaluate_dataset(root, dataset, spec, labels):
    root = Path(root)
    tasks = spec["tasks_by_dataset"][dataset]
    seeds = spec["seeds"]
    counts_rows = []
    targets = sorted({t["target"] for t in tasks})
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
    runs_rows = []
    diag_rows = []
    index_rows = []
    for task in tasks:
        ds, src, tgt = task["dataset"], task["source"], task["target"]
        info = labels[tgt]
        missing = bool(info["missing"])
        yw = None if missing else info["y_window"]
        for seed in seeds:
            unit = root / "sealed" / ds / src / tgt / f"seed{seed}"
            idx = validate_index_file(unit / "index.npz")
            with np.load(unit / "scores.npz", allow_pickle=False) as z:
                key_set = set(z.files)
                eval_groups = list(task["groups"]) + [r for r in R_GROUPS if r in key_set]
                scores = {g: np.asarray(z[g], dtype=float) for g in eval_groups}
            n = int(idx["n"])
            if not missing and len(yw) != n:
                raise ValueError(f"{ds}/{src}/{tgt}/seed{seed}: 窗口标签数 {len(yw)} != 分数长度 {n}")
            idg = index_diagnostics(idx, yw, not missing)
            index_rows.append({"dataset": ds, "source": src, "target": tgt,
                               "seed": int(seed), "missing": info["missing"], **idg})
            n_mask = mask_union(idx["sets"]["N"], n)
            frozen_thr = idg["frozen_q95_threshold"]
            for g in eval_groups:
                x = scores[g]
                m = nan_metrics("missing label") if missing else compute_metrics(yw, x)
                runs_rows.append({
                    "dataset": ds, "source": src, "target": tgt, "seed": int(seed),
                    "group": g, "is_branch_group": bool(g in BRANCH_GROUPS),
                    "is_duplicate_control": bool(g in R_GROUPS),
                    "best_f1": m["best_f1"], "macro_f1": m["macro_f1"],
                    "ap": m["ap"], "auroc": m["auroc"], "threshold": m["threshold"],
                    "missing": m["missing"], "n_windows": n,
                    "n_positive": int(yw.sum()) if not missing else np.nan,
                    "n_negative": int(n - yw.sum()) if not missing else np.nan,
                })
                sd = score_diagnostics(x, idx["p"], yw, frozen_thr, n_mask,
                                       m["threshold"], not missing)
                diag_rows.append({
                    "dataset": ds, "source": src, "target": tgt, "seed": int(seed),
                    "group": g, "is_branch_group": bool(g in BRANCH_GROUPS),
                    "missing": info["missing"], **idg, **sd,
                })
    counts = pd.DataFrame(counts_rows)
    index_diag = pd.DataFrame(index_rows)
    runs = pd.DataFrame(runs_rows)
    diagnostics = pd.DataFrame(diag_rows)
    return {"counts": counts, "index_diagnostics": index_diag,
            "runs": runs, "diagnostics": diagnostics}


def build_scopes(spec, dataset):
    tasks = spec["tasks_by_dataset"][dataset]
    route_set = {(t["source"], t["target"]) for t in tasks}
    out = []
    def add(scope, label, routes, primary=False):
        rs = sorted({(str(s), str(t)) for s, t in routes})
        missing = set(rs) - route_set
        if missing:
            raise SealError(f"{dataset} scope {scope} 引用计划外路线: {sorted(missing)}")
        out.append({"dataset": dataset, "scope": scope, "scope_label": label,
                    "is_primary": bool(primary), "tasks": rs, "n_tasks": len(rs)})
    if dataset == "SMD":
        add("smd_main7", "SMD 七机主机（machine-1-1 → machine-1-2..8）", SMD_MAIN7, True)
        add("smd_main6", "SMD 六机（排除 1-7）", SMD_MAIN6)
        add("smd_1_7", "SMD 1-7 单列", SMD_1_7)
        add("smd_cross_m1", "SMD 换源 machine-1-1 → machine-2-2/5/8", SMD_SUPP_M1)
        add("smd_cross_m2", "SMD 换源 machine-2-1 → machine-2-2/5/8", SMD_SUPP_M2)
        add("smd_m2_8", "SMD machine-2-1 → machine-2-2..9 八机", SMD_M2_8)
    elif dataset == "Boiler":
        all_routes = [(t["source"], t["target"]) for t in tasks]
        add("boiler_all6", "Boiler 六方向等权", all_routes, True)
        for src in sorted({t["source"] for t in tasks}):
            routes = [(t["source"], t["target"]) for t in tasks if t["source"] == src]
            add(f"boiler_source_{src}", f"Boiler 按源：源 {src}", routes)
    elif dataset == "MSL":
        sources = sorted({t["source"] for t in tasks}, key=lambda s: (s != "F-5", s))
        target_sets = {}
        for src in sources:
            rs = [(t["source"], t["target"]) for t in tasks if t["source"] == src]
            target_sets[src] = {t for _, t in rs}
            add(f"msl_{src}_all26", f"MSL 源 {src} 全 26 目标", rs, src == "F-5")
        if len(sources) > 1:
            common = set.intersection(*(target_sets[s] for s in sources))
            for src in sources:
                rs = [(t["source"], t["target"]) for t in tasks
                      if t["source"] == src and t["target"] in common]
                add(f"msl_{src}_common{len(common)}",
                    f"MSL 源 {src} 共同 {len(common)} 目标", rs)
    else:
        raise SealError(f"未知 dataset: {dataset}")
    return out


def make_scope_table(scopes_by_ds):
    rows = []
    for ds in DATASETS:
        for sc in scopes_by_ds.get(ds, []):
            rows.append({"dataset": ds, "scope": sc["scope"],
                         "scope_label": sc["scope_label"],
                         "is_primary": bool(sc["is_primary"]),
                         "n_tasks": int(sc["n_tasks"]),
                         "tasks": ";".join(f"{s}->{t}" for s, t in sc["tasks"])})
    return pd.DataFrame(rows)


def ordered_groups(spec, dataset):
    order = []
    for t in spec["tasks_by_dataset"][dataset]:
        for g in t["groups"]:
            if g not in order:
                order.append(g)
    return order


def ordered_groups_with_extras(spec, dataset, present):
    order = [g for g in ordered_groups(spec, dataset) if g in present]
    for g in R_GROUPS:
        if g in present and g not in order:
            order.append(g)
    return order


def _combine_reasons(values):
    reasons = sorted({str(v) for v in values if isinstance(v, str) and v})
    return "; ".join(reasons)


def build_machines(runs, spec):
    rows = []
    for ds in DATASETS:
        sub = runs[runs.dataset == ds] if not runs.empty else runs
        if sub.empty:
            continue
        for (src, tgt, group), d in sub.groupby(["source", "target", "group"], sort=False):
            row = {"dataset": ds, "source": src, "target": tgt, "group": group,
                   "is_branch_group": bool(group in BRANCH_GROUPS),
                   "is_duplicate_control": bool(group in R_GROUPS),
                   "n_expected_seeds": len(spec["seeds"]),
                   "n_valid_seeds": int(d["ap"].notna().sum())}
            row["seeds"] = ";".join(str(int(s)) for s in sorted(d.loc[d["ap"].notna(), "seed"].unique()))
            for col in METRICS:
                row[col] = float(d[col].mean()) if d[col].notna().any() else float("nan")
            row["threshold_mean"] = float(d["threshold"].mean()) if d["threshold"].notna().any() else float("nan")
            row["missing"] = _combine_reasons(d["missing"])
            rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["dataset", "source", "target", "group",
                                     "is_branch_group", "is_duplicate_control",
                                     "n_expected_seeds", "n_valid_seeds", "seeds",
                                     "best_f1", "macro_f1", "ap", "auroc",
                                     "threshold_mean", "missing"])
    return pd.DataFrame(rows)


def build_summary(machines, spec, scopes_by_ds, selected):
    rows = []
    for ds in DATASETS:
        if ds not in selected or ds not in scopes_by_ds or machines.empty:
            continue
        dm = machines[machines.dataset == ds]
        if dm.empty:
            continue
        groups = ordered_groups_with_extras(spec, ds, set(dm.group))
        for sc in scopes_by_ds[ds]:
            route_set = set(sc["tasks"])
            mask = np.array([((r.source, r.target) in route_set) for r in dm.itertuples()], dtype=bool)
            sub = dm[mask]
            for g in groups:
                sm = sub[sub.group == g]
                row = {"dataset": ds, "scope": sc["scope"],
                       "scope_label": sc["scope_label"],
                       "is_primary": bool(sc["is_primary"]), "group": g,
                       "is_branch_group": bool(g in BRANCH_GROUPS),
                       "is_duplicate_control": bool(g in R_GROUPS),
                       "n_expected_tasks": int(sc["n_tasks"]),
                       "n_tasks_present": int(len(sm)),
                       "n_valid_tasks": int(sm[METRICS].notna().all(axis=1).sum()) if len(sm) else 0}
                for col in METRICS:
                    vals = sm[col].dropna() if len(sm) else pd.Series(dtype=float)
                    row[col] = float(vals.mean()) if len(vals) else float("nan")
                    row["n_valid_tasks_" + col] = int(len(vals))
                rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["dataset", "scope", "scope_label", "is_primary",
                                     "group", "is_branch_group", "is_duplicate_control",
                                     "n_expected_tasks", "n_tasks_present", "n_valid_tasks",
                                     "best_f1", "macro_f1", "ap", "auroc"] +
                                    ["n_valid_tasks_" + m for m in METRICS])
    return pd.DataFrame(rows)

def build_diagnostics_summary(diag, spec, scopes_by_ds, selected):
    base_cols = ["dataset", "scope", "scope_label", "is_primary",
                 "group", "is_branch_group", "is_duplicate_control",
                 "n_expected_tasks", "n_tasks_present", "n_valid_tasks"] + DIAG_VALUE_FIELDS
    if diag.empty:
        return pd.DataFrame(columns=base_cols)
    seed_avg = diag.groupby(["dataset", "source", "target", "group"], as_index=False)[
        DIAG_VALUE_FIELDS].mean(numeric_only=True)
    key_cols = ["normal_all_mean", "anomaly_mean_percentile", "N_purity"]
    rows = []
    for ds in DATASETS:
        if ds not in selected or ds not in scopes_by_ds:
            continue
        da = seed_avg[seed_avg.dataset == ds]
        if da.empty:
            continue
        for sc in scopes_by_ds[ds]:
            route_set = set(sc["tasks"])
            mask = np.array([((r.source, r.target) in route_set) for r in da.itertuples()], dtype=bool)
            sub = da[mask]
            for g in ordered_groups_with_extras(spec, ds, set(da.group)):
                sg = sub[sub.group == g]
                row = {"dataset": ds, "scope": sc["scope"],
                       "scope_label": sc["scope_label"],
                       "is_primary": bool(sc["is_primary"]), "group": g,
                       "is_branch_group": bool(g in BRANCH_GROUPS),
                       "is_duplicate_control": bool(g in R_GROUPS),
                       "n_expected_tasks": int(sc["n_tasks"]),
                       "n_tasks_present": int(len(sg))}
                if len(sg):
                    row["n_valid_tasks"] = int(sg[key_cols].notna().any(axis=1).sum())
                else:
                    row["n_valid_tasks"] = 0
                for col in DIAG_VALUE_FIELDS:
                    vals = sg[col].dropna() if len(sg) else pd.Series(dtype=float)
                    row[col] = float(vals.mean()) if len(vals) else float("nan")
                rows.append(row)
    if not rows:
        return pd.DataFrame(columns=base_cols)
    return pd.DataFrame(rows)


def comparison_defs(available_groups):
    avail = set(available_groups)
    defs = []
    def add(cid, family, ctype, baseline, treatment, reference, terms, branch_controls=False):
        if not all(m in avail for _, m in terms):
            return
        terms2 = [(float(c), m) for c, m in terms]
        formula = " ".join(("+" if c > 0 else "-") + f"{abs(c):g}*{m}" for c, m in terms2)
        defs.append({"comparison_id": cid, "family": family,
                     "contrast_type": ctype, "baseline_type": baseline,
                     "treatment": treatment, "reference": reference,
                     "terms": terms2, "formula": formula,
                     "uses_branch_controls": bool(branch_controls)})
    add("main::00-Frozen", "mainline", "simple", "frozen", "00", "Frozen",
        [(1, "00"), (-1, "Frozen")])
    add("main::00-F0", "mainline", "simple", "mainline_control", "00", "F0",
        [(1, "00"), (-1, "F0")])
    add("main::A0-00", "mainline", "simple", "unprotected", "A0", "00",
        [(1, "A0"), (-1, "00")])
    add("main::S0-00", "mainline", "simple", "unprotected", "S0", "00",
        [(1, "S0"), (-1, "00")])
    if all(g in avail for g in BRANCH_GROUPS):
        add("branch::AR-A0", "branch_primary", "simple", "mainline_control", "AR", "A0",
            [(1, "AR"), (-1, "A0")], True)
        add("branch::SR-S0", "branch_primary", "simple", "mainline_control", "SR", "S0",
            [(1, "SR"), (-1, "S0")], True)
        add("branch::0R-00", "branch_primary", "simple", "unprotected", "0R", "00",
            [(1, "0R"), (-1, "00")], True)
        add("branch::AR-00", "branch_vs_unprotected", "simple", "unprotected", "AR", "00",
            [(1, "AR"), (-1, "00")], True)
        add("branch::SR-00", "branch_vs_unprotected", "simple", "unprotected", "SR", "00",
            [(1, "SR"), (-1, "00")], True)
        add("branch::AR-Ah", "branch_vs_half", "simple", "half_weight", "AR", "Ah",
            [(1, "AR"), (-1, "Ah")])
        add("branch::SR-Sh", "branch_vs_half", "simple", "half_weight", "SR", "Sh",
            [(1, "SR"), (-1, "Sh")])
        add("branch::AR-AC", "branch_vs_CE", "simple", "CE", "AR", "AC",
            [(1, "AR"), (-1, "AC")])
        add("branch::SR-SC", "branch_vs_CE", "simple", "CE", "SR", "SC",
            [(1, "SR"), (-1, "SC")])
        add("branch::0R-0C", "branch_vs_CE", "simple", "CE", "0R", "0C",
            [(1, "0R"), (-1, "0C")])
        add("branch::Ah-A0", "branch_control", "simple", "mainline_control", "Ah", "A0",
            [(1, "Ah"), (-1, "A0")], True)
        add("branch::Sh-S0", "branch_control", "simple", "mainline_control", "Sh", "S0",
            [(1, "Sh"), (-1, "S0")], True)
        add("branch::AC-A0", "branch_control", "simple", "mainline_control", "AC", "A0",
            [(1, "AC"), (-1, "A0")], True)
        add("branch::SC-S0", "branch_control", "simple", "mainline_control", "SC", "S0",
            [(1, "SC"), (-1, "S0")], True)
        add("branch::0C-00", "branch_control", "simple", "unprotected", "0C", "00",
            [(1, "0C"), (-1, "00")], True)
        add("interaction::(AR-A0)-(0R-00)", "branch_interaction", "interaction",
            "zero_interaction", "interaction", "zero",
            [(1, "AR"), (-1, "A0"), (-1, "0R"), (1, "00")], True)
        add("interaction::(SR-S0)-(0R-00)", "branch_interaction", "interaction",
            "zero_interaction", "interaction", "zero",
            [(1, "SR"), (-1, "S0"), (-1, "0R"), (1, "00")], True)
        add("interaction::(AC-A0)-(0C-00)", "branch_interaction", "interaction",
            "zero_interaction", "interaction", "zero",
            [(1, "AC"), (-1, "A0"), (-1, "0C"), (1, "00")], True)
        add("interaction::(SC-S0)-(0C-00)", "branch_interaction", "interaction",
            "zero_interaction", "interaction", "zero",
            [(1, "SC"), (-1, "S0"), (-1, "0C"), (1, "00")], True)
        add("interaction::(AR-AC)-(0R-0C)", "branch_interaction", "interaction",
            "zero_interaction", "interaction", "zero",
            [(1, "AR"), (-1, "AC"), (-1, "0R"), (1, "0C")], True)
        add("interaction::(SR-SC)-(0R-0C)", "branch_interaction", "interaction",
            "zero_interaction", "interaction", "zero",
            [(1, "SR"), (-1, "SC"), (-1, "0R"), (1, "0C")], True)
    return defs


def paired_stats_scope(delta, sc, defn, metric, dataset, seeds, route_idx):
    scope_routes = [tuple(r) for r in sorted(sc["tasks"])]
    idx = np.array([route_idx[r] for r in scope_routes], dtype=int)
    mat = delta[idx, :].copy() if len(idx) else np.empty((0, len(seeds)), dtype=float)
    finite = np.isfinite(mat)
    n_pairs = int(finite.sum())
    n_expected = len(scope_routes) * len(seeds)
    row = {
        "dataset": dataset, "scope": sc["scope"], "scope_label": sc["scope_label"],
        "is_primary": bool(sc["is_primary"]), "metric": metric,
        "comparison_id": defn["comparison_id"], "family": defn["family"],
        "contrast_type": defn["contrast_type"], "baseline_type": defn["baseline_type"],
        "treatment": defn["treatment"], "reference": defn["reference"],
        "terms": defn["formula"], "uses_branch_controls": bool(defn["uses_branch_controls"]),
        "n_tasks_expected": int(len(scope_routes)), "n_tasks_valid": 0,
        "n_pairs": n_pairs, "n_expected_pairs": int(n_expected),
        "n_missing_pairs": int(n_expected - n_pairs),
        "wins_tasks": 0, "ties_tasks": 0, "losses_tasks": 0,
        "wins_pairs": 0, "ties_pairs": 0, "losses_pairs": 0,
        "mean_delta": float("nan"), "median_delta": float("nan"),
        "seed_positive_count": 0, "seed_negative_count": 0, "seed_zero_count": 0,
        "seed_flip": False,
        "worst_task_delta": float("nan"), "worst_task_source": "",
        "worst_task_target": "", "worst_task_degradation": float("nan"),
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
    row["n_tasks_valid"] = int(len(machine))
    row["mean_delta"] = mean_delta
    row["median_delta"] = float(np.median(mat[finite]))
    row["wins_tasks"] = int((machine > TOL).sum())
    row["ties_tasks"] = int((np.abs(machine) <= TOL).sum())
    row["losses_tasks"] = int((machine < -TOL).sum())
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
    row["worst_task_delta"] = float(machine[worst_pos])
    row["worst_task_source"], row["worst_task_target"] = wsrc, wtgt
    row["worst_task_degradation"] = min(0.0, float(machine[worst_pos]))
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
            "excluded_target": route[1], "n_remaining_tasks": int(rem_n),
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
            "contrast_type": defn["contrast_type"], "baseline_type": defn["baseline_type"],
            "treatment": defn["treatment"], "reference": defn["reference"],
            "source": src, "target": tgt, "seed": int(seeds[int(si)]),
            "delta": float(mat[ti, si]),
        })
    return row, pairs, loos


def build_paired(frame, value_cols, spec, scopes_by_ds, selected):
    stats_rows, pair_rows, loo_rows = [], [], []
    for ds in DATASETS:
        if ds not in selected or ds not in scopes_by_ds:
            continue
        sub = frame[frame.dataset == ds] if not frame.empty else frame
        if sub.empty:
            continue
        present = ordered_groups_with_extras(spec, ds, set(sub["group"]))
        extra = sorted(set(sub["group"]) - set(present))
        if extra:
            present.extend(extra)
        defs = comparison_defs(present)
        if not defs:
            continue
        all_routes = sorted({(t["source"], t["target"]) for t in spec["tasks_by_dataset"][ds]})
        route_idx = {r: i for i, r in enumerate(all_routes)}
        seeds = spec["seeds"]
        seed_idx = {int(s): j for j, s in enumerate(seeds)}
        unit_groups = {}
        for rec in sub[["source", "target", "seed", "group"]].itertuples(index=False):
            src, tgt, seed, g = rec
            i = route_idx[(src, tgt)]
            j = seed_idx[int(seed)]
            unit_groups.setdefault((i, j), set()).add(g)
        for col in value_cols:
            mats = {g: np.full((len(all_routes), len(seeds)), np.nan, dtype=float)
                    for g in present}
            for rec in sub[["source", "target", "seed", "group", col]].itertuples(index=False):
                src, tgt, seed, g, val = rec
                i = route_idx[(src, tgt)]
                j = seed_idx[int(seed)]
                mats[g][i, j] = float(val) if val is not None and pd.notna(val) else float("nan")
            for defn in defs:
                delta = np.zeros((len(all_routes), len(seeds)), dtype=float)
                for coef, method in defn["terms"]:
                    if defn["uses_branch_controls"] and method in CONTROL_MAP:
                        arr = np.full_like(delta, np.nan)
                        rmethod = CONTROL_MAP[method]
                        for i in range(len(all_routes)):
                            for j in range(len(seeds)):
                                ug = unit_groups.get((i, j), set())
                                resolved = rmethod if rmethod in ug else method
                                if resolved in mats:
                                    arr[i, j] = mats[resolved][i, j]
                    else:
                        arr = mats.get(method)
                        if arr is None:
                            arr = np.full_like(delta, np.nan)
                    delta = delta + float(coef) * arr
                for sc in scopes_by_ds[ds]:
                    row, pairs, loos = paired_stats_scope(
                        delta, sc, defn, col, ds, seeds, route_idx)
                    stats_rows.append(row)
                    pair_rows.extend(pairs)
                    loo_rows.extend(loos)
    seed_cols = []
    for s in spec["seeds"]:
        seed_cols.extend([f"seed_{s}_mean", f"seed_{s}_n"])
    base_cols = ["dataset", "scope", "scope_label", "is_primary", "metric",
                 "comparison_id", "family", "contrast_type", "baseline_type",
                 "treatment", "reference", "terms", "uses_branch_controls",
                 "n_tasks_expected", "n_tasks_valid", "n_pairs", "n_expected_pairs",
                 "n_missing_pairs", "wins_tasks", "ties_tasks", "losses_tasks",
                 "wins_pairs", "ties_pairs", "losses_pairs", "mean_delta",
                 "median_delta", "seed_positive_count", "seed_negative_count",
                 "seed_zero_count", "seed_flip", "worst_task_delta",
                 "worst_task_source", "worst_task_target", "worst_task_degradation",
                 "worst_pair_delta", "worst_pair_source", "worst_pair_target",
                 "worst_pair_seed", "loo_min_mean", "loo_max_mean", "loo_n"] + seed_cols
    pair_cols = ["dataset", "scope", "metric", "comparison_id", "family",
                 "contrast_type", "baseline_type", "treatment", "reference",
                 "source", "target", "seed", "delta"]
    loo_cols = ["dataset", "scope", "metric", "comparison_id", "family",
                "contrast_type", "treatment", "reference", "excluded_source",
                "excluded_target", "n_remaining_tasks", "mean_delta_without",
                "delta_from_full"]
    paired = pd.DataFrame(stats_rows) if stats_rows else pd.DataFrame(columns=base_cols)
    pairs = pd.DataFrame(pair_rows) if pair_rows else pd.DataFrame(columns=pair_cols)
    loos = pd.DataFrame(loo_rows) if loo_rows else pd.DataFrame(columns=loo_cols)
    return paired, pairs, loos

def run(root, out=None, label_root="D:/Datasets/DACAD", datasets=None,
        check_seal_only=False, quiet=False):
    root = Path(root).resolve()
    out = Path(out).resolve() if out is not None else root / "analysis"
    if datasets is None:
        selected = list(DATASETS)
    else:
        requested = set(datasets)
        if not requested or not requested <= set(DATASETS):
            raise PlanError(f"未知数据集选择: {datasets}")
        selected = [d for d in DATASETS if d in requested]
    spec, verified, plan_sha = load_and_verify_seal(root)
    target_n = inspect_sealed_units(root, spec)
    if check_seal_only:
        if not quiet:
            n_tasks = len(spec["tasks"])
            n_seeds = len(spec["seeds"])
            print(f"SEAL OK: verified_files={len(verified)} tasks={n_tasks} seeds={n_seeds}")
        return {"check_seal_only": True, "verified_files": len(verified),
                "plan_sha256": plan_sha}
    out.mkdir(parents=True, exist_ok=True)
    unlock = {"schema": "ts21-unlock-v1", "unlocked_utc": time.time(),
              "seal_file": "seal.json",
              "seal_sha256": sha256_file(root / "seal.json"),
              "plan_sha256": plan_sha, "verified_files": len(verified),
              "labels_loaded_after_hash_verification": True}
    atomic_write_json(out / "unlock.json", unlock)
    labels_by_ds = {}
    for ds in selected:
        targets = {t["target"] for t in spec["tasks_by_dataset"][ds]}
        target_lengths = {target: int(target_n[(ds, target)] + WIN) for target in targets}
        labels_by_ds[ds] = load_dataset_labels(label_root, ds, target_lengths, spec)
    counts_list, runs_list, diag_list, index_list = [], [], [], []
    for ds in selected:
        res = evaluate_dataset(root, ds, spec, labels_by_ds[ds])
        counts_list.append(res["counts"])
        index_list.append(res["index_diagnostics"])
        runs_list.append(res["runs"])
        diag_list.append(res["diagnostics"])
    counts = pd.concat(counts_list, ignore_index=True) if counts_list else pd.DataFrame()
    index_diag = pd.concat(index_list, ignore_index=True) if index_list else pd.DataFrame()
    runs_full = pd.concat(runs_list, ignore_index=True) if runs_list else pd.DataFrame()
    diagnostics_full = pd.concat(diag_list, ignore_index=True) if diag_list else pd.DataFrame()
    # Optional 00r/A0r/S0r keys are controls only for branch paired contrasts;
    # they are not standalone methods in runs/machines/summary/diagnostics.
    runs = runs_full[~runs_full["group"].isin(R_GROUPS)].reset_index(drop=True) if not runs_full.empty else runs_full
    diagnostics = (diagnostics_full[~diagnostics_full["group"].isin(R_GROUPS)].reset_index(drop=True)
                   if not diagnostics_full.empty else diagnostics_full)
    machines = build_machines(runs, spec)
    scopes_by_ds = {ds: build_scopes(spec, ds) for ds in selected}
    scopes = make_scope_table(scopes_by_ds)
    summary = build_summary(machines, spec, scopes_by_ds, selected)
    diag_summary = build_diagnostics_summary(diagnostics, spec, scopes_by_ds, selected)
    paired, pairs, leaveout = build_paired(runs_full, METRICS, spec, scopes_by_ds, selected)
    diag_paired, diag_pairs, diag_leaveout = build_paired(
        diagnostics_full, DIAG_PAIR_FIELDS, spec, scopes_by_ds, selected)
    frames = {
        "counts.csv": counts,
        "scopes.csv": scopes,
        "runs.csv": runs,
        "machines.csv": machines,
        "summary.csv": summary,
        "paired.csv": paired,
        "pairs.csv": pairs,
        "leaveout.csv": leaveout,
        "diagnostics.csv": diagnostics,
        "diagnostics_summary.csv": diag_summary,
        "diagnostics_paired.csv": diag_paired,
        "diagnostics_pairs.csv": diag_pairs,
        "diagnostics_leaveout.csv": diag_leaveout,
        "index_diagnostics.csv": index_diag,
    }
    for name, df in frames.items():
        write_csv(df, out / name)
    validation = {
        "schema": "ts21-validation-v1", "generated_utc": time.time(),
        "root": ".", "plan_sha256": plan_sha,
        "seal_file": "seal.json",
        "seal_sha256": sha256_file(root / "seal.json"),
        "verified_files": len(verified),
        "selected_datasets": selected,
        "labels_loaded_after_hash_verification": True,
        "row_counts": {name: int(len(df)) for name, df in frames.items()},
        "outputs": list(frames.keys()) + ["unlock.json", "validation.json"],
    }
    atomic_write_json(out / "validation.json", validation)
    ctx = {"root": str(root), "out": str(out), "plan_sha256": plan_sha,
           "verified_files": len(verified), "selected_datasets": selected,
           "counts": counts, "scopes": scopes, "runs": runs,
           "machines": machines, "summary": summary, "paired": paired,
           "pairs": pairs, "leaveout": leaveout, "diagnostics": diagnostics,
           "runs_full": runs_full, "diagnostics_full": diagnostics_full,
           "diagnostics_summary": diag_summary, "diagnostics_paired": diag_paired,
           "diagnostics_pairs": diag_pairs, "diagnostics_leaveout": diag_leaveout,
           "index_diagnostics": index_diag, "validation": validation}
    if not quiet:
        for ds in selected:
            print(f"EVAL {ds}: runs={int((runs.dataset == ds).sum())} "
                  f"machines={int((machines.dataset == ds).sum())} "
                  f"summary={int((summary.dataset == ds).sum())}")
        print(f"WROTE {len(frames)} CSV files + unlock.json + validation.json -> {out}")
    return ctx


def build_arg_parser():
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="TS21 封存校验、封存后统计评价、配对对照与诊断")
    parser.add_argument("--root", default=str(default_root),
                        help="TS21 根目录（默认脚本上一级，即 experiments/TS21）")
    parser.add_argument("--out", default=None,
                        help="输出目录（默认 <root>/analysis）")
    parser.add_argument("--label-root", default="D:/Datasets/DACAD",
                        help="本地标签根目录（仅在全部封存哈希校验通过后读取）")
    parser.add_argument("--dataset", action="append", choices=DATASETS, default=None,
                        help="只处理指定数据集，可重复；缺省处理 SMD/Boiler/MSL")
    parser.add_argument("--check-seal", action="store_true",
                        help="只校验 seal.json 全部哈希与封存结构，不加载标签")
    parser.add_argument("--quiet", action="store_true", help="减少标准输出")
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    root = Path(args.root).resolve()
    try:
        run(root=root, out=args.out, label_root=args.label_root,
            datasets=args.dataset, check_seal_only=args.check_seal,
            quiet=args.quiet)
    except (SealError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

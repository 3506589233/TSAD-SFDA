#!/usr/bin/env python3
"""TS5_v2: blind/oracle training driver and independent snapshot reload checks.

Only run5.py is implemented here.  The recoverer itself lives in recovery.py and is
called exactly through recover(model, windows, ids, seed, out, steps=..., batch=...).

All files written by this driver stay below --root.  The blind phase never opens
whitelist/*.npy.  The oracle phase first verifies the complete blind phase seal and
only then reads whitelist/<machine>.npy.

The alignment loss deliberately follows TS2 ts2_core._sqdist / mmd2_torch numeric
order (Gram-matrix squared distances, clamp_min, per-sigma accumulation).  Reference
features are the source argument and the alignment-pool features are the target
argument.  U-side alignment draws remain the TS3 build_sampling alignment_orig_idx /
alignment_ref_idx streams for comparison with TS3; they are not TS2's uniform stream.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P = None
TS3Model = None
ROOT = None

PHASE_BLIND = "blind"
PHASE_ORACLE = "oracle"
PHASES = (PHASE_BLIND, PHASE_ORACLE)

GROUP_SPECS = {
    "UU": {"phase": PHASE_BLIND, "reference": "U", "alignment": "U"},
    "NU": {"phase": PHASE_ORACLE, "reference": "N", "alignment": "U"},
    "NN": {"phase": PHASE_ORACLE, "reference": "N", "alignment": "N"},
    "UN": {"phase": PHASE_ORACLE, "reference": "U", "alignment": "N"},
    "RawNU": {"phase": PHASE_ORACLE, "reference": "RawN", "alignment": "U"},
    "RawNN": {"phase": PHASE_ORACLE, "reference": "RawN", "alignment": "N"},
}
BLIND_GROUPS = ("UU",)
ORACLE_GROUPS = ("NU", "NN", "UN", "RawNU", "RawNN")
GROUP_ORDER = ("UU", "NU", "NN", "UN", "RawNU", "RawNN")

RUN_SEAL = "run_seal.json"
PHASE_SEAL = "PHASE_SEAL.json"
UNIT_NORM_TOL = 5e-5
RELOAD_PROB_TOL = 1e-5
RECOVERY_FILE_TOL = 1e-6
TS2_SIGMAS = (0.25, 0.5, 1.0, 2.0)

GROUP_STREAM = {
    ("U", "align"): {"name": "U_alignment", "index_key": "alignment_orig_idx", "start_key": "u_orig_start"},
    ("U", "ref"): {"name": "U_reference", "index_key": "alignment_ref_idx", "start_key": "u_ref_start"},
    ("N", "align"): {"name": "N_alignment", "index_key": "n_orig_idx", "start_key": "n_orig_start"},
    ("N", "ref"): {"name": "N_reference", "index_key": "n_ref_idx", "start_key": "n_ref_start"},
    ("RawN", "ref"): {"name": "RawN_reference", "index_key": "n_ref_idx", "start_key": "n_ref_start"},
}


# ---------------------------------------------------------------------------
# small IO / digest / model helpers


def phase_groups(phase):
    if phase == PHASE_BLIND:
        return BLIND_GROUPS
    if phase == PHASE_ORACLE:
        return ORACLE_GROUPS
    raise ValueError("unknown phase: " + str(phase))


def phase_dir(root, phase):
    return Path(root) / phase


def run_dir_of(root, phase, machine, seed):
    return phase_dir(root, phase) / str(machine) / ("seed%d" % int(seed))


def sha_path_for(json_path):
    json_path = Path(json_path)
    return json_path.with_name(json_path.stem + ".sha256")


def atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path, obj):
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def write_jsonl(path, rows):
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in rows)
    atomic_write_bytes(path, text.encode("utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def atomic_npy(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, np.ascontiguousarray(arr), allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def torch_load_compat(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def array_sha(a):
    return P.array_sha256(np.ascontiguousarray(a))


def arr_meta(a):
    a = np.asarray(a)
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "sha256": array_sha(a),
        "min": int(a.min()) if a.size else None,
        "max": int(a.max()) if a.size else None,
        "n_unique": int(np.unique(a).size) if a.size else 0,
    }


def file_entry(base, rel):
    p = Path(base) / rel
    return {"path": str(rel), "sha256": P.file_sha256(p), "bytes": p.stat().st_size}


def canonical_equal(a, b):
    return P.canonical_json_bytes(a) == P.canonical_json_bytes(b)


def unit_norm_max_abs_error(arr, chunk=4096):
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError("feature array must be 2-D")
    out = 0.0
    for s in range(0, int(arr.shape[0]), int(chunk)):
        c = np.asarray(arr[s:s + int(chunk)], dtype=np.float64)
        if not np.isfinite(c).all():
            return float("inf")
        nrm = np.sqrt(np.einsum("ij,ij->i", c, c))
        out = max(out, float(np.max(np.abs(nrm - 1.0))))
    return out


def validate_feature_array(arr, label, tol=UNIT_NORM_TOL):
    arr = np.asarray(arr)
    if arr.ndim != 2 or arr.dtype != np.float32:
        raise ValueError("%s must be float32 2-D, got %s %s" % (label, arr.shape, arr.dtype))
    if arr.size == 0:
        raise ValueError("%s is empty" % label)
    err = unit_norm_max_abs_error(arr)
    if not np.isfinite(err) or err > tol:
        raise ValueError("%s is not L2-unit (max |norm-1|=%.9g)" % (label, err))
    return float(err)


def bootstrap(root):
    global P, TS3Model, ROOT
    root = Path(root).resolve()
    ROOT = root
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    P = importlib.import_module("ts3_protocol")
    TS3Model = importlib.import_module("ts3_model")
    return P, TS3Model


def load_s1_state(root, protocol, seed):
    e = protocol["s1"][str(int(seed))]
    path = (Path(root) / e["state_dict_path"]).resolve()
    try:
        path.relative_to(Path(root).resolve())
    except ValueError:
        raise ValueError("S1 path escapes root")
    if not path.is_file() or path.stat().st_size != int(e["state_dict_bytes"]):
        raise ValueError("S1 file missing or size mismatch: " + str(path))
    if P.file_sha256(path) != e["state_dict_sha256"]:
        raise ValueError("S1 file sha256 mismatch: " + str(path))
    sd = P.load_state_dict_file(path)
    if P.state_dict_digest(sd) != e["state_dict_digest"]:
        raise ValueError("S1 state_dict digest mismatch")
    return sd


def load_target_windows(root, protocol, machine):
    e = protocol["targets"][machine]
    path = (Path(root) / e["path"]).resolve()
    try:
        path.relative_to(Path(root).resolve())
    except ValueError:
        raise ValueError("target path escapes root")
    if not path.is_file() or path.stat().st_size != int(e["bytes"]):
        raise ValueError("target file missing/size mismatch: " + str(path))
    if P.file_sha256(path) != e["sha256"]:
        raise ValueError("target file sha256 mismatch: " + str(path))
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(a.shape) != list(e["shape"]) or str(a.dtype) != str(e["dtype"]):
        raise ValueError("target dtype/shape mismatch: " + machine)
    del a
    w = np.asarray(P.target_windows(root, protocol, machine), dtype=np.float32)
    if w.ndim != 3 or w.shape[1:] != (int(P.WINDOW), int(protocol["model"]["temporal_conv"]["num_inputs"])):
        raise ValueError("unexpected window shape: %r" % (w.shape,))
    if not np.isfinite(w).all():
        raise FloatingPointError("non-finite standardized target windows")
    return np.ascontiguousarray(w)


def make_s1_model(protocol, s1_sd, device):
    m = TS3Model.build_model(protocol)
    m.load_state_dict(s1_sd, strict=True)
    m = m.to(device)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@torch.no_grad()
def infer_full_windows(model, windows, device, batch_size):
    """Unmasked full-window inference from a model that stays in eval mode."""
    if torch.is_tensor(windows):
        n = int(windows.shape[0])
    else:
        n = int(windows.shape[0])
    d = int(model.classifier.in_features)
    logits = np.empty((n, 2), dtype=np.float32)
    feats = np.empty((n, d), dtype=np.float32)
    was_training = model.training
    model.eval()
    try:
        for s in range(0, n, int(batch_size)):
            e = min(n, s + int(batch_size))
            if torch.is_tensor(windows):
                xb = windows[s:e].to(device=device, dtype=torch.float32)
            else:
                xb = torch.from_numpy(np.ascontiguousarray(windows[s:e])).to(device)
            if not xb.is_contiguous():
                xb = xb.contiguous()
            f = model.encode(xb)
            l = model.classifier(f)
            if not torch.isfinite(f).all():
                raise FloatingPointError("non-finite full-window encoder features")
            if not torch.isfinite(l).all():
                raise FloatingPointError("non-finite full-window logits")
            feats[s:e] = f.detach().to("cpu", dtype=torch.float32).numpy()
            logits[s:e] = l.detach().to("cpu", dtype=torch.float32).numpy()
    finally:
        if was_training:
            model.train()
    return logits, feats


def probability_from_logits(logits):
    t = torch.from_numpy(np.ascontiguousarray(logits, dtype=np.float32))
    p = torch.softmax(t, dim=1)[:, 1].numpy().astype(np.float32, copy=False)
    return np.ascontiguousarray(p)


# ---------------------------------------------------------------------------
# Exact TS2 alignment numeric order


def _sqdist(a, b):
    d = (a * a).sum(dim=1, keepdim=True) + (b * b).sum(dim=1).unsqueeze(0) - 2.0 * a @ b.t()
    return d.clamp_min_(0.0)


def mmd2_torch(source_features, target_features, sigmas=TS2_SIGMAS):
    """TS2 ts2_core.mmd2_torch copied numeric order (biased, diagonal included)."""
    total = 0.0
    for sig in sigmas:
        denom = 2.0 * float(sig) * float(sig)
        kss = torch.exp(-_sqdist(source_features, source_features) / denom)
        ktt = torch.exp(-_sqdist(target_features, target_features) / denom)
        kst = torch.exp(-_sqdist(source_features, target_features) / denom)
        total = total + kss.mean() + ktt.mean() - 2.0 * kst.mean()
    return total / float(len(sigmas))


def mmd2_ts2_with_terms(source_features, target_features, sigmas=TS2_SIGMAS):
    """Same order as TS2 mmd2_torch, plus detached per-sigma terms for logs."""
    total = 0.0
    terms = {}
    for sig in sigmas:
        denom = 2.0 * float(sig) * float(sig)
        kss = torch.exp(-_sqdist(source_features, source_features) / denom)
        ktt = torch.exp(-_sqdist(target_features, target_features) / denom)
        kst = torch.exp(-_sqdist(source_features, target_features) / denom)
        term = kss.mean() + ktt.mean() - 2.0 * kst.mean()
        total = total + term
        terms[float(sig)] = term
    return total / float(len(sigmas)), terms


# ---------------------------------------------------------------------------
# settings / sampling


def make_settings(protocol):
    al = protocol["alignment"]
    mmd = al["mmd"]
    opt = al["optimizer"]
    rec = protocol["recovery"]
    steps = int(al["steps"])
    batch = int(al["batch_size"])
    if steps <= 0 or batch <= 0:
        raise ValueError("non-positive alignment steps/batch")
    snaps = [int(x) for x in al["snapshots"]]
    snap_steps = tuple(x for x in snaps if x > 0)
    if not snap_steps or len(set(snap_steps)) != len(snap_steps) or max(snap_steps) != steps:
        raise ValueError("snapshots must contain distinct positive steps ending at steps")
    sigmas = [float(x) for x in mmd["sigmas"]]
    if len(sigmas) != 4 or any((not np.isfinite(s)) or s <= 0 for s in sigmas):
        raise ValueError("TS2 alignment requires four positive sigmas")
    if mmd.get("include_diagonal") is not True:
        raise ValueError("TS2 MMD includes the diagonal; profile does not")
    if str(opt.get("name", "")).lower() != "adam":
        raise ValueError("TS2 optimizer must be Adam")
    lr = float(opt["lr"])
    betas = [float(opt["betas"][0]), float(opt["betas"][1])]
    eps = float(opt["eps"])
    wd = float(opt["weight_decay"])
    if lr <= 0 or wd != 0.0:
        raise ValueError("TS2 alignment requires Adam lr>0 and weight_decay=0")
    rsteps = int(rec["steps"])
    rbatch = int(rec["batch_size"])
    settings = {
        "steps": steps,
        "batch_size": batch,
        "snapshots_declared": snaps,
        "snapshot_steps": list(snap_steps),
        "sigmas": sigmas,
        "include_diagonal": True,
        "sigma_weighting": "equal_mean_over_sigmas",
        "optimizer": {"name": "Adam", "lr": lr, "betas": betas, "eps": eps,
                      "weight_decay": wd, "amsgrad": False},
        "recovery_steps": rsteps,
        "recovery_batch_size": rbatch,
        "eval_batch_size": int(protocol.get("eval_batch_size", 512)),
        "window_length": int(P.WINDOW),
        "mmd_impl": "TS2 ts2_core._sqdist + mmd2_torch numeric order (a @ b.t(), clamp_min_, per-kernel accumulation)",
        "mmd_argument_order": "source/reference features first; target/alignment-pool features second",
        "u_sampling": "TS3 build_sampling alignment_orig_idx / alignment_ref_idx",
        "u_sampling_difference_from_ts2": "TS2 uniform RNG batches are not used for U; TS5 U batches are the original TS3 two alignment streams for TS3 comparison",
        "n_sampling": "independent deterministic PCG64 streams (ts5-n-sampling-v1|machine|seed|orig/ref)",
    }
    settings["canonical_ts2_contract"] = bool(
        steps == 200 and batch == 128 and list(snap_steps) == [50, 200]
        and sigmas == list(TS2_SIGMAS) and lr == 1e-5 and wd == 0.0
        and betas == [0.9, 0.999] and eps == 1e-8)
    return settings


def _seed_words32(material):
    h = hashlib.sha256(material.encode("utf-8")).digest()
    if len(h) < 32:
        raise AssertionError("short sha256")
    return [int.from_bytes(h[i * 4:(i + 1) * 4], "little") for i in range(8)]


def build_n_sampling(n_pool, machine, seed, steps, batch):
    n_pool = int(n_pool)
    if n_pool <= 0:
        raise ValueError("N pool must be non-empty")
    arrays = {}
    meta = {}
    for side in ("orig", "ref"):
        material = "ts5-n-sampling-v1|%s|%d|%s" % (machine, int(seed), side)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(_seed_words32(material))))
        idx = rng.integers(0, n_pool, size=(int(steps), int(batch)), dtype=np.int32)
        key = "n_%s_idx" % side
        arrays[key] = np.ascontiguousarray(idx, dtype=np.int32)
        meta[key] = {"seed_material": material,
                     "seed_material_sha256": hashlib.sha256(material.encode("utf-8")).hexdigest(),
                     "dtype": "int32", "shape": [int(steps), int(batch)],
                     "sha256": array_sha(arrays[key]),
                     "uniform_with_replacement": True}
    return arrays, meta


def _ts3_alignment_arrays(n_windows, machine, seed, protocol, settings):
    s = P.build_sampling(int(n_windows), str(machine), int(seed), protocol)
    P.validate_sampling(s, int(n_windows), protocol)
    u_orig = np.ascontiguousarray(s["alignment_orig_idx"], dtype=np.int32)
    u_ref = np.ascontiguousarray(s["alignment_ref_idx"], dtype=np.int32)
    if u_orig.shape != (settings["steps"], settings["batch_size"]) or u_ref.shape != u_orig.shape:
        raise ValueError("TS3 alignment stream shape mismatch")
    if int(u_orig.min()) < 0 or int(u_orig.max()) >= n_windows:
        raise ValueError("TS3 alignment_orig_idx out of range")
    if int(u_ref.min()) < 0 or int(u_ref.max()) >= n_windows:
        raise ValueError("TS3 alignment_ref_idx out of range")
    material = "ts3-sampling-v1|%s|%d" % (str(machine), int(seed))
    return u_orig, u_ref, {
        "seed_material": material,
        "seed_material_sha256": hashlib.sha256(material.encode("utf-8")).hexdigest(),
    }


def build_sampling_arrays(protocol, machine, seed, n_windows, settings, n_starts=None,
                          blind_npz_path=None):
    """Return all sampling arrays.

    n_starts is None for blind (U is the whole window pool).  For oracle it is the
    sorted whitelist start vector.  U-side arrays are the exact TS3 alignment arrays.
    """
    n_windows = int(n_windows)
    if n_starts is None:
        if blind_npz_path is not None:
            raise ValueError("blind sampling cannot reuse blind itself")
        u_orig, u_ref, u_source = _ts3_alignment_arrays(n_windows, machine, seed, protocol, settings)
    else:
        n_starts = np.ascontiguousarray(np.asarray(n_starts, dtype=np.int64).reshape(-1), dtype=np.int64)
        if len(n_starts) <= 0 or np.any(np.diff(n_starts) <= 0):
            raise ValueError("N starts must be non-empty strictly ascending int64")
        if int(n_starts[0]) < 0 or int(n_starts[-1]) >= n_windows:
            raise ValueError("N starts out of range")
        u_orig, u_ref, u_source = _ts3_alignment_arrays(n_windows, machine, seed, protocol, settings)
        if blind_npz_path is not None:
            with np.load(blind_npz_path, allow_pickle=False) as bz:
                bo = np.asarray(bz["alignment_orig_idx"], dtype=np.int32)
                br = np.asarray(bz["alignment_ref_idx"], dtype=np.int32)
            if not np.array_equal(bo, u_orig) or not np.array_equal(br, u_ref):
                raise ValueError("blind U alignment arrays differ from TS3 build_sampling")
            # Bytes reconstructed from the sealed blind arrays; equality was checked above.
            u_orig = np.ascontiguousarray(bo, dtype=np.int32)
            u_ref = np.ascontiguousarray(br, dtype=np.int32)
            u_source["reused_from_blind_sampling"] = True
        else:
            u_source["reused_from_blind_sampling"] = False
    u_source["arrays"] = {
        "alignment_orig_idx": arr_meta(u_orig),
        "alignment_ref_idx": arr_meta(u_ref),
    }
    arrays = {
        "alignment_orig_idx": u_orig,
        "alignment_ref_idx": u_ref,
        "u_orig_idx": np.ascontiguousarray(u_orig, dtype=np.int32),
        "u_ref_idx": np.ascontiguousarray(u_ref, dtype=np.int32),
        "u_orig_start": np.ascontiguousarray(u_orig.astype(np.int64)),
        "u_ref_start": np.ascontiguousarray(u_ref.astype(np.int64)),
    }
    n_source = None
    if n_starts is not None:
        n_arrays, n_meta = build_n_sampling(len(n_starts), machine, seed, settings["steps"], settings["batch_size"])
        arrays.update(n_arrays)
        arrays["n_orig_start"] = np.ascontiguousarray(n_starts[n_arrays["n_orig_idx"].astype(np.int64)], dtype=np.int64)
        arrays["n_ref_start"] = np.ascontiguousarray(n_starts[n_arrays["n_ref_idx"].astype(np.int64)], dtype=np.int64)
        arrays["n_starts"] = np.ascontiguousarray(n_starts, dtype=np.int64)
        n_source = {"generator": "numpy.random.Generator(PCG64(SeedSequence(sha256 words)))",
                    "uniform_with_replacement": True,
                    "shared_n_ref_stream_for_RawN": True,
                    "arrays": n_meta,
                    "n_pool": int(len(n_starts))}
    return arrays, u_source, n_source


def make_sampling_manifest(phase, machine, seed, n_windows, arrays, u_source, n_source,
                           settings, n_starts, blind_sampling_file_sha=None):
    required_stream_names = set()
    for g, sp in GROUP_SPECS.items():
        if sp["phase"] != phase:
            continue
        required_stream_names.add(GROUP_STREAM[(sp["alignment"], "align")]["name"])
        required_stream_names.add(GROUP_STREAM[(sp["reference"], "ref")]["name"])
    stream_desc = {}
    for key, d in GROUP_STREAM.items():
        if d["name"] not in required_stream_names:
            continue
        if d["index_key"] not in arrays or d["start_key"] not in arrays:
            raise ValueError("required sampling stream is missing for phase %s: %s" % (phase, d["name"]))
        stream_desc[d["name"]] = {
            "pool": ("U" if key[0] == "U" else ("N" if key[0] == "N" else "RawN")),
            "role": ("alignment" if key[1] == "align" else "reference"),
            "index_key": d["index_key"], "start_key": d["start_key"],
            "array_sha256": array_sha(arrays[d["index_key"]]),
            "start_sha256": array_sha(arrays[d["start_key"]]),
        }
    if "RawN_reference" in stream_desc:
        stream_desc["RawN_reference"]["shared_index_stream_with"] = "N_reference"
    group_map = {}
    for g, sp in GROUP_SPECS.items():
        if sp["phase"] != phase:
            continue
        rk = sp["reference"]
        rs = GROUP_STREAM[(rk, "ref")]
        akey = GROUP_STREAM[(sp["alignment"], "align")]
        group_map[g] = {"reference_stream": rs["name"], "alignment_stream": akey["name"],
                        "reference_kind": ("recovered_U" if rk == "U" else
                                           ("recovered_N" if rk == "N" else "raw_frozen_N_feature")),
                        "reference_index_key": rs["index_key"], "alignment_index_key": akey["index_key"]}
    man = {
        "schema": "ts5-v2-sampling-manifest-v1",
        "phase": phase, "machine": str(machine), "seed": int(seed),
        "n_windows": int(n_windows), "steps": int(settings["steps"]),
        "batch_size": int(settings["batch_size"]),
        "replacement": True,
        "u_source": u_source,
        "n_source": n_source,
        "n_starts": None if n_starts is None else {
            "dtype": "int64", "shape": [int(len(n_starts))],
            "sha256": array_sha(n_starts),
            "first": int(n_starts[0]), "last": int(n_starts[-1]), "strictly_ascending": True},
        "streams": stream_desc,
        "groups": group_map,
        "shared_stream_rule": "same side and same role share one index stream; N and RawN share n_ref_idx window-for-window",
        "arrays": {k: arr_meta(arrays[k]) for k in sorted(arrays)},
        "ts3_u_sampling_note": "U batches use TS3 build_sampling alignment_orig_idx / alignment_ref_idx unchanged; they differ from TS2 uniform batches",
    }
    if blind_sampling_file_sha is not None:
        man["blind_sampling_file_sha256"] = blind_sampling_file_sha
    return man


def make_run_config(phase, protocol, protocol_sha, machine, seed, settings, sampling_file_sha,
                    sampling_manifest_sha, phase_seal_sha=None, blind_run_seal_sha=None,
                    whitelist_entry=None):
    specs = {}
    for g in phase_groups(phase):
        sp = dict(GROUP_SPECS[g])
        specs[g] = sp
    cfg = {
        "schema": "ts5-v2-run-config-v1",
        "phase": phase, "machine": str(machine), "seed": int(seed),
        "protocol_sha256": protocol_sha,
        "groups": list(phase_groups(phase)),
        "group_specs": specs,
        "group_order": list(GROUP_ORDER),
        "settings": settings,
        "n_windows": int(protocol["targets"][machine]["shape"][0]) - int(P.WINDOW),
        "sampling_file": "sampling.npz",
        "sampling_file_sha256": sampling_file_sha,
        "sampling_manifest": "logs/sampling.json",
        "sampling_manifest_sha256": sampling_manifest_sha,
        "reference_resolution": {
            "U": "recover(all-window U) reference frozen after blind; UN in oracle reuses blind",
            "N": "recover(whitelist N, once) reference frozen in the oracle run",
            "RawN": "blind frozen A_features at N starts; shares n_ref_idx with N",
        },
        "phase_dependencies": {},
        "notes": [
            "TS2 alignment: exact _sqdist Gram-matrix order; reference passed first, target second",
            "U alignment batches: TS3 build_sampling streams (for TS3 comparison), not TS2 uniform batches",
            "initial model is a fresh strict reload of pure S1; eval mode; only encoder requires grad",
        ],
    }
    if phase == PHASE_ORACLE:
        cfg["phase_dependencies"] = {
            "blind_phase_seal_sha256": phase_seal_sha,
            "blind_run_seal_sha256": blind_run_seal_sha,
            "blind_A_cache": "blind/%s/seed%d/A_features.npy" % (machine, int(seed)),
            "blind_U_reference": "blind/%s/seed%d/recovery/ref.npy" % (machine, int(seed)),
        }
        if whitelist_entry is not None:
            cfg["whitelist"] = dict(whitelist_entry)
    return cfg


# ---------------------------------------------------------------------------
# frozen A cache, recoverer call and evidence validation


def _frozen_state_digest(model):
    return P.state_dict_digest({k: v.detach().cpu() for k, v in model.state_dict().items()})


def _array_entry(run_dir, path, arr):
    path = Path(run_dir) / path
    return {
        "path": path.name if path.parent == Path(run_dir) else path.relative_to(run_dir).as_posix(),
        "sha256": P.file_sha256(path),
        "array_sha256": P.array_sha256(np.ascontiguousarray(arr)),
        "bytes": path.stat().st_size,
        "shape": list(np.asarray(arr).shape),
        "dtype": str(np.asarray(arr).dtype),
    }


def compute_a_cache(run_dir, protocol, protocol_sha, machine, seed, frozen_model,
                    windows_gpu, device, settings, s1_sd):
    """Unmasked frozen-S1 full-window features and probabilities, saved before recover."""
    n = int(windows_gpu.shape[0])
    d = int(frozen_model.classifier.in_features)
    t0 = time.perf_counter()
    logits, feats = infer_full_windows(frozen_model, windows_gpu, device, settings["eval_batch_size"])
    prob = probability_from_logits(logits)
    sec = float(time.perf_counter() - t0)
    if feats.shape != (n, d) or prob.shape != (n,):
        raise ValueError("A cache output shape mismatch")
    if not np.isfinite(prob).all() or float(prob.min()) < 0.0 or float(prob.max()) > 1.0:
        raise ValueError("A probability not finite in [0,1]")
    feat_err = validate_feature_array(feats, "A_features")
    starts = np.arange(n, dtype=np.int64)
    paths = {"A_features": "A_features.npy", "A_probability": "A_probability.npy",
             "A_starts": "A_starts.npy"}
    atomic_npy(Path(run_dir) / paths["A_features"], feats)
    atomic_npy(Path(run_dir) / paths["A_probability"], prob)
    atomic_npy(Path(run_dir) / paths["A_starts"], starts)
    meta = {
        "schema": "ts5-v2-A-cache-v1",
        "phase": PHASE_BLIND, "machine": str(machine), "seed": int(seed),
        "protocol_sha256": protocol_sha,
        "n_windows": n, "feature_dim": d,
        "source": "frozen S1 eval, unmasked original full-window inference over every window",
        "model_mode": "eval", "frozen": True,
        "s1_state_dict_digest": P.state_dict_digest(s1_sd),
        "s1_state_dict_sha256": protocol["s1"][str(int(seed))]["state_dict_sha256"],
        "s1_file": protocol["s1"][str(int(seed))]["state_dict_path"],
        "inference_batch_size": int(settings["eval_batch_size"]),
        "arrays": {
            k: _array_entry(run_dir, v, {"A_features": feats, "A_probability": prob,
                                         "A_starts": starts}[k])
            for k, v in paths.items()
        },
        "feature_unit_norm_max_abs_error": feat_err,
        "feature_unit_norm_tolerance": UNIT_NORM_TOL,
        "probability_min": float(prob.min()), "probability_max": float(prob.max()),
        "probability_finite": True,
        "timing_seconds": sec,
    }
    write_json(Path(run_dir) / "evidence" / "A.json", meta)
    return meta


def validate_a_evidence(run_dir, protocol, machine, seed, n_windows, settings):
    run_dir = Path(run_dir)
    ev = read_json(run_dir / "evidence" / "A.json")
    if ev.get("schema") != "ts5-v2-A-cache-v1" or ev.get("phase") != PHASE_BLIND:
        raise ValueError("bad A cache evidence schema")
    if str(ev.get("machine")) != str(machine) or int(ev.get("seed", -1)) != int(seed):
        raise ValueError("A cache machine/seed mismatch")
    if int(ev.get("n_windows", -1)) != int(n_windows) or ev.get("frozen") is not True:
        raise ValueError("A cache n/frozen mismatch")
    if ev.get("s1_state_dict_digest") != protocol["s1"][str(int(seed))]["state_dict_digest"]:
        raise ValueError("A cache S1 digest mismatch")
    expected = {"A_features": "A_features.npy", "A_probability": "A_probability.npy",
                "A_starts": "A_starts.npy"}
    if set(ev.get("arrays", {})) != set(expected):
        raise ValueError("A cache array set mismatch")
    for k, name in expected.items():
        e = ev["arrays"][k]
        if e.get("path") != name:
            raise ValueError("A cache array path mismatch")
        p = run_dir / name
        if not p.is_file() or p.stat().st_size != int(e["bytes"]):
            raise ValueError("A cache file missing/size mismatch: " + name)
        if P.file_sha256(p) != e["sha256"]:
            raise ValueError("A cache file sha mismatch: " + name)
        a = np.load(p, allow_pickle=False)
        if list(a.shape) != list(e["shape"]) or str(a.dtype) != e["dtype"]:
            raise ValueError("A cache dtype/shape mismatch: " + name)
        if P.array_sha256(np.ascontiguousarray(a)) != e["array_sha256"]:
            raise ValueError("A cache array sha mismatch: " + name)
        if k == "A_features" and a.shape != (int(n_windows), int(a.shape[1])):
            raise ValueError("A feature shape mismatch")
        if k == "A_probability":
            if a.shape != (int(n_windows),) or not np.isfinite(a).all():
                raise ValueError("A probability invalid")
            if float(a.min()) < 0.0 or float(a.max()) > 1.0:
                raise ValueError("A probability out of [0,1]")
        if k == "A_starts" and not np.array_equal(a, np.arange(int(n_windows), dtype=np.int64)):
            raise ValueError("A starts mismatch")
    if ev.get("feature_unit_norm_max_abs_error") is None or ev.get("feature_unit_norm_max_abs_error") > UNIT_NORM_TOL:
        raise ValueError("A feature unit norm evidence failed")
    return ev


def import_recovery_module(root):
    root = Path(root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    rp = root / "recovery.py"
    if rp.is_file():
        spec = importlib.util.spec_from_file_location("recovery", str(rp))
        if spec is None or spec.loader is None:
            raise ImportError("cannot load recovery.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["recovery"] = mod
        spec.loader.exec_module(mod)
        if not hasattr(mod, "recover"):
            raise ImportError("recovery.py has no recover()")
        return mod, rp
    mod = importlib.import_module("recovery")
    return mod, Path(mod.__file__).resolve()


def _sync_device(device):
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _recovery_files(out_dir):
    out_dir = Path(out_dir)
    rels = P.list_relative_files(out_dir)
    entries = []
    for rel in rels:
        e = file_entry(out_dir, rel)
        e["path"] = "recovery/" + rel
        entries.append(e)
    return sorted(entries, key=lambda x: x["path"])


def call_recover_and_save_evidence(root, run_dir, phase, machine, seed, ids, windows_gpu,
                                   device, model, settings, s1_digest):
    """The single recover() call for this phase/run; validates the returned contract."""
    run_dir = Path(run_dir)
    ids = np.ascontiguousarray(np.asarray(ids, dtype=np.int64).reshape(-1), dtype=np.int64)
    if ids.ndim != 1 or ids.size == 0 or (ids.size > 1 and np.any(np.diff(ids) <= 0)):
        raise ValueError("recover ids must be non-empty strictly ascending")
    if not torch.is_tensor(windows_gpu) or windows_gpu.dtype != torch.float32:
        raise ValueError("recover windows must be a float32 torch tensor")
    if windows_gpu.ndim != 3 or windows_gpu.device.type != torch.device(device).type:
        raise ValueError("recover windows must be [Nw,100,38] on the model device")
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("recover model must be frozen eval")
    if _frozen_state_digest(model) != s1_digest:
        raise ValueError("recover model is not pure frozen S1")
    rec_mod, rec_path = import_recovery_module(root)
    out = run_dir / "recovery"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with torch.enable_grad():
        ref = rec_mod.recover(model, windows_gpu, ids, int(seed), out,
                               steps=int(settings["recovery_steps"]),
                               batch=int(settings["recovery_batch_size"]))
    seconds = float(time.perf_counter() - t0)
    _sync_device(device)
    if _frozen_state_digest(model) != s1_digest:
        raise ValueError("recover changed the frozen S1 model state")
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("recover changed frozen eval/requires_grad state")
    if not torch.is_tensor(ref):
        raise TypeError("recover must return a torch.Tensor")
    if ref.ndim != 2 or int(ref.shape[0]) != int(len(ids)):
        raise ValueError("recover return shape mismatch")
    d = int(model.classifier.in_features)
    if int(ref.shape[1]) != d:
        raise ValueError("recover feature dimension mismatch: %s vs %d" % (tuple(ref.shape), d))
    if ref.dtype != torch.float32:
        raise ValueError("recover return must be float32")
    if ref.device.type != torch.device(device).type:
        raise ValueError("recover return device mismatch")
    if ref.requires_grad or ref.grad_fn is not None:
        raise ValueError("recover return must be detached")
    ref_cpu = ref.detach().to("cpu", dtype=torch.float32).contiguous()
    arr = np.ascontiguousarray(ref_cpu.numpy())
    if not np.isfinite(arr).all():
        raise FloatingPointError("recover returned non-finite features")
    norm_err = unit_norm_max_abs_error(arr)
    if not np.isfinite(norm_err) or norm_err > UNIT_NORM_TOL:
        raise ValueError("recover features not L2-unit: %r" % norm_err)
    ref_path = out / "ref.npy"
    if not ref_path.is_file():
        raise FileNotFoundError("recover did not save out/ref.npy")
    saved = np.load(ref_path, allow_pickle=False)
    if saved.dtype != np.float32 or list(saved.shape) != list(arr.shape):
        raise ValueError("recovery/ref.npy dtype/shape mismatch")
    if not np.isfinite(saved).all():
        raise FloatingPointError("recovery/ref.npy has non-finite values")
    diff = float(np.max(np.abs(arr.astype(np.float64) - saved.astype(np.float64))))
    if not np.isfinite(diff) or diff > RECOVERY_FILE_TOL:
        raise ValueError("recover return differs from out/ref.npy: max_abs_diff=%r" % diff)
    ref_file_sha = P.file_sha256(ref_path)
    rec_files = _recovery_files(out)
    if not any(e["path"] == "recovery/ref.npy" for e in rec_files):
        raise AssertionError("recovery file listing missing ref.npy")
    ev = {
        "schema": "ts5-v2-recovery-use-v1",
        "phase": phase, "machine": str(machine), "seed": int(seed),
        "protocol_sha256": P.file_sha256(Path(root) / "protocol.json"),
        "recovery_dir": "recovery",
        "ref_path": "recovery/ref.npy",
        "ref_file_sha256": ref_file_sha,
        "ref_file_bytes": ref_path.stat().st_size,
        "ref_array_sha256": P.array_sha256(arr),
        "feature_shape": [int(len(ids)), int(d)],
        "feature_dtype": "float32",
        "feature_unit_norm_max_abs_error": norm_err,
        "ret_minus_file_max_abs_diff": diff,
        "ids_kind": "all_windows_U" if phase == PHASE_BLIND else "whitelist_N",
        "ids_dtype": "int64", "ids_n": int(len(ids)),
        "ids_sha256": P.array_sha256(ids),
        "ids_first": int(ids[0]), "ids_last": int(ids[-1]),
        "ids_strictly_ascending": True,
        "seed_passed": int(seed), "steps": int(settings["recovery_steps"]),
        "batch": int(settings["recovery_batch_size"]),
        "windows_shape": list(windows_gpu.shape), "windows_dtype": "float32",
        "windows_device": str(windows_gpu.device),
        "returned_device": str(ref.device), "returned_requires_grad": False,
        "model_state_dict_digest": s1_digest,
        "frozen_model_eval_after": True,
        "module_file": rec_path.name,
        "module_sha256": P.file_sha256(rec_path),
        "seconds": seconds,
        "recovery_files": rec_files,
        "evidence_files_excluding_ref": [e for e in rec_files if e["path"] != "recovery/ref.npy"],
    }
    write_json(run_dir / "evidence" / "recovery.json", ev)
    return arr, ev


def validate_recovery_evidence(run_dir, phase, machine, seed, ids, settings, s1_digest,
                               feature_dim=None):
    run_dir = Path(run_dir)
    ev = read_json(run_dir / "evidence" / "recovery.json")
    if ev.get("schema") != "ts5-v2-recovery-use-v1":
        raise ValueError("bad recovery evidence schema")
    if ev.get("phase") != phase or str(ev.get("machine")) != str(machine) or int(ev.get("seed", -1)) != int(seed):
        raise ValueError("recovery evidence phase/machine/seed mismatch")
    ids = np.ascontiguousarray(np.asarray(ids, dtype=np.int64).reshape(-1), dtype=np.int64)
    if ev.get("ids_n") != int(len(ids)) or ev.get("ids_sha256") != P.array_sha256(ids):
        raise ValueError("recovery ids mismatch")
    if int(ev.get("seed_passed", -1)) != int(seed) or int(ev.get("steps", -1)) != int(settings["recovery_steps"]) \
            or int(ev.get("batch", -1)) != int(settings["recovery_batch_size"]):
        raise ValueError("recovery call settings mismatch")
    if ev.get("model_state_dict_digest") != s1_digest:
        raise ValueError("recovery frozen model digest mismatch")
    if feature_dim is not None and list(ev.get("feature_shape", []))[1:] != [int(feature_dim)]:
        raise ValueError("recovery feature dimension mismatch")
    rec_dir = run_dir / "recovery"
    entries = ev.get("recovery_files", [])
    actual = {"recovery/" + r for r in P.list_relative_files(rec_dir)}
    listed = {e["path"] for e in entries}
    if actual != listed:
        raise ValueError("recovery directory file set differs from evidence")
    for e in entries:
        rel = e["path"][len("recovery/"):]
        p = rec_dir / rel
        if not p.is_file() or p.stat().st_size != int(e["bytes"]) or P.file_sha256(p) != e["sha256"]:
            raise ValueError("recovery output file changed: " + e["path"])
    ref_path = run_dir / "recovery" / "ref.npy"
    if P.file_sha256(ref_path) != ev["ref_file_sha256"]:
        raise ValueError("recovery ref file sha mismatch")
    a = np.load(ref_path, allow_pickle=False)
    if a.dtype != np.float32 or list(a.shape) != list(ev["feature_shape"]):
        raise ValueError("recovery ref shape/dtype mismatch")
    if not np.isfinite(a).all() or unit_norm_max_abs_error(a) > UNIT_NORM_TOL:
        raise ValueError("recovery ref not finite/unit")
    if P.array_sha256(np.ascontiguousarray(a)) != ev["ref_array_sha256"]:
        raise ValueError("recovery ref array sha mismatch")
    return ev


# ---------------------------------------------------------------------------
# sealed checkpoints and snapshots


def write_sealed_json(path, obj):
    path = Path(path)
    write_json(path, obj)
    digest = P.file_sha256(path)
    atomic_write_bytes(sha_path_for(path), (digest + "  " + path.name + "\n").encode("ascii"))
    return digest


def read_sealed_json(path):
    """Return the parsed JSON for a sidecar-signed file, or None if both are absent."""
    path = Path(path)
    side = sha_path_for(path)
    if not path.exists() and not side.exists():
        return None
    if not path.is_file() or not side.is_file():
        raise FileNotFoundError("incomplete seal pair: " + str(path))
    parts = side.read_text(encoding="ascii").strip().split()
    if not parts or parts[0] != P.file_sha256(path):
        raise ValueError("seal sha256 sidecar mismatch: " + str(path))
    return read_json(path)


def _classifier_digest(sd):
    return P.state_dict_digest({k: v for k, v in sd.items() if k.startswith("classifier.")})


def _encoder_state_dict_from_sd(sd):
    out = {}
    for k, v in sd.items():
        if k.startswith("encoder."):
            out[k[len("encoder."):]] = v
    if not out:
        raise ValueError("no encoder state_dict entries")
    return out


def build_training_model(protocol, s1_sd, device, s1_digest):
    """A fresh strict S1 reload, eval with dropout off, only encoder trainable."""
    model = TS3Model.build_model(protocol)
    model.load_state_dict(s1_sd, strict=True)
    model = model.to(device)
    model.eval()
    for p in model.classifier.parameters():
        p.requires_grad_(False)
    for p in model.encoder.parameters():
        p.requires_grad_(True)
    if P.state_dict_digest({k: v.detach().cpu() for k, v in model.state_dict().items()}) != s1_digest:
        raise ValueError("training model is not a pure S1 reload")
    return model


def snapshot_npz_name(group, step):
    return "%s%d.npz" % (group, int(step))


def snapshot_weight_name(group, step):
    return "%s%d_encoder.pt" % (group, int(step))


def reload_evidence_name(group, step):
    return "evidence/reload_%s_%d.json" % (group, int(step))


def training_evidence_name(group):
    return "evidence/training_%s.json" % group


def step_log_name(group):
    return "logs/%s_steps.jsonl" % group


def group_expected_files(group, settings):
    out = []
    for st in settings["snapshot_steps"]:
        out.extend([snapshot_npz_name(group, st), snapshot_weight_name(group, st),
                    reload_evidence_name(group, st)])
    out.extend([step_log_name(group), training_evidence_name(group)])
    return out


def validate_probability_npz(path, n_windows):
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {"starts", "probability"}:
            raise ValueError("snapshot keys mismatch: " + path.name)
        starts = np.asarray(z["starts"])
        prob = np.asarray(z["probability"])
    if starts.dtype != np.int64 or starts.shape != (int(n_windows),):
        raise ValueError("snapshot starts dtype/shape mismatch: " + path.name)
    if not np.array_equal(starts, np.arange(int(n_windows), dtype=np.int64)):
        raise ValueError("snapshot starts mismatch: " + path.name)
    if prob.dtype != np.float32 or prob.shape != (int(n_windows),):
        raise ValueError("snapshot probability dtype/shape mismatch: " + path.name)
    if not np.isfinite(prob).all() or float(prob.min()) < 0.0 or float(prob.max()) > 1.0:
        raise ValueError("snapshot probability invalid: " + path.name)
    return starts, prob


def save_snapshot_and_reload_check(run_dir, phase, machine, seed, group, step, protocol,
                                   settings, s1_sd, s1_digest, initial_classifier_digest,
                                   model, windows_gpu, device, n_windows):
    """Save NPZ + encoder-only state, then independently reload a fresh model and check."""
    run_dir = Path(run_dir)
    npz_path = run_dir / snapshot_npz_name(group, step)
    w_path = run_dir / snapshot_weight_name(group, step)
    enc_sd = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
    full_state = {k: v.detach().cpu().clone() for k, v in s1_sd.items()}
    for k, v in enc_sd.items():
        full_state["encoder." + k] = v
    if _classifier_digest(full_state) != initial_classifier_digest:
        raise AssertionError("snapshot classifier is not S1 classifier")
    enc_digest = P.state_dict_digest(enc_sd)
    ck = {"schema": "ts5-v2-encoder-snapshot-v1", "phase": phase, "machine": str(machine),
          "seed": int(seed), "group": group, "step": int(step),
          "initial_s1_state_dict_digest": s1_digest,
          "encoder_state_dict": enc_sd, "encoder_state_dict_digest": enc_digest,
          "classifier_state_dict_digest": _classifier_digest(full_state),
          "only_encoder_state_saved": True}
    atomic_torch_save(ck, w_path)
    logits, _ = infer_full_windows(model, windows_gpu, device, settings["eval_batch_size"])
    prob = probability_from_logits(logits)
    starts = np.arange(int(n_windows), dtype=np.int64)
    atomic_npz(npz_path, starts=starts, probability=prob)
    validate_probability_npz(npz_path, n_windows)
    # Independent fresh reload: original S1 state with only encoder replaced by snapshot.
    fresh = TS3Model.build_model(protocol)
    fresh.load_state_dict(full_state, strict=True)
    fresh = fresh.to(device).eval()
    for p in fresh.parameters():
        p.requires_grad_(False)
    f_logits, _ = infer_full_windows(fresh, windows_gpu, device, settings["eval_batch_size"])
    f_prob = probability_from_logits(f_logits)
    diff = float(np.max(np.abs(f_prob.astype(np.float64) - prob.astype(np.float64))))
    if not np.isfinite(diff) or diff > RELOAD_PROB_TOL:
        raise AssertionError("fresh snapshot reload probability mismatch: %r" % diff)
    fresh_state = {k: v.detach().cpu() for k, v in fresh.state_dict().items()}
    if P.state_dict_digest(fresh_state) != P.state_dict_digest(full_state):
        raise AssertionError("fresh reload state digest mismatch")
    if _classifier_digest(fresh_state) != initial_classifier_digest:
        raise AssertionError("fresh reload classifier changed")
    if P.state_dict_digest({k: v.detach().cpu() for k, v in s1_sd.items()}) != s1_digest:
        raise AssertionError("baseline S1 state was modified")
    if P.state_dict_digest({k: v.detach().cpu() for k, v in s1_sd.items()}) != protocol["s1"][str(int(seed))]["state_dict_digest"]:
        raise AssertionError("baseline S1 state does not match protocol")
    ev = {
        "schema": "ts5-v2-reload-verification-v1",
        "phase": phase, "machine": str(machine), "seed": int(seed), "group": group,
        "step": int(step), "n_windows": int(n_windows),
        "probability_file": npz_path.name, "probability_file_sha256": P.file_sha256(npz_path),
        "probability_keys": ["starts", "probability"],
        "probability_dtype": "float32", "starts_dtype": "int64",
        "probability_sha256": P.array_sha256(np.ascontiguousarray(prob)),
        "starts_sha256": P.array_sha256(starts),
        "encoder_file": w_path.name, "encoder_file_sha256": P.file_sha256(w_path),
        "encoder_state_dict_digest": enc_digest,
        "full_state_dict_digest": P.state_dict_digest(full_state),
        "initial_s1_state_dict_digest": s1_digest,
        "original_s1_state_unchanged": True,
        "fresh_reload_was_strict_and_from_s1_then_snapshot_encoder": True,
        "fresh_reload_encoder_state_digest": P.state_dict_digest(_encoder_state_dict_from_sd(fresh_state)),
        "classifier_state_dict_digest": _classifier_digest(full_state),
        "initial_classifier_state_dict_digest": initial_classifier_digest,
        "classifier_unchanged": True,
        "reload_max_abs_probability_diff": diff,
        "reload_probability_tolerance": RELOAD_PROB_TOL,
        "reload_probability_within_tolerance": True,
        "snapshot_probability_min": float(prob.min()),
        "snapshot_probability_max": float(prob.max()),
    }
    write_json(run_dir / reload_evidence_name(group, step), ev)
    del fresh
    return ev


def train_group(run_dir, phase, machine, seed, group, protocol, settings, s1_sd, s1_digest,
                windows_gpu, device, sampling, banks, n_starts):
    """Train one group from pure S1, with reference-first TS2-order MMD."""
    run_dir = Path(run_dir)
    n_windows = int(windows_gpu.shape[0])
    spec = GROUP_SPECS[group]
    ref_kind, align_kind = spec["reference"], spec["alignment"]
    if ref_kind not in banks or int(banks[ref_kind].shape[0]) <= 0:
        raise ValueError("missing feature bank for group " + group)
    ref_bank_np = np.ascontiguousarray(banks[ref_kind], dtype=np.float32)
    if ref_bank_np.ndim != 2 or ref_bank_np.shape[1] != 512:
        raise ValueError("reference bank shape mismatch")
    if ref_kind == "U":
        ref_idx = sampling["u_ref_idx"]
    else:
        ref_idx = sampling["n_ref_idx"]
    if align_kind == "U":
        align_win_idx = sampling["u_orig_idx"]
    else:
        align_win_idx = sampling["n_orig_start"]
    ref_idx = np.asarray(ref_idx, dtype=np.int64)
    align_win_idx = np.asarray(align_win_idx, dtype=np.int64)
    if ref_idx.shape != (settings["steps"], settings["batch_size"]) or \
            align_win_idx.shape != ref_idx.shape:
        raise ValueError("group batch stream shape mismatch: " + group)
    if int(ref_idx.min()) < 0 or int(ref_idx.max()) >= int(ref_bank_np.shape[0]):
        raise ValueError("reference index out of range: " + group)
    if int(align_win_idx.min()) < 0 or int(align_win_idx.max()) >= n_windows:
        raise ValueError("alignment window index out of range: " + group)

    initial_classifier_digest = _classifier_digest(s1_sd)
    model = build_training_model(protocol, s1_sd, device, s1_digest)
    opt_cfg = settings["optimizer"]
    opt = torch.optim.Adam([p for p in model.encoder.parameters() if p.requires_grad],
                           lr=float(opt_cfg["lr"]), betas=tuple(opt_cfg["betas"]),
                           eps=float(opt_cfg["eps"]), weight_decay=float(opt_cfg["weight_decay"]))
    for name, p in model.named_parameters():
        if p.requires_grad and not name.startswith("encoder."):
            raise AssertionError("non-encoder trainable parameter: " + name)
    bank = torch.as_tensor(ref_bank_np, dtype=torch.float32, device=device)
    ref_idx_t = torch.as_tensor(ref_idx, dtype=torch.long, device=device)
    align_idx_t = torch.as_tensor(align_win_idx, dtype=torch.long, device=device)
    snapshots = set(int(x) for x in settings["snapshot_steps"])
    rows = []
    t0 = time.perf_counter()
    for step in range(1, int(settings["steps"]) + 1):
        row = step - 1
        ref_batch = bank[ref_idx_t[row]]
        xa = windows_gpu[align_idx_t[row]].to(device=device, dtype=torch.float32)
        za = model.encode(xa)
        loss, terms = mmd2_ts2_with_terms(ref_batch, za, settings["sigmas"])
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite alignment loss: %s step %d" % (group, step))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            for p in model.classifier.parameters():
                if p.grad is not None:
                    raise AssertionError("frozen classifier received gradient")
        for p in model.encoder.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError("non-finite encoder gradient")
        opt.step()
        rowdict = {
            "step": int(step), "machine": str(machine), "seed": int(seed), "group": group,
            "reference_pool": ref_kind, "alignment_pool": align_kind,
            "reference_index_stream": ("u_ref_idx" if ref_kind == "U" else "n_ref_idx"),
            "alignment_index_stream": ("u_orig_idx" if align_kind == "U" else "n_orig_start"),
            "batch_row": int(row), "batch_size": int(settings["batch_size"]),
            "ref_batch_row_sha256": P.array_sha256(np.asarray(ref_idx[row], dtype=np.int64)),
            "align_batch_row_sha256": P.array_sha256(np.asarray(align_win_idx[row], dtype=np.int64)),
            "mmd2": float(loss.detach().item()),
            "mmd2_by_sigma": {str(float(k)): float(v.detach().item()) for k, v in terms.items()},
            "lr": float(opt_cfg["lr"]),
        }
        rows.append(rowdict)
        if step in snapshots:
            save_snapshot_and_reload_check(run_dir, phase, machine, seed, group, step,
                                           protocol, settings, s1_sd, s1_digest,
                                           initial_classifier_digest, model, windows_gpu,
                                           device, n_windows)
    train_sec = float(time.perf_counter() - t0)
    write_jsonl(run_dir / step_log_name(group), rows)
    final_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if _classifier_digest(final_state) != initial_classifier_digest:
        raise AssertionError("classifier changed after training: " + group)
    tr_ev = {
        "schema": "ts5-v2-training-evidence-v1",
        "phase": phase, "machine": str(machine), "seed": int(seed), "group": group,
        "initial_s1_state_dict_digest": s1_digest,
        "final_state_dict_digest": P.state_dict_digest(final_state),
        "initial_classifier_state_dict_digest": initial_classifier_digest,
        "final_classifier_state_dict_digest": _classifier_digest(final_state),
        "classifier_unchanged": True,
        "optimizer_only_encoder": True,
        "optimizer": dict(opt_cfg),
        "steps": int(settings["steps"]), "batch_size": int(settings["batch_size"]),
        "sigmas": list(settings["sigmas"]),
        "mmd_argument_order": "reference features first; live encoded alignment-pool features second",
        "mmd_impl": settings["mmd_impl"],
        "reference_pool": ref_kind, "alignment_pool": align_kind,
        "reference_bank_n": int(ref_bank_np.shape[0]),
        "n_windows": n_windows, "snapshot_steps": list(settings["snapshot_steps"]),
        "trainable_parameter_names": [n for n, p in model.named_parameters() if p.requires_grad],
        "steps_log": step_log_name(group), "steps_log_sha256": P.file_sha256(run_dir / step_log_name(group)),
        "training_seconds": train_sec,
        "eval_mode_kept_during_training": not model.training,
    }
    write_json(run_dir / training_evidence_name(group), tr_ev)
    del opt, model, bank, ref_idx_t, align_idx_t
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return tr_ev


def write_group_seal(run_dir, phase, machine, seed, group, protocol_sha, config_sha,
                     sampling_sha, settings, n_windows):
    run_dir = Path(run_dir)
    names = group_expected_files(group, settings)
    missing = [n for n in names if not (run_dir / n).is_file()]
    if missing:
        raise FileNotFoundError("group outputs missing before seal: " + ", ".join(missing))
    obj = {
        "schema": "ts5-v2-group-seal-v1", "phase": phase, "machine": str(machine),
        "seed": int(seed), "group": group, "protocol_sha256": protocol_sha,
        "config_sha256": config_sha, "sampling_file_sha256": sampling_sha,
        "n_windows": int(n_windows), "steps": int(settings["steps"]),
        "snapshot_steps": list(settings["snapshot_steps"]),
        "files": [file_entry(run_dir, n) for n in names],
    }
    return write_sealed_json(run_dir / "group_seals" / (group + ".json"), obj)


def verify_group_seal(run_dir, phase, machine, seed, group, protocol_sha, config_sha,
                      sampling_sha, settings, n_windows):
    run_dir = Path(run_dir)
    obj = read_sealed_json(run_dir / "group_seals" / (group + ".json"))
    if obj is None:
        return None
    if obj.get("schema") != "ts5-v2-group-seal-v1":
        raise ValueError("bad group seal schema")
    for k, want in (("phase", phase), ("machine", str(machine)), ("seed", int(seed)),
                    ("group", group), ("protocol_sha256", protocol_sha),
                    ("config_sha256", config_sha), ("sampling_file_sha256", sampling_sha),
                    ("n_windows", int(n_windows)), ("steps", int(settings["steps"]))):
        if obj.get(k) != want:
            raise ValueError("group seal field mismatch %s: %s %s" % (k, group, machine))
    names = group_expected_files(group, settings)
    entries = obj.get("files", [])
    if {e.get("path") for e in entries} != set(names):
        raise ValueError("group seal file set mismatch: " + group)
    for e in entries:
        p = run_dir / e["path"]
        if not p.is_file() or p.stat().st_size != int(e["bytes"]) or P.file_sha256(p) != e["sha256"]:
            raise ValueError("group seal file changed/missing: " + e["path"])
    for st in settings["snapshot_steps"]:
        validate_probability_npz(run_dir / snapshot_npz_name(group, st), n_windows)
        rev = read_json(run_dir / reload_evidence_name(group, st))
        if rev.get("schema") != "ts5-v2-reload-verification-v1" or rev.get("group") != group \
                or int(rev.get("step", -1)) != int(st) or rev.get("reload_probability_within_tolerance") is not True \
                or rev.get("classifier_unchanged") is not True or rev.get("original_s1_state_unchanged") is not True:
            raise ValueError("reload verification evidence failed: %s %d" % (group, st))
        if float(rev.get("reload_max_abs_probability_diff", 1.0)) > RELOAD_PROB_TOL:
            raise ValueError("reload probability difference exceeds tolerance")
        ck = torch_load_compat(run_dir / snapshot_weight_name(group, st), map_location="cpu")
        if ck.get("schema") != "ts5-v2-encoder-snapshot-v1" or ck.get("group") != group \
                or int(ck.get("step", -1)) != int(st):
            raise ValueError("encoder snapshot metadata mismatch")
        if P.state_dict_digest(ck["encoder_state_dict"]) != ck.get("encoder_state_dict_digest"):
            raise ValueError("encoder snapshot digest mismatch")
    rows = read_jsonl(run_dir / step_log_name(group))
    if len(rows) != int(settings["steps"]) or [int(r["step"]) for r in rows] != list(range(1, int(settings["steps"]) + 1)):
        raise ValueError("training step log coverage mismatch: " + group)
    tr = read_json(run_dir / training_evidence_name(group))
    if tr.get("classifier_unchanged") is not True or tr.get("optimizer_only_encoder") is not True:
        raise ValueError("training evidence unchanged-feature flags failed")
    return obj


def write_run_seal(run_dir, phase, machine, seed, protocol_sha, settings, n_windows):
    run_dir = Path(run_dir)
    all_rel = [Path(x).as_posix() for x in P.list_relative_files(run_dir)]
    rels = [r for r in all_rel if r not in ("run_seal.json", "run_seal.sha256")]
    obj = {
        "schema": "ts5-v2-run-seal-v1", "phase": phase, "machine": str(machine),
        "seed": int(seed), "protocol_sha256": protocol_sha,
        "config_sha256": P.file_sha256(run_dir / "config.json"),
        "sampling_file_sha256": P.file_sha256(run_dir / "sampling.npz"),
        "n_windows": int(n_windows), "settings": settings,
        "groups": list(phase_groups(phase)),
        "files": [file_entry(run_dir, r) for r in rels],
    }
    return write_sealed_json(run_dir / RUN_SEAL, obj)


def verify_run_seal(run_dir, phase, machine, seed, protocol, protocol_sha, settings=None):
    run_dir = Path(run_dir)
    obj = read_sealed_json(run_dir / RUN_SEAL)
    if obj is None:
        return None
    if obj.get("schema") != "ts5-v2-run-seal-v1":
        raise ValueError("bad run seal schema")
    for k, want in (("phase", phase), ("machine", str(machine)), ("seed", int(seed)),
                    ("protocol_sha256", protocol_sha), ("groups", list(phase_groups(phase)))):
        if obj.get(k) != want:
            raise ValueError("run seal field mismatch: " + k)
    cfg = read_json(run_dir / "config.json")
    config_sha = P.file_sha256(run_dir / "config.json")
    sampling_sha = P.file_sha256(run_dir / "sampling.npz")
    if config_sha != obj.get("config_sha256") or sampling_sha != obj.get("sampling_file_sha256"):
        raise ValueError("run seal config/sampling hash mismatch")
    if cfg.get("protocol_sha256") != protocol_sha or cfg.get("phase") != phase \
            or cfg.get("machine") != str(machine) or int(cfg.get("seed", -1)) != int(seed):
        raise ValueError("run config identity mismatch")
    cfg_settings = cfg["settings"]
    if settings is not None and not canonical_equal(cfg_settings, settings):
        raise ValueError("run config settings differ from protocol-derived settings")
    n_windows = int(cfg["n_windows"])
    entries = obj.get("files", [])
    listed = {Path(e["path"]).as_posix() for e in entries}
    actual = {Path(x).as_posix() for x in P.list_relative_files(run_dir)} - {"run_seal.json", "run_seal.sha256"}
    if listed != actual:
        raise ValueError("run seal file set mismatch for %s %s seed %s" % (phase, machine, seed))
    for e in entries:
        p = run_dir / e["path"]
        if not p.is_file() or p.stat().st_size != int(e["bytes"]) or P.file_sha256(p) != e["sha256"]:
            raise ValueError("run seal file changed/missing: " + e["path"])
    for g in phase_groups(phase):
        gs = verify_group_seal(run_dir, phase, machine, seed, g, protocol_sha, config_sha,
                               sampling_sha, cfg_settings, n_windows)
        if gs is None:
            raise ValueError("run seal has no group seal: " + g)
    return obj


def phase_run_keys(protocol):
    machines = list(protocol.get("targets_order", protocol["targets"].keys()))
    seeds = [int(x) for x in protocol.get("seeds", protocol["s1"].keys())]
    return machines, seeds


def write_phase_seal(root, phase, protocol, protocol_sha, settings=None):
    root = Path(root)
    pdir = phase_dir(root, phase)
    machines, seeds = phase_run_keys(protocol)
    runs = []
    for machine in machines:
        for seed in seeds:
            rd = run_dir_of(root, phase, machine, seed)
            s = verify_run_seal(rd, phase, machine, seed, protocol, protocol_sha, settings)
            if s is None:
                raise FileNotFoundError("run seal missing before phase seal: " + str(rd))
            runs.append({"machine": str(machine), "seed": int(seed),
                         "run_seal_path": "%s/seed%d/run_seal.json" % (machine, int(seed)),
                         "run_seal_sha256": P.file_sha256(rd / RUN_SEAL)})
    rels = [Path(x).as_posix() for x in P.list_relative_files(pdir)
            if Path(x).as_posix() not in (PHASE_SEAL, "PHASE_SEAL.sha256")]
    obj = {
        "schema": "ts5-v2-phase-seal-v1", "phase": phase, "protocol_sha256": protocol_sha,
        "machines": list(machines), "seeds": list(seeds),
        "n_runs": len(runs), "run_seals": runs,
        "files": [file_entry(pdir, r) for r in rels],
    }
    return write_sealed_json(pdir / PHASE_SEAL, obj)


def verify_phase_seal(root, phase, protocol, protocol_sha, settings=None):
    root = Path(root)
    pdir = phase_dir(root, phase)
    obj = read_sealed_json(pdir / PHASE_SEAL)
    if obj is None:
        return None
    if obj.get("schema") != "ts5-v2-phase-seal-v1" or obj.get("phase") != phase \
            or obj.get("protocol_sha256") != protocol_sha:
        raise ValueError("phase seal schema/identity mismatch")
    machines, seeds = phase_run_keys(protocol)
    expected = {(str(m), int(s)) for m in machines for s in seeds}
    have = [(str(r.get("machine")), int(r.get("seed", -1))) for r in obj.get("run_seals", [])]
    if set(have) != expected or len(have) != len(expected):
        raise ValueError("phase seal run set mismatch")
    for r in obj["run_seals"]:
        m, s = str(r["machine"]), int(r["seed"])
        rd = run_dir_of(root, phase, m, s)
        rs = verify_run_seal(rd, phase, m, s, protocol, protocol_sha, settings)
        if rs is None or P.file_sha256(rd / RUN_SEAL) != r["run_seal_sha256"]:
            raise ValueError("phase seal run seal missing/changed: %s %s" % (m, s))
    entries = obj.get("files", [])
    listed = {Path(e["path"]).as_posix() for e in entries}
    actual = {Path(x).as_posix() for x in P.list_relative_files(pdir)} - {PHASE_SEAL, "PHASE_SEAL.sha256"}
    if listed != actual:
        raise ValueError("phase seal file set mismatch: " + phase)
    for e in entries:
        p = pdir / e["path"]
        if not p.is_file() or p.stat().st_size != int(e["bytes"]) or P.file_sha256(p) != e["sha256"]:
            raise ValueError("phase seal file changed/missing: " + e["path"])
    return obj


# ---------------------------------------------------------------------------
# small resume-friendly file helpers, whitelist and blind source reuse


def ensure_json_file(path, obj):
    path = Path(path)
    if path.exists():
        if not canonical_equal(read_json(path), obj):
            raise ValueError("existing JSON differs from recomputed expected content: " + str(path))
    else:
        write_json(path, obj)


def ensure_sampling_file(path, arrays):
    path = Path(path)
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if set(z.files) != set(arrays):
                raise ValueError("existing sampling array set mismatch")
            for k in arrays:
                if str(z[k].dtype) != str(arrays[k].dtype) or list(z[k].shape) != list(arrays[k].shape) \
                        or not np.array_equal(z[k], arrays[k]):
                    raise ValueError("existing sampling array changed: " + k)
    else:
        atomic_npz(path, **arrays)


def load_sampling_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.ascontiguousarray(z[k]) for k in z.files}


def read_whitelist_starts(root, protocol, machine, seed, n_windows):
    """Caller must already have verified the sealed blind phase."""
    path = Path(root) / "whitelist" / (str(machine) + ".npy")
    if not path.is_file():
        raise FileNotFoundError("whitelist file missing: " + str(path))
    a = np.load(path, allow_pickle=False)
    if a.dtype != np.int64 or a.ndim != 1 or a.size == 0:
        raise ValueError("whitelist must be non-empty int64 1-D")
    if a.size > 1 and np.any(np.diff(a) <= 0):
        raise ValueError("whitelist starts must be strictly ascending")
    if int(a.min()) < 0 or int(a.max()) >= int(n_windows):
        raise ValueError("whitelist starts out of range")
    starts = np.ascontiguousarray(a, dtype=np.int64)
    entry = {
        "path": "whitelist/%s.npy" % machine, "sha256": P.file_sha256(path),
        "bytes": path.stat().st_size, "dtype": "int64", "shape": [int(a.size)],
        "starts_sha256": P.array_sha256(starts), "n": int(a.size),
        "first": int(a[0]), "last": int(a[-1]), "strictly_ascending": True,
    }
    return starts, entry


def make_blind_sources_evidence(root, protocol, protocol_sha, machine, seed, n_windows,
                                settings, blind_phase_seal_sha):
    blind_dir = run_dir_of(root, PHASE_BLIND, machine, seed)
    s1_digest = protocol["s1"][str(int(seed))]["state_dict_digest"]
    a = validate_a_evidence(blind_dir, protocol, machine, seed, n_windows, settings)
    rec = validate_recovery_evidence(blind_dir, PHASE_BLIND, machine, seed,
                                     np.arange(int(n_windows), dtype=np.int64),
                                     settings, s1_digest, feature_dim=512)
    return {
        "schema": "ts5-v2-blind-reuse-v1", "phase": PHASE_ORACLE,
        "machine": str(machine), "seed": int(seed),
        "blind_phase_seal_sha256": blind_phase_seal_sha,
        "blind_run_seal_sha256": P.file_sha256(blind_dir / RUN_SEAL),
        "blind_config_sha256": P.file_sha256(blind_dir / "config.json"),
        "blind_sampling_file_sha256": P.file_sha256(blind_dir / "sampling.npz"),
        "blind_sampling_manifest_sha256": P.file_sha256(blind_dir / "logs" / "sampling.json"),
        "blind_A_meta_sha256": P.file_sha256(blind_dir / "evidence" / "A.json"),
        "blind_A_features_sha256": a["arrays"]["A_features"]["sha256"],
        "blind_A_probability_sha256": a["arrays"]["A_probability"]["sha256"],
        "blind_recovery_evidence_sha256": P.file_sha256(blind_dir / "evidence" / "recovery.json"),
        "blind_U_recovery_ref_file_sha256": rec["ref_file_sha256"],
        "blind_U_recovery_ref_array_sha256": rec["ref_array_sha256"],
        "blind_U_recovery_n": int(rec["ids_n"]),
        "reused": {"U_alignment_and_ref_indices": True, "U_recovered_reference": True,
                   "A_features_for_RawN": True},
    }


# ---------------------------------------------------------------------------
# one blind/oracle seed


def run_blind_seed(root, protocol, protocol_sha, settings, machine, seed, windows_gpu, device):
    root = Path(root)
    phase = PHASE_BLIND
    run_dir = run_dir_of(root, phase, machine, seed)
    rs = verify_run_seal(run_dir, phase, machine, seed, protocol, protocol_sha, settings)
    if rs is not None:
        print("[skip] sealed run %s %s seed %d" % (phase, machine, seed), flush=True)
        return rs
    run_dir.mkdir(parents=True, exist_ok=True)
    n_windows = int(windows_gpu.shape[0])
    s1_sd = load_s1_state(root, protocol, seed)
    s1_digest = protocol["s1"][str(int(seed))]["state_dict_digest"]
    arrays, u_source, n_source = build_sampling_arrays(protocol, machine, seed, n_windows, settings)
    ensure_sampling_file(run_dir / "sampling.npz", arrays)
    sampling_sha = P.file_sha256(run_dir / "sampling.npz")
    manifest = make_sampling_manifest(phase, machine, seed, n_windows, arrays, u_source,
                                      n_source, settings, None)
    ensure_json_file(run_dir / "logs" / "sampling.json", manifest)
    manifest_sha = P.file_sha256(run_dir / "logs" / "sampling.json")
    config = make_run_config(phase, protocol, protocol_sha, machine, seed, settings,
                             sampling_sha, manifest_sha)
    ensure_json_file(run_dir / "config.json", config)
    frozen = None
    a_path = run_dir / "evidence" / "A.json"
    if a_path.exists():
        validate_a_evidence(run_dir, protocol, machine, seed, n_windows, settings)
    else:
        if (run_dir / "evidence" / "recovery.json").exists():
            raise FileNotFoundError("blind recovery exists before A cache")
        frozen = make_s1_model(protocol, s1_sd, device)
        compute_a_cache(run_dir, protocol, protocol_sha, machine, seed, frozen,
                        windows_gpu, device, settings, s1_sd)
        validate_a_evidence(run_dir, protocol, machine, seed, n_windows, settings)
    ids = np.arange(int(n_windows), dtype=np.int64)
    rec_ev_path = run_dir / "evidence" / "recovery.json"
    if rec_ev_path.exists():
        validate_recovery_evidence(run_dir, phase, machine, seed, ids, settings, s1_digest, 512)
    else:
        if frozen is None:
            frozen = make_s1_model(protocol, s1_sd, device)
        call_recover_and_save_evidence(root, run_dir, phase, machine, seed, ids,
                                       windows_gpu, device, frozen, settings, s1_digest)
    if frozen is not None:
        del frozen
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
    u_ev = validate_recovery_evidence(run_dir, phase, machine, seed, ids, settings, s1_digest, 512)
    u_feat = np.load(run_dir / "recovery" / "ref.npy", allow_pickle=False)
    if u_feat.shape != (n_windows, 512):
        raise ValueError("blind U recovered feature shape mismatch")
    validate_feature_array(u_feat, "blind U recovered")
    sampling = load_sampling_npz(run_dir / "sampling.npz")
    for group in BLIND_GROUPS:
        gs = verify_group_seal(run_dir, phase, machine, seed, group, protocol_sha,
                               P.file_sha256(run_dir / "config.json"), sampling_sha,
                               settings, n_windows)
        if gs is None:
            print("[train] %s %s seed %d group %s" % (phase, machine, seed, group), flush=True)
            train_group(run_dir, phase, machine, seed, group, protocol, settings, s1_sd,
                        s1_digest, windows_gpu, device, sampling, {"U": u_feat}, None)
            write_group_seal(run_dir, phase, machine, seed, group, protocol_sha,
                             P.file_sha256(run_dir / "config.json"), sampling_sha,
                             settings, n_windows)
            gs = verify_group_seal(run_dir, phase, machine, seed, group, protocol_sha,
                                   P.file_sha256(run_dir / "config.json"), sampling_sha,
                                   settings, n_windows)
            if gs is None:
                raise AssertionError("group seal write failed")
        else:
            print("[skip] sealed group %s" % group, flush=True)
    write_run_seal(run_dir, phase, machine, seed, protocol_sha, settings, n_windows)
    rs = verify_run_seal(run_dir, phase, machine, seed, protocol, protocol_sha, settings)
    if rs is None:
        raise AssertionError("run seal failed to write")
    print("[sealed] run %s %s seed %d" % (phase, machine, seed), flush=True)
    return rs


def run_oracle_seed(root, protocol, protocol_sha, settings, machine, seed, windows_gpu, device,
                    blind_phase_seal_sha):
    root = Path(root)
    phase = PHASE_ORACLE
    run_dir = run_dir_of(root, phase, machine, seed)
    rs = verify_run_seal(run_dir, phase, machine, seed, protocol, protocol_sha, settings)
    if rs is not None:
        print("[skip] sealed run %s %s seed %d" % (phase, machine, seed), flush=True)
        return rs
    run_dir.mkdir(parents=True, exist_ok=True)
    n_windows = int(windows_gpu.shape[0])
    s1_sd = load_s1_state(root, protocol, seed)
    s1_digest = protocol["s1"][str(int(seed))]["state_dict_digest"]
    blind_dir = run_dir_of(root, PHASE_BLIND, machine, seed)
    n_starts, wl_entry = read_whitelist_starts(root, protocol, machine, seed, n_windows)
    ensure_json_file(run_dir / "evidence" / "whitelist.json", {
        "schema": "ts5-v2-whitelist-v1", "phase": phase, "machine": str(machine),
        "seed": int(seed), **wl_entry,
    })
    arrays, u_source, n_source = build_sampling_arrays(
        protocol, machine, seed, n_windows, settings, n_starts=n_starts,
        blind_npz_path=blind_dir / "sampling.npz")
    ensure_sampling_file(run_dir / "sampling.npz", arrays)
    sampling_sha = P.file_sha256(run_dir / "sampling.npz")
    blind_sampling_sha = P.file_sha256(blind_dir / "sampling.npz")
    manifest = make_sampling_manifest(phase, machine, seed, n_windows, arrays, u_source,
                                      n_source, settings, n_starts, blind_sampling_sha)
    ensure_json_file(run_dir / "logs" / "sampling.json", manifest)
    manifest_sha = P.file_sha256(run_dir / "logs" / "sampling.json")
    sources_ev = make_blind_sources_evidence(root, protocol, protocol_sha, machine, seed,
                                             n_windows, settings, blind_phase_seal_sha)
    ensure_json_file(run_dir / "evidence" / "blind_sources.json", sources_ev)
    blind_run_seal_sha = P.file_sha256(blind_dir / RUN_SEAL)
    config = make_run_config(phase, protocol, protocol_sha, machine, seed, settings,
                             sampling_sha, manifest_sha, phase_seal_sha=blind_phase_seal_sha,
                             blind_run_seal_sha=blind_run_seal_sha, whitelist_entry=wl_entry)
    ensure_json_file(run_dir / "config.json", config)
    u_feat = np.ascontiguousarray(np.load(blind_dir / "recovery" / "ref.npy", allow_pickle=False))
    if u_feat.shape != (n_windows, 512):
        raise ValueError("blind U reference shape mismatch")
    validate_feature_array(u_feat, "blind U reference")
    ids = n_starts
    frozen = None
    if (run_dir / "evidence" / "recovery.json").exists():
        validate_recovery_evidence(run_dir, phase, machine, seed, ids, settings, s1_digest, 512)
    else:
        frozen = make_s1_model(protocol, s1_sd, device)
        call_recover_and_save_evidence(root, run_dir, phase, machine, seed, ids,
                                       windows_gpu, device, frozen, settings, s1_digest)
    if frozen is not None:
        del frozen
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
    n_ev = validate_recovery_evidence(run_dir, phase, machine, seed, ids, settings, s1_digest, 512)
    n_feat = np.ascontiguousarray(np.load(run_dir / "recovery" / "ref.npy", allow_pickle=False))
    if n_feat.shape != (int(len(n_starts)), 512):
        raise ValueError("oracle N recovered feature shape mismatch")
    validate_feature_array(n_feat, "oracle N recovered")
    a_features = np.load(blind_dir / "A_features.npy", allow_pickle=False)
    raw_n_bank = np.ascontiguousarray(a_features[n_starts], dtype=np.float32)
    validate_feature_array(raw_n_bank, "blind A_features at N starts")
    banks = {"U": u_feat, "N": n_feat, "RawN": raw_n_bank}
    sampling = load_sampling_npz(run_dir / "sampling.npz")
    for group in ORACLE_GROUPS:
        cfg_sha = P.file_sha256(run_dir / "config.json")
        gs = verify_group_seal(run_dir, phase, machine, seed, group, protocol_sha,
                               cfg_sha, sampling_sha, settings, n_windows)
        if gs is None:
            print("[train] %s %s seed %d group %s" % (phase, machine, seed, group), flush=True)
            train_group(run_dir, phase, machine, seed, group, protocol, settings, s1_sd,
                        s1_digest, windows_gpu, device, sampling, banks, n_starts)
            write_group_seal(run_dir, phase, machine, seed, group, protocol_sha, cfg_sha,
                             sampling_sha, settings, n_windows)
            gs = verify_group_seal(run_dir, phase, machine, seed, group, protocol_sha,
                                   cfg_sha, sampling_sha, settings, n_windows)
            if gs is None:
                raise AssertionError("group seal write failed")
        else:
            print("[skip] sealed group %s" % group, flush=True)
    write_run_seal(run_dir, phase, machine, seed, protocol_sha, settings, n_windows)
    rs = verify_run_seal(run_dir, phase, machine, seed, protocol, protocol_sha, settings)
    if rs is None:
        raise AssertionError("run seal failed to write")
    print("[sealed] run %s %s seed %d" % (phase, machine, seed), flush=True)
    return rs


def resolve_device(protocol, requested):
    if requested is not None and str(requested).lower() != "auto":
        return torch.device(requested)
    d = protocol.get("device", "auto")
    if isinstance(d, str) and d.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(d, str) and d.lower() == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(d, str) and d.lower() == "cpu":
        return torch.device("cpu")
    return torch.device(requested or "cpu")


def run_phase(root, phase, device=None):
    root = Path(root).resolve()
    bootstrap(root)
    protocol = read_json(root / "protocol.json")
    protocol_sha = P.file_sha256(root / "protocol.json")
    settings = make_settings(protocol)
    machines, seeds = phase_run_keys(protocol)
    if str(device).lower() == "cpu" or device is None:
        pass
    dev = resolve_device(protocol, device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if phase == PHASE_BLIND:
        old = verify_phase_seal(root, phase, protocol, protocol_sha, settings)
        if old is not None:
            print("[skip] complete sealed phase blind", flush=True)
            return old
        for machine in machines:
            windows_np = load_target_windows(root, protocol, machine)
            windows_gpu = torch.from_numpy(windows_np).to(device=dev, dtype=torch.float32)
            for seed in seeds:
                run_blind_seed(root, protocol, protocol_sha, settings, machine, seed,
                               windows_gpu, dev)
            del windows_gpu
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
        write_phase_seal(root, phase, protocol, protocol_sha, settings)
        sealed = verify_phase_seal(root, phase, protocol, protocol_sha, settings)
        if sealed is None:
            raise AssertionError("blind phase seal write failed")
        print("[sealed] phase blind", flush=True)
        return sealed
    if phase == PHASE_ORACLE:
        blind_seal = verify_phase_seal(root, PHASE_BLIND, protocol, protocol_sha, settings)
        if blind_seal is None:
            raise FileNotFoundError("oracle requires a complete sealed blind phase")
        blind_phase_seal_sha = P.file_sha256(phase_dir(root, PHASE_BLIND) / PHASE_SEAL)
        old = verify_phase_seal(root, phase, protocol, protocol_sha, settings)
        if old is not None:
            print("[skip] complete sealed phase oracle", flush=True)
            return old
        for machine in machines:
            windows_np = load_target_windows(root, protocol, machine)
            windows_gpu = torch.from_numpy(windows_np).to(device=dev, dtype=torch.float32)
            for seed in seeds:
                run_oracle_seed(root, protocol, protocol_sha, settings, machine, seed,
                                windows_gpu, dev, blind_phase_seal_sha)
            del windows_gpu
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
        write_phase_seal(root, phase, protocol, protocol_sha, settings)
        sealed = verify_phase_seal(root, phase, protocol, protocol_sha, settings)
        if sealed is None:
            raise AssertionError("oracle phase seal write failed")
        print("[sealed] phase oracle", flush=True)
        return sealed
    raise ValueError("unknown phase: " + str(phase))


def verify_only(root, phase=None):
    root = Path(root).resolve()
    bootstrap(root)
    protocol = read_json(root / "protocol.json")
    protocol_sha = P.file_sha256(root / "protocol.json")
    settings = make_settings(protocol)
    phases = [PHASE_BLIND, PHASE_ORACLE] if phase in (None, "all") else [phase]
    for ph in phases:
        if ph == PHASE_ORACLE:
            b = verify_phase_seal(root, PHASE_BLIND, protocol, protocol_sha, settings)
            if b is None:
                raise FileNotFoundError("blind phase seal missing")
        obj = verify_phase_seal(root, ph, protocol, protocol_sha, settings)
        if obj is None:
            raise FileNotFoundError("phase seal missing: " + ph)
        print("[verified] phase %s: %d runs, %d files" % (ph, int(obj["n_runs"]), len(obj["files"])), flush=True)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="TS5_v2 blind/oracle run5 driver")
    ap.add_argument("--root", type=Path, default=HERE,
                    help="flat cloud-root directory containing protocol.json etc (default: script dir)")
    ap.add_argument("--phase", choices=[PHASE_BLIND, PHASE_ORACLE, "all"], default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args(argv)
    if a.phase is None:
        if a.verify_only:
            a.phase = "all"
        else:
            ap.error("--phase blind or --phase oracle is required")
    if a.verify_only:
        verify_only(a.root, a.phase)
        return 0
    if a.phase == "all":
        ap.error("--phase all is only valid with --verify-only; run blind and oracle as separate commands")
    run_phase(a.root, a.phase, a.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Local acceptance checker for inputB.zip, formal.zip and oracle.zip."""
from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

import engine_b as E

ROOT = Path(__file__).resolve().parent


def _safe_extract(zp, dest):
    dest = Path(dest)
    for name in zp.namelist():
        p = (dest / name).resolve()
        if not str(p).startswith(str(dest.resolve()) + ("\\" if "\\" in str(dest.resolve()) else "/")) and p != dest.resolve():
            raise ValueError("unsafe archive path: " + name)
        if name.startswith("/") or ".." in Path(name).parts:
            raise ValueError("unsafe archive path: " + name)
    zp.extractall(dest)


def _check_file_entries(base, entries):
    listed = set()
    for e in entries:
        rel = e["path"]
        if rel in listed:
            raise ValueError("duplicate manifest path: " + rel)
        listed.add(rel)
        p = Path(base) / rel
        if not p.is_file():
            raise FileNotFoundError("manifest file missing: " + rel)
        if p.stat().st_size != int(e["bytes"]) or E.sha256_file(p) != e["sha256"]:
            raise ValueError("manifest hash/size mismatch: " + rel)
    actual = {p.relative_to(base).as_posix() for p in Path(base).rglob("*") if p.is_file()}
    return listed, actual


def _verify_input_archive(zp, dest):
    base = Path(dest)
    man = E.read_json(base / "inputB_manifest.json")
    listed, actual = _check_file_entries(base, man["files"])
    if actual != listed | {"inputB_manifest.json"}:
        raise ValueError("inputB archive has extra/missing files")
    side = E.read_json(base / "config_sha256.json")
    cfg = E.read_json(base / "config.json")
    if E.canonical_sha256(cfg) != side["config_sha256"] or man["config_sha256"] != side["config_sha256"]:
        raise ValueError("inputB config hash mismatch")
    if E.sha256_file(base / "config.json") != side["config_file_sha256"]:
        raise ValueError("inputB config file hash mismatch")
    # No labels or oracle ground truth are part of the input package.
    forbidden = [n for n in actual if "label" in n.lower() or n.startswith("oracle_pools/")]
    if forbidden:
        raise ValueError("inputB unexpectedly contains labels/oracle pools: " + repr(forbidden[:5]))
    return {
        "schema": "ts18-b-verify-input-v1", "ok": True,
        "n_files": len(actual), "config_sha256": side["config_sha256"],
        "zip_sha256": E.sha256_file(zp), "bytes": Path(zp).stat().st_size,
    }


def _load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return E._ArrayDict({k: np.asarray(z[k]) for k in z.files})


def _check_common_unit_scores(scores, n, combos, snapshots, mode, unit, primary_step=200):
    if "Frozen" not in scores.files or scores["Frozen"].shape != (n,):
        raise ValueError("Frozen missing/shape mismatch: " + unit)
    fz = np.asarray(scores["Frozen"])
    if fz.dtype != np.float32 or not np.isfinite(fz).all() or fz.min() < 0 or fz.max() > 1:
        raise ValueError("Frozen score contract mismatch: " + unit)
    for combo in combos:
        for step in snapshots:
            key = f"{combo}__step{int(step):03d}"
            if key not in scores.files:
                raise KeyError("missing score key " + key + " in " + unit)
            a = np.asarray(scores[key])
            if a.shape != (n,) or a.dtype != np.float32 or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
                raise ValueError("score contract mismatch: " + unit + " " + key)
        if not np.array_equal(np.asarray(scores[f"{combo}__step000"]), fz):
            raise ValueError("step0 is not shared Frozen: " + unit + " " + combo)
    if mode == "formal":
        for combo in combos:
            k = f"{combo}__step{int(primary_step):03d}_rerun"
            if k not in scores.files:
                raise KeyError("missing rerun key " + k + " in " + unit)
            a = np.asarray(scores[k])
            if a.shape != (n,) or a.dtype != np.float32 or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
                raise ValueError("rerun score contract mismatch: " + unit + " " + k)


def _check_trajectory_and_snapshots(traj_by_unit, snap_by_unit, combos, snapshots, unit, n, steps_n=200):
    steps_rows = traj_by_unit.get(unit, [])
    snap_rows = snap_by_unit.get(unit, [])
    expected_rows = len(combos) * int(steps_n)
    if len(steps_rows) != expected_rows:
        raise ValueError(f"trajectory row count mismatch for {unit}: {len(steps_rows)} != {expected_rows}")
    if len(snap_rows) != len(combos) * len(snapshots):
        raise ValueError(f"snapshot row count mismatch for {unit}: {len(snap_rows)}")
    by_combo = {}
    for r in steps_rows:
        for key in ("mmd", "grad_norm", "grad_max_abs"):
            if not np.isfinite(float(r[key])):
                raise ValueError("non-finite trajectory metric")
        by_combo.setdefault(r["combo"], []).append(r)
    for combo in combos:
        rows = sorted(by_combo.get(combo, []), key=lambda r: r["step"])
        if [int(r["step"]) for r in rows] != list(range(1, int(steps_n) + 1)):
            raise ValueError("trajectory steps mismatch: " + unit + " " + combo)
        if not all(r["classifier_grad_none"] for r in rows):
            raise ValueError("classifier received gradient: " + unit + " " + combo)
        if not all(r["target_requires_grad"] for r in rows):
            raise ValueError("target encoder missing gradient: " + unit + " " + combo)
        align = rows[0]["alignment"]
        if align == "fixed":
            if any(r["reference_requires_grad"] for r in rows):
                raise ValueError("fixed reference unexpectedly requires grad: " + unit + " " + combo)
        elif align == "shared":
            if not all(r["reference_requires_grad"] for r in rows):
                raise ValueError("shared reference missing gradient: " + unit + " " + combo)
        else:
            raise ValueError("unknown alignment " + str(align))
    for r in snap_rows:
        for q in (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99):
            if not np.isfinite(float(r[f"score_q{int(round(q * 100)):02d}"])):
                raise ValueError("non-finite snapshot quantile")
        qs = [float(r[f"score_q{int(round(q * 100)):02d}"]) for q in (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)]
        if any(qs[i] > qs[i + 1] + 1e-7 for i in range(len(qs) - 1)):
            raise ValueError("snapshot quantiles not monotone")
        if r["scores_sha256"] not in (r.get("scores_sha256"),) or len(r["scores_sha256"]) != 64:
            raise ValueError("bad snapshot score sha")
        for key in ("mmd_train", "mmd_fixed_eval_batch", "grad_norm", "target_l2_mean", "ref_encoder_l2_mean", "reference_used_feature_change_l2_mean"):
            if key in r and not np.isfinite(float(r[key])):
                raise ValueError("non-finite snapshot metric " + key)
    return by_combo, snap_rows


def _verify_formal_archive(zp, dest, cfg, side, local_root=ROOT):
    base = Path(dest) / "formal"
    if not (base / "manifest.json").is_file():
        raise FileNotFoundError("formal/manifest.json missing")
    manifest = E.read_json(base / "manifest.json")
    seal = E.read_json(base / "_SEAL.json")
    if E.sha256_file(base / "manifest.json") != seal["manifest_sha256"]:
        raise ValueError("formal manifest seal hash mismatch")
    if manifest["config_sha256"] != side["config_sha256"] or seal["config_sha256"] != side["config_sha256"]:
        raise ValueError("formal config hash mismatch vs local inputB")
    listed, actual = _check_file_entries(base, manifest["files"])
    if actual != listed | {"manifest.json", "_SEAL.json"}:
        raise ValueError("formal archive extra/missing files")
    cfg_copy = E.read_json(base / "config.json")
    if E.canonical_sha256(cfg_copy) != side["config_sha256"]:
        raise ValueError("formal embedded config canonical hash mismatch")
    cfg = cfg_copy
    units = cfg["units"]
    combos = cfg["formal"]["combos"]
    snapshots = cfg["formal"].get("snapshots", cfg["snapshots"])
    primary_step = int(cfg["formal"]["primary_step"])
    steps_n = int(cfg["protocol"]["alignment"]["steps"])
    batch_n = int(cfg["protocol"]["alignment"]["batch_size"])
    reused_map = cfg["formal"]["reuse_endpoints"]
    traj = [json.loads(l) for l in (base / "trajectory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    snaps = [json.loads(l) for l in (base / "snapshots.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    traj_by_unit, snap_by_unit = {}, {}
    for r in traj:
        traj_by_unit.setdefault(r["unit"], []).append(r)
    for r in snaps:
        snap_by_unit.setdefault(r["unit"], []).append(r)
    reused_report = {}
    max_reuse_mae = 0.0
    for unit in units:
        d = base / "units" / unit.split("/")[0] / unit.split("/")[1] / unit.split("/")[2]
        done = E.read_json(d / "done.json")
        if done.get("config_sha256") != side["config_sha256"] or done.get("mode") != "formal" or done.get("unit") != unit:
            raise ValueError("unit done identity mismatch: " + unit)
        for fn in ("scores.npz", "index.npz", "trajectory.jsonl", "snapshots.jsonl", "meta.json"):
            if E.sha256_file(d / fn) != done["files"][fn]["sha256"]:
                raise ValueError("unit done hash mismatch: " + unit + "/" + fn)
        meta = E.read_json(d / "meta.json")
        n = int(meta["n_windows"])
        if n != int(cfg["inputs"]["targets"][unit.split("/")[1]]["n_windows"]):
            raise ValueError("unit N mismatch: " + unit)
        scores = _load_npz(d / "scores.npz")
        _check_common_unit_scores(scores, n, combos, snapshots, "formal", unit, primary_step)
        if "Frozen_rerun" not in scores.files or scores["Frozen_rerun"].shape != (n,):
            raise ValueError("Frozen_rerun missing: " + unit)
        by_combo, srows = _check_trajectory_and_snapshots(traj_by_unit, snap_by_unit, combos, snapshots, unit, n, steps_n)
        # Verify snapshot score hashes and stored endpoint hashes.
        for r in srows:
            combo = r["combo"]
            step = int(r["step"])
            key = f"{combo}__step{step:03d}"
            stored = np.asarray(scores[key])
            if "stored_scores_sha256" in r and r["stored_scores_sha256"] != E.array_sha256(stored):
                raise ValueError("stored snapshot score hash mismatch: " + unit + " " + combo + " " + str(step))
            if r["scores_sha256"] != E.array_sha256(stored):
                # The only permitted difference is a reused step-200 endpoint:
                # the snapshot diagnostics belong to the rerun array.
                rerun_key = f"{combo}__step{primary_step:03d}_rerun"
                if not (step == primary_step and combo in reused_map and rerun_key in scores.files
                        and r["scores_sha256"] == E.array_sha256(scores[rerun_key])):
                    raise ValueError("snapshot score hash mismatch: " + unit + " " + combo + " " + str(step))
        idx = _load_npz(d / "index.npz")
        for need in ("starts", "ref", "flow_UU", "flow_G60", "p_G60"):
            if need not in idx.files:
                raise KeyError("formal index missing " + need + " in " + unit)
        if not np.array_equal(idx["starts"], np.arange(n, dtype=np.int64)):
            raise ValueError("formal starts mismatch: " + unit)
        if idx["ref"].shape != (steps_n, batch_n) or idx["flow_UU"].shape != (steps_n, batch_n) or idx["flow_G60"].shape != (steps_n, batch_n):
            raise ValueError("formal index stream shape mismatch: " + unit)
        if not np.isin(idx["flow_G60"], idx["p_G60"]).all() or not np.isin(idx["flow_UU"], np.arange(n)).all():
            raise ValueError("formal index range mismatch: " + unit)
        # Compare with local sealed TS17 arrays when available.
        sealed_cfg = cfg["inputs"]["sealed"][unit]
        sealed_index_path = Path(local_root) / sealed_cfg["index"]["path"]
        if sealed_index_path.is_file():
            old_idx = _load_npz(sealed_index_path)
            if not (np.array_equal(idx["ref"], old_idx["ref"])
                    and np.array_equal(idx["flow_UU"], old_idx["f_UU"])
                    and np.array_equal(idx["flow_G60"], old_idx["f_G60"])
                    and np.array_equal(idx["p_G60"], old_idx["p_G60"])):
                raise ValueError("formal index differs from sealed TS17: " + unit)
            old_scores_path = Path(local_root) / sealed_cfg["scores"]["path"]
            if old_scores_path.is_file():
                old = _load_npz(old_scores_path)
                if not np.array_equal(scores["Frozen"], old["Frozen"]):
                    raise ValueError("canonical Frozen differs from sealed TS17: " + unit)
        for combo, old_key in reused_map.items():
            mc = meta["combos"][combo]
            if not mc.get("endpoint_reused"):
                old = _load_npz(Path(local_root)/cfg["inputs"]["sealed"][unit]["scores"]["path"])
                key=f"{combo}__step{primary_step:03d}"
                assert np.array_equal(scores[key],scores[key+"_rerun"])
                actual=float(np.abs(scores[key]-old[old_key]).mean())
                assert actual>cfg["formal"]["reuse_tolerance_mae"] and abs(actual-mc["reuse_mae"])<1e-8
                continue
            if not mc.get("endpoint_reused") or mc.get("old_endpoint_key") != old_key:
                raise ValueError("reused endpoint metadata missing: " + unit + " " + combo)
            mae = float(mc["reuse_mae"])
            max_reuse_mae = max(max_reuse_mae, mae)
            if mae > float(cfg["formal"]["reuse_tolerance_mae"]):
                raise ValueError("reuse deviation exceeds tolerance: " + unit + " " + combo)
            if mc["reuse_old_sha256"] != E.array_sha256(np.asarray(scores[f"{combo}__step{primary_step:03d}"])):
                raise ValueError("reused endpoint sha mismatch: " + unit + " " + combo)
            # Compare exact old score when local sealed input is present.
            sp = Path(local_root) / cfg["inputs"]["sealed"][unit]["scores"]["path"]
            if sp.is_file():
                old = _load_npz(sp)
                if not np.array_equal(np.asarray(scores[f"{combo}__step{primary_step:03d}"]), np.asarray(old[old_key])):
                    raise ValueError("reused endpoint not identical to sealed TS17: " + unit + " " + combo)
        reused_report[unit] = {c: float(meta["combos"][c]["reuse_mae"]) for c in reused_map}
    if len(traj) != len(units) * len(combos) * steps_n:
        raise ValueError("formal global trajectory row count mismatch")
    if len(snaps) != len(units) * len(combos) * len(snapshots):
        raise ValueError("formal global snapshot row count mismatch")
    return {
        "schema": "ts18-b-verify-formal-v1", "ok": True,
        "config_sha256": side["config_sha256"], "n_units": len(units),
        "n_trajectory_rows": len(traj), "n_snapshot_rows": len(snaps),
        "max_reuse_mae": max_reuse_mae, "reuse_mae": reused_report,
        "zip_sha256": E.sha256_file(zp), "bytes": Path(zp).stat().st_size,
    }


def _verify_oracle_archive(zp, dest, cfg, side, local_root=ROOT):
    base = Path(dest) / "oracle"
    manifest = E.read_json(base / "manifest.json")
    seal = E.read_json(base / "_SEAL.json")
    if E.sha256_file(base / "manifest.json") != seal["manifest_sha256"]:
        raise ValueError("oracle manifest seal hash mismatch")
    if manifest["config_sha256"] != side["config_sha256"] or seal["config_sha256"] != side["config_sha256"]:
        raise ValueError("oracle config hash mismatch vs local inputB")
    listed, actual = _check_file_entries(base, manifest["files"])
    if actual != listed | {"manifest.json", "_SEAL.json"}:
        raise ValueError("oracle archive extra/missing files")
    cfg_copy = E.read_json(base / "config.json")
    if E.canonical_sha256(cfg_copy) != side["config_sha256"]:
        raise ValueError("oracle embedded config canonical hash mismatch")
    cfg = cfg_copy
    units = cfg["units"]
    combos = cfg["oracle"]["combos"]
    snapshots = cfg["formal"].get("snapshots", cfg["snapshots"])
    steps_n = int(cfg["protocol"]["alignment"]["steps"])
    batch_n = int(cfg["protocol"]["alignment"]["batch_size"])
    oracle_pools = cfg["oracle"]["pools"]
    traj = [json.loads(l) for l in (base / "trajectory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    snaps = [json.loads(l) for l in (base / "snapshots.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    traj_by_unit, snap_by_unit = {}, {}
    for r in traj:
        traj_by_unit.setdefault(r["unit"], []).append(r)
    for r in snaps:
        snap_by_unit.setdefault(r["unit"], []).append(r)
    random_hashes_by_target = {}
    for unit in units:
        src, tgt, seed_s = unit.split("/")
        d = base / "units" / src / tgt / seed_s
        done = E.read_json(d / "done.json")
        if done.get("config_sha256") != side["config_sha256"] or done.get("mode") != "oracle" or done.get("unit") != unit:
            raise ValueError("oracle done identity mismatch: " + unit)
        for fn in ("scores.npz", "index.npz", "trajectory.jsonl", "snapshots.jsonl", "meta.json"):
            if E.sha256_file(d / fn) != done["files"][fn]["sha256"]:
                raise ValueError("oracle unit done hash mismatch: " + unit + "/" + fn)
        meta = E.read_json(d / "meta.json")
        n = int(meta["n_windows"])
        scores = _load_npz(d / "scores.npz")
        _check_common_unit_scores(scores, n, combos, snapshots, "oracle", unit)
        _check_trajectory_and_snapshots(traj_by_unit, snap_by_unit, combos, snapshots, unit, n, steps_n)
        idx = _load_npz(d / "index.npz")
        for need in ("starts", "ref", "u", "pool_normal", "flow_normal", "pool_random1", "flow_random1", "pool_random2", "flow_random2", "pool_random3", "flow_random3"):
            if need not in idx.files:
                raise KeyError("oracle index missing " + need + " in " + unit)
        if not np.array_equal(idx["starts"], np.arange(n, dtype=np.int64)):
            raise ValueError("oracle starts mismatch: " + unit)
        pools = {p: np.asarray(idx["pool_" + p], dtype=np.int64) for p in oracle_pools}
        flows = {p: np.asarray(idx["flow_" + p], dtype=np.int64) for p in oracle_pools}
        sizes = {int(v.size) for v in pools.values()}
        if len(sizes) != 1 or 0 in sizes:
            raise ValueError("oracle pools unequal/empty: " + unit)
        if len({E.array_sha256(v) for v in pools.values()}) != 4:
            raise ValueError("oracle pools not distinct: " + unit)
        for p, a in pools.items():
            if a.dtype != np.int64 or a.ndim != 1 or a[0] < 0 or a[-1] >= n or np.any(np.diff(a) <= 0):
                raise ValueError("oracle pool contract mismatch: " + unit + " " + p)
            if flows[p].shape != (steps_n, batch_n) or not np.isin(flows[p], a).all():
                raise ValueError("oracle flow contract mismatch: " + unit + " " + p)
            if not np.array_equal(flows[p], E.flow_for_pool(a, np.asarray(idx["u"], dtype=np.float64))):
                raise ValueError("oracle flow does not use shared u mapping: " + unit + " " + p)
        h = tuple(E.array_sha256(pools[p]) for p in oracle_pools[1:])
        if tgt in random_hashes_by_target and random_hashes_by_target[tgt] != h:
            raise ValueError("oracle random pools not target-level deterministic: " + tgt)
        random_hashes_by_target[tgt] = h
        # Check references and u against sealed TS17 originals if locally present.
        sealed_cfg = cfg["inputs"]["sealed"][unit]
        sip = Path(local_root) / sealed_cfg["index"]["path"]
        if sip.is_file():
            old = _load_npz(sip)
            if not np.array_equal(idx["ref"], old["ref"]):
                raise ValueError("oracle reference stream changed from sealed ref: " + unit)
            want_u = E.oracle_flow_u(old["f_UU"], tgt, int(seed_s[4:]), n)
            if not np.allclose(idx["u"], want_u, rtol=0.0, atol=1e-15):
                raise ValueError("oracle u mismatch: " + unit)
        # Verify target flow uses only the pool membership changed across pools:
        # all four flows are derived from the same u vector and sorted pools.
        u = np.asarray(idx["u"], dtype=np.float64)
        if not np.array_equal(flows["normal"], E.flow_for_pool(pools["normal"], u)):
            raise ValueError("oracle normal flow mismatch: " + unit)
    if len(traj) != len(units) * len(combos) * steps_n:
        raise ValueError("oracle global trajectory row count mismatch")
    if len(snaps) != len(units) * len(combos) * len(snapshots):
        raise ValueError("oracle global snapshot row count mismatch")
    return {
        "schema": "ts18-b-verify-oracle-v1", "ok": True,
        "config_sha256": side["config_sha256"], "n_units": len(units),
        "n_trajectory_rows": len(traj), "n_snapshot_rows": len(snaps),
        "zip_sha256": E.sha256_file(zp), "bytes": Path(zp).stat().st_size,
    }


def verify_archive(zip_path, local_root=ROOT):
    zip_path = Path(zip_path).resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(str(zip_path))
    with tempfile.TemporaryDirectory(prefix="ts18b_verify_") as td:
        with zipfile.ZipFile(zip_path) as zp:
            _safe_extract(zp, td)
            names = set(zp.namelist())
        base = Path(td)
        if "formal/manifest.json" in names:
            cfg, side = E.load_config(local_root)
            return _verify_formal_archive(zip_path, base, cfg, side, local_root)
        if "oracle/manifest.json" in names:
            cfg, side = E.load_config(local_root)
            return _verify_oracle_archive(zip_path, base, cfg, side, local_root)
        if "inputB_manifest.json" in names and "config.json" in names:
            return _verify_input_archive(zip_path, base)
        raise ValueError("unrecognized archive layout: " + str(zip_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archives", nargs="+")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    reports = {}
    for a in args.archives:
        rep = verify_archive(a)
        reports[Path(a).name] = rep
        print("PASS", a, json.dumps({k: v for k, v in rep.items() if k not in ("reuse_mae",)}, ensure_ascii=False))
    if args.json_out:
        out = Path(args.json_out)
        if not out.is_absolute():
            out = Path.cwd() / out
        E.write_json(out, {"schema": "ts18-b-local-acceptance-v1", "ok": True, "archives": reports})
        print("wrote", out)


if __name__ == "__main__":
    main()

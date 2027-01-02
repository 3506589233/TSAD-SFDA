#!/usr/bin/env python3
"""Local label-free TS20 self-test: dynamic channels, old streams, full pipeline with tiny protocol steps."""
from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import proto20 as P20
import selector20 as SEL
import engine20 as E20
from plan20 import normalize_plan, units_for, parse_group, ALL_GROUPS, BASE_GROUPS, EXTRA_GROUPS

def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("[selftest] ok:", msg, flush=True)

def _stream_checks():
    orig, ref = SEL.ts3_alignment_streams("machine-1-2", 42, 1000)
    _check(orig.shape == (200, 128) and ref.shape == (200, 128), "TS3 alignment stream shapes")
    _check(not np.array_equal(orig, ref), "TS3 reference stream independent of target stream")
    n = 240
    rng = np.random.default_rng(123)
    z = rng.standard_normal((n, 16)).astype(np.float32)
    p = rng.random(n).astype(np.float32)
    g60, gm = SEL.g60_pool_from_frozen(z, p, 42)
    _check(len(g60) == n * 60 // 100 and np.all(np.diff(g60) > 0), "G60 size/order boundary")
    _check(gm["k"] == 10 and gm["gap"] == 100, "G60 k=10 gap>=100 rule")
    # Deterministic replay of G60.
    g60b, _ = SEL.g60_pool_from_frozen(z, p, 42)
    _check(np.array_equal(g60, g60b), "G60 deterministic")
    # Protection pools and independent P flow.
    stab = -rng.random(n).astype(np.float64)
    pools, sm = SEL.select_pools(p, stab, "C-1", 42)
    _check(set(pools) == set(E20.PROTECT_POOLS), "P pools H/top/stable/match1..3")
    kh = len(pools["H"])
    _check(kh == max(1, ((n * 2 // 5) * 1 // 10)), "H size rule")
    _check(all(len(pools[k]) == kh for k in E20.PROTECT_POOLS), "control pool equal size")
    bins = ((np.lexsort((np.arange(n), p)).argsort()) * 50 // n)
    hb = np.bincount(bins[pools["H"]], minlength=50)
    for r in (1, 2, 3):
        mb = np.bincount(bins[pools["match%d" % r]], minlength=50)
        _check(np.array_equal(hb, mb), "stratified match%d counts" % r)
        _check(not np.array_equal(pools["match%d" % r], pools["H"]), "match%d is a replacement sample" % r)
    u = SEL.branch_u("C-1", 42, 200, 128, "P")
    _check(u.shape == (200, 128) and u.min() >= 0 and u.max() < 1, "independent P_u stream")
    fh = SEL.map_u(pools["H"], u)
    _check(np.isin(fh, pools["H"]).all() and not np.array_equal(fh, pools["H"]), "P_H mapping boundary")
    fu, fr = SEL.ts3_alignment_streams("C-1", 42, n)
    _check(not np.array_equal(u, fu.astype(np.float64)), "P_u differs from target alignment stream")
    fg = SEL.g60_flow_from_pool(g60, fu, "C-1", 42, n)
    _check(np.isin(fg, g60).all(), "G60 flow contained in G60 pool")
    _check(SEL._target_suffix("machine-1-12") == 12 and SEL._target_suffix("F-5") == 5 and SEL._target_suffix("3") == 3,
           "target suffix seed mapping rule")

def _old_stream_checks():
    # Replay relations on the real SMD TS17 npz files without reading labels.
    smd_inputs = ROOT / "inputs" / "SMD"
    if not smd_inputs.is_dir():
        print("[selftest] skip real SMD old stream replay (no inputs/SMD)", flush=True)
        return
    plan_file = ROOT / "plan.json"
    if not plan_file.is_file():
        return
    norm, _ = normalize_plan(ROOT, plan_file)
    smd_units = [u for u in units_for(norm, dataset_filter="SMD")]
    checked = 0
    for u in smd_units:
        old = E20.old_stream_path(ROOT, u["task"], u["seed"])
        if not old.is_file():
            continue
        arr = np.load(E20.raw_path(ROOT, u["task"]), mmap_mode="r", allow_pickle=False)
        n = int(arr.shape[0]) - P20.WINDOW
        accepted, info = SEL.load_and_check_old_streams(old, u["target"], u["seed"], n, frozen_replay=None)
        _check(accepted is not None, "old SMD stream replay %s" % u["id"])
        checked += 1
        if checked >= 3:
            break
    _check(checked > 0, "found and replayed SMD old streams")

def _model_channel_checks():
    # Dynamic-channel strict state_dict compatibility for the canonical TS19 width.
    for C in (38, 20, 55):
        cfg = {"num_inputs": C, "num_classes": 2, "channels": [128, 256, 512],
               "kernel_size": 7, "dilation_factor": 3, "stride": 1, "dropout": 0.1}
        m = P20.build_model_from_cfg(cfg)
        _check(tuple(m.encoder.network[0].conv1.weight.shape) == (128, C, 7), "canonical TCN input shape C=%d" % C)
        sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
        m2 = P20.build_model_from_cfg(cfg, sd)
        _check(P20.sd_equal(sd, m2.state_dict()), "strict pure-state reload C=%d" % C)
        from _vendor.recover import ops as O17
        rec = O17.make("conv", channels=C)
        _check(rec.net[0].in_channels == C + 1 and rec.net[4].out_channels == C, "dynamic recoverer shape C=%d" % C)
    # Real SMD frozen replay on a tiny batch if the sealed weights/input exist.
    plan_file = ROOT / "plan.json"
    raw = ROOT / "inputs" / "SMD" / "machine-1-2.npy"
    w = ROOT / "weights" / "SMD" / "machine-1-1" / "seed42.pt"
    old = ROOT / "inputs" / "SMD" / "machine-1-1" / "machine-1-2" / "seed42.npz"
    if plan_file.is_file() and raw.is_file() and w.is_file() and old.is_file():
        norm, _ = normalize_plan(ROOT, plan_file)
        cfg = P20.model_config_from_plan(norm, 38)
        sd = P20.load_pure_state_dict(w)
        m = P20.build_model_from_cfg(cfg, sd)
        m.eval()
        raw_np = np.load(raw, allow_pickle=False)
        wnd = P20.target_windows_from_raw(raw_np)[:8]
        logits, _ = P20.infer_full(m, torch.from_numpy(wnd), torch.device("cpu"), 8)
        p = P20.anomaly_prob(logits)
        with np.load(old, allow_pickle=False) as z:
            fo = np.asarray(z["frozen"])[:8]
        mae = float(np.abs(p.astype(np.float64) - fo.astype(np.float64)).mean())
        _check(mae < 5e-4, "real SMD Frozen replay first 8 windows mae=%.3g" % mae)
    else:
        print("[selftest] skip real SMD Frozen replay (assets absent)", flush=True)

def _device_audit_check():
    # Local torch is CPU-only; use a meta-device model with CPU x so any
    # accidental x.device initialization is caught by Bank's device audit.
    from _vendor.align import bank as B17
    C = 20
    cfg = {"num_inputs": C, "num_classes": 2, "channels": [4, 4, 4],
           "kernel_size": 7, "dilation_factor": 3, "stride": 1, "dropout": 0.1}
    m = P20.build_model_from_cfg(cfg).to("meta")
    x = torch.zeros((16, 100, C), dtype=torch.float32)
    b = B17.Bank(x, m, {})
    devs = [b._rec.device, b._entropy.device, b._normal.device, b._valid.device,
            b._anchor_seen.device, b._anchor_seen_valid.device, b._anchor_count.device, b._orig_feat.device]
    _check(all(str(d) == "meta" for d in devs), "Bank tensors follow model device, not CPU x.device")


def _tiny_state_dict(C, widths=(8, 8, 8), seed=7):
    torch.manual_seed(seed)
    cfg = {"num_inputs": C, "num_classes": 2, "channels": list(widths),
           "kernel_size": 7, "dilation_factor": 3, "stride": 1, "dropout": 0.1}
    m = P20.build_model_from_cfg(cfg)
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, cfg

def _end_to_end_checks():
    original = {
        "steps": P20.STEPS, "batch": P20.BATCH, "eval_batch": P20.EVAL_BATCH,
        "nh": dict(P20.NH_CONFIG), "s_selector": dict(SEL.SELECTOR), "s_stability": dict(SEL.STABILITY),
        "s_steps": SEL.STEPS, "s_batch": SEL.BATCH,
    }
    with tempfile.TemporaryDirectory(prefix="ts20_selftest_") as td:
        root = Path(td)
        (root / "inputs").mkdir(parents=True)
        (root / "weights").mkdir(parents=True)
        N = 160
        T = N + P20.WINDOW
        rng = np.random.default_rng(20260102)
        specs = [
            ("Toy38", "s38", "t38", 38, True, "tiny38", (8, 8, 8)),
            ("Toy20", "s20", "t20", 20, False, "tiny20", (8, 8, 8)),
            ("Toy55", "s55", "t55", 55, False, "tiny55", (8, 8, 8)),
        ]
        tasks = []
        sources = []
        mapping = {}
        c_for_ds = {}
        old_data = {}
        for ds, src, tgt, C, extra, model_key, widths in specs:
            c_for_ds[ds] = C
            raw = rng.standard_normal((T, C)).astype(np.float64) + np.linspace(0, 2, T)[:, None]
            raw[:, 0] = np.linspace(-1, 1, T)
            if C > 3:
                raw[:, 1] = 0.0  # inactive channel test for NoiseCos
            ip = root / "inputs" / ds / (tgt + ".npy")
            ip.parent.mkdir(parents=True, exist_ok=True)
            np.save(ip, raw)
            sd, cfg = _tiny_state_dict(C, widths, seed=C)
            wp = root / "weights" / ds / src / "seed42.pt"
            wp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(sd, wp)
            groups = list(BASE_GROUPS + (EXTRA_GROUPS if extra else ()))
            tasks.append({"dataset": ds, "source": src, "target": tgt, "extra": extra, "groups": groups})
            sources.append({"dataset": ds, "source": src, "channels": C, "split": [0, 130, 150]})
            mapping[ds + "/" + tgt] = {"shape": [T, C], "points": T, "windows": N}
        # Add an old SMD-style npz for Toy20 to exercise verified Frozen/stream reuse.
        # Build a tiny-state raw replay for frozen.
        raw20 = np.load(root / "inputs" / "Toy20" / "t20.npy", allow_pickle=False)
        sd20, cfg20 = _tiny_state_dict(20, (8, 8, 8), seed=20)
        m20 = P20.build_model_from_cfg(cfg20, sd20)
        m20.eval()
        logits20, z20 = P20.infer_full(m20, torch.from_numpy(P20.target_windows_from_raw(raw20)), torch.device("cpu"), 32)
        p20 = P20.anomaly_prob(logits20)
        old_dir = root / "inputs" / "Toy20" / "s20" / "t20"
        old_dir.mkdir(parents=True, exist_ok=True)
        old = old_dir / "seed42.npz"
        plan = {"version": "TS20.1-selftest", "seeds": [42], "tasks": tasks, "sources": sources,
                "mapping": mapping, "model": {"num_channels": 2, "channels": [8, 8, 8],
                "kernel_size": 7, "dilation_factor": 3, "stride": 1, "dropout": 0.1,
                "num_inputs": {"Toy38": 38, "Toy20": 20, "Toy55": 55}}}
        plan_path = root / "plan.json"
        P20.write_json(plan_path, plan)
        norm, _ = normalize_plan(root, plan_path)
        units = units_for(norm)
        _check(len(units) == 3, "synthetic plan expanded to 3 units")
        # Reduced protocol only inside this selftest process.
        P20.STEPS = 2
        P20.BATCH = 8
        P20.EVAL_BATCH = 32
        P20.NH_CONFIG.update({"steps": 2, "batch": 8})
        SEL.STEPS = 2
        SEL.BATCH = 8
        # Build tiny old npz with agreed keys and exact stream relations under reduced shape.
        n = N
        orig_old, ref_old = SEL.ts3_alignment_streams("t20", 42, n)
        p_g60, _ = SEL.g60_pool_from_frozen(z20, p20, 42)
        f_g60_old = SEL.g60_flow_from_pool(p_g60, orig_old, "t20", 42, n)
        np.savez_compressed(old, ref=ref_old, f_uu=orig_old, f_g60=f_g60_old, p_g60=p_g60, frozen=p20.astype(np.float32))
        # A corrupted old stream/Frozen file must be rejected (triggering uniform regeneration).
        bad_old = old_dir / "bad_seed42.npz"
        bad_frozen = p20.astype(np.float32).copy(); bad_frozen[0] = 0.0 if abs(float(bad_frozen[0]) - 1.0) < 1e-6 else 1.0
        np.savez_compressed(bad_old, ref=ref_old, f_uu=orig_old, f_g60=f_g60_old, p_g60=p_g60, frozen=bad_frozen)
        acc_bad, info_bad = SEL.load_and_check_old_streams(bad_old, "t20", 42, n, frozen_replay=p20)
        _check(acc_bad is None and not info_bad["accepted"], "old stream Frozen mismatch rejected for uniform regeneration")
        bad_old.unlink()
        # End-to-end with an injected interruption after 2 groups to test resume missing groups only.
        u20 = next(u for u in units if u["dataset"] == "Toy20")
        orig_lot = E20._load_or_train_group
        trained_counter = {"n": 0}
        def interrupting(*args, **kwargs):
            res = orig_lot(*args, **kwargs)
            if not res[3]:
                trained_counter["n"] += 1
                if trained_counter["n"] == 2:
                    raise RuntimeError("synthetic interruption after two trained groups")
            return res
        E20._load_or_train_group = interrupting
        try:
            try:
                E20.process_unit(root, norm, u20, device="cpu")
                raise AssertionError("synthetic interruption did not fire")
            except RuntimeError as exc:
                _check("synthetic interruption" in str(exc), "interruption leaves resumable work cache")
        finally:
            E20._load_or_train_group = orig_lot
        res20 = E20.process_unit(root, norm, u20, device="cpu")
        _check(res20["resumed_groups"] == 2 and res20["trained_groups"] == 10, "resume only missing groups: %r" % res20)
        _check(E20.verify_unit_result(root, norm, u20["task"], 42, require_done=True, deep=True)["ok"],
               "Toy20 old-stream reuse unit verified")
        _check(not (root / "work" / u20["id"]).exists(), "Toy20 work cache removed after done")
        # Skip verified done.
        res20b = E20.process_unit(root, norm, u20, device="cpu")
        _check(res20b.get("skipped") is True, "verified done unit skipped")
        # Run the two new-domain units (including all 21 groups for C=38).
        for ds in ("Toy38", "Toy55"):
            u = next(x for x in units if x["dataset"] == ds)
            res = E20.process_unit(root, norm, u, device="cpu")
            _check(E20.verify_unit_result(root, norm, u["task"], 42, require_done=True, deep=True)["ok"],
                   "%s full group pipeline verified" % ds)
            _check(res["trained_groups"] == (20 if ds == "Toy38" else 12), "%s trained group count" % ds)
            _check(not (root / "work" / u["id"]).exists(), "%s work cache removed" % ds)
        # Inspect schema/keys invariants.
        d38 = root / "result" / next(u["id"] for u in units if u["dataset"] == "Toy38")
        with np.load(d38 / "scores.npz", allow_pickle=False) as z:
            _check(len(z.files) == 21 and "J_UU_A" in z.files and "J_UU_A_match3" in z.files, "21 group scores incl extras")
            _check(all(z[k].shape == (N,) for k in z.files), "all scores full-window 1-D")
        with np.load(d38 / "index.npz", allow_pickle=False) as z:
            _check(set(z.files) == set(E20.REQUIRED_INDEX_KEYS), "index required key set")
            _check(z["p"].shape == (N,) and z["stability"].shape == (N,), "p/stability full length")
            _check(all(z[k].ndim == 1 for k in ("H", "top", "stable", "match1", "match2", "match3", "G60")),
                   "all pool indices 1-D starts")
        done = P20.read_json(d38 / "done.json")
        _check(isinstance(done.get("files"), dict) and all(isinstance(v, str) and len(v) == 64 for v in done["files"].values()),
               "done.files relative-name -> sha256 map")
        meta = P20.read_json(d38 / "meta.json")
        _check(meta["cleanup"]["work_dir_removed"] and all(x["removed"] for x in meta["cleanup"]["large_caches"]),
               "large cache hashes recorded and removal marked")
        _check(meta["H_boundary"]["size"] == len(np.load(d38 / "index.npz")["H"]) and
               meta["G60_boundary"]["size"] == len(np.load(d38 / "index.npz")["G60"]),
               "H/G60 size boundaries recorded")
        # Corruption detection.
        bad = root / "result" / u20["id"] / "scores.npz"
        backup = bad.read_bytes()
        bad.write_bytes(backup + b"\0")
        vr = E20.verify_unit_result(root, norm, u20["task"], 42, require_done=True, deep=True)
        _check(not vr["ok"], "done hash corruption detected")
        bad.write_bytes(backup)
    # Restore canonical globals.
    P20.STEPS = original["steps"]
    P20.BATCH = original["batch"]
    P20.EVAL_BATCH = original["eval_batch"]
    P20.NH_CONFIG.clear(); P20.NH_CONFIG.update(original["nh"])
    SEL.SELECTOR.clear(); SEL.SELECTOR.update(original["s_selector"])
    SEL.STABILITY.clear(); SEL.STABILITY.update(original["s_stability"])
    SEL.STEPS = original["s_steps"]
    SEL.BATCH = original["s_batch"]
    _check(P20.STEPS == 200 and P20.BATCH == 128 and P20.NH_CONFIG["steps"] == 500, "canonical protocol restored")

def main():
    t0 = time.time()
    print("[selftest] start", flush=True)
    _check(all(parse_group(g)["name"] == g for g in ALL_GROUPS), "group grammar covers all 21 groups")
    try:
        parse_group("bad_group")
        raise AssertionError("bad group accepted")
    except ValueError:
        print("[selftest] ok: bad group rejected", flush=True)
    _stream_checks()
    _old_stream_checks()
    _model_channel_checks()
    _device_audit_check()
    saved = {"steps": P20.STEPS, "batch": P20.BATCH, "eval_batch": P20.EVAL_BATCH,
             "nh": dict(P20.NH_CONFIG), "selector": dict(SEL.SELECTOR), "stability": dict(SEL.STABILITY),
             "s_steps": SEL.STEPS, "s_batch": SEL.BATCH}
    try:
        _end_to_end_checks()
    finally:
        P20.STEPS = saved["steps"]
        P20.BATCH = saved["batch"]
        P20.EVAL_BATCH = saved["eval_batch"]
        P20.NH_CONFIG.clear(); P20.NH_CONFIG.update(saved["nh"])
        SEL.SELECTOR.clear(); SEL.SELECTOR.update(saved["selector"])
        SEL.STABILITY.clear(); SEL.STABILITY.update(saved["stability"])
        SEL.STEPS = saved["s_steps"]
        SEL.BATCH = saved["s_batch"]
    print("[selftest] ALL PASSED in %.1fs" % (time.time() - t0), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

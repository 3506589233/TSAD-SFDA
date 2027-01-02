#!/usr/bin/env python3
"""TS21 local no-label self-test (synthetic replay vs TS20 _train_group, pools, channels, resume)."""
from __future__ import annotations

import json
import shutil
import subprocess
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

import runner as R
P20, SEL, E20, PLAN20 = R.P20, R.SEL, R.E20, R.PLAN20


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("[selftest] ok:", msg, flush=True)


def _snap():
    return {"steps": P20.STEPS, "batch": P20.BATCH, "eval": P20.EVAL_BATCH,
            "nh": dict(P20.NH_CONFIG), "s_steps": SEL.STEPS, "s_batch": SEL.BATCH,
            "selector": dict(SEL.SELECTOR), "stability": dict(SEL.STABILITY)}


def _restore(s):
    P20.STEPS, P20.BATCH, P20.EVAL_BATCH = s["steps"], s["batch"], s["eval"]
    P20.NH_CONFIG.clear(); P20.NH_CONFIG.update(s["nh"])
    SEL.STEPS, SEL.BATCH = s["s_steps"], s["s_batch"]
    SEL.SELECTOR.clear(); SEL.SELECTOR.update(s["selector"])
    SEL.STABILITY.clear(); SEL.STABILITY.update(s["stability"])


def _tiny_model(C, widths=(8, 8, 8), seed=7):
    torch.manual_seed(seed)
    cfg = {"num_inputs": C, "num_classes": 2, "channels": list(widths),
           "kernel_size": 7, "dilation_factor": 3, "stride": 1, "dropout": 0.1}
    m = P20.build_model_from_cfg(cfg)
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, cfg


def _make_raw(C, T, seed):
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((T, C)).astype(np.float64) + np.linspace(0, 2, T)[:, None]
    raw[:, 0] = np.linspace(-1, 1, T)
    if C > 3:
        raw[:, 1] = 0.0
    return raw


def _logits_for_p(p):
    p = torch.tensor(p, dtype=torch.float32)
    z = torch.log(p / (1.0 - p))
    return torch.stack([torch.zeros_like(z), z], dim=1)


def _direction_checks():
    _check(R.parse_new_group("Ah")["anomaly_weight"] == 0.5 and R.parse_new_group("Ah")["normal"] is None,
           "Ah has no normal branch and anomaly weight 0.5")
    _check(R.parse_new_group("Sh")["anomaly_weight"] == 0.5 and R.parse_new_group("Sh")["anomaly"] == "S",
           "Sh anomaly S weight 0.5")
    _check(R.parse_new_group("AC")["anomaly"] == "A" and R.parse_new_group("AC")["normal"] == "C"
           and R.parse_new_group("AC")["anomaly_weight"] == 1.0, "AC = A + C weight 1")
    _check(R.parse_new_group("SR")["anomaly"] == "S" and R.parse_new_group("SR")["normal"] == "R",
           "SR = S + R")
    for bad in ("00", "J_UU_0", "AK", "RC", "0h"):
        try:
            R.parse_new_group(bad)
            raise AssertionError("bad group accepted: " + bad)
        except ValueError:
            pass
    print("[selftest] ok: bad TS21 group names rejected", flush=True)
    p0 = torch.tensor([0.2, 0.5], requires_grad=True)
    l_below = _logits_for_p([0.10, 0.30]).requires_grad_(True)
    l_above = _logits_for_p([0.35, 0.60]).requires_grad_(True)
    loss_b = R.normal_loss(l_below, p0, "R")
    _check(abs(float(loss_b)) <= 1e-12, "R loss zero below p0+0.05")
    loss_b.backward()
    loss_a = R.normal_loss(l_above, p0, "R")
    exp = ((0.35 - 0.2 - 0.05) ** 2 + (0.60 - 0.5 - 0.05) ** 2) / 2.0
    _check(abs(float(loss_a) - exp) < 1e-5, "R loss = mean(relu(p-p0-0.05)^2) direction upward only")
    loss_a.backward()
    _check(p0.grad is None, "R p0 detached (no gradient to p0)")
    _check(l_below.grad is None or float(l_below.grad.abs().max()) == 0.0,
           "R gradient zero below threshold")
    _check(float(l_above.grad[0].abs().sum()) > 0.0 and float(l_above.grad[1].abs().sum()) > 0.0,
           "R gradient nonzero above threshold")
    p0b = torch.tensor([0.5], requires_grad=True)
    grad = torch.autograd.grad(R.normal_loss(_logits_for_p([0.4]).requires_grad_(True), p0b, "R"),
                               p0b, allow_unused=True)[0]
    _check(grad is None or float(grad.abs().max()) == 0.0, "R p0 requires_grad receives no gradient")
    l_good = torch.tensor([[2.0, 0.0]], requires_grad=True)
    l_bad = torch.tensor([[0.0, 2.0]], requires_grad=True)
    c_good = R.normal_loss(l_good, torch.tensor([0.0]), "C")
    c_bad = R.normal_loss(l_bad, torch.tensor([0.0]), "C")
    _check(float(c_good) < float(c_bad), "C cross-entropy favors class 0")
    a_good = R.anomaly_loss(l_bad, torch.tensor([0.0]), "A")
    a_bad = R.anomaly_loss(l_good, torch.tensor([0.0]), "A")
    _check(float(a_good) < float(a_bad), "A cross-entropy favors class 1 anomaly")
    p0s = torch.tensor([0.8])
    s_low = R.anomaly_loss(_logits_for_p([0.6]), p0s, "S")
    s_high = R.anomaly_loss(_logits_for_p([0.9]), p0s, "S")
    _check(abs(float(s_low) - 0.04) < 1e-5 and float(s_high) == 0.0,
           "S = relu(p0-p)^2 one-sided decrease")


def _channel_shape_checks():
    from _vendor.recover import ops as O17
    for C in (38, 20, 55):
        cfg = {"num_inputs": C, "num_classes": 2, "channels": [128, 256, 512],
               "kernel_size": 7, "dilation_factor": 3, "stride": 1, "dropout": 0.1}
        m = P20.build_model_from_cfg(cfg)
        _check(tuple(m.encoder.network[0].conv1.weight.shape) == (128, C, 7),
               "canonical TCN input conv shape C=%d" % C)
        del m
        rec = O17.make("conv", channels=C)
        _check(rec.net[0].in_channels == C + 1 and rec.net[4].out_channels == C,
               "dynamic NH recoverer shape C=%d" % C)


def _pool_checks():
    p = np.array([0.5, 0.1, 0.1, 0.9, 0.2, 0.2, 0.3, 0.4, 0.05, 0.6], dtype=np.float32)
    H = np.array([1], dtype=np.int64)
    N = R.compute_n_pool(p, H)
    _check(np.array_equal(N, np.array([2, 8], dtype=np.int64)),
           "N lowest floor(20%) by p, ties start asc, excluding H, stored asc")
    N2 = R.compute_n_pool(p, np.array([8], dtype=np.int64))
    _check(np.array_equal(N2, np.array([1, 2], dtype=np.int64)), "N excludes H without replacing")
    p_small = np.array([0.1, 0.1, 0.2, 0.3], dtype=np.float32)
    _check(R.compute_n_pool(p_small, np.array([0])).size == 0, "N empty when floor(0.2*n)==0")


def _empty_and_freeze_checks():
    C = 38
    n = 16
    sd, _ = _tiny_model(C, (8, 8, 8), seed=3)
    raw = _make_raw(C, n + 100, 11)
    x_np = P20.target_windows_from_raw(raw)
    x_t = torch.from_numpy(x_np)
    y_mm = x_np.copy()
    p_frozen = np.linspace(0.1, 0.9, n, dtype=np.float32)
    plan = {"model": {"num_classes": 2, "channels": [8, 8, 8], "kernel_size": 7,
                      "dilation_factor": 3, "stride": 1, "dropout": 0.1}}
    unit = {"id": "Toy/s/t/seed42", "dataset": "Toy", "source": "s", "target": "t",
            "seed": 42, "groups": ["0C"]}
    task = R.make_task20(unit, C, plan)
    norm = {"model": plan["model"], "plan_file_sha256": "0" * 64, "plan_sha256": "0" * 64}
    dev = torch.device("cpu")
    ref_flow = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)
    tgt_flow = np.array([[8, 9, 10, 11, 12, 13, 14, 15], [0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)
    H_pool = np.array([0, 1, 2], dtype=np.int64)
    PH = np.array([[0, 1, 2, 0, 1, 2, 0, 1], [0, 1, 2, 0, 1, 2, 0, 1]], dtype=np.int64)
    flows = {"ref": ref_flow, "f_uu": tgt_flow, "P_H": PH, "P_N": np.empty((0,), dtype=np.int64)}
    scores, rows, meta = R.train_group_ts21(
        norm, task, 42, unit["id"], "0C", R.parse_new_group("0C"), x_t, flows, p_frozen,
        y_mm, sd, dev, None, H_pool=H_pool, N_pool=np.empty(0, dtype=np.int64))
    _check(len(rows) == int(P20.STEPS) and all(list(r["losses"].keys()) == ["M"] for r in rows),
           "empty N pool skips normal branch; alignment only for 0C")
    _check(all(r["normal_branch_active"] is False and r["R_active_ratio"] is None for r in rows),
           "empty N branch logs inactive/no R ratio")
    _check(meta["empty_pools"] == ["N"] and meta["gradient_paths"]["normal"] is None,
           "empty N marked and normal gradient path None")
    _check(all(r["reference_requires_grad"] is True and r["target_requires_grad"] is True
               and r["shared_two_branch_grad_ok"] is True for r in rows),
           "J_UU reference and target both require grad / connected")
    _check(rows[0]["reference_grad_norm_step1"] > 0 and rows[0]["target_grad_norm_step1"] > 0,
           "both J sides receive nonzero step1 gradient")
    _check(all(r["classifier_grad_none"] is True and r["model_training"] is False for r in rows),
           "classifier frozen/no grad and eval mode")
    _check(meta["classifier_unchanged"] is True and meta["classifier_digest_initial"] == meta["classifier_digest_final"]
           and meta["encoder_changed"] is True, "classifier unchanged; encoder updated")
    # H empty -> anomaly branch skipped for Ah.
    flows_h = {"ref": ref_flow, "f_uu": tgt_flow, "P_H": np.empty((0,), dtype=np.int64),
               "P_N": np.array([[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int64)}
    _, rows_h, meta_h = R.train_group_ts21(
        norm, task, 42, unit["id"], "Ah", R.parse_new_group("Ah"), x_t, flows_h, p_frozen,
        y_mm, sd, dev, None, H_pool=np.empty(0, dtype=np.int64), N_pool=np.arange(n, dtype=np.int64))
    _check(all(list(r["losses"].keys()) == ["M"] for r in rows_h) and meta_h["empty_pools"] == ["H"]
           and meta_h["gradient_paths"]["anomaly"] is None, "empty H pool skips anomaly branch (Ah only M)")
    # Sh with H nonempty,N empty: anomaly S weight 0.5, total = M + 0.5*PS.
    _, rows_s, meta_s = R.train_group_ts21(
        norm, task, 42, unit["id"], "Sh", R.parse_new_group("Sh"), x_t, flows, p_frozen,
        y_mm, sd, dev, None, H_pool=H_pool, N_pool=np.empty(0, dtype=np.int64))
    _check(all(list(r["losses"].keys()) == ["M", "PS"] for r in rows_s)
           and all(abs(r["loss_weights"]["PS"] - 0.5) < 1e-12 for r in rows_s),
           "Sh h-branch anomaly weight 0.5")
    _check(all(abs(r["loss_total"] - (r["loss_M"] + 0.5 * r["losses"]["PS"])) < 2e-5 for r in rows_s),
           "Sh total loss = M + 0.5*S anomaly")
    # AR with both pools: anomaly A + normal R, R active ratio logged.
    N_pool = np.arange(8, 16, dtype=np.int64)
    flows_ar = {"ref": ref_flow, "f_uu": tgt_flow, "P_H": PH,
                "P_N": np.array([[8, 9, 10, 11, 12, 13, 14, 15], [8, 9, 10, 11, 12, 13, 14, 15]], dtype=np.int64)}
    _, rows_r, meta_r = R.train_group_ts21(
        norm, task, 42, unit["id"], "AR", R.parse_new_group("AR"), x_t, flows_ar, p_frozen,
        y_mm, sd, dev, None, H_pool=H_pool, N_pool=N_pool)
    _check(all(list(r["losses"].keys()) == ["M", "PA", "NR"] for r in rows_r)
           and all(r["R_active_ratio"] is not None and 0.0 <= r["R_active_ratio"] <= 1.0 for r in rows_r),
           "AR = alignment + anomaly A + normal R with R active ratio")
    _check(all(abs(r["loss_total"] - (r["loss_M"] + r["losses"]["PA"] + r["losses"]["NR"])) < 2e-5 for r in rows_r),
           "AR branch mean weights all 1")
    _check(meta_r["gradient_paths"]["anomaly"]["mode"] == "A" and meta_r["gradient_paths"]["normal"]["mode"] == "R"
           and meta_r["classifier_unchanged"] is True, "AR gradient paths and frozen classifier")


def _save_target(root, ds, src, tgt, C, raw_seed, sd):
    raw = _make_raw(C, 160 + 100, raw_seed)
    rp = root / "inputs" / ds / (tgt + ".npy")
    rp.parent.mkdir(parents=True, exist_ok=True)
    np.save(rp, raw)
    wp = root / "weights" / ds / src / "seed42.pt"
    wp.parent.mkdir(parents=True, exist_ok=True)
    if not wp.is_file():
        torch.save(sd, wp)
    return rp, wp


def _make_history(root, unit, plan, plan_path, sd, ch):
    task = R.make_task20(unit, ch, plan)
    norm = R.make_norm20(plan, plan_path)
    dev = torch.device("cpu")
    identity, identity_hash = E20._identity(root, norm, task, 42)
    prep_meta, index, flows, p_frozen, stability, raw = E20._prepare(
        root, norm, task, 42, identity, identity_hash, dev, unit["id"])
    raw_arr, _ = E20._load_raw(root, task)
    x_np = P20.target_windows_from_raw(np.asarray(raw_arr, dtype=np.float64))
    nh_meta, yp, zp = E20._load_or_compute_nh(
        root, norm, task, 42, identity, identity_hash, x_np, sd, dev, unit["id"], None)
    hd = R.history_dir(root, unit)
    hd.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(hd / "index.npz", **index)
    np.savez_compressed(hd / "flows.npz", **flows)
    meta = {"schema": "ts20-unit-meta-v1", "unit": unit["id"], "dataset": unit["dataset"],
            "source": unit["source"], "target": unit["target"], "seed": 42,
            "n": int(p_frozen.shape[0]), "steps": int(P20.STEPS), "batch": int(P20.BATCH),
            "nh": {"y_sha256": nh_meta["y_sha256"], "z_sha256": nh_meta["z_sha256"],
                   "diag": nh_meta["diag"]}}
    P20.write_json(hd / "meta.json", meta)
    shutil.rmtree(R.work_dir(root, unit["id"]), ignore_errors=True)
    return meta


def _pipeline_checks():
    with tempfile.TemporaryDirectory(prefix="ts21_selftest_") as td:
        root = Path(td)
        n = 160
        specs = [
            ("Toy38", "s38", "t38rep", 38, 101, ["Frozen", "F0", "00", "A0", "S0"]),
            ("Toy38", "s38", "t38new", 38, 102, list(R.NEW_GROUPS)),
            ("Toy20", "s20", "t20", 20, 103, ["Frozen", "F0", "00", "A0", "S0"]),
            ("Toy20", "s20", "t20h", 20, 104, list(R.NEW_GROUPS)),
            ("Toy20", "s20", "t20m", 20, 105, ["0C", "Ah"]),
            ("Toy55", "s55", "t55", 55, 106, list(R.NEW_GROUPS)),
        ]
        sds = {}
        units_in = []
        for i, (ds, src, tgt, C, rseed, groups) in enumerate(specs):
            if C not in sds:
                sds[C] = _tiny_model(C, (8, 8, 8), seed=C)[0]
            _save_target(root, ds, src, tgt, C, rseed, sds[C])
            units_in.append({"dataset": ds, "source": src, "target": tgt,
                             "seed": 42, "groups": groups})
        plan = {"version": "TS21-selftest", "model": {"num_classes": 2, "channels": [8, 8, 8],
                "kernel_size": 7, "dilation_factor": 3, "stride": 1, "dropout": 0.1,
                "num_inputs": {"Toy38": 38, "Toy20": 20, "Toy55": 55}},
                "units": units_in, "tasks": []}
        plan_path = root / "plan.json"
        P20.write_json(plan_path, plan)
        raw_plan, units, norm_path = R.normalize_plan(root, plan_path)
        _check(len(units) == 6 and all(isinstance(u["seed"], int) for u in units),
               "TS21 plan units normalized (string ids, integer seed)")
        by_id = {u["id"]: u for u in units}
        dev = torch.device("cpu")

        # Toy20 old-stream reuse setup.
        unit_t20 = by_id["Toy20/s20/t20/seed42"]
        raw20 = np.load(root / "inputs" / "Toy20" / "t20.npy", allow_pickle=False)
        m20 = P20.build_model_from_cfg(
            {"num_inputs": 20, "num_classes": 2, "channels": [8, 8, 8], "kernel_size": 7,
             "dilation_factor": 3, "stride": 1, "dropout": 0.1}, sds[20])
        logits20, z20 = P20.infer_full(m20, torch.from_numpy(P20.target_windows_from_raw(raw20)), dev, 32)
        p20 = P20.anomaly_prob(logits20)
        orig20, ref20 = SEL.ts3_alignment_streams("t20", 42, n)
        g60, _ = SEL.g60_pool_from_frozen(z20, p20, 42)
        fg60 = SEL.g60_flow_from_pool(g60, orig20, "t20", 42, n)
        oldp = root / "inputs" / "Toy20" / "s20" / "t20" / "seed42.npz"
        oldp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(oldp, ref=ref20, f_uu=orig20, f_g60=fg60, p_g60=g60,
                            frozen=p20.astype(np.float32))

        # Synthetic history for t20h (matching NH) and t20m (corrupted y summary).
        unit_h = by_id["Toy20/s20/t20h/seed42"]
        unit_m = by_id["Toy20/s20/t20m/seed42"]
        hist_h_meta = _make_history(root, unit_h, raw_plan, plan_path, sds[20], 20)
        hist_m_meta = _make_history(root, unit_m, raw_plan, plan_path, sds[20], 20)
        hd_m = R.history_dir(root, unit_m)
        bad_meta = P20.read_json(hd_m / "meta.json")
        bad_meta["nh"]["y_sha256"] = "0" * 64
        bad_meta["nh"]["diag"]["nh_recovered_sha256"] = "0" * 64
        P20.write_json(hd_m / "meta.json", bad_meta)

        # --- Synthetic replay vs TS20 original _train_group for 00/A0/S0 ---
        unit_rep = by_id["Toy38/s38/t38rep/seed42"]
        task20 = R.make_task20(unit_rep, 38, raw_plan)
        norm20 = R.make_norm20(raw_plan, plan_path)
        identity, identity_hash = E20._identity(root, norm20, task20, 42)
        prep_meta, index, flows, p_frozen, stability, raw = E20._prepare(
            root, norm20, task20, 42, identity, identity_hash, dev, unit_rep["id"])
        raw_arr, _ = E20._load_raw(root, task20)
        x_np = P20.target_windows_from_raw(np.asarray(raw_arr, dtype=np.float64))
        x_t = torch.from_numpy(x_np)
        source_sd = P20.load_pure_state_dict(E20.weight_path(root, task20, 42))
        nh_meta, yp, zp = E20._load_or_compute_nh(
            root, norm20, task20, 42, identity, identity_hash, x_np, source_sd, dev, unit_rep["id"], None)
        y_mm = np.load(yp, mmap_mode="r", allow_pickle=False)
        z_nh_np = np.ascontiguousarray(np.load(zp, allow_pickle=False), dtype=np.float32)
        ref_scores = {}
        ref_rows = {}
        for g in ("00", "A0", "S0"):
            spec = PLAN20.parse_group(R.ALIASES[g])
            sc, rw, _ = E20._train_group(norm20, task20, 42, unit_rep["id"], g, spec, x_t, flows,
                                         p_frozen, y_mm, z_nh_np, source_sd, dev, None)
            ref_scores[g] = sc
            ref_rows[g] = rw
        y_mm._mmap.close()
        del y_mm
        z_nh_np = None
        res_rep = R.process_unit(root, raw_plan, plan_path, unit_rep, device=dev)
        _check(res_rep["skipped"] is False and res_rep["trained_groups"] == 4,
               "TS38 base pipeline trained F0/00/A0/S0 (Frozen reused)")
        d_rep = R.result_dir(root, unit_rep["id"])
        with np.load(d_rep / "scores.npz", allow_pickle=False) as z:
            for g in ("00", "A0", "S0"):
                _check(np.array_equal(z[g], ref_scores[g]),
                       "replay vs TS20 _train_group exact scores %s" % g)
        rows_rep = [json.loads(x) for x in (d_rep / "trajectory.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        for g in ("00", "A0", "S0"):
            got = [r for r in rows_rep if r["group"] == g]
            _check(got == ref_rows[g],
                   "replay vs TS20 _train_group exact trajectory %s" % g)
        meta_rep = P20.read_json(d_rep / "meta.json")
        _check(meta_rep["stream_meta"]["source"] == "generated_new_domain"
               and meta_rep["nh_check"]["applicable"] is False,
               "new-domain C=38 unit uses TS20 generated streams and no r controls")

        # --- C=20 old five-key reuse per TS20 ---
        R.process_unit(root, raw_plan, plan_path, unit_t20, device=dev)
        meta_t20 = P20.read_json(R.result_dir(root, unit_t20["id"]) / "meta.json")
        _check(meta_t20["stream_meta"]["source"] == "reused_old_streams"
               and meta_t20["old_stream_check"]["accepted"] is True
               and meta_t20["frozen_replay"]["reused_old_frozen"] is True,
               "new SMD-style old five-key npz accepted and Frozen reused per TS20")
        with np.load(R.result_dir(root, unit_t20["id"]) / "index.npz") as z:
            _check(np.array_equal(z["p"], p20.astype(np.float32)), "reused old Frozen in index p")

        # --- C=38 and C=55 actual-channel new 8-group pipelines ---
        for uid in ("Toy38/s38/t38new/seed42", "Toy55/s55/t55/seed42"):
            u = by_id[uid]
            res = R.process_unit(root, raw_plan, plan_path, u, device=dev)
            d = R.result_dir(root, uid)
            meta = P20.read_json(d / "meta.json")
            _check(res["trained_groups"] == len(R.NEW_GROUPS) and meta["channels"] == int(u["dataset"][3:]),
                   "%s new 8 groups trained with actual C" % uid)
            _check(set(meta["groups"]) == set(R.NEW_GROUPS) and meta["matched_control_groups"] == [],
                   "%s output keys = 8 new groups only" % uid)
            with np.load(d / "index.npz", allow_pickle=False) as z:
                _check(set(z.files) == {"p", "H", "N"} and np.array_equal(z["N"], R.compute_n_pool(z["p"], z["H"])),
                       "%s index p/H/N and N rule" % uid)
            with np.load(d / "flows.npz", allow_pickle=False) as z:
                _check({"ref", "f_uu", "P_H", "P_N", "N_u"} <= set(z.files)
                       and np.array_equal(z["P_N"], SEL.map_u(np.load(d / "index.npz")["N"], z["N_u"])),
                       "%s flows include independent N stream P_N" % uid)
            lines = [json.loads(x) for x in (d / "trajectory.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            _check(len(lines) == len(R.NEW_GROUPS) * int(P20.STEPS), "%s trajectory rows = groups*steps" % uid)
            for g in R.NEW_GROUPS:
                grows = [r for r in lines if r["group"] == g]
                _check(all(r["shared_two_branch_grad_ok"] is True and r["reference_requires_grad"] is True
                           and r["target_requires_grad"] is True for r in grows),
                       "%s %s J_UU two-sided grad" % (uid, g))
                if g in ("0R", "AR", "SR"):
                    _check(all(r["R_active_ratio"] is not None for r in grows), "%s %s logs R active ratio" % (uid, g))
                if g in ("Ah", "Sh"):
                    _check(all(abs(r["loss_weights"]["PA" if g == "Ah" else "PS"] - 0.5) < 1e-12 for r in grows),
                           "%s %s h anomaly weight 0.5" % (uid, g))
            _check(all(meta["group_metas"][g]["classifier_unchanged"] for g in R.NEW_GROUPS)
                   and all(meta["fixed_weights"][g]["classifier_unchanged"] for g in R.NEW_GROUPS),
                   "%s frozen classifier across groups" % uid)

        # --- History reuse: matching NH, interruption + resume, skip done ---
        orig_lot = R._load_or_train_group
        count = {"n": 0}
        def interrupting(*args, **kwargs):
            out = orig_lot(*args, **kwargs)
            if not out[3]:
                count["n"] += 1
                if count["n"] == 2:
                    raise RuntimeError("synthetic TS21 interruption")
            return out
        R._load_or_train_group = interrupting
        try:
            try:
                R.process_unit(root, raw_plan, plan_path, unit_h, device=dev)
                raise AssertionError("synthetic interruption did not fire")
            except RuntimeError as exc:
                _check("synthetic TS21 interruption" in str(exc), "TS21 interruption leaves work cache")
        finally:
            R._load_or_train_group = orig_lot
        res_h = R.process_unit(root, raw_plan, plan_path, unit_h, device=dev)
        _check(res_h["resumed_groups"] == 2 and res_h["trained_groups"] == 6,
               "TS21 resume only missing groups: %r" % res_h)
        d_h = R.result_dir(root, unit_h["id"])
        meta_h = P20.read_json(d_h / "meta.json")
        _check(meta_h["mode"] == "history_reuse" and meta_h["nh_check"]["match"] is True
               and meta_h["matched_control_groups"] == [] and meta_h["history_checks"]["flows_ref_f_uu_are_TS3_alignment"],
               "history reuse reuses p/H/ref/f_uu/P_H; NH summary matches")
        with np.load(d_h / "index.npz") as z, np.load(R.history_dir(root, unit_h) / "index.npz") as hz:
            _check(np.array_equal(z["p"], hz["p"]) and np.array_equal(z["H"], hz["H"]),
                   "history p/H reused exactly")
        with np.load(d_h / "scores.npz") as z:
            _check(set(z.files) == set(R.NEW_GROUPS), "matching NH output only 8 new groups (no r)")
        _check(R.process_unit(root, raw_plan, plan_path, unit_h, device=dev).get("skipped") is True,
               "verified done unit skipped")
        _check(not R.work_dir(root, unit_h["id"]).exists(), "work cache removed after done")

        # --- NH mismatch -> marked matched controls 00r/A0r/S0r ---
        R.process_unit(root, raw_plan, plan_path, unit_m, device=dev)
        d_m = R.result_dir(root, unit_m["id"])
        meta_m = P20.read_json(d_m / "meta.json")
        _check(meta_m["nh_check"]["match"] is False and meta_m["nh_check"]["y_match"] is False
               and meta_m["nh_check"]["z_match"] is True,
               "NH summary mismatch detected and recorded")
        _check(meta_m["matched_control_groups"] == R.R_GROUPS and meta_m["matched_controls_marked"] is True
               and meta_m["matched_control_mark"]["reference"] == "rebuilt NH (same reference as new groups)",
               "NH mismatch marks matched control groups 00r/A0r/S0r")
        with np.load(d_m / "scores.npz") as z:
            _check(set(z.files) == {"0C", "Ah", "00r", "A0r", "S0r"}, "mismatch scores = plan groups + 00r/A0r/S0r")
        _check(all(meta_m["group_metas"][g]["matched_control"] is True for g in R.R_GROUPS)
               and meta_m["group_metas"]["00r"]["spec"]["name"] == "J_UU_0"
               and meta_m["group_metas"]["A0r"]["spec"]["name"] == "J_UU_A"
               and meta_m["group_metas"]["S0r"]["spec"]["name"] == "J_UU_S",
               "matched controls recomputed with J_UU_0/A/S specs and marked")
        _check(meta_m["group_metas"]["00r"]["classifier_unchanged"] is True,
               "matched control classifier frozen")

        # --- done hash corruption detection ---
        bad = R.result_dir(root, unit_t20["id"]) / "scores.npz"
        backup = bad.read_bytes()
        bad.write_bytes(backup + b"\0")
        vr = R.verify_unit_result(root, raw_plan, plan_path, unit_t20, require_done=True, deep=True)
        _check(not vr["ok"], "done hash corruption detected")
        bad.write_bytes(backup)
        _check(R.verify_unit_result(root, raw_plan, plan_path, unit_t20, require_done=True, deep=True)["ok"],
               "restored unit verifies")

        # --- bad plan validation ---
        badp = root / "bad_plan.json"
        P20.write_json(badp, {"units": [{"dataset": "SMD", "source": "a", "target": "b",
                                         "seed": 42, "groups": ["J_UU_0"]}]})
        try:
            R.normalize_plan(root, badp)
            raise AssertionError("bad group accepted in plan")
        except ValueError:
            print("[selftest] ok: TS21 plan rejects TS20/unknown group names", flush=True)

        # --- cross-process --verify-only on all synthetic done units ---
        cmd = [sys.executable, "-B", "-X", "utf8", str(HERE / "runner.py"),
               "--root", str(root), "--plan", str(plan_path), "--verify-only", "--device", "cpu"]
        p = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode != 0:
            print(p.stdout[-3000:])
            print(p.stderr[-3000:])
        _check(p.returncode == 0 and "[verify] total=6 bad=0" in p.stdout,
               "cross-process runner.py --verify-only verifies all 6 synthetic units")


def main():
    t0 = time.time()
    print("[selftest] start", flush=True)
    saved = _snap()
    try:
        _direction_checks()
        _pool_checks()
        _channel_shape_checks()
        P20.STEPS = 2
        P20.BATCH = 8
        P20.EVAL_BATCH = 32
        P20.NH_CONFIG.update({"steps": 2, "batch": 8})
        SEL.STEPS = 2
        SEL.BATCH = 8
        _empty_and_freeze_checks()
        _pipeline_checks()
    finally:
        _restore(saved)
    _check(P20.STEPS == 200 and P20.BATCH == 128 and P20.NH_CONFIG["steps"] == 500,
           "canonical protocol restored")
    print("[selftest] ALL PASSED in %.1fs" % (time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

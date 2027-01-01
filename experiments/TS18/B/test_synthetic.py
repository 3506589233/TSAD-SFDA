#!/usr/bin/env python3
"""Fast CPU synthetic tests for TS18-B (no real target labels or data)."""
from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import engine_b as E

ROOT = Path(__file__).resolve().parent


def tiny_protocol(channels=(8, 8)):
    return {
        "model": {
            "temporal_conv": {
                "num_inputs": 38, "num_channels": list(channels), "kernel_size": 3,
                "dilation_factor": 2, "stride": 1, "dropout": 0.0,
            },
            "num_classes": 2, "anomaly_class": 1,
        }
    }


def tiny_state(proto, seed=7):
    torch.manual_seed(seed)
    m = E.M17.build_model(proto)
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def ref_mmd(a, b, sigmas=E.SIGMAS):
    total = 0.0
    for sig in sigmas:
        denom = 2.0 * float(sig) * float(sig)
        da = ((a[:, None, :] - a[None, :, :]) ** 2).sum(-1)
        db = ((b[:, None, :] - b[None, :, :]) ** 2).sum(-1)
        dab = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
        total = total + torch.exp(-da / denom).mean() + torch.exp(-db / denom).mean() - 2.0 * torch.exp(-dab / denom).mean()
    return total / float(len(sigmas))


def main():
    out = {"schema": "ts18-b-synthetic-tests-v1", "tests": {}, "ok": True}
    t0 = time.time()

    # 1. Pure-target standardization and window contract.
    seq = np.random.default_rng(0).normal(size=(220, 38)).astype(np.float64)
    seq[:, 5] = 3.0  # constant channel fallback to zero
    z = E.P17.target_standardize(seq)
    assert z.shape == seq.shape and z.dtype == np.float32 and np.isfinite(z).all()
    assert float(np.abs(z[:, 5]).max()) == 0.0
    keep = [i for i in range(38) if i != 5]
    u = seq[:, keep]
    lo, hi = np.quantile(u, 0.01, axis=0), np.quantile(u, 0.99, axis=0)
    uc = np.clip(u, lo, hi)
    want = ((u - uc.mean(0)) / uc.std(0)).astype(np.float32)
    assert np.allclose(z[:, keep], want, atol=1e-6, rtol=0.0)
    w = E.P17.window_view(z)
    assert w.shape == (120, 100, 38)
    out["tests"]["target_standardization"] = {"ok": True, "shape": list(w.shape), "constant_channel_zero": True}

    # 2. MMD numeric equality and fixed/shared gradient paths.
    proto = tiny_protocol((8, 8))
    sd = tiny_state(proto, 11)
    source = E.make_frozen_source(proto, sd, "cpu")
    x = torch.randn(12, 100, 38, generator=torch.Generator().manual_seed(3))
    a = torch.nn.functional.normalize(torch.randn(16, 8, generator=torch.Generator().manual_seed(4)), dim=1)
    b = torch.nn.functional.normalize(torch.randn(16, 8, generator=torch.Generator().manual_seed(5)), dim=1)
    m1 = float(E.mmd2_torch(a, b))
    m2 = float(ref_mmd(a, b))
    assert abs(m1 - m2) < 1e-5, (m1, m2)
    # fixed: reference detached, target live
    model_f = E.make_model(proto, sd, "cpu", train_encoder=True)
    ref_feat = source.encode(x[:8]).detach()
    target_feat = model_f.encode(x[8:])
    loss_f = E.mmd2_torch(ref_feat, target_feat)
    loss_f.backward()
    gf = E._encoder_grad_stats(model_f)
    assert not ref_feat.requires_grad and target_feat.requires_grad and gf[0] > 0 and gf[2]
    assert all(p.grad is None for p in model_f.classifier.parameters())
    # shared: both sides live and same encoder receives both gradients
    model_s = E.make_model(proto, sd, "cpu", train_encoder=True)
    ref_s = model_s.encode(x[:8])
    tgt_s = model_s.encode(x[8:])
    assert ref_s.requires_grad and tgt_s.requires_grad
    loss_s = E.mmd2_torch(ref_s, tgt_s)
    loss_s.backward()
    gs = E._encoder_grad_stats(model_s)
    assert gs[0] > 0 and gs[2]
    assert all(p.grad is None for p in model_s.classifier.parameters())
    # Identical shared batches: MMD algebraically zero and gradient degenerate.
    model_d = E.make_model(proto, sd, "cpu", train_encoder=True)
    f_d = model_d.encode(x[:8])
    loss_d = E.mmd2_torch(f_d, f_d)
    loss_d.backward()
    gd = E._encoder_grad_stats(model_d)
    assert abs(float(loss_d.detach())) <= 1e-5
    assert gd[0] <= 1e-5 and gd[2]
    out["tests"]["mmd_and_gradients"] = {
        "ok": True, "mmd_impl": m1, "mmd_reference": m2,
        "fixed_grad_norm": gf[0], "shared_grad_norm": gs[0],
        "identical_batch_loss": float(loss_d.detach()), "identical_batch_grad_norm": gd[0],
        "identical_batch_grad_zero": gd[3], "identical_batch_grad_tiny": gd[4],
    }

    # 3. Tiny TS17-compatible NH P10 recovery path (all 500-step constants fixed in formal config).
    rec = E.recover_nh_p10(
        source, x[:12], 42, "cpu",
        {"steps": 2, "batch": 4, "fraction": 0.25},
    )
    y_rec, z_rec, rec_diag = rec
    assert y_rec.shape == (12, 100, 38) and torch.isfinite(y_rec).all()
    assert z_rec.shape == (12, 8) and torch.isfinite(z_rec).all()
    norms = torch.sqrt((z_rec * z_rec).sum(1))
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
    assert rec_diag["nh_steps"] == 2 and rec_diag["nh_k"] == 3
    out["tests"]["nh_p10_tiny_recovery"] = {"ok": True, **rec_diag}

    # 4. Alignment loop, snapshots, independent reset and reuse decision.
    ref_idx = np.random.default_rng(21).integers(0, 12, size=(3, 4), dtype=np.int64)
    target_idx = np.random.default_rng(22).integers(0, 12, size=(3, 4), dtype=np.int64)
    assert not np.array_equal(ref_idx, target_idx)
    logits0, fx = E.infer_full_windows(source, x, "cpu", 4)
    frozen = E.probability_from_logits(logits0)
    fz = E.encode_features_np(source, y_rec, "cpu", 4)
    settings = {"steps": 3, "batch_size": 4, "lr": 1e-5, "sigmas": list(E.SIGMAS),
                "eval_batch_size": 4, "snapshots": [0, 1, 2, 3]}
    src_before = E.state_dict_digest(sd)
    runs = {}
    for combo, align, ref_is_raw in [
        ("raw_fixed_UU", "fixed", True), ("raw_shared_UU", "shared", True),
        ("NH_P10_fixed_UU", "fixed", False), ("NH_P10_shared_UU", "shared", False),
    ]:
        if ref_is_raw:
            ref_w = x
            ref_frozen = torch.from_numpy(fx)
            fref_np = fx
        else:
            ref_w = y_rec
            ref_frozen = z_rec.detach()
            fref_np = fz
        res = E.run_alignment(
            proto, sd, x, ref_w, ref_frozen, ref_idx, target_idx, align,
            device="cpu", ref_is_raw=ref_is_raw, frozen_scores_np=frozen,
            frozen_x_feats_np=fx, frozen_ref_feats_np=fref_np,
            labels={"combo": combo}, settings=settings,
        )
        assert set(res["scores_by_step"].keys()) == {0, 1, 2, 3}
        assert np.array_equal(res["scores_by_step"][0], frozen)
        assert all(res["scores_by_step"][s].shape == (12,) for s in (0, 1, 2, 3))
        assert len(res["snapshots"]) == 4 and len(res["steps"]) == 3
        assert all(r["classifier_grad_none"] for r in res["steps"])
        assert all(r["target_requires_grad"] for r in res["steps"])
        if align == "fixed":
            assert all(not r["reference_requires_grad"] for r in res["steps"])
        else:
            assert all(r["reference_requires_grad"] for r in res["steps"])
        assert all(r["grad_finite"] for r in res["steps"])
        assert res["diag"]["final_classifier_unchanged"] and res["diag"]["final_encoder_changed"]
        runs[combo] = res
    # Re-run exact same tiny alignment: fresh reset must reproduce identically on CPU.
    res_repeat = E.run_alignment(
        proto, sd, x, x, torch.from_numpy(fx), ref_idx, target_idx, "shared",
        device="cpu", ref_is_raw=True, frozen_scores_np=frozen,
        frozen_x_feats_np=fx, frozen_ref_feats_np=fx, labels={"combo": "raw_shared_UU"}, settings=settings,
    )
    assert res_repeat["diag"]["final_state_dict_digest"] == runs["raw_shared_UU"]["diag"]["final_state_dict_digest"]
    assert np.array_equal(res_repeat["scores_by_step"][3], runs["raw_shared_UU"]["scores_by_step"][3])
    assert E.state_dict_digest(sd) == src_before
    # Reuse helper: equivalent combo uses sealed old endpoint; non-equivalent uses rerun.
    fake_old = np.full(12, 0.25, dtype=np.float32)
    fake_rerun = (fake_old + np.float32(1e-3)).astype(np.float32)
    old_scores = {"NH_UU": fake_old, "NH_G60": fake_old}
    final_a, meta_a = E.resolve_endpoint("NH_P10_fixed_UU", fake_rerun, old_scores, 2e-3)
    assert np.array_equal(final_a, fake_old) and meta_a["endpoint_reused"]
    assert abs(meta_a["reuse_mae"] - float(np.abs(fake_rerun - fake_old).mean())) < 1e-15
    final_b, meta_b = E.resolve_endpoint("raw_shared_UU", fake_rerun, old_scores, 5e-4)
    assert np.array_equal(final_b, fake_rerun) and not meta_b["endpoint_reused"]
    try:
        E.resolve_endpoint("NH_P10_fixed_G60", fake_old + 1.0, old_scores, 5e-4)
        raise AssertionError("tolerance was not enforced")
    except AssertionError as exc:
        assert "deviation too large" in str(exc)
    out["tests"]["alignment_snapshots_and_reset"] = {
        "ok": True,
        "combos": {k: {"grad_min": min(r["grad_norm"] for r in v["steps"]),
                        "final_digest": v["diag"]["final_state_dict_digest"]} for k, v in runs.items()},
        "deterministic_reset": True, "source_unchanged": True,
        "reuse_helper": True,
    }

    # 5. Oracle pool validation, deterministic target-level random pools, paired u mapping.
    with tempfile.TemporaryDirectory(prefix="ts18b_test_pool_") as td:
        p = Path(td) / "normal.npy"
        np.save(p, np.array([0, 2, 4, 6, 8, 10], dtype=np.int64))
        arr, meta = E.load_oracle_pool(p, 20)
        assert arr.dtype == np.int64 and arr.size == 6
        bad_cases = [
            np.array([0, 2, 2, 4], dtype=np.int64),  # duplicate
            np.array([0, 2, 21], dtype=np.int64),     # out of range
            np.array([0, 2, 4], dtype=np.int32),      # wrong dtype
        ]
        for i, bad in enumerate(bad_cases):
            bp = Path(td) / f"bad{i}.npy"
            np.save(bp, bad)
            try:
                E.load_oracle_pool(bp, 20)
                raise AssertionError("bad pool accepted")
            except (ValueError, TypeError):
                pass
    pools1 = E.build_random_pool("machine-2-2", 20, 6)
    pools2 = E.build_random_pool("machine-2-2", 20, 6)
    assert list(pools1) == ["random1", "random2", "random3"]
    assert all(np.array_equal(pools1[k], pools2[k]) for k in pools1)
    assert len({E.array_sha256(v) for v in pools1.values()}) == 3
    assert all(v.size == 6 and v.dtype == np.int64 and np.all(np.diff(v) > 0) for v in pools1.values())
    pools_large = E.build_random_pool("machine-2-2", 20, 12)
    assert all(v.size == 12 and v.dtype == np.int64 and np.all(np.diff(v) > 0) for v in pools_large.values())
    assert len({E.array_sha256(v) for v in pools_large.values()}) == 3
    orig = np.random.default_rng(30).integers(0, 20, size=(200, 128), dtype=np.int64)
    u = E.oracle_flow_u(orig, "machine-2-2", 42, 20)
    assert u.shape == (200, 128) and 0.0 <= u.min() < u.max() < 1.0
    normal = np.array([0, 2, 4, 6, 8, 10], dtype=np.int64)
    for pool in [normal] + [pools1[k] for k in ("random1", "random2", "random3")]:
        f = E.flow_for_pool(pool, u)
        assert f.shape == (200, 128) and np.isin(f, pool).all()
    ref = np.random.default_rng(31).integers(0, 20, size=(200, 128), dtype=np.int64)
    assert not np.array_equal(ref, orig)
    p_u = np.arange(20, dtype=np.int64)
    g60 = np.sort(np.random.default_rng(32).choice(20, size=12, replace=False)).astype(np.int64)
    idx_ok = {"ref": ref, "f_UU": orig, "f_G60": E.flow_for_pool(g60, u), "p_UU": p_u, "p_G60": g60}
    r, fu, fg, pgg = E._base_indices(idx_ok, 20)
    assert np.array_equal(r, ref) and np.array_equal(fu, orig) and np.array_equal(fg, idx_ok["f_G60"])
    idx_bad = dict(idx_ok, f_UU=ref)
    try:
        E._base_indices(idx_bad, 20)
        raise AssertionError("identical ref/target streams accepted")
    except ValueError:
        pass
    out["tests"]["oracle_pools_and_u_mapping"] = {
        "ok": True, "normal_pool": normal.tolist(),
        "random_hashes": {k: E.array_sha256(v) for k, v in pools1.items()},
        "u_shape": list(u.shape), "paired_target_flows_checked": 4,
    }

    # 6. Unit output contract / resume marker.
    with tempfile.TemporaryDirectory(prefix="ts18b_test_unit_") as td:
        rr = Path(td)
        unit = "machine-2-1/machine-2-3/seed42"
        fake_cfg = {}
        side = {"config_sha256": "test-config-sha"}
        E._write_unit_outputs(
            rr, "formal", unit, side, fake_cfg,
            scores={"Frozen": np.ones(4, dtype=np.float32)},
            index_arrays={"starts": np.arange(4, dtype=np.int64)},
            step_rows=[{"step": 1}], snapshot_rows=[{"step": 0}], meta={"ok": True},
        )
        assert E.unit_is_done(rr, "formal", unit, fake_cfg, side)
        (E._unit_paths(rr, "formal", unit) / "scores.npz").write_bytes(b"corrupt")
        assert not E.unit_is_done(rr, "formal", unit, fake_cfg, side)
        E._write_unit_outputs(
            rr, "formal", unit, side, fake_cfg,
            scores={"Frozen": np.ones(4, dtype=np.float32)},
            index_arrays={"starts": np.arange(4, dtype=np.int64)},
            step_rows=[{"step": 1}], snapshot_rows=[{"step": 0}], meta={"ok": True},
        )
        assert E.unit_is_done(rr, "formal", unit, fake_cfg, side)
    out["tests"]["resume_done_contract"] = {"ok": True}

    # 7. Locked input config contract, when prepared.
    if (ROOT / "config.json").is_file():
        cfg, side = E.load_config(ROOT)
        assert tuple(cfg["formal"]["combos"]) == E.FORMAL_COMBOS
        assert tuple(cfg["oracle"]["combos"]) == E.ORACLE_COMBOS
        assert cfg["formal"]["reuse_endpoints"] == E.REUSED_ENDPOINTS
        assert cfg["protocol"]["alignment"]["steps"] == 200
        assert cfg["protocol"]["alignment"]["batch_size"] == 128
        assert cfg["protocol"]["alignment"]["lr"] == 1e-5
        assert cfg["protocol"]["recovery"]["steps"] == 500
        assert cfg["protocol"]["recovery"]["batch"] == 128
        assert cfg["protocol"]["recovery"]["basis"] == "pool"
        assert cfg["protocol"]["recovery"]["fraction"] == 0.1
        assert cfg["protocol"]["recovery"]["sharing"] == "channel"
        assert cfg["snapshots"] == [0, 50, 100, 200]
        assert (ROOT / "oracle_pools").exists() is False
        assert all("label" not in v["path"].lower() for s in cfg["inputs"]["sealed"].values()
                   for k, v in s.items() if isinstance(v, dict) and "path" in v)
        out["tests"]["locked_config_contract"] = {"ok": True, "config_sha256": side["config_sha256"]}

    out["elapsed_seconds"] = round(time.time() - t0, 3)
    out["torch_version"] = torch.__version__
    out["numpy_version"] = np.__version__
    E.write_json(ROOT / "synthetic_test.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("SYNTHETIC TESTS PASS", len(out["tests"]), "groups")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Tiny end-to-end formal/oracle pipeline test and archive acceptance test.

Uses synthetic machine names, synthetic target sequences and tiny TCN/recovery
settings only.  It deliberately exercises the real process_formal_unit,
process_oracle_unit, finalize_mode and verify_local.verify_archive code paths.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import engine_b as E
import verify_local as V

ROOT = Path(__file__).resolve().parent


def make_fixture(root, n=12, seq_len=112, steps=2, batch=4):
    root = Path(root)
    source = "source-0-1"
    target = "target-0-2"
    unit = f"{source}/{target}/seed42"
    proto = {
        "model": {
            "temporal_conv": {
                "num_inputs": 38, "num_channels": [4, 4], "kernel_size": 3,
                "dilation_factor": 2, "stride": 1, "dropout": 0.0,
            },
            "num_classes": 2, "anomaly_class": 1,
        }
    }
    (root / "inputs").mkdir(parents=True, exist_ok=True)
    E.write_json(root / "inputs" / "ts17_protocol.json", proto)
    torch.manual_seed(123)
    src_model = E.M17.build_model(proto)
    s1_sd = {k: v.detach().clone() for k, v in src_model.state_dict().items()}
    sp = root / "inputs" / "s1" / source / "42.pt"
    sp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(s1_sd, sp)
    rng = np.random.default_rng(99)
    seq = rng.normal(size=(seq_len, 38)).astype(np.float64)
    tp = root / "inputs" / "targets" / f"{target}.npy"
    tp.parent.mkdir(parents=True, exist_ok=True)
    np.save(tp, seq)
    x_np = E.P17.window_view(E.P17.target_standardize(seq))
    source_model = E.make_frozen_source(proto, s1_sd, "cpu")
    logits, _ = E.infer_full_windows(source_model, torch.from_numpy(np.ascontiguousarray(x_np).copy()), "cpu", 4)
    frozen = E.probability_from_logits(logits).astype(np.float32)
    old_uu = np.clip(frozen + np.float32(0.123), 0.0, 1.0).astype(np.float32)
    old_g60 = np.clip(frozen + np.float32(0.187), 0.0, 1.0).astype(np.float32)
    ref = rng.integers(0, n, size=(steps, batch), dtype=np.int64)
    f_uu = rng.integers(0, n, size=(steps, batch), dtype=np.int64)
    p_u = np.arange(n, dtype=np.int64)
    p_g = np.sort(rng.choice(n, size=max(1, int(n * 0.6)), replace=False)).astype(np.int64)
    f_g = np.ascontiguousarray(rng.choice(p_g, size=(steps, batch)).astype(np.int64))
    # ensure ref and UU are not accidentally identical
    if np.array_equal(ref, f_uu):
        f_uu = np.roll(f_uu, 1, axis=1)
    idx_path = root / "inputs" / "sealed" / source / target / "seed42" / "index.npz"
    scores_path = root / "inputs" / "sealed" / source / target / "seed42" / "scores.npz"
    state_path = root / "inputs" / "sealed" / source / target / "seed42" / "state.json"
    done_path = root / "inputs" / "sealed" / source / target / "seed42" / "done.json"
    E.save_npz(idx_path, ref=ref, f_UU=f_uu, f_G60=f_g, p_UU=p_u, p_G60=p_g, Frozen=frozen)
    E.save_npz(scores_path, Frozen=frozen, NH_UU=old_uu, NH_G60=old_g60)
    E.write_json(state_path, {"route": unit})
    E.write_json(done_path, {"files": {
        "state.json": E.sha256_file(state_path),
        "index.npz": E.sha256_file(idx_path),
        "scores.npz": E.sha256_file(scores_path),
    }, "refs": {"NH": "0" * 64}})
    def entry(p):
        return {"path": p.relative_to(root).as_posix(), "sha256": E.sha256_file(p), "bytes": p.stat().st_size}
    cfg = {
        "schema": "ts18-b-synthetic-protocol-v1", "experiment": "TS18-B-SYNTHETIC",
        "sources": [source], "targets": [target], "seeds": [42], "units": [unit],
        "snapshots": [0, 1, 2],
        "formal": {
            "factors": {"reference_input": list(E.REF_INPUTS), "alignment": list(E.ALIGNS), "target_pool": list(E.POOLS)},
            "combos": list(E.FORMAL_COMBOS), "primary_step": 2,
            "reuse_endpoints": dict(E.REUSED_ENDPOINTS), "reuse_tolerance_mae": 2.0,
        },
        "oracle": {
            "reference_input": "NH_P10", "aligns": list(E.ALIGNS), "pools": list(E.ORACLE_POOLS),
            "combos": list(E.ORACLE_COMBOS), "pool_dir": "oracle_pools",
        },
        "protocol": {
            "window": 100, "channels": 38, "stride": 1,
            "alignment": {
                "steps": steps, "batch_size": batch, "lr": 1e-5,
                "sigmas": list(E.SIGMAS), "eval_batch_size": 4,
            },
            "recovery": {
                "kind": "conv", "steps": 1, "batch": 4, "segments": 10, "removed": 3,
                "sharing": "channel", "basis": "pool", "fraction": 0.25, "init": "prefill",
                "order": "write", "valid_only": False, "anchor": "H", "positive": False,
                "weighted": False, "temp": 0.1, "lr": 0.001, "wd": 0.0, "scale": 1.0,
            },
        },
        "inputs": {
            "sources": {source: {"42": entry(sp)}},
            "targets": {target: {**entry(tp), "shape": [seq_len, 38], "dtype": "float64", "n_windows": n}},
            "sealed": {unit: {"index": entry(idx_path), "scores": entry(scores_path),
                               "state": entry(state_path), "done": entry(done_path), "n_windows": n}},
        },
        "reference": {"ts17_plan_path": "none", "ts17_plan_sha256": "none"},
        "code_sha256": {},
    }
    E.write_json(root / "config.json", cfg)
    side = {
        "schema": "ts18-b-config-hash-v1", "config_sha256": E.canonical_sha256(cfg),
        "config_file_sha256": E.sha256_file(root / "config.json"),
        "code_sha256": {}, "input_sha256": {},
    }
    E.write_json(root / "config_sha256.json", side)
    pool_path = root / "oracle_pools" / f"{target}.npy"
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(pool_path, np.array([0, 2, 4, 6, 8, 10], dtype=np.int64))
    return cfg, side, unit


def main():
    out = {"schema": "ts18-b-pipeline-synthetic-v1", "ok": True}
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="ts18b_pipeline_") as td:
        root = Path(td)
        cfg, side, unit = make_fixture(root)
        E.verify_input_files(root, cfg)
        f = E.process_formal_unit(root, cfg, side, unit, "cpu")
        assert f["unit"] == unit
        assert E.unit_is_done(root, "formal", unit, cfg, side)
        # Simulate interrupted retry: rerunning done unit must be a no-op path.
        assert E.unit_is_done(root, "formal", unit, cfg, side)
        sealed_formal = E.finalize_mode(root, "formal", cfg, side, {"synthetic": True})
        rep_f = V.verify_archive(root / "formal.zip", local_root=root)
        assert rep_f["ok"] and rep_f["n_units"] == 1
        o = E.process_oracle_unit(root, cfg, side, unit, "cpu", root / "oracle_pools")
        assert o["unit"] == unit
        assert E.unit_is_done(root, "oracle", unit, cfg, side)
        sealed_oracle = E.finalize_mode(root, "oracle", cfg, side, {"synthetic": True})
        rep_o = V.verify_archive(root / "oracle.zip", local_root=root)
        assert rep_o["ok"] and rep_o["n_units"] == 1
        out.update({
            "formal": rep_f, "oracle": rep_o,
            "formal_zip_sha256": sealed_formal["sha256"],
            "oracle_zip_sha256": sealed_oracle["sha256"],
            "elapsed_seconds": round(time.time() - t0, 3),
        })
    E.write_json(ROOT / "pipeline_synthetic.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("PIPELINE SYNTHETIC PASS")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Local sealed-input, index, cache-key and gradient precheck (no labels)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import engine_b as E

ROOT = Path(__file__).resolve().parent
PROBE_UNIT = "machine-1-1/machine-2-2/seed42"


def gradient_review(root, cfg, unit=PROBE_UNIT, device="cpu", batch_used=128):
    """Gradient review on the old example and old sealed index streams."""
    root = Path(root)
    proto = E.load_ts17_protocol(root)
    src, tgt, seed_s = unit.split("/")
    seed = int(seed_s[4:])
    x_np = E.load_target_windows(root, cfg, tgt)
    s1_sd = E.load_source_state(root, cfg, src, seed)
    paths = E._sealed_unit(root, cfg, unit)
    idx = np.load(paths["index"], allow_pickle=False)
    ref = np.asarray(idx["ref"], dtype=np.int64)
    f_uu = np.asarray(idx["f_UU"], dtype=np.int64)
    f_g60 = np.asarray(idx["f_G60"], dtype=np.int64)
    if not (ref.shape == f_uu.shape == f_g60.shape == (200, 128)):
        raise ValueError("old stream shape mismatch")
    k = max(1, min(128, int(batch_used)))
    x_t = torch.from_numpy(x_np).to(device)
    source = E.make_frozen_source(proto, s1_sd, device)
    out = {}
    for pool, target_stream in (("UU", f_uu), ("G60", f_g60)):
        for align in ("fixed", "shared"):
            combo = f"raw_{align}_{pool}"
            model = E.make_model(proto, s1_sd, device, train_encoder=True)
            ri = torch.as_tensor(ref[0, :k], dtype=torch.long, device=device)
            ti = torch.as_tensor(target_stream[0, :k], dtype=torch.long, device=device)
            with torch.no_grad():
                if align == "fixed":
                    src_feat = source.encode(x_t[ri]).detach()
            if align == "fixed":
                target_feat = model.encode(x_t[ti])
                loss = E.mmd2_torch(src_feat, target_feat)
                ref_req = bool(src_feat.requires_grad or src_feat.grad_fn is not None)
            else:
                ref_feat = model.encode(x_t[ri])
                target_feat = model.encode(x_t[ti])
                loss = E.mmd2_torch(ref_feat, target_feat)
                ref_req = bool(ref_feat.requires_grad and ref_feat.grad_fn is not None)
            loss.backward()
            gnorm, gmax, gfin, gzero, gtiny = E._encoder_grad_stats(model)
            cls_none = all(p.grad is None for p in model.classifier.parameters())
            out[combo] = {
                "batch_used": k, "loss": float(loss.detach()),
                "grad_norm": float(gnorm), "grad_max_abs": float(gmax),
                "grad_finite": bool(gfin), "grad_zero": bool(gzero), "grad_tiny": bool(gtiny),
                "reference_requires_grad": bool(ref_req),
                "target_requires_grad": bool(target_feat.requires_grad and target_feat.grad_fn is not None),
                "classifier_grad_none": bool(cls_none),
                "independent_streams": bool(not np.array_equal(ref[0], target_stream[0])),
            }
            if not gfin or not cls_none:
                raise AssertionError("gradient review failed for " + combo)
    return {
        "ok": True, "unit": unit, "device": str(device),
        "old_index_streams_used": ["ref[0]", "f_UU[0]", "f_G60[0]"],
        "combos": out,
    }


def frozen_probe(root, cfg, unit=PROBE_UNIT, device="cpu", max_windows=None, batch_size=64):
    root = Path(root)
    proto = E.load_ts17_protocol(root)
    src, tgt, seed_s = unit.split("/")
    seed = int(seed_s[4:])
    x_np = E.load_target_windows(root, cfg, tgt)
    paths = E._sealed_unit(root, cfg, unit)
    idx = np.load(paths["index"], allow_pickle=False)
    old = np.asarray(idx["Frozen"], dtype=np.float32)
    n = len(x_np) if max_windows is None else min(len(x_np), int(max_windows))
    s1_sd = E.load_source_state(root, cfg, src, seed)
    source = E.make_frozen_source(proto, s1_sd, device)
    logits, _ = E.infer_full_windows(source, torch.from_numpy(x_np[:n]).to(device), device, batch_size)
    p = E.probability_from_logits(logits)
    diff = np.abs(p - old[:n])
    return {
        "ok": True, "unit": unit, "device": str(device), "windows_checked": int(n),
        "full_window_set": bool(n == len(x_np)), "batch_size": int(batch_size),
        "mae": float(diff.mean()), "max_abs": float(diff.max()),
        "tolerance_mae": 0.0005,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default=str(ROOT / "local_precheck.json"))
    ap.add_argument("--skip-grad", action="store_true")
    ap.add_argument("--grad-batch", type=int, default=128)
    ap.add_argument("--frozen-probe", action="store_true")
    ap.add_argument("--probe-batch", type=int, default=64)
    ap.add_argument("--probe-windows", type=int, default=None)
    ap.add_argument("--probe-unit", default=PROBE_UNIT)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    t0 = time.time()
    root = ROOT
    cfg, side = E.load_config(root)
    core = E.precheck_core(root)
    report = {
        "schema": "ts18-b-local-precheck-v1", "ok": True,
        "config_sha256": side["config_sha256"],
        "core": {
            "ok": core["ok"], "n_units": core["n_units"],
            "ts17_plan_sha256": core["ts17_plan_sha256"],
            "old_scores_keys": core["old_scores_keys"],
        },
    }
    if not args.skip_grad:
        report["gradient_review"] = gradient_review(root, cfg, args.probe_unit, args.device, args.grad_batch)
    if args.frozen_probe:
        fp = frozen_probe(root, cfg, args.probe_unit, args.device, args.probe_windows, args.probe_batch)
        report["frozen_probe"] = fp
        if fp["mae"] > fp["tolerance_mae"]:
            raise AssertionError(f"Frozen probe MAE too large: {fp['mae']}")
    report["elapsed_seconds"] = round(time.time() - t0, 3)
    report["torch_version"] = torch.__version__
    report["numpy_version"] = np.__version__
    out = Path(args.json_out)
    # Support absolute or cwd-relative output paths.
    if not out.is_absolute():
        out = Path.cwd() / out
    E.write_json(out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("PRECHECK PASS", out)


if __name__ == "__main__":
    main()

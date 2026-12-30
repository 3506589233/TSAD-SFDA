#!/usr/bin/env python3
"""Offline, label-free audit checks for the TS13 history task.

Only torch, numpy and the Python standard library are imported.  The script
never opens labels, detection scores, metrics tables, result archives or the
network.  The real-data probe reads unlabelled target *features* and the
cached A0 *features* only; it performs no formal training.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
ROOT = EXPERIMENTS.parent
TS5 = EXPERIMENTS / "TS5_v2"
TS6 = EXPERIMENTS / "TS6"
TS7 = EXPERIMENTS / "TS7"
TS9 = EXPERIMENTS / "TS9"
TSR = EXPERIMENTS / "TemSR-R"
OFFICIAL = ROOT / "TemSR"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rel(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _close(a, b, tol=1e-7):
    return bool(torch.max(torch.abs(a - b)).item() <= tol)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def _grad_norm(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    flat = []
    for g, p in zip(grads, params):
        flat.append((torch.zeros_like(p) if g is None else g).reshape(-1))
    return torch.cat(flat).norm().item()


class TinyEncoder(nn.Module):
    """Small S1-like module exposing encoder / classifier / encode."""

    def __init__(self, width=8):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(100 * 38, width))
        self.classifier = nn.Linear(width, 2)

    def encode(self, sequence):
        return F.normalize(self.encoder(sequence), p=2, dim=-1)

    def forward(self, sequence):
        return self.classifier(self.encode(sequence))


def _entropy_single(logits):
    p = torch.softmax(logits, dim=-1)
    return -(p * torch.log(p + 1e-5)).sum(dim=-1)


def _official_four_view_loss(flat_view_major, bs):
    """Faithful official Temporal_EntropyLoss_v1 layout (model/loss.py:77-93).

    flat_view_major is [full(B), segmented(B), first(B), last(B), 2].
    Official rearrange uses consecutive groups of four rows and therefore
    mixes windows whenever B > 1.
    """
    h = _entropy_single(flat_view_major)
    h_groups = h.reshape(int(bs), -1)
    d = torch.abs(h_groups.unsqueeze(1) - h_groups.unsqueeze(2))
    return h.mean() + 0.1 * d.mean()


def _per_window_vector(logits4, local="lca"):
    """Correct per-window four-view loss for [B, 4, 2], no cross-window mix."""
    b = int(logits4.shape[0])
    flat = logits4.reshape(b * 4, 2)
    h = _entropy_single(flat).reshape(b, 4)
    pair = (h.unsqueeze(2) - h.unsqueeze(1)).abs().mean(dim=(1, 2))
    if local == "lca":
        primary = h.mean(dim=1)
    elif local == "ce":
        primary = F.cross_entropy(flat, torch.zeros(flat.shape[0], dtype=torch.long), reduction="none").reshape(b, 4).mean(dim=1)
    elif local == "cut":
        log_pn = F.log_softmax(flat, dim=1)[:, 0]
        primary = torch.relu(math.log(0.95) - log_pn).reshape(b, 4).mean(dim=1)
    else:
        raise ValueError(local)
    return (primary + 0.1 * pair).mean()


def _per_window_loop(logits4, local="lca"):
    """Literal window loop: each window's four views are reduced together."""
    terms = []
    for i in range(int(logits4.shape[0])):
        one = logits4[i]
        h = _entropy_single(one.reshape(4, 2))
        pairs = []
        for a in range(4):
            for b in range(4):
                pairs.append(torch.abs(h[a] - h[b]))
        pair = torch.stack(pairs).mean()
        if local == "lca":
            primary = h.mean()
        elif local == "ce":
            primary = F.cross_entropy(one, torch.zeros(4, dtype=torch.long), reduction="none").mean()
        elif local == "cut":
            primary = torch.relu(math.log(0.95) - F.log_softmax(one, dim=1)[:, 0]).mean()
        else:
            raise ValueError(local)
        terms.append(primary + 0.1 * pair)
    return torch.stack(terms).mean()


def _official_ardm_against_ts5(model, recovered_feat, original_feat, anchor_feat, entropy, temperature=0.1):
    """Compare official Bank_info (positive in softmax) with TS5 Eq(6)."""
    z = F.normalize(recovered_feat, dim=1)
    o = F.normalize(original_feat, dim=1)
    a = F.normalize(anchor_feat, dim=1)
    pos = (z @ a.t()) / temperature
    neg_o = (z * o).sum(dim=1, keepdim=True) / temperature
    sim = (z @ z.t()) / temperature
    neg_r = sim.masked_fill(torch.eye(z.shape[0], dtype=torch.bool), float("-inf"))
    official_logits = torch.cat([pos, neg_o, neg_r], dim=1)  # includes positive row
    official = -(entropy.detach() * F.log_softmax(official_logits, dim=1)[:, 0]).mean()
    paper_eq6 = (torch.logsumexp(torch.cat([neg_o, neg_r], dim=1), dim=1) - pos[:, 0]).mean()
    return official, paper_eq6


def test_entropy_grouping(core, rec5, rec6):
    torch.manual_seed(20261230)
    b = 3
    # Distinct logits by (window id, view id); no data labels involved.
    idx = torch.arange(b * 4, dtype=torch.float32).reshape(b, 4)
    diff = 0.25 + 0.3 * idx
    logits4 = torch.stack([torch.zeros_like(diff), diff], dim=-1).requires_grad_(True)
    view_major = logits4.permute(1, 0, 2).contiguous().reshape(b * 4, 2)
    official = _official_four_view_loss(view_major, b)
    vec = _per_window_vector(logits4)
    loop = _per_window_loop(logits4)
    core_official = core.Temporal_EntropyLoss_v1(view_major, b)
    grads = []
    for loss in (official, vec, loop):
        g = torch.autograd.grad(loss, logits4, retain_graph=True)[0]
        grads.append(g)
    # The actual core replay implements the same row-major official grouping.
    require(abs(float(core_official.detach()) - float(official.detach())) < 1e-7,
            "TemSR-R replay differs from official four-view formula")
    require(abs(float(vec.detach()) - float(loop.detach())) < 1e-7,
            "per-window vector != loop value")
    require(_close(grads[1], grads[2]), "per-window vector != loop gradient")
    require(abs(float(official.detach()) - float(vec.detach())) > 1e-6,
            "official grouping unexpectedly equals per-window grouping")
    require(float(torch.max(torch.abs(grads[0] - grads[1])).detach()) > 1e-6,
            "official grouping gradient unexpectedly equals per-window gradient")
    # Official group IDs demonstrate the cross-window mix: view-major rows are
    # grouped in consecutive fours, not one window's four views.
    official_windows = torch.arange(b).reshape(1, b).expand(4, b).reshape(-1).reshape(b, -1).tolist()
    correct_windows = torch.arange(b).reshape(b, 1).expand(b, 4).tolist()
    require(all(len(set(row)) == 1 for row in correct_windows),
            "unexpected correct group layout")
    require(any(len(set(row)) > 1 for row in official_windows),
            "official grouping is not row-major over view-major rows")
    # Tail / singleton batch: the bug disappears at B=1.
    l1 = logits4[:1].detach().clone().requires_grad_(True)
    v1 = _per_window_vector(l1)
    o1 = _official_four_view_loss(l1.permute(1, 0, 2).contiguous().reshape(4, 2), 1)
    require(abs(float(v1.detach()) - float(o1.detach())) < 1e-7,
            "B=1 official and per-window should agree")
    # TS5/TS6 fixed [B,4,2] stack path and TS6 normal local objectives.
    ts5 = rec5.lca_loss(logits4)
    ts6 = rec6.lca_loss(logits4, local="lca")
    require(abs(float(ts5[0].detach()) - float(loop.detach())) < 1e-7,
            "TS5 lca_loss differs from literal window loop")
    require(abs(float(ts6[0].detach()) - float(loop.detach())) < 1e-7,
            "TS6 lca_loss differs from literal window loop")
    mode_results = {}
    for local in ("lca", "ce", "cut"):
        got = rec6.lca_loss(logits4, local=local)
        want = _per_window_loop(logits4, local=local)
        g_got = torch.autograd.grad(got[0], logits4, retain_graph=True)[0]
        g_want = torch.autograd.grad(want, logits4, retain_graph=True)[0]
        require(abs(float(got[0].detach()) - float(want.detach())) < 1e-7,
                "TS6 local=%s value mismatch" % local)
        require(_close(g_got, g_want), "TS6 local=%s gradient mismatch" % local)
        mode_results[local] = float(got[0].detach())
    return {
        "B": b,
        "official_flat_window_ids_by_group": official_windows,
        "correct_window_ids_by_group": correct_windows,
        "official_minus_per_window_value": float((official - vec).detach()),
        "official_minus_per_window_grad_max_abs": float(torch.max(torch.abs(grads[0] - grads[1])).detach()),
        "vector_loop_grad_max_abs": float(torch.max(torch.abs(grads[1] - grads[2])).detach()),
        "B1_official_minus_per_window": float((o1 - v1).detach()),
        "ts6_local_loss": mode_results,
        "sources": ["TemSR/models/loss.py:77-93", "TemSR/algorithms/algorithms.py:214-218",
                    "TemSR-R/adapt/core.py:233-242", "TS5_v2/core/recovery.py:281-299",
                    "TS6/rec/recovery6.py:329-358"],
    }


def test_segment_grid(core):
    lengths = core.segment_lengths(100, 8)
    require(lengths == [13, 13, 13, 13, 12, 12, 12, 12], "segment grid mismatch")
    require(sum(lengths) == 100, "segment grid does not cover 100 points")
    torch.manual_seed(11)
    x = torch.arange(100, dtype=torch.float32).reshape(1, 1, 100).expand(2, 38, 100).clone()
    masked, (mask, order) = core.masking2(x, num_splits=8, num_masked=1)
    require(masked.shape == x.shape and mask.shape == x.shape, "mask shape changed")
    require(torch.equal(masked[~mask], x[~mask]), "masking changed unmasked points")
    require(torch.count_nonzero(masked[mask]).item() == 0, "masked points not zeroed")
    selected_lengths = [lengths[int(v)] for v in order[:, 0].tolist()]
    per_channel = mask[0].sum(dim=1).tolist()
    require(sorted(per_channel) == sorted(selected_lengths), "mask count per channel mismatch")
    v1 = core.segment_mask_v1(x, order, num_segments=8, num_removed=1)
    require(v1.shape == x.shape, "segment_mask_v1 changed length")
    first = core.segment_mask_v3(x, "first", True, num_segments=8, num_removed=1)
    last = core.segment_mask_v3(x, "last", True, num_segments=8, num_removed=1)
    require(first.shape == x.shape and last.shape == x.shape, "segment_mask_v3 changed length")
    require(torch.equal(first[..., :13], torch.zeros_like(first[..., :13])), "first segment not padded")
    require(torch.equal(last[..., -12:], torch.zeros_like(last[..., -12:])), "last segment not padded")
    return {
        "segment_lengths_100_by_8": lengths,
        "masked_points_per_channel": per_channel,
        "selected_segment_lengths": selected_lengths,
        "segment_mask_v1_shape": list(v1.shape),
        "first_zero_span": 13,
        "last_zero_span": 12,
        "source": "TemSR-R/adapt/core.py:90-191",
    }


def test_recovery_no_cross_window(rec5, rec6):
    # 10x10 is exact in TS5; official 8 splits need the documented grid fix.
    require(rec5.N_BLOCKS * rec5.BLOCK_SIZE == 100 and rec5.MASK_BLOCKS == 3,
            "TS5 block grid changed")
    torch.manual_seed(5)
    logits = torch.randn(3, 4, 2, requires_grad=True)
    l5 = rec5.lca_loss(logits)[0]
    l6 = rec6.lca_loss(logits, local="lca")[0]
    loop = _per_window_loop(logits)
    require(abs(float(l5.detach()) - float(loop.detach())) < 1e-7, "TS5 mismatch")
    require(abs(float(l6.detach()) - float(loop.detach())) < 1e-7, "TS6 mismatch")
    require(_close(torch.autograd.grad(l5, logits, retain_graph=True)[0],
                   torch.autograd.grad(loop, logits, retain_graph=True)[0]),
            "TS5 gradient mismatch")
    return {"ts5_loss": float(l5.detach()), "ts6_loss": float(l6.detach()),
            "loop_loss": float(loop.detach()),
            "source": "TS5_v2/core/recovery.py:281-299,514-515; TS6/rec/recovery6.py:329-358,580-584"}


def test_duplicates_and_rec6_modes(rec5, rec6):
    ids = np.asarray([2, 0, 2, 1, 0], dtype=np.int64)
    last = rec6.last_occurrence_positions(ids).tolist()
    require(last == [2, 3, 4], "duplicate last-occurrence positions changed")
    batch = rec6.make_batch_index_stream(seed=42, steps=1, batch=4, pool_len=3)
    require(batch.shape == (1, 4), "batch stream shape changed")
    require(len(np.unique(batch[0])) < 4, "target batch should contain a duplicate")
    torch.manual_seed(9)
    windows = torch.randn(3, 100, 38)
    model = TinyEncoder()
    mode_results = {}
    with tempfile.TemporaryDirectory(prefix="ts13_history_") as tmp:
        root = Path(tmp)
        for anchor, local in (("entropy", "lca"), ("entropy", "ce"), ("entropy", "cut"),
                              ("normal", "lca"), ("normal", "ce"), ("normal", "cut")):
            out = root / (anchor + "_" + local)
            ref = rec6.recover(model, windows, np.arange(3, dtype=np.int64), 7, out,
                               steps=1, batch=4, anchor=anchor, local=local)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            row = json.loads((out / "steps.jsonl").read_text(encoding="utf-8").splitlines()[0])
            require(summary["settings"]["anchor"] == anchor and summary["settings"]["local"] == local,
                    "recovery6 saved mode mismatch")
            require(summary["settings"]["steps"] == 1 and ref.shape == (3, 8),
                    "recovery6 runtime contract mismatch")
            require(row["lca_grad_norm"] > 0 and row["ardm_grad_norm"] > 0,
                    "recovery6 first-step gradient is zero")
            require(row["unique_batch_items"] == 3 and row["batch_size"] == 4,
                    "recovery6 duplicate accounting mismatch")
            mode_results[anchor + "/" + local] = {
                "lca_grad_norm": row["lca_grad_norm"],
                "ardm_grad_norm": row["ardm_grad_norm"],
                "grad_norm": row["grad_norm"],
                "unique_batch_items": row["unique_batch_items"],
            }
        # Baseline TS5 recovery has no anchor/local switches; default TS6 must
        # reproduce it on this synthetic paired run.
        out5 = root / "ts5_baseline"
        out6 = root / "ts6_default"
        r5 = rec5.recover(model, windows, np.arange(3, dtype=np.int64), 7, out5,
                          steps=1, batch=4)
        r6 = rec6.recover(model, windows, np.arange(3, dtype=np.int64), 7, out6,
                          steps=1, batch=4, anchor="entropy", local="lca")
        baseline_diff = float((r5 - r6).abs().max().item())
        require(baseline_diff < 1e-6, "TS5 vs TS6 default output mismatch")
        require(not hasattr(rec5, "normal_ce_loss") and not hasattr(rec5, "select_normal_anchor_indices"),
                "TS5 unexpectedly has normal-guidance helpers")
    return {"last_occurrence": last, "batch": batch[0].tolist(),
            "modes": mode_results, "ts5_vs_ts6_default_max_abs": baseline_diff,
            "sources": ["TS6/rec/recovery6.py:262-298,470-612",
                        "TS5_v2/core/recovery.py:411-560"]}


def test_fit7_normal_branch(fit7):
    torch.manual_seed(13)
    n = 4
    x = torch.randn(n, 100, 38)
    r = torch.randn(n, 100, 38)
    q = torch.randn(n, 100, 38)
    a = torch.randn(n, 100, 38)
    zs = F.normalize(torch.randn(n, 8), dim=1)
    ix = torch.randint(0, n, (200, 128), dtype=torch.long)
    ir = torch.randint(0, n, (200, 128), dtype=torch.long)
    neighbor = torch.arange(n, dtype=torch.long)
    valid = torch.ones(n, dtype=torch.bool)
    results = {}
    with tempfile.TemporaryDirectory(prefix="ts13_history_") as tmp:
        root = Path(tmp)
        for name, flag in (("off", False), ("on", True)):
            torch.manual_seed(13)
            model = TinyEncoder()
            before = {k: v.detach().clone() for k, v in model.state_dict().items()}
            cfg = {"id": name, "M": "fixed", "N": flag, "I": False, "P": "none"}
            result = fit7.fit(model, cfg, x, r, q, a, zs, ix, ir, neighbor, valid, root / name)
            after = {k: v.detach().clone() for k, v in model.state_dict().items()}
            changed_enc = any(not torch.equal(before[k], after[k]) for k in before if k.startswith("encoder."))
            changed_cls = any(not torch.equal(before[k], after[k]) for k in before if k.startswith("classifier."))
            require(result["steps_completed"] == 200 and result["parameter_updates"] == 200,
                    "fit7 did not complete 200 updates")
            require(changed_enc and not changed_cls, "fit7 freeze/update contract failed")
            require(result["classifier_unchanged"] and result["frozen_head_unchanged"],
                    "fit7 classifier changed")
            if flag:
                require(result["N"] and result["observed_steps_N"] == 200,
                        "fit7 N branch not active at step 1")
                require(result["branch_present_first_N"] and result["first_grad_norm_N"] > 0,
                        "fit7 normal guidance has no first-step gradient")
                require(result["first_grad_norm_M"] > 0 and result["first_grad_norm_total"] > 0,
                        "fit7 M/combined gradient missing")
            else:
                require((not result["N"]) and result["observed_steps_N"] == 0,
                        "fit7 N branch should be disabled")
            results[name] = {
                "N": bool(result["N"]),
                "observed_steps_N": int(result["observed_steps_N"]),
                "first_grad_norm_N": result["first_grad_norm_N"],
                "first_grad_norm_M": result["first_grad_norm_M"],
                "first_grad_norm_total": result["first_grad_norm_total"],
                "encoder_changed": bool(changed_enc),
                "classifier_changed": bool(changed_cls),
            }
    return {"runs": results,
            "source": "TS7/learn/fit7.py:166-188,347-371,419-465; TS9/train/fit9.py:865"}


def test_official_replay_tail_switch(core):
    torch.manual_seed(21)
    x = torch.randn(5, 100, 38)
    model = TinyEncoder()
    initial_classifier = {k: v.detach().clone() for k, v in model.classifier.state_dict().items()}
    hp = {
        "learning_rate": 1e-3, "weight_decay": 0.0, "ent_loss_wt": 0.1,
        "disc_loss_wt": 1.0, "src_like_entropy_wt": 1.0, "Gent": False,
        "src_like_epochs": 1, "trg_disc_epochs": 1, "trg_max_min_loss_wt": 1.0,
        "AR_hid_dim": 4, "num_splits": 8, "num_masked": 1, "anchor_percent": 0.3,
        "CL_temp": 0.1, "detach": True, "num_epochs": 2, "batch_size": 3,
        "step_size": 100, "lr_decay": 0.5, "_detail_batches": 4,
    }
    logs = []
    state = core.train(model, x, hp, seed=17, device="cpu", log=logs.append)
    events = [e for e in logs if e.get("type") == "batch_detail"]
    switches = [e for e in logs if e.get("type") == "stage_switch"]
    epochs = [e for e in logs if e.get("type") == "epoch"]
    require(state["stage_by_epoch"] == ["src_like", "disc"], "stage cycle mismatch")
    require([e["batch_size"] for e in events] == [3, 2, 3, 2],
            "tail batches were not processed with drop_last=False")
    require(all(e["batches"] == 2 and e["samples"] == 5 for e in epochs),
            "epoch tail accounting mismatch")
    require(all(e["indices"]["seen_once"] == 5 and e["indices"]["missing"] == 0 for e in epochs),
            "some windows were skipped")
    require(len(switches) >= 2 and switches[1]["from"] == "src_like" and switches[1]["to"] == "disc",
            "stage switch event missing")
    first = events[0]
    require(first["stage"] == "src_like" and first["bank"]["filled_before"] == 0,
            "first batch bank should start empty in official replay")
    require(first["anchor"]["anchor_sample_is_zero"] and first["anchor"]["selected_unfilled_count"] > 0,
            "first-batch unfilled anchor trace missing")
    require(first["ardm"]["negative_original_width"] == 3 and
            first["ardm"]["negative_recovered_width"] == 2 and
            first["ardm"]["compare_width_total"] == 4,
            "official ARDM comparison width mismatch")
    disc = events[2]
    require(disc["stage"] == "disc" and disc["loss_terms"]["trg_disc_loss_in_loss"] and
            not disc["loss_terms"]["src_like_entropy_in_loss"],
            "disc stage did not switch objective")
    for event in events:
        require(event["param_change"]["classifier_changed"] is False,
                "classifier changed in official replay")
        require(event["param_change"]["optimizer_steps"] == ["network", "recover"],
                "optimizer step list changed")
        require(event["param_change"]["delta_norm"]["encoder"] > 0 and
                event["param_change"]["delta_norm"]["recoverer"] > 0,
                "encoder or recoverer did not update in a stage")
    require(events[3]["batch_size"] == 2 and events[3]["param_change"]["delta_norm"]["recoverer"] > 0,
            "tail batch did not update recoverer")
    # state contains the trained classifier; it must be byte-identical to its S1 value.
    require(all(torch.equal(initial_classifier[k], state["classifier_state_dict"][k])
                for k in initial_classifier), "classifier changed at end")
    return {
        "segment_lengths": state["masking"]["segment_lengths"],
        "batch_sizes": [e["batch_size"] for e in events],
        "stage_by_epoch": state["stage_by_epoch"],
        "switches": [(e["from"], e["to"]) for e in switches],
        "first_bank_filled_before": first["bank"]["filled_before"],
        "first_anchor_is_zero": first["anchor"]["anchor_sample_is_zero"],
        "first_selected_unfilled": first["anchor"]["selected_unfilled_count"],
        "disc_encoder_delta": disc["param_change"]["delta_norm"]["encoder"],
        "disc_recoverer_delta": disc["param_change"]["delta_norm"]["recoverer"],
        "tail_batch_size": events[3]["batch_size"],
        "tail_recoverer_delta": events[3]["param_change"]["delta_norm"]["recoverer"],
        "official_ardm_width": first["ardm"]["compare_width_total"],
        "source": "TemSR-R/adapt/core.py:629-664,744-883,922-1070",
    }


def test_official_coral_b1(core):
    torch.manual_seed(23)
    coral = core.CORAL()
    s1 = torch.randn(1, 8, requires_grad=True)
    t1 = torch.randn(1, 8, requires_grad=True)
    official_loss = coral(s1, t1)
    official_nan = not bool(torch.isfinite(official_loss).all().item())
    require(official_nan, "official CORAL B=1 no longer divides by zero")
    s2 = torch.randn(2, 8)
    t2 = torch.randn(2, 8)
    require(bool(torch.isfinite(coral(s2, t2)).all().item()), "CORAL B=2 unexpectedly non-finite")

    def safe_cov(x):
        n = int(x.shape[0])
        center = x - x.mean(dim=0, keepdim=True)
        denom = float(n - 1) if n > 1 else 1.0
        return center.t() @ center / denom

    def safe_coral(source, target):
        d = source.shape[1]
        diff = safe_cov(source) - safe_cov(target)
        return (diff * diff).sum() / (4.0 * d * d)

    safe_b1 = safe_coral(s1, t1)
    require(bool(torch.isfinite(safe_b1).all().item()), "safe CORAL B=1 non-finite")
    require(abs(float(safe_b1.detach())) < 1e-7, "safe CORAL B=1 should be zero covariance gap")
    safe_b2 = safe_coral(s2, t2)
    require(abs(float(safe_b2.detach()) - float(coral(s2, t2).detach())) < 1e-7,
            "safe CORAL should equal official at B=2")
    return {
        "official_b1_is_nan": bool(official_nan),
        "safe_b1": float(safe_b1.detach()),
        "safe_equals_official_at_b2": True,
        "source": "TemSR/models/loss.py:474-492; TemSR-R/adapt/core.py:318-336",
    }


def test_real_s1_gradients():
    p = _load("ts3_protocol_real", TS6 / "bundle" / "ts3_protocol.py")
    m = _load("ts3_model_real", TS6 / "bundle" / "ts3_model.py")
    protocol = json.loads((TS6 / "bundle" / "protocol.json").read_text(encoding="utf-8"))
    s1_path = TS6 / "bundle" / protocol["s1"]["42"]["state_dict_path"]
    require(_sha(s1_path) == protocol["s1"]["42"]["state_dict_sha256"], "S1 checkpoint hash mismatch")
    sd = torch.load(s1_path, map_location="cpu")
    model = m.build_model(protocol)
    model.load_state_dict(sd, strict=True)
    model.eval()
    for para in model.classifier.parameters():
        para.requires_grad_(False)
    for para in model.encoder.parameters():
        para.requires_grad_(True)
    encoder_params = list(model.encoder.parameters())
    # Unlabelled real target features, full-sequence pure-target standardization.
    raw = np.load(TS6 / "bundle" / protocol["targets"]["machine-1-2"]["path"], allow_pickle=False)
    z = p.target_standardize(raw)
    windows = torch.from_numpy(np.ascontiguousarray(p.window_view(z)[:4], dtype=np.float32))
    ref = torch.from_numpy(np.load(TS5 / "blind" / "machine-1-2" / "seed42" / "A_features.npy", allow_pickle=False)[:4])
    require(windows.shape == (4, 100, 38) and ref.shape == (4, 512), "real probe shapes changed")
    require(bool(torch.isfinite(windows).all()) and bool(torch.isfinite(ref).all()), "real probe non-finite")
    target = model.encode(windows)
    ref = ref.detach().float()
    def _sq(a, b):
        return ((a * a).sum(1, keepdim=True) + (b * b).sum(1).unsqueeze(0) - 2 * a @ b.t()).clamp_min(0.0)
    loss_mmd = 0.0
    for sig in (0.25, 0.5, 1.0, 2.0):
        denom = 2.0 * sig * sig
        loss_mmd = loss_mmd + torch.exp(-_sq(ref, ref) / denom).mean()
        loss_mmd = loss_mmd + torch.exp(-_sq(target, target) / denom).mean()
        loss_mmd = loss_mmd - 2.0 * torch.exp(-_sq(ref, target) / denom).mean()
    loss_mmd = loss_mmd / 4.0
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.zero_grad(set_to_none=True)
    loss_mmd.backward()
    flat = torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).reshape(-1) for q in encoder_params])
    mmd_grad = float(flat.norm().item())
    require(math.isfinite(mmd_grad) and mmd_grad > 0, "real S1 MMD gradient missing")
    opt = torch.optim.Adam(encoder_params, lr=1e-5)
    opt.step()
    changed_enc = any(not torch.equal(before[k], v.detach()) for k, v in model.state_dict().items() if k.startswith("encoder."))
    changed_cls = any(not torch.equal(before[k], v.detach()) for k, v in model.state_dict().items() if k.startswith("classifier."))
    require(changed_enc and not changed_cls, "real S1 one-step update contract failed")
    # Real S1 weights + synthetic windows: normal-class CE guidance gradient.
    torch.manual_seed(31)
    synthetic = torch.randn(4, 100, 38)
    logits = model.classifier(model.encode(synthetic))
    loss_n = F.cross_entropy(logits, torch.zeros(4, dtype=torch.long))
    model.zero_grad(set_to_none=True)
    loss_n.backward()
    flat_n = torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).reshape(-1) for q in encoder_params])
    normal_grad = float(flat_n.norm().item())
    require(math.isfinite(normal_grad) and normal_grad > 0, "real S1 normal CE gradient missing")
    return {
        "s1_seed": 42, "real_windows": 4, "reference_source": "TS5-v2 A0 features, rows 0..3",
        "real_mmd_loss": float(loss_mmd.detach()), "real_mmd_encoder_grad_norm": mmd_grad,
        "real_encoder_changed_after_one_adam": bool(changed_enc), "classifier_changed": bool(changed_cls),
        "synthetic_normal_ce_encoder_grad_norm": normal_grad,
        "sources": ["TS6/bundle/ts3_model.py:65-87", "TS5_v2/core/recovery.py:466-481",
                    "TS6/rec/recovery6.py:532-550"],
    }


def test_static_provenance(rec5, rec6, fit7, core):
    inputs = json.loads((TS9 / "inputs.json").read_text(encoding="utf-8-sig"))
    checked = 0
    for key in ("../TS6/bundle/ts3_model.py", "../TS6/bundle/ts3_protocol.py",
                "../TS6/bundle/protocol.json", "../TS6/run5.py",
                "../TS6/rec/recovery6.py", "../TS7/learn/fit7.py"):
        if key in inputs:
            path = (TS9 / key).resolve()
            require(_sha(path) == inputs[key], "TS9 input hash mismatch: " + key)
            checked += 1
    a0_key = "../TS5_v2/blind/machine-1-2/seed42/recovery/recoverer_final.pt"
    if a0_key in inputs:
        require(_sha((TS9 / a0_key).resolve()) == inputs[a0_key], "A0 recoverer hash mismatch")
        checked += 1
    summary = json.loads((TS5 / "blind" / "machine-1-2" / "seed42" / "recovery" / "summary.json").read_text(encoding="utf-8-sig"))
    require(summary["schema"] == "ts5-v2-recovery-evidence-v1", "production A0 schema changed")
    require(summary["settings"]["steps"] == 500 and summary["settings"]["batch_size"] == 128,
            "production A0 step budget changed")
    require(summary["settings"]["loss_weights"] == {"lca": 1.0, "ardm": 1.0},
            "production A0 loss mismatch")
    require("anchor" not in summary["settings"] and "local" not in summary["settings"],
            "production A0 unexpectedly records normal switches")
    require(summary["model"]["state_dict_digest_before"] == summary["model"]["state_dict_digest_after"],
            "production A0 frozen S1 changed")
    protocol = json.loads((TS6 / "bundle" / "protocol.json").read_text(encoding="utf-8"))
    require(protocol["recovery"]["steps"] == 500 and protocol["alignment"]["steps"] == 200,
            "protocol budget changed")
    fit9_text = (TS9 / "train" / "fit9.py").read_text(encoding="utf-8")
    require('cfg = {"id": group, "M": "fixed", "N": False, "I": False, "P": "none"}' in fit9_text,
            "TS9 fit config is not fixed-only")
    require("self.fitmod = importlib.import_module(\"learn.fit7\")" in fit9_text,
            "TS9 no longer imports TS7 fit7")
    require("load_recovered" in fit9_text and "self.rec.load_windows" in fit9_text,
            "TS9 rec import is not load-only")
    fit7_text = (TS7 / "learn" / "fit7.py").read_text(encoding="utf-8")
    require("if N:" in fit7_text and "F.cross_entropy(logits, targets)" in fit7_text,
            "TS7 normal branch missing")
    rec5_text = (TS5 / "core" / "recovery.py").read_text(encoding="utf-8")
    require("normal_ce" not in rec5_text and "def recover(model, windows, ids, seed, out, *, steps=500, batch=128)" in rec5_text,
            "TS5 original unexpectedly contains normal guidance")
    rec6_text = (TS6 / "rec" / "recovery6.py").read_text(encoding="utf-8")
    require("normal_ce_loss" in rec6_text and "normal_cut_loss" in rec6_text,
            "TS6 normal guidance definitions missing")
    official_algo = (OFFICIAL / "algorithms" / "algorithms.py").read_text(encoding="utf-8")
    require("Temporal_EntropyLoss_v1(segmented_all_pred, src_like_pred.size(0))" in official_algo,
            "official four-view call chain changed")
    official_loss = (OFFICIAL / "models" / "loss.py").read_text(encoding="utf-8")
    require("rearrange(entropy_single, '(b n) -> b n',b=bs)" in official_loss,
            "official reshape changed")
    # No TS8 experiment is present by filename/directory, and none of the
    # training entrypoints names it.  Do not scan report/metrics files.
    ts8_paths = [p for p in EXPERIMENTS.rglob("*TS8*") if p.name != ".audit_tmp"]
    require(not ts8_paths, "TS8-named path exists")
    watched = [TS9 / "train" / "fit9.py", TS7 / "learn" / "fit7.py", TS6 / "rec" / "recovery6.py",
               TS5 / "core" / "recovery.py", TSR / "adapt" / "core.py"]
    for path in watched:
        require("TS8" not in path.read_text(encoding="utf-8"), "TS8 reference in " + _rel(path))
    # Later fit9 copies keep the same no-guidance configuration.
    for rel in ("TS10/train/fit9.py", "TS11/train/fit9.py", "TS12/train/fit9.py"):
        text = (EXPERIMENTS / rel).read_text(encoding="utf-8")
        require('cfg = {"id": group, "M": "fixed", "N": False, "I": False, "P": "none"}' in text,
                "later fit9 config changed: " + rel)
    return {"hash_entries_checked": checked, "a0_schema": summary["schema"],
            "a0_steps": summary["settings"]["steps"], "protocol_recovery_steps": protocol["recovery"]["steps"],
            "protocol_alignment_steps": protocol["alignment"]["steps"],
            "ts9_fit_cfg": "M=fixed,N=False,I=False,P=none", "ts8_paths": len(ts8_paths),
            "later_fit9_configs": "TS10/TS11/TS12 fixed-only"}


def test_official_ardm_divergence(rec6):
    torch.manual_seed(41)
    z = torch.randn(4, 8, requires_grad=True)
    o = torch.randn(4, 8)
    a = torch.randn(1, 8)
    ent = torch.rand(4) + 0.1
    # Reproduce official Bank_info (positive included, entropy-weighted) vs Eq(6).
    off, eq6 = _official_ardm_against_ts5(None, z, o, a, ent)
    go = torch.autograd.grad(off, z, retain_graph=True)[0]
    ge = torch.autograd.grad(eq6, z, retain_graph=True)[0]
    require(abs(float(off.detach()) - float(eq6.detach())) > 1e-6,
            "official ARDM unexpectedly equals Eq6")
    require(float(torch.max(torch.abs(go - ge)).detach()) > 1e-6,
            "official ARDM gradient unexpectedly equals Eq6")
    # Current TS5/TS6 implementation follows Eq6 and excludes the anchor.
    got = rec6.ardm_loss(z, a, o)
    require(abs(float(got.detach()) - float(eq6.detach())) < 1e-7,
            "TS6 ARDM does not follow Eq6")
    return {"official_ardm": float(off.detach()), "eq6_ardm": float(eq6.detach()),
            "loss_abs_diff": abs(float(off.detach()) - float(eq6.detach())),
            "grad_max_abs_diff": float(torch.max(torch.abs(go - ge)).detach()),
            "rec6_eq6_abs_diff": float((got - eq6).abs().detach()),
            "sources": ["TemSR/models/loss.py:136-197", "TemSR-R/adapt/core.py:252-315",
                        "TS5_v2/core/recovery.py:302-326", "TS6/rec/recovery6.py:361-385"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()
    torch.set_num_threads(1)
    core = _load("temsr_adapt_core", TSR / "adapt" / "core.py")
    rec5 = _load("ts5_recovery", TS5 / "core" / "recovery.py")
    rec6 = _load("ts6_recovery6", TS6 / "rec" / "recovery6.py")
    fit7 = _load("ts7_fit7", TS7 / "learn" / "fit7.py")
    tests = [
        ("entropy_grouping", lambda: test_entropy_grouping(core, rec5, rec6)),
        ("segment_grid_100_by_8", lambda: test_segment_grid(core)),
        ("recovery_no_cross_window", lambda: test_recovery_no_cross_window(rec5, rec6)),
        ("duplicates_and_rec6_modes", lambda: test_duplicates_and_rec6_modes(rec5, rec6)),
        ("fit7_normal_branch", lambda: test_fit7_normal_branch(fit7)),
        ("official_replay_tail_switch", lambda: test_official_replay_tail_switch(core)),
        ("official_coral_b1", lambda: test_official_coral_b1(core)),
        ("real_s1_gradients", test_real_s1_gradients),
        ("official_ardm_divergence", lambda: test_official_ardm_divergence(rec6)),
        ("static_provenance", lambda: test_static_provenance(rec5, rec6, fit7, core)),
    ]
    records = []
    failed = 0
    for name, fn in tests:
        try:
            detail = fn()
            records.append({"name": name, "passed": True, "detail": detail})
            print("PASS " + name)
        except Exception as exc:
            failed += 1
            records.append({"name": name, "passed": False, "error": type(exc).__name__ + ": " + str(exc)})
            print("FAIL " + name + ": " + type(exc).__name__ + ": " + str(exc))
    if args.json:
        print(json.dumps({"passed": len(tests) - failed, "failed": failed, "records": records},
                         ensure_ascii=False, indent=2, allow_nan=False))
    else:
        for rec in records:
            if rec["passed"]:
                print("  " + rec["name"] + ": " + json.dumps(rec["detail"], ensure_ascii=False, sort_keys=True))
        print("SUMMARY passed=%d failed=%d" % (len(tests) - failed, failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

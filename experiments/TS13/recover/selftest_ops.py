#!/usr/bin/env python3
"""Synthetic self-test for ops.py. Uses only torch/stdlib; no data, labels, network or training."""
from __future__ import annotations

import json
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

import ops

CHECKS = []
SECTIONS = []


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    CHECKS.append(msg)


def close(a, b, tol=1e-6, msg="close"):
    check(torch.allclose(a, b, atol=tol, rtol=tol), msg)


def section(name):
    def deco(fn):
        def wrapped():
            t0 = time.perf_counter()
            fn()
            dt = time.perf_counter() - t0
            SECTIONS.append({"name": name, "seconds": round(dt, 4), "checks": len(CHECKS)})
            print("[ok] %-28s %.4fs checks=%d" % (name, dt, len(CHECKS)), flush=True)
        return wrapped
    return deco


# ---------------------------------------------------------------------------
# reference structures copied from TS5 recovery.py and official TemSR models.py
# ---------------------------------------------------------------------------
class RefTS5(nn.Module):
    def __init__(self, in_channels=39, hidden=(64, 64), out_channels=38,
                 kernel_size=5, padding=2, T=100, n_blocks=10):
        super().__init__()
        self.T = int(T)
        self.n_blocks = int(n_blocks)
        self.in_channels = int(in_channels)
        self.hidden = tuple(int(x) for x in hidden)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.padding = int(padding)
        self.net = nn.Sequential(
            nn.Conv1d(self.in_channels, self.hidden[0], self.kernel_size, padding=self.padding),
            nn.ReLU(),
            nn.Conv1d(self.hidden[0], self.hidden[1], self.kernel_size, padding=self.padding),
            nn.ReLU(),
            nn.Conv1d(self.hidden[1], self.out_channels, self.kernel_size, padding=self.padding),
        )

    def forward(self, windows, mask):
        masked = windows * (~mask).unsqueeze(-1).to(windows.dtype)
        inp = torch.cat([masked.transpose(1, 2), mask.unsqueeze(1).to(windows.dtype)], dim=1)
        pred = self.net(inp).transpose(1, 2)
        return torch.where(mask.unsqueeze(-1), pred, windows), pred


class RefSignalRecover(nn.Module):
    def __init__(self):
        super().__init__()
        self.seq_length = 100
        self.num_channels = 38
        self.hid_dim = 38
        self.rnn_encoder = nn.LSTM(input_size=self.num_channels, hidden_size=64, batch_first=True)
        self.rnn_decoder = nn.LSTM(input_size=64, hidden_size=self.hid_dim, batch_first=True)

    def forward(self, x):
        x = x.transpose(-1, -2)
        out, (h, c) = self.rnn_encoder(x)
        out, (h, c) = self.rnn_decoder(out)
        return out.transpose(-1, -2)


class TinyTemporal(nn.Module):
    """Tiny variable-length synthetic encoder (time-mean linear projection)."""
    def __init__(self, hidden=16, dropout=0.0):
        super().__init__()
        self.proj = nn.Linear(38, hidden)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 2)

    def encode(self, x):
        return self.drop(self.proj(x.mean(dim=1)))


class LastPointModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.classifier.weight.copy_(torch.eye(2))

    def encode(self, x):
        return x[:, -1, :2]


class TagModel(nn.Module):
    """Reads per-sample ID tags at t=50 (preserved by all official views)."""
    def __init__(self):
        super().__init__()
        self.classifier = nn.Identity()
        self.calls = []

    def encode(self, x):
        self.calls.append(x.detach().clone())
        return x[:, 50, :2]


def perm_with_last(pair, D=8):
    rest = [i for i in range(D) if i not in pair]
    return rest + list(pair)


def perm_first_last(first, last, D=8):
    rest = [i for i in range(D) if i not in (first, last)]
    return [first] + rest + [last]


def seg_lengths(D):
    base, rem = divmod(100, D)
    return [base + 1] * rem + [base] * (D - rem)


@section("structures_and_init")
def test_structures():
    torch.manual_seed(42)
    conv = ops.make("conv")
    torch.manual_seed(42)
    ref = RefTS5()
    expected = ["net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias",
                "net.4.weight", "net.4.bias"]
    check(list(conv.state_dict().keys()) == expected, "conv state_dict names exact TS5")
    check(list(ref.state_dict().keys()) == expected, "reference conv keys")
    for k in expected:
        close(conv.state_dict()[k], ref.state_dict()[k], 0.0, "conv seeded init " + k)
    check(tuple(conv.net[0].weight.shape) == (64, 39, 5), "conv first weight shape TS5")
    check(tuple(conv.net[2].weight.shape) == (64, 64, 5), "conv second weight shape TS5")
    check(tuple(conv.net[4].weight.shape) == (38, 64, 5), "conv third weight shape TS5")
    check(isinstance(conv.net[1], nn.ReLU) and isinstance(conv.net[3], nn.ReLU), "conv ReLU positions")

    torch.manual_seed(123)
    lstm = ops.make("lstm")
    torch.manual_seed(123)
    ref_l = RefSignalRecover()
    expected_l = ["rnn_encoder.weight_ih_l0", "rnn_encoder.weight_hh_l0",
                  "rnn_encoder.bias_ih_l0", "rnn_encoder.bias_hh_l0",
                  "rnn_decoder.weight_ih_l0", "rnn_decoder.weight_hh_l0",
                  "rnn_decoder.bias_ih_l0", "rnn_decoder.bias_hh_l0"]
    check(list(lstm.state_dict().keys()) == expected_l, "lstm official state_dict names")
    for k in expected_l:
        close(lstm.state_dict()[k], ref_l.state_dict()[k], 0.0, "lstm seeded init " + k)
    check(tuple(lstm.rnn_encoder.weight_ih_l0.shape) == (256, 38), "lstm encoder input 38 hidden 64")
    check(tuple(lstm.rnn_decoder.weight_hh_l0.shape) == (152, 38), "lstm decoder hidden 64 output 38")
    try:
        ops.make("other")
        raise AssertionError("make accepted bad kind")
    except ValueError:
        CHECKS.append("make rejects unknown kind")

    # Shared-mask conv output equals TS5 reference forward exactly.
    torch.manual_seed(7)
    c = ops.make("conv")
    torch.manual_seed(7)
    r = RefTS5()
    x = torch.randn(3, 100, 38)
    ids = torch.stack([torch.randperm(10) for _ in range(3)])
    m = ops.mask(ids, 3)
    m2 = m[..., 0]
    ref_filled, ref_pred = r(x, m2)
    pred = ops.recover(c, x, m)
    close(pred, ref_pred, 1e-6, "conv shared mask equals TS5 pred")
    close(torch.where(m, pred, x), ref_filled, 1e-6, "outer backfill equals TS5 filled")

    # LSTM recover equals official Signal_Recover on zero-masked input.
    torch.manual_seed(9)
    l = ops.make("lstm")
    torch.manual_seed(9)
    rl = RefSignalRecover()
    xm = torch.where(m, torch.zeros_like(x), x)
    y_ref = rl(xm.transpose(1, 2))
    y_ours = ops.recover(l, x, m)
    close(y_ours.transpose(1, 2), y_ref, 1e-6, "lstm recover equals official forward")


@section("mask_layout")
def test_mask():
    ids = torch.arange(10, dtype=torch.long).unsqueeze(0).repeat(2, 1)
    m = ops.mask(ids, 3)
    check(m.shape == (2, 100, 38) and m.dtype is torch.bool, "mask shape/dtype")
    check(bool(torch.equal(m[:, :, 0], m[:, :, 1])), "2-D ids mask shared across channels")
    check(int(m.sum()) == 2 * 30 * 38, "10-seg mask-3 masks 30 points per channel")
    check(bool(m[:, :30, :].all()) and not bool(m[:, 30:, :].any()), "leading segments 0,1,2 masked")

    ids8 = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 0, 1, 2, 3]], dtype=torch.long)
    m8 = ops.mask(ids8, 1)
    check(int(m8[0].sum()) == 13 * 38 and int(m8[1].sum()) == 12 * 38,
          "8-seg first-remainder-long lengths 13/12")
    ids8b = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 0, 1, 2, 3]], dtype=torch.long)
    m8b = ops.mask(ids8b, 2)
    check(int(m8b[0].sum()) == 26 * 38 and int(m8b[1].sum()) == 24 * 38, "8-seg mask-2 counts")

    torch.manual_seed(3)
    idc = torch.stack([torch.randperm(10) for _ in range(2 * 38)]).view(2, 38, 10)
    mc = ops.mask(idc, 3)
    check(mc.shape == (2, 100, 38) and int(mc.sum()) == 2 * 38 * 30, "per-channel mask count")
    check(not torch.equal(mc[0, :, 0], mc[0, :, 1]), "per-channel masks differ across channels")
    check(int(mc[0, :, 0].sum()) == 30, "per-channel channel count 30")

    for bad_ids, bad_mode, desc in [
        (ids.to(torch.int32), 1, "ids dtype"),
        (torch.tensor([[0, 0, 1]], dtype=torch.long), 1, "non-permutation"),
        (ids, True, "bool mode"),
        (ids, 11, "mode > D"),
        (torch.zeros(2, 37, 10, dtype=torch.long), 1, "per-channel !=38"),
    ]:
        try:
            ops.mask(bad_ids, bad_mode)
            raise AssertionError("mask accepted " + desc)
        except (TypeError, ValueError):
            CHECKS.append("mask rejects " + desc)


@section("recover_semantics")
def test_recover():
    x = torch.randn(2, 100, 38)
    ids = torch.stack([torch.randperm(10) for _ in range(2)])
    m = ops.mask(ids, 3)
    for kind in ("conv", "lstm"):
        net = ops.make(kind)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
        out = ops.recover(net, x, m)
        check(out.shape == x.shape, kind + " recover shape")
        check(bool((out == 0).all()), kind + " zero-net returns raw zeros, not backfill")

    for kind in ("conv", "lstm"):
        torch.manual_seed(11)
        net = ops.make(kind)
        xg = torch.randn(2, 100, 38, requires_grad=True)
        x0 = xg.detach().clone()
        out = ops.recover(net, xg, m)
        out.square().sum().backward()
        check(xg.grad is not None and bool(torch.isfinite(xg.grad).all()), kind + " input grad finite")
        check(bool((xg.grad[m] == 0).all()), kind + " masked x positions have zero grad")
        check(float(xg.grad[~m].abs().sum()) > 0.0, kind + " unmasked x positions receive grad")
        check(bool(torch.equal(xg.detach(), x0)), kind + " recover does not modify x")

    # Conv 39th input channel = per-time fraction of masked channels.
    torch.manual_seed(5)
    net = ops.make("conv")
    inp = ops._conv_input(x, m)
    check(inp.shape == (2, 39, 100), "conv input [B,39,T]")
    close(inp[:, 38, :], m.to(x.dtype).mean(-1), 0.0, "conv extra channel is per-time mask ratio")
    check(bool((inp[:, :38, :][m.transpose(1, 2)] == 0).all()), "conv masked values zero")
    p = ops.recover(net, x, m)
    check(bool(torch.equal(torch.where(m, p, x)[~m], x[~m])), "outer backfill leaves unmasked untouched")


@section("h_n_counterexample")
def test_h_n():
    logits = torch.tensor([[1.3, -0.7], [0.0, 0.0], [8.0, 0.0], [0.0, 8.0]],
                          dtype=torch.float32, requires_grad=True)
    p = torch.softmax(logits, dim=-1)
    h_ref = -(p * torch.log(p + 1e-5)).sum(-1)
    n_ref = -torch.log_softmax(logits, dim=-1)[..., 0]
    c_ref = torch.relu(math.log(0.95) - torch.log_softmax(logits, dim=-1)[..., 0])
    close(ops.prediction_entropy(logits), h_ref, 1e-6, "H matches TS5 +1e-5 formula")
    close(ops.normal_nll(logits), n_ref, 1e-6, "N stable log_softmax")
    close(ops.cutoff_normal_ce(logits), c_ref, 1e-6, "C cutoff normal CE")
    normal, anomaly = logits[2], logits[3]
    hn = ops.prediction_entropy(normal)
    ha = ops.prediction_entropy(anomaly)
    nn_, na = ops.normal_nll(normal), ops.normal_nll(anomaly)
    check(float((hn - ha).abs()) < 1e-6, "high-confidence normal/anomaly H nearly equal")
    check(float(na - nn_) > 7.9, "high-confidence normal/anomaly N very different")
    check(float(nn_) < 1e-3 and float(na) > 7.9, "N normal small anomaly large")
    extreme = torch.tensor([[1000.0, -1000.0], [-1000.0, 1000.0]])
    check(bool(torch.isfinite(ops.prediction_entropy(extreme)).all()), "H extreme finite")
    check(bool(torch.isfinite(ops.normal_nll(extreme)).all()), "N extreme finite")
    check(float(ops.normal_nll(extreme)[1] - ops.normal_nll(extreme)[0]) > 1999.0,
          "N extreme stable difference")
    loss = ops.normal_nll(torch.tensor([[8.0, 0.0], [0.0, 8.0]], requires_grad=True)).sum()
    loss.backward()
    check(bool(torch.isfinite(loss).all()), "N counterexample differentiable")


def ref_lca(logits4, ab, marginal=False, full_logits=None):
    lp = torch.log_softmax(logits4, dim=-1)
    pp = torch.softmax(logits4, dim=-1)
    terms = {
        "H": -(pp * torch.log(pp + 1e-5)).sum(-1),
        "N": -lp[..., 0],
        "C": torch.relu(math.log(0.95) - lp[..., 0]),
    }
    B = logits4.shape[0]
    a = terms[ab[0]].reshape(B, 4)
    b = terms[ab[1]].reshape(B, 4)
    pair = (b[:, :, None] - b[:, None, :]).abs().mean(dim=(1, 2))
    loss = (a.mean(1) + 0.1 * pair).mean()
    if marginal:
        fl = logits4[:, 0, :] if full_logits is None else full_logits
        mp = torch.softmax(fl, dim=-1).mean(0)
        loss = loss + (mp * torch.log(mp + 1e-5)).sum()
    return loss


@section("lca_formula")
def test_lca_formula():
    torch.manual_seed(13)
    logits4 = torch.randn(4, 4, 2, requires_grad=True)
    for ab in ops.AB_MODES:
        for marginal in (False, True):
            got = ops.lca_from_logits(logits4, ab, marginal)
            exp = ref_lca(logits4, ab, marginal)
            close(got, exp, 1e-6, "lca_from_logits %s marginal=%s" % (ab, marginal))
    # Verify denominator 16 (4x4 incl. diagonal), not the 12/6 off-diagonal mean.
    logits = torch.tensor([[[0.2, -0.1], [1.0, -0.3], [-0.4, 0.7], [0.3, 0.3]]])
    got = ops.lca_from_logits(logits, "HH")
    h = -(torch.softmax(logits, -1) * torch.log(torch.softmax(logits, -1) + 1e-5)).sum(-1)
    pair16 = (h[:, :, None] - h[:, None, :]).abs().mean(dim=(1, 2))
    exp = (h.mean(1) + 0.1 * pair16).mean()
    close(got, exp, 1e-6, "LCA uses 4x4 pair mean incl diagonal")
    # Marginal is computed from separate full logits, even for mispaired mixed rows.
    full = torch.randn(3, 2)
    l4 = torch.randn(3, 4, 2)
    got = ops.lca_from_logits(l4, "HH", marginal=True, full_logits=full)
    close(got, ref_lca(l4, "HH", True, full), 1e-6, "marginal uses supplied full logits")


@section("views_crop_pad_official")
def test_views_standard():
    torch.manual_seed(17)
    y = torch.rand(2, 100, 38) + 1.0
    ids = torch.tensor([perm_first_last(7, 4), perm_first_last(7, 4)], dtype=torch.long)
    m = ops.mask(ids, 1)
    views = ops._build_views(y, m, ids, "official", removed=1)
    lengths = seg_lengths(8)
    masks = []
    for seg_id in (0, 7):
        tm = torch.zeros(100, dtype=torch.bool)
        start = sum(lengths[:seg_id]); tm[start:start + lengths[seg_id]] = True
        masks.append(tm)
    # official random view uses last id=4 (segment 4), first uses 0, last uses 7
    lens = seg_lengths(8)
    v1_zero = torch.zeros(2, 100, 38, dtype=torch.bool)
    s4 = sum(lens[:4]); v1_zero[:, s4:s4 + lens[4], :] = True
    v2_zero = masks[0].view(1, 100, 1).expand(2, 100, 38)
    v3_zero = masks[1].view(1, 100, 1).expand(2, 100, 38)
    close(views[1], torch.where(v1_zero, torch.zeros_like(y), y), 0.0, "official random view zeros last-id segment")
    close(views[2], torch.where(v2_zero, torch.zeros_like(y), y), 0.0, "official first view zeros first segment")
    close(views[3], torch.where(v3_zero, torch.zeros_like(y), y), 0.0, "official last view zeros last segment")
    check(bool((views[2][:, 50, :] > 0).all()) and bool((views[3][:, 50, :] > 0).all()),
          "ID-tag time t=50 preserved by official local views")
    check(not torch.equal(v1_zero, m), "official random-last view differs from input mask (D=8,r=1)")

    # Matched control: rolling m by 5 changes no official view and does not break r inference.
    m_roll = torch.roll(m, 5, 1)
    check(ops._infer_removed(ids, m_roll) == 1, "infer r is roll-invariant")
    views_roll = ops._build_views(y, m_roll, ids, "official", removed=1)
    for i in range(4):
        close(views[i], views_roll[i], 0.0, "official views unchanged by rolled m slot %d" % i)

    # D=10 mask-3 and D=100 mask-30 official r inference / view counts.
    torch.manual_seed(19)
    id10 = torch.stack([torch.randperm(10) for _ in range(2)])
    m10 = ops.mask(id10, 3)
    check(ops._infer_removed(id10, m10) == 3, "infer r=3 for D=10")
    v10 = ops._build_views(y, m10, id10, "official", removed=3)
    check(int((v10[2] == 0).all(-1)[0].sum()) == 30, "official first view D=10,r=3 masks 30 points")
    id100 = torch.stack([torch.randperm(100) for _ in range(2)])
    m100 = ops.mask(id100, 30)
    check(ops._infer_removed(id100, m100) == 30, "infer r=30 for D=100")
    v100 = ops._build_views(y, m100, id100, "official", removed=30)
    check(int((v100[1] == 0).all(-1)[0].sum()) == 30, "official random view D=100,r=30 masks 30 points")

    # crop and pad contain exactly the same retained points; crop removes, pad zeroes.
    mc = ops.mask(id10, 3)
    crop = ops._build_views(y, mc, None, "crop")
    pad = ops._build_views(y, mc, None, "pad")
    check(len(crop[3]) == 2 and crop[3][0].shape == (30, 38), "crop mask-point view length 30")
    sel = mc.any(-1)
    for b in range(2):
        close(crop[3][b], y[b][sel[b]], 0.0, "crop points gather")
    close(crop[1], y[:, :75], 0.0, "crop prefix75")
    close(crop[2], y[:, 25:], 0.0, "crop suffix75")
    close(pad[1][:, :75], y[:, :75], 0.0, "pad prefix keeps points")
    check(bool((pad[1][:, 75:] == 0).all()), "pad prefix zeroes tail")
    close(pad[2][:, 25:], y[:, 25:], 0.0, "pad suffix keeps points")
    check(bool((pad[2][:, :25] == 0).all()), "pad suffix zeroes head")
    close(pad[3][sel], y[sel], 0.0, "pad points keeps same points")
    check(bool((pad[3][~sel] == 0).all()), "pad points zeroes other positions")
    # Last-step effect: crop prefix ends at t=74; pad prefix ends at zeroed t=99.
    lp_model = LastPointModel()
    crop_prefix_logits = lp_model.classifier(lp_model.encode(crop[1]))
    pad_prefix_logits = lp_model.classifier(lp_model.encode(pad[1]))
    check(float((crop_prefix_logits - pad_prefix_logits).abs().max()) > 1e-4,
          "crop prefix vs pad prefix changes last-step logits")
    check(float((lp_model.classifier(lp_model.encode(crop[2])) - lp_model.classifier(lp_model.encode(pad[2]))).abs().max()) == 0.0,
          "suffix has same last step for crop and pad")

    first25, last25 = ops._first_last25_masks(y)
    mz = ops._build_views(y, m, ids, "maskzero")
    close(mz[1], torch.where(m, torch.zeros_like(y), y), 0.0, "maskzero uses input mask")
    close(mz[2], torch.where(first25, torch.zeros_like(y), y), 0.0, "maskzero first25")
    close(mz[3], torch.where(last25, torch.zeros_like(y), y), 0.0, "maskzero last25")


@section("views_zero25_crop25")
def test_views_25():
    torch.manual_seed(23)
    y = torch.rand(3, 100, 38) + 1.0
    ids = torch.tensor([perm_with_last((0, 1)), perm_with_last((4, 5)), perm_with_last((2, 4))],
                       dtype=torch.long)
    m = ops.mask(ids, 1)
    zero = ops._build_views(y, m, ids, "zero25")
    crop = ops._build_views(y, m, ids, "crop25")
    r25 = ops._random25_mask(ids)
    check(int(r25.sum()) == 3 * 25 and bool((r25.sum(1) == 25).all()), "random25 selects exactly 25 per sample")
    # zero25 random view and crop25 third view must use the exact same 25 points.
    zero_mask = (zero[1] == 0).all(-1)  # [B,T], True where entire channel vector zeroed
    check(torch.equal(zero_mask, r25), "zero25 random view zeroes exactly random25 points")
    keep_expected = ~r25
    for b in range(3):
        keep_idx = keep_expected[b].nonzero().flatten()
        check(keep_idx.numel() == 75, "crop25 third retains 75 points")
        close(crop[1][b], y[b][keep_idx], 0.0, "crop25 third gathers complement of random25")
        close(crop[2][b], y[b, 25:], 0.0, "crop25 suffix is first25 complement")
        close(crop[3][b], y[b, :75], 0.0, "crop25 prefix is last25 complement")
    # All three crop25 local views are exactly complements of the three zero25 views.
    zmask_first = (zero[2] == 0).all(-1)
    zmask_last = (zero[3] == 0).all(-1)
    check(bool((zmask_first[:, :25].all()) and not zmask_first[:, 25:].any()), "zero first25 mask")
    check(bool((zmask_last[:, 75:].all()) and not zmask_last[:, :75].any()), "zero last25 mask")
    for b in range(3):
        close(crop[2][b], y[b][~zmask_first[b]], 0.0, "crop suffix = zero25 first25 complement")
        close(crop[3][b], y[b][~zmask_last[b]], 0.0, "crop prefix = zero25 last25 complement")
    # Selected last-2 lengths: 26, 24, 25 -> fixed25 trims/fills deterministically.
    check(int(r25[0].sum()) == 25 and int(r25[1].sum()) == 25 and int(r25[2].sum()) == 25,
          "24/25/26 last-2 counts all become exactly 25")
    before = sorted(set(range(100)) - set(r25[2].nonzero().flatten().tolist()))
    check(len(before) == 75, "exact25 for mixed-length selected segments")
    # D must be 8 for zero25/crop25.
    for view in ("zero25", "crop25"):
        try:
            ops._build_views(y, m, torch.arange(10).repeat(3, 1), view)
            raise AssertionError(view + " accepted D=10")
        except ValueError:
            CHECKS.append(view + " rejects D=10")


@section("mixed_id_pairing")
def test_mixed_id():
    B = 5
    torch.manual_seed(29)
    ids = torch.tensor([perm_first_last(7, 4)] * B, dtype=torch.long)
    m = ops.mask(ids, 1)
    y = torch.zeros(B, 100, 38)
    tags = torch.arange(1, B + 1, dtype=torch.float32)
    y[:, 50, 0] = tags
    y[:, 50, 1] = -tags
    lens = seg_lengths(8)
    # Expected local views for ids: first=7 masks segment7 in input; v1 zeros last=4;
    # first view zeros segment0; last view zeros segment7.
    zero_windows = []
    for seg_id in (4, 0, 7):
        z = torch.zeros(B, 100, 38)
        start = sum(lens[:seg_id])
        zero_windows.append((start, start + lens[seg_id]))
    expected_local = []
    for start, end in zero_windows:
        v = y.clone()
        v[:, start:end, :] = 0.0
        expected_local.append(v)
    expected_local_batch = torch.cat(expected_local, dim=0)
    tag_logits = torch.stack([tags, -tags], dim=1)  # [B,2]
    flat_ids = torch.arange(B).repeat(4)  # full, random, first, last blocks
    expected_mixed_groups = flat_ids.reshape(B, 4)  # sample id in each mixed group
    expected_mixed_logits = tag_logits[flat_ids].reshape(B, 4, 2)
    expected_correct_logits = tag_logits.unsqueeze(1).expand(B, 4, 2)

    model = TagModel()
    losses = {}
    outputs = {}
    for mixed in (False, True):
        model.calls = []
        loss, z, logits = ops.lca(model, y, m, ids, "official", "HH", True, mixed)
        check(len(model.calls) == 2, "mixed=%s does full B + local 3B forwards" % mixed)
        check(model.calls[0].shape == (B, 100, 38), "full forward batch B")
        check(model.calls[1].shape == (3 * B, 100, 38), "local forward batch 3B")
        check(bool(torch.equal(model.calls[0], y)), "full forward receives complete y")
        check(bool(torch.equal(model.calls[1], expected_local_batch)),
              "local forward order = random(last-id), first, last with exact IDs")
        check(bool(torch.equal(z, tag_logits)), "z is complete-window full feature")
        check(bool(torch.equal(logits, tag_logits)), "logits are complete-window full logits")
        if mixed:
            expected = ref_lca(expected_mixed_logits, "HH", True, tag_logits)
            check(not torch.equal(expected_mixed_groups, torch.arange(B).unsqueeze(1).expand(B, 4)),
                  "mixed grouping is not per-ID for B>1")
            check(bool(torch.equal((expected_mixed_logits[:, :, 0] - 1).long(), expected_mixed_groups)),
                  "mixed IDs follow cat(0).reshape(B,4,2)")
        else:
            expected = ref_lca(expected_correct_logits, "HH", True, tag_logits)
        close(loss, expected, 1e-6, "lca mixed=%s matches its pairing formula" % mixed)
        losses[mixed] = float(loss)
        outputs[mixed] = (z.detach().clone(), logits.detach().clone(),
                          model.calls[0].clone(), model.calls[1].clone())
    check(abs(losses[True] - losses[False]) > 1e-5,
          "mixed=True and False differ only because of pairing")
    check(bool(torch.equal(outputs[True][2], outputs[False][2])),
          "full forward identical in both pairing modes")
    check(bool(torch.equal(outputs[True][3], outputs[False][3])),
          "local 3B forward identical in both pairing modes")
    close(outputs[True][0], outputs[False][0], 0.0, "z identical in both modes")
    close(outputs[True][1], outputs[False][1], 0.0, "full logits identical in both modes")
    # The mixed loss must not use the mispaired rows for the official marginal term.
    wrong_marg = ref_lca(expected_mixed_logits, "HH", True, expected_mixed_logits[:, 0, :])
    check(abs(wrong_marg.item() - losses[True]) > 1e-7,
          "mixed loss marginal uses separate full logits, not reshaped rows")
    # B=1 mixed equals correct (reshape of 1x4 is still per sample).
    model2 = TagModel()
    y1, ids1 = y[:1], ids[:1]
    loss1f = ops.lca(model2, y1, m[:1], ids1, "official", "NN", True, False)[0]
    loss1t = ops.lca(model2, y1, m[:1], ids1, "official", "NN", True, True)[0]
    close(loss1t, loss1f, 1e-7, "B=1 mixed and correct pairing coincide")


@section("marginal_conflict")
def test_marginal():
    # High-confidence normal batch: N/base guidance wants pN -> 1; the
    # official Gent marginal term adds +sum(m log(m+1e-5)), i.e. subtracts
    # batch marginal entropy and pushes the batch mean toward diversity.
    logits = torch.full((4, 4, 2), 8.0)
    logits[..., 1] = 0.0
    leaf = logits.clone().requires_grad_(True)
    base = ops.lca_from_logits(leaf, "NH", False)
    p = torch.softmax(leaf[:, 0, :], dim=-1)
    mp = p.mean(0)
    marg_term = (mp * torch.log(mp + 1e-5)).sum()
    gbase = torch.autograd.grad(base, leaf, retain_graph=True)[0]
    gmarg = torch.autograd.grad(marg_term, leaf)[0]
    cos = float(F.cosine_similarity(gbase.flatten(), gmarg.flatten(), dim=0))
    # The marginal term differentiates only the full view, so against the
    # four-view N base the expected cosine is -1/2 (not -1).
    check(cos < -0.49, "marginal gradient opposes N guidance on all-normal high-confidence batch")
    # For CH, cutoff normal CE has zero gradient above p=.95 and all views are
    # identical, so the base loss has zero gradient; marginal is the only force.
    leaf2 = logits.clone().requires_grad_(True)
    base_ch = ops.lca_from_logits(leaf2, "CH", False)
    g_ch = torch.autograd.grad(base_ch, leaf2, retain_graph=True, allow_unused=True)[0]
    check(g_ch is None or float(g_ch.abs().max()) < 1e-7, "CH cutoff primary is zero above .95")
    p2 = torch.softmax(leaf2[:, 0, :], dim=-1)
    mp2 = p2.mean(0)
    marg2 = (mp2 * torch.log(mp2 + 1e-5)).sum()
    gmarg2 = torch.autograd.grad(marg2, leaf2)[0]
    n_loss = ops.normal_nll(leaf2[:, 0, :]).mean()
    gn = torch.autograd.grad(n_loss, leaf2)[0]
    cos2 = float(F.cosine_similarity(gn.flatten(), gmarg2.flatten(), dim=0))
    check(float(gmarg2.abs().sum()) > 0, "CH marginal gradient is nonzero above cutoff")
    check(cos2 < -0.5, "CH marginal opposes N gradient on all-normal high-confidence batch")
    # Marginal with mixed pairing still uses the separate full logits.
    torch.manual_seed(31)
    full = torch.randn(3, 2, requires_grad=True)
    l4 = torch.randn(3, 4, 2, requires_grad=True)
    got = ops.lca_from_logits(l4, "NN", True, full)
    check(bool(torch.isfinite(got).all()), "marginal with supplied full logits finite")
    got.backward()
    check(full.grad is not None and bool(torch.isfinite(full.grad).all()), "marginal full-logit grad finite")


@section("gradient_and_tail_loop")
def test_gradient_loops():
    torch.manual_seed(37)
    model = TinyTemporal(hidden=16)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    B = 4
    x = torch.randn(B, 100, 38)
    ids_one = torch.tensor(perm_first_last(7, 4), dtype=torch.long)
    ids = ids_one.unsqueeze(0).repeat(B, 1)
    m = ops.mask(ids, 1)
    loops = []
    for kind in ("conv", "lstm"):
        for ab in ops.AB_MODES:
            torch.manual_seed(50 + (0 if kind == "conv" else 1))
            net = ops.make(kind)
            opt = torch.optim.Adam(net.parameters(), lr=0.02)
            first = None
            for step in range(6):
                opt.zero_grad(set_to_none=True)
                pred = ops.recover(net, x, m)
                y = torch.where(m, pred, x)
                loss, z, logits = ops.lca(model, y, m, ids, "official", ab, False, False)
                check(bool(torch.isfinite(loss).all()), "loss finite %s/%s" % (kind, ab))
                check(z.shape[0] == B and logits.shape == (B, 2), "z/logits full shapes")
                loss.backward()
                gs = [p.grad for p in net.parameters() if p.grad is not None]
                gn = math.sqrt(sum(float(g.float().pow(2).sum()) for g in gs)) if gs else 0.0
                check(gn > 0.0 and math.isfinite(gn), "nonzero finite grad %s/%s step %d" % (kind, ab, step))
                if step == 0:
                    first = float(loss.detach())
                opt.step()
            last = float(loss.detach())
            loops.append({"kind": kind, "ab": ab, "first": first, "last": last})
    check(len(loops) == 10, "all conv/lstm x five ab gradient loops completed")
    # Backfill vs whole-window rewrite, and full-run HH -> late NN switch.
    for kind in ("conv", "lstm"):
        torch.manual_seed(71)
        net = ops.make(kind)
        opt = torch.optim.Adam(net.parameters(), lr=0.02)
        for step in range(4):
            opt.zero_grad(set_to_none=True)
            pred = ops.recover(net, x, m)
            y = pred if step >= 2 else torch.where(m, pred, x)
            ab = "NN" if step >= 2 else "HH"
            loss, z, logits = ops.lca(model, y, m, ids, "official", ab, True, True)
            loss.backward()
            check(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in net.parameters()),
                  kind + " rewrite/late grads finite")
            opt.step()
            check(abs(float(loss.detach())) < 1e6, kind + " rewrite/late loss finite")
    # Tail batches, including B=1 with marginal+mixed, both kinds.
    N = 8
    x_all = torch.randn(N, 100, 38)
    tail_sizes = []
    for kind in ("conv", "lstm"):
        torch.manual_seed(81)
        net = ops.make(kind)
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        for start in (0, 5, 7):
            bsz = N - start
            ids_t = ids_one.unsqueeze(0).repeat(bsz, 1)
            m_t = ops.mask(ids_t, 1)
            xb = x_all[start:]
            opt.zero_grad(set_to_none=True)
            pred = ops.recover(net, xb, m_t)
            y = torch.where(m_t, pred, xb)
            loss, z, logits = ops.lca(model, y, m_t, ids_t, "official", "NN", True, True)
            check(bool(torch.isfinite(loss).all()), kind + " tail loss finite B=%d" % bsz)
            loss.backward()
            check(any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in net.parameters()),
                  kind + " tail grads nonzero B=%d" % bsz)
            opt.step()
            tail_sizes.append(bsz)
    check(sorted(set(tail_sizes)) == [1, 3, 8], "tail batches include sizes 8,3,1")
    # Per-channel ids (B,38,D) run through recover/lca.
    torch.manual_seed(91)
    idc = torch.stack([torch.randperm(8) for _ in range(B * 38)]).view(B, 38, 8)
    mc = ops.mask(idc, 1)
    netc = ops.make("conv")
    predc = ops.recover(netc, x, mc)
    yc = torch.where(mc, predc, x)
    lossc, zc, lc = ops.lca(model, yc, mc, idc, "official", "NH", False, False)
    lossc.backward()
    check(bool(torch.isfinite(lossc).all()), "per-channel ids conv lca finite")
    check(any(p.grad is not None for p in netc.parameters()), "per-channel ids grads flow")
    for mixed_flag in (False, True):
        lcrop, _, _ = ops.lca(model, x, mc, idc, "crop", "HH", False, mixed_flag)
        check(bool(torch.isfinite(lcrop).all()), "per-channel crop ragged lca mixed=%s finite" % mixed_flag)


def main():
    t0 = time.perf_counter()
    tests = [test_structures, test_mask, test_recover, test_h_n, test_lca_formula,
             test_views_standard, test_views_25, test_mixed_id, test_marginal,
             test_gradient_loops]
    for fn in tests:
        fn()
    elapsed = time.perf_counter() - t0
    summary = {"status": "ok", "checks": len(CHECKS), "sections": SECTIONS,
               "seconds": round(elapsed, 3), "torch": torch.__version__}
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

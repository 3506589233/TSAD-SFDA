"""Independent synthetic tests for bank.py (torch/numpy/stdlib only).

No real data, labels, historical metrics, network, or formal training is used.
Run with:
    python -B -X utf8 test_bank.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bank import Bank, DEFAULT_CFG

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOL = 3e-5


class ToyModel(nn.Module):
    def __init__(self, feat_dim=8, seed=7):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.proj = nn.Linear(38, feat_dim)
        self.head = nn.Linear(feat_dim, 2)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.35)
        self.eval()

    def encode(self, x):
        h = torch.tanh(self.proj(x.mean(dim=1)))
        return F.normalize(h, p=2, dim=1)

    def classifier(self, z):
        return self.head(z)


def make_data(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 100, 38, generator=g).to(DEVICE)
    y = x + 0.15 * torch.randn(n, 100, 38, generator=g).to(DEVICE)
    return x, y


def forward(model, y, requires_grad=False):
    if requires_grad:
        y = y.detach().clone().requires_grad_(True)
    z = model.encode(y)
    logits = model.classifier(z)
    return y, z, logits


def author_scores(logits):
    p = torch.softmax(logits.detach().float(), dim=-1)
    ent = -(p * torch.log(p + 1e-5)).sum(dim=-1)
    return ent.detach(), p[:, 0].detach()


def fill_scores(model, y):
    with torch.no_grad():
        z = model.encode(y)
        logits = model.classifier(z)
    return author_scores(logits)


def orig_feat(model, x, idx):
    with torch.no_grad():
        return model.encode(x.index_select(0, idx))


def anchor_feat(model, rec, sel):
    sel_t = torch.tensor(sel, dtype=torch.long, device=DEVICE)
    mean = rec.index_select(0, sel_t).mean(dim=0, keepdim=True)
    with torch.no_grad():
        return model.encode(mean)


def ref_ardm(z, anchor_raw, orig_raw, ent_weight, temp, positive, weighted):
    z = F.normalize(z.float(), p=2, dim=1)
    a = F.normalize(anchor_raw.detach().float(), p=2, dim=1)
    o = F.normalize(orig_raw.detach().float(), p=2, dim=1)
    b = int(z.shape[0])
    pos = (z @ a.t()).squeeze(1) / float(temp)
    neg_orig = (z * o).sum(dim=1, keepdim=True) / float(temp)
    sim = (z @ z.t()) / float(temp)
    eye = torch.eye(b, dtype=torch.bool, device=z.device)
    neg = torch.cat([neg_orig, sim.masked_fill(eye, float("-inf"))], dim=1)
    if positive:
        all_logits = torch.cat([pos.unsqueeze(1), neg], dim=1)
        per = -F.log_softmax(all_logits, dim=1)[:, 0]
    else:
        per = torch.logsumexp(neg, dim=1) - pos
    if weighted:
        return (ent_weight.detach().float() * per).mean()
    return per.mean()


def apply_write(rec, ent, normal, idx, y, ent_b, normal_b):
    idx_list = [int(v) for v in idx.detach().cpu().tolist()]
    last = {}
    for i, s in enumerate(idx_list):
        last[s] = i
    with torch.no_grad():
        for s, i in last.items():
            rec[s].copy_(y[i].detach())
            ent[s] = ent_b[i].detach()
            normal[s] = normal_b[i].detach()


def stable_select(scores, k, valid=None):
    s = scores.detach().cpu().numpy()
    n = int(s.shape[0])
    if valid is not None:
        mask = valid.detach().cpu().numpy().astype(bool)
        key = np.where(mask, s, np.float32(np.inf))
        order = np.lexsort((np.arange(n), key))[:k]
        return [int(v) for v in order if bool(mask[v])]
    order = np.lexsort((np.arange(n), s))[:k]
    return [int(v) for v in order]


def topk_select(entropy, normal, k, anchor):
    if anchor == "H":
        return [int(v) for v in torch.topk(entropy, k, largest=False).indices.detach().cpu().tolist()]
    return [int(v) for v in torch.topk(-normal, k, largest=False).indices.detach().cpu().tolist()]


def close(name, a, b, tol=TOL):
    a_t = torch.as_tensor(a)
    b_t = torch.as_tensor(b)
    if not torch.allclose(a_t, b_t, atol=tol, rtol=tol):
        raise AssertionError("%s mismatch: shapes=%r,%r maxabs=%r" % (
            name, tuple(a_t.shape), tuple(b_t.shape),
            float((a_t - b_t).abs().max().item())))


def json_stats(bank):
    s = bank.stats()
    text = json.dumps(s, allow_nan=False, sort_keys=True)
    assert isinstance(text, str) and len(text) > 0
    return s


def test_ts5_default_prefill_write_duplicates_and_grad():
    torch.manual_seed(11)
    model = ToyModel()
    n = 37
    x, y_full = make_data(n, seed=3)
    bank = Bank(x, model, {})
    assert bank.cfg == DEFAULT_CFG
    assert not model.training
    assert all(not p.requires_grad for p in model.parameters())
    bank.fill(y_full)

    rec = y_full.clone()
    ent, normal = fill_scores(model, y_full)
    k = max(1, n // 10)
    assert k == 3

    # First batch with duplicate starts: only the last duplicate may be stored.
    idx = torch.tensor([3, 7, 3, 12, 7, 20, 1], dtype=torch.long, device=DEVICE)
    _, y_batch = make_data(7, seed=101)
    y_batch, z, logits = forward(model, y_batch)
    ent_b, normal_b = author_scores(logits)
    apply_write(rec, ent, normal, idx, y_batch, ent_b, normal_b)
    sel = stable_select(ent, k)
    anchor_raw = anchor_feat(model, rec, sel)
    orig_raw = orig_feat(model, x, idx)
    expected = ref_ardm(z, anchor_raw, orig_raw, ent_b, 0.1, False, False)
    got = bank.step(idx, y_batch, z, logits)
    assert got.ndim == 0 and torch.isfinite(got)
    close("ts5 first batch", got.detach(), expected.detach())
    st = json_stats(bank)
    assert st["last_anchor_starts"] == sel
    assert st["anchor_slots_total"] == k
    assert st["unique_anchor_count"] == len(set(sel))
    assert st["unfilled_slots"] == 0
    assert st["anchor_coverage"] == len(set(sel)) / n
    # Duplicate last wins for windows and entropies.
    last = {}
    for i, s in enumerate(idx.detach().cpu().tolist()):
        last[s] = i
    for s, i in last.items():
        close("dup window %d" % s, bank._rec[s], y_batch[i].detach())
        close("dup entropy %d" % s, bank._entropy[s], ent_b[i].detach())

    # Second batch: prefill/write state is updated and full-pool selection runs.
    idx2 = torch.tensor([0, 0, 36, 15, 3], dtype=torch.long, device=DEVICE)
    _, y2 = make_data(5, seed=202)
    y2, z2, logits2 = forward(model, y2)
    ent2, normal2 = author_scores(logits2)
    apply_write(rec, ent, normal, idx2, y2, ent2, normal2)
    sel2 = stable_select(ent, k)
    expected2 = ref_ardm(z2, anchor_feat(model, rec, sel2), orig_feat(model, x, idx2),
                         ent2, 0.1, False, False)
    got2 = bank.step(idx2, y2, z2, logits2)
    close("ts5 second batch", got2.detach(), expected2.detach())
    st2 = json_stats(bank)
    assert st2["steps"] == 2 and st2["anchor_steps"] == 2
    assert st2["last_anchor_starts"] == sel2
    union = sorted(set(sel) | set(sel2))
    assert st2["anchor_starts"] == union
    assert st2["unique_anchor_count"] == len(union)
    assert st2["anchor_slots_total"] == 2 * k

    # Gradients flow through z to y, while the frozen model gets no grads.
    bank_g = Bank(x, model, {})
    bank_g.fill(y_full)
    y_g, z_g, logits_g = forward(model, y_batch, requires_grad=True)
    loss_g = bank_g.step(idx, y_g, z_g, logits_g)
    assert loss_g.requires_grad
    loss_g.backward()
    assert y_g.grad is not None and torch.isfinite(y_g.grad).all()
    assert float(y_g.grad.abs().sum().item()) > 0.0
    for p in model.parameters():
        assert p.grad is None
    # Gradient agrees with a direct reference at the same state.
    bank_r = Bank(x, model, {})
    bank_r.fill(y_full)
    y_r, z_r, logits_r = forward(model, y_batch, requires_grad=True)
    ent_r, _ = author_scores(logits_r)
    ref_loss = ref_ardm(z_r, anchor_raw, orig_raw, ent_r, 0.1, False, False)
    ref_loss.backward()
    close("ts5 grad", y_g.grad, y_r.grad, tol=1e-5)


def test_official_empty_read_positive_weighted_basis():
    torch.manual_seed(12)
    model = ToyModel()
    n = 40
    x, _ = make_data(n, seed=5)
    cfg = dict(init="empty", order="read", valid_only=False, anchor="H",
               fraction=0.1, basis="batch", positive=True, weighted=True, temp=0.1)
    bank = Bank(x, model, cfg)
    st0 = json_stats(bank)
    assert st0["filled_slots"] == 0 and st0["unfilled_slots"] == n
    assert torch.equal(bank._rec, torch.zeros_like(bank._rec))
    assert torch.equal(bank._entropy, torch.ones_like(bank._entropy))

    rec = torch.zeros_like(x)
    ent = torch.ones(n, dtype=torch.float32, device=DEVICE)
    normal = torch.zeros(n, dtype=torch.float32, device=DEVICE)
    k = 2  # int(20 * 0.1)
    idx = torch.arange(20, dtype=torch.long, device=DEVICE)
    _, y = make_data(20, seed=301)
    y, z, logits = forward(model, y)
    ent_b, normal_b = author_scores(logits)
    sel = topk_select(ent, normal, k, "H")
    expected = ref_ardm(z, anchor_feat(model, rec, sel), orig_feat(model, x, idx),
                        ent_b, 0.1, True, True)
    got = bank.step(idx, y, z, logits)
    assert got is not None
    close("official first batch", got.detach(), expected.detach())
    apply_write(rec, ent, normal, idx, y, ent_b, normal_b)
    st1 = json_stats(bank)
    assert st1["last_anchor_starts"] == sel
    assert st1["last_anchor_filled"] == [False] * k
    assert st1["unfilled_slots"] == 20
    assert st1["unique_anchor_count"] == k

    # Second batch reads the bank BEFORE writing this batch.
    idx2 = torch.arange(20, 40, dtype=torch.long, device=DEVICE)
    _, y2 = make_data(20, seed=302)
    y2, z2, logits2 = forward(model, y2)
    ent2, normal2 = author_scores(logits2)
    sel2 = topk_select(ent, normal, k, "H")
    expected2 = ref_ardm(z2, anchor_feat(model, rec, sel2), orig_feat(model, x, idx2),
                         ent2, 0.1, True, True)
    got2 = bank.step(idx2, y2, z2, logits2)
    close("official second batch", got2.detach(), expected2.detach())
    apply_write(rec, ent, normal, idx2, y2, ent2, normal2)
    st2 = json_stats(bank)
    assert st2["last_anchor_starts"] == sel2
    assert st2["unfilled_slots"] == 0
    union = sorted(set(sel) | set(sel2))
    assert st2["anchor_starts"] == union
    assert st2["unique_anchor_count"] == len(union)
    assert st2["anchor_slots_total"] == 2 * k

    # Official weighted gradient is through z, not through the detached entropy.
    bank_g = Bank(x, model, cfg)
    bank_g.step(idx, y, z, logits)
    y_g = y2.detach().clone().requires_grad_(True)
    z_g = model.encode(y_g)
    logits_g = model.classifier(z_g)
    loss_g = bank_g.step(idx2, y_g, z_g, logits_g)
    loss_g.backward()
    assert y_g.grad is not None and torch.isfinite(y_g.grad).all()
    assert float(y_g.grad.abs().sum().item()) > 0.0
    # Reference graph at the same pre-step state (empty first step skipped via order read).
    # Reference pre-step state after the first batch was written.
    rec1 = torch.zeros_like(x)
    ent1 = torch.ones(n, dtype=torch.float32, device=DEVICE)
    normal1 = torch.zeros(n, dtype=torch.float32, device=DEVICE)
    apply_write(rec1, ent1, normal1, idx, y, ent_b, normal_b)
    y_r = y2.detach().clone().requires_grad_(True)
    z_r = model.encode(y_r)
    logits_r = model.classifier(z_r)
    ent_r, _ = author_scores(logits_r)
    sel_r = topk_select(ent, normal, k, "H")
    ref_loss = ref_ardm(z_r, anchor_feat(model, rec1, sel_r), orig_feat(model, x, idx2),
                        ent_r, 0.1, True, True)
    ref_loss.backward()
    close("official grad", y_g.grad, y_r.grad, tol=1e-5)


def test_empty_valid_slots_skip_and_order():
    torch.manual_seed(13)
    model = ToyModel()
    n = 20
    x, _ = make_data(n, seed=7)
    _, y_full = make_data(n, seed=8)
    base = dict(init="empty", valid_only=True, anchor="H", fraction=0.3, basis="pool",
                positive=False, weighted=False, temp=0.1)

    # read + empty + zero valid: skip ARDM, still write batch afterward.
    cfg_read = dict(base, order="read")
    bank = Bank(x, model, cfg_read)
    idx1 = torch.tensor([2, 5, 7], dtype=torch.long, device=DEVICE)
    _, y1 = make_data(3, seed=401)
    y1, z1, l1 = forward(model, y1)
    assert bank.step(idx1, y1, z1, l1) is None
    st = json_stats(bank)
    assert st["skipped_steps"] == 1 and st["anchor_steps"] == 0
    assert st["steps"] == 1 and st["write_steps"] == 1
    assert st["filled_slots"] == 3 and st["unfilled_slots"] == 17
    assert st["last_anchor_starts"] == [] and st["last_anchor_count"] == 0
    assert torch.isfinite(z1).all()

    # Second step: k=6 requested but only 3 valid slots exist -> use all 3.
    rec = torch.zeros_like(x)
    ent = torch.ones(n, dtype=torch.float32, device=DEVICE)
    normal = torch.zeros(n, dtype=torch.float32, device=DEVICE)
    ent1, normal1 = author_scores(l1)
    apply_write(rec, ent, normal, idx1, y1, ent1, normal1)
    idx2 = torch.tensor([1, 9, 18, 4], dtype=torch.long, device=DEVICE)
    _, y2 = make_data(4, seed=402)
    y2, z2, l2 = forward(model, y2)
    # Build validity mask from the written batch.
    valid = torch.zeros(n, dtype=torch.bool, device=DEVICE)
    valid[idx1] = True
    sel2 = stable_select(ent, 6, valid=valid)
    expected2 = ref_ardm(z2, anchor_feat(model, rec, sel2), orig_feat(model, x, idx2),
                         author_scores(l2)[0], 0.1, False, False)
    got2 = bank.step(idx2, y2, z2, l2)
    assert got2 is not None
    close("empty valid insufficient", got2.detach(), expected2.detach())
    st2 = json_stats(bank)
    assert st2["last_anchor_k"] == 6
    assert st2["last_anchor_count"] == 3
    assert st2["last_anchor_starts"] == sel2
    assert st2["anchor_slots_total"] == 3

    # write + empty: the write makes valid slots available before selection,
    # so the very first read-after-write batch does not skip and uses all 3.
    bank_w = Bank(x, model, dict(base, order="write"))
    got_w = bank_w.step(idx1, y1, z1, l1)
    assert got_w is not None
    stw = json_stats(bank_w)
    assert stw["skipped_steps"] == 0 and stw["last_anchor_count"] == 3
    assert bank_w.step(idx2, y2, z2, l2) is not None

    # valid_only=False with an empty bank does NOT skip; unfilled zeros are
    # selected exactly like official, even on the first read.
    cfg_nv = dict(base, order="read", valid_only=False)
    bank_nv = Bank(x, model, cfg_nv)
    rec0 = torch.zeros_like(x)
    ent0 = torch.ones(n, dtype=torch.float32, device=DEVICE)
    normal0 = torch.zeros(n, dtype=torch.float32, device=DEVICE)
    sel_nv = topk_select(ent0, normal0, 6, "H")
    expected_nv = ref_ardm(z1, anchor_feat(model, rec0, sel_nv), orig_feat(model, x, idx1),
                           author_scores(l1)[0], 0.1, False, False)
    got_nv = bank_nv.step(idx1, y1, z1, l1)
    assert got_nv is not None
    close("empty valid_only false", got_nv.detach(), expected_nv.detach())
    st_nv = json_stats(bank_nv)
    assert st_nv["last_anchor_starts"] == sel_nv
    assert st_nv["last_anchor_filled"] == [False] * 6

    # Prefill vs empty valid_only, and read/write order on a changing batch.
    bank_pref = Bank(x, model, {"init": "prefill", "order": "read", "fraction": 0.1,
                               "basis": "pool"})
    bank_pref.fill(y_full)
    ent_pref, normal_pref = fill_scores(model, y_full)
    sel_pref = stable_select(ent_pref, max(1, n // 10))
    _, yb = make_data(4, seed=403)
    yb, zb, lb = forward(model, yb)
    expected_pref = ref_ardm(zb, anchor_feat(model, y_full, sel_pref),
                             orig_feat(model, x, idx2), author_scores(lb)[0], 0.1,
                             False, False)
    got_pref = bank_pref.step(idx2, yb, zb, lb)
    close("prefill read", got_pref.detach(), expected_pref.detach())
    assert json_stats(bank_pref)["last_anchor_starts"] == sel_pref
    assert json_stats(bank_pref)["unfilled_slots"] == 0

    # Read/write difference with prefilled state: choose a batch overwriting
    # one selected anchor so the two orders see different libraries.
    sel_to_overwrite = int(sel_pref[0])
    idx_rw = torch.tensor([sel_to_overwrite, 11], dtype=torch.long, device=DEVICE)
    _, y_rw = make_data(2, seed=404)
    y_rw, z_rw, l_rw = forward(model, y_rw)
    ent_rw, normal_rw = author_scores(l_rw)
    rec_read = y_full.clone()
    ent_read, normal_read = fill_scores(model, y_full)
    sel_read = stable_select(ent_read, max(1, n // 10))
    exp_read = ref_ardm(z_rw, anchor_feat(model, rec_read, sel_read),
                        orig_feat(model, x, idx_rw), ent_rw, 0.1, False, False)
    bank_read = Bank(x, model, {"init": "prefill", "order": "read", "fraction": 0.1,
                                "basis": "pool"})
    bank_read.fill(y_full)
    got_read = bank_read.step(idx_rw, y_rw, z_rw, l_rw)
    close("order read prefilled", got_read.detach(), exp_read.detach())
    rec_write = y_full.clone()
    ent_write, normal_write = fill_scores(model, y_full)
    apply_write(rec_write, ent_write, normal_write, idx_rw, y_rw, ent_rw, normal_rw)
    sel_write = stable_select(ent_write, max(1, n // 10))
    exp_write = ref_ardm(z_rw, anchor_feat(model, rec_write, sel_write),
                         orig_feat(model, x, idx_rw), ent_rw, 0.1, False, False)
    bank_write = Bank(x, model, {"init": "prefill", "order": "write", "fraction": 0.1,
                                 "basis": "pool"})
    bank_write.fill(y_full)
    got_write = bank_write.step(idx_rw, y_rw, z_rw, l_rw)
    close("order write prefilled", got_write.detach(), exp_write.detach())
    assert not torch.allclose(got_read.detach(), got_write.detach(), atol=1e-7, rtol=0)


def test_anchor_h_n_basis_full_pool_and_ties():
    torch.manual_seed(14)
    model = ToyModel()
    n = 60
    x, y_full = make_data(n, seed=9)
    ent_true, pn_true = fill_scores(model, y_full)
    h_sel = stable_select(ent_true, 6)
    n_sel = [int(v) for v in np.lexsort((np.arange(n), -pn_true.detach().cpu().numpy()))[:6]]
    assert h_sel != n_sel, "synthetic data should separate low-H from high-pN anchors"

    idx = torch.tensor([2, 9, 17, 25, 33, 41, 49, 55], dtype=torch.long, device=DEVICE)
    _, yb = make_data(len(idx), seed=501)
    yb, z, logits = forward(model, yb)
    ent_b, pn_b = author_scores(logits)
    for anchor, manual in (("H", h_sel), ("N", n_sel)):
        cfg = dict(init="prefill", order="read", valid_only=True, anchor=anchor,
                   fraction=0.1, basis="pool", positive=False, weighted=False, temp=0.1)
        bank = Bank(x, model, cfg)
        bank.fill(y_full)
        exp = ref_ardm(z, anchor_feat(model, y_full, manual), orig_feat(model, x, idx),
                       ent_b, 0.1, False, False)
        got = bank.step(idx, yb, z, logits)
        close("anchor %s" % anchor, got.detach(), exp.detach())
        st = json_stats(bank)
        assert st["last_anchor_starts"] == manual
        assert st["last_anchor_count"] == 6
        assert any(s not in idx.detach().cpu().tolist() for s in manual)

    # basis=pool uses N; basis=batch uses current B.
    for basis, expect_k in (("pool", 18), ("batch", max(1, int(len(idx) * 0.3)))):
        cfg = dict(init="prefill", order="read", valid_only=True, anchor="H",
                   fraction=0.3, basis=basis)
        bank = Bank(x, model, cfg)
        bank.fill(y_full)
        sel = stable_select(ent_true, expect_k)
        # order=read selects before writing this batch
        exp = ref_ardm(z, anchor_feat(model, y_full, sel), orig_feat(model, x, idx),
                       ent_b, 0.1, False, False)
        got = bank.step(idx, yb, z, logits)
        close("basis %s" % basis, got.detach(), exp.detach())
        st = json_stats(bank)
        assert st["last_anchor_k"] == expect_k
        assert st["last_anchor_count"] == expect_k
        assert st["last_anchor_starts"] == sel

    # Full-pool selection + prefilled tie stability, versus official topk.
    ties = torch.tensor([0.4, 0.2, 0.2, 0.4, 0.1, 0.4, 0.3, 0.3, 0.1, 0.2],
                        dtype=torch.float32, device=DEVICE)
    n10 = ties.numel()
    x10, y10 = make_data(n10, seed=61)
    kties = 3
    bank_t = Bank(x10, model, {"init": "prefill", "order": "read",
                               "valid_only": True, "fraction": 0.3, "basis": "pool"})
    bank_t.fill(y10)
    with torch.no_grad():
        bank_t._entropy.copy_(ties)
    idx_t = torch.arange(4, dtype=torch.long, device=DEVICE)
    _, yt = make_data(4, seed=602)
    yt, zt, lt = forward(model, yt)
    bank_t.step(idx_t, yt, zt, lt)
    stable_sel = stable_select(ties, kties)
    assert json_stats(bank_t)["last_anchor_starts"] == stable_sel

    bank_top = Bank(x10, model, {"init": "empty", "order": "read",
                                 "valid_only": False, "fraction": 0.3, "basis": "pool"})
    with torch.no_grad():
        bank_top._entropy.copy_(ties)
    bank_top.step(idx_t, yt, zt, lt)
    topk_sel = topk_select(ties, bank_top._normal, kties, "H")
    assert json_stats(bank_top)["last_anchor_starts"] == topk_sel

    # Normal-probability ties are also stable by start outside official topk.
    pn_ties = torch.tensor([0.9, 0.8, 0.8, 0.9, 0.7, 0.8, 0.85, 0.85, 0.7, 0.8],
                           dtype=torch.float32, device=DEVICE)
    bank_n = Bank(x10, model, {"init": "prefill", "order": "read",
                               "valid_only": True, "anchor": "N",
                               "fraction": 0.3, "basis": "pool"})
    bank_n.fill(y10)
    with torch.no_grad():
        bank_n._normal.copy_(pn_ties)
    bank_n.step(idx_t, yt, zt, lt)
    exp_n_tie = [int(v) for v in np.lexsort((np.arange(n10), -pn_ties.detach().cpu().numpy()))[:kties]]
    assert json_stats(bank_n)["last_anchor_starts"] == exp_n_tie


def test_positive_weighted_temp_coeff_and_inbatch_negatives():
    torch.manual_seed(15)
    model = ToyModel()
    n = 30
    x, y_full = make_data(n, seed=11)
    ent_fill, pn_fill = fill_scores(model, y_full)
    idx = torch.tensor([1, 6, 12, 19, 27], dtype=torch.long, device=DEVICE)
    _, yb = make_data(len(idx), seed=701)
    yb, z, logits = forward(model, yb)
    ent_b, pn_b = author_scores(logits)
    sel = stable_select(ent_fill, max(1, n // 10))
    anchor_raw = anchor_feat(model, y_full, sel)
    orig_raw = orig_feat(model, x, idx)

    # positive in denominator vs TS5 positive excluded
    base = dict(init="prefill", order="read", valid_only=True, anchor="H",
                fraction=0.1, basis="pool", weighted=False, temp=0.1)
    exp_false = ref_ardm(z, anchor_raw, orig_raw, ent_b, 0.1, False, False)
    exp_true = ref_ardm(z, anchor_raw, orig_raw, ent_b, 0.1, True, False)
    bank_f = Bank(x, model, dict(base, positive=False))
    bank_f.fill(y_full)
    got_f = bank_f.step(idx, yb, z, logits)
    bank_t = Bank(x, model, dict(base, positive=True))
    bank_t.fill(y_full)
    got_t = bank_t.step(idx, yb, z, logits)
    close("positive false", got_f.detach(), exp_false.detach())
    close("positive true", got_t.detach(), exp_true.detach())
    assert not torch.allclose(got_f.detach(), got_t.detach(), atol=1e-7, rtol=0)
    assert float((got_t - got_f).detach().item()) > 0.0

    # entropy weighting (official style detached weights)
    exp_w = ref_ardm(z, anchor_raw, orig_raw, ent_b, 0.1, True, True)
    bank_w = Bank(x, model, dict(base, positive=True, weighted=True))
    bank_w.fill(y_full)
    got_w = bank_w.step(idx, yb, z, logits)
    close("weighted true", got_w.detach(), exp_w.detach())
    assert not torch.allclose(got_w.detach(), got_t.detach(), atol=1e-7, rtol=0)
    # weighted gradient with detached entropy
    bank_wg = Bank(x, model, dict(base, positive=True, weighted=True))
    bank_wg.fill(y_full)
    y_g = yb.detach().clone().requires_grad_(True)
    z_g = model.encode(y_g)
    l_g = model.classifier(z_g)
    loss_wg = bank_wg.step(idx, y_g, z_g, l_g)
    loss_wg.backward()
    y_r = yb.detach().clone().requires_grad_(True)
    z_r = model.encode(y_r)
    l_r = model.classifier(z_r)
    ent_r, _ = author_scores(l_r)
    ref_w = ref_ardm(z_r, anchor_raw, orig_raw, ent_r, 0.1, True, True)
    ref_w.backward()
    close("weighted grad", y_g.grad, y_r.grad, tol=1e-5)

    # temperature
    for temp in (0.05, 0.2):
        exp_t = ref_ardm(z, anchor_raw, orig_raw, ent_b, temp, False, False)
        bank_temp = Bank(x, model, dict(base, temp=temp))
        bank_temp.fill(y_full)
        got_temp = bank_temp.step(idx, yb, z, logits)
        close("temp %s" % temp, got_temp.detach(), exp_t.detach())
    bank_a = Bank(x, model, dict(base, temp=0.05)); bank_a.fill(y_full)
    bank_b = Bank(x, model, dict(base, temp=0.2)); bank_b.fill(y_full)
    la = bank_a.step(idx, yb, z, logits)
    lb = bank_b.step(idx, yb, z, logits)
    assert not torch.allclose(la.detach(), lb.detach(), atol=1e-7, rtol=0)

    # coefficient schedule: raw bank loss multiplied outside; epoch 1 coefficient 0.
    max_min_wt, num_epochs = 3.64, 4
    for epoch in (1, 2, 3, 4):
        coeff = max_min_wt * ((epoch - 1) / num_epochs)
        bk = Bank(x, model, base)
        bk.fill(y_full)
        raw = bk.step(idx, yb, z, logits)
        close("schedule coeff %d" % epoch, coeff * raw.detach(), coeff * exp_false.detach())
    bk0 = Bank(x, model, base)
    bk0.fill(y_full)
    y_s = yb.detach().clone().requires_grad_(True)
    z_s = model.encode(y_s)
    l_s = model.classifier(z_s)
    raw_g = bk0.step(idx, y_s, z_s, l_s)
    scheduled = (max_min_wt * ((1 - 1) / num_epochs)) * raw_g
    scheduled.backward()
    assert y_s.grad is not None and torch.equal(y_s.grad, torch.zeros_like(y_s.grad))
    bk1 = Bank(x, model, base)
    bk1.fill(y_full)
    y_s2 = yb.detach().clone().requires_grad_(True)
    z_s2 = model.encode(y_s2)
    l_s2 = model.classifier(z_s2)
    raw_g2 = bk1.step(idx, y_s2, z_s2, l_s2)
    coeff = max_min_wt * ((3 - 1) / num_epochs)
    (coeff * raw_g2).backward()
    y_r2 = yb.detach().clone().requires_grad_(True)
    z_r2 = model.encode(y_r2)
    l_r2 = model.classifier(z_r2)
    ref_g = ref_ardm(z_r2, anchor_raw, orig_raw, author_scores(l_r2)[0], 0.1, False, False)
    (coeff * ref_g).backward()
    close("schedule grad", y_s2.grad, y_r2.grad, tol=1e-5)

    # In-batch negatives: changing another row changes the loss even though the
    # anchor is fixed; this cannot be explained by own-original-only negatives.
    _, y_other = make_data(len(idx), seed=702)
    y_other, z_other, l_other = forward(model, y_other)
    # Keep row 0 and anchor identical; vary the remaining rows.
    y_mix = yb.clone()
    y_mix[1:] = y_other[1:]
    with torch.no_grad():
        z_mix = model.encode(y_mix)
        l_mix = model.classifier(z_mix)
    ent_mix, _ = author_scores(l_mix)
    exp_mix = ref_ardm(z_mix, anchor_raw, orig_raw, ent_mix, 0.1, False, False)
    bank_mix = Bank(x, model, base)
    bank_mix.fill(y_full)
    got_mix = bank_mix.step(idx, y_mix, z_mix, l_mix)
    close("inbatch mix", got_mix.detach(), exp_mix.detach())
    assert not torch.allclose(got_mix.detach(), exp_false.detach(), atol=1e-7, rtol=0)
    # Formula that omits off-diagonal recovered negatives must differ.
    z_n = F.normalize(z.float(), p=2, dim=1)
    a_n = F.normalize(anchor_raw.detach().float(), p=2, dim=1)
    o_n = F.normalize(orig_raw.detach().float(), p=2, dim=1)
    pos = (z_n @ a_n.t()).squeeze(1) / 0.1
    neg_own = (z_n * o_n).sum(dim=1) / 0.1
    no_recovered_neg = (torch.logsumexp(neg_own.unsqueeze(1), dim=1) - pos).mean()
    assert not torch.allclose(no_recovered_neg.detach(), exp_false.detach(), atol=1e-7, rtol=0)


def main():
    tests = [
        test_ts5_default_prefill_write_duplicates_and_grad,
        test_official_empty_read_positive_weighted_basis,
        test_empty_valid_slots_skip_and_order,
        test_anchor_h_n_basis_full_pool_and_ties,
        test_positive_weighted_temp_coeff_and_inbatch_negatives,
    ]
    print("device:", DEVICE)
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("ALL PASS", len(tests))


if __name__ == "__main__":
    main()

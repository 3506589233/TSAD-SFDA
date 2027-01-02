"""Online recovery-window bank for ARDM ablations.

Default configuration is TS5 A0: prefill the library with full-pool recovered
windows, write each batch before reading anchors, select lowest-entropy
anchors over the full pool with ties broken by original start, and use the
TS5 ARDM (anchor not in the denominator, no entropy weighting).

Interface:
    bank = Bank(x, model, cfg=None)
    bank.fill(y)                         # only init='prefill'
    loss = bank.step(idx, y, z, logits)  # ARDM scalar, or None if skipped
    bank.stats()                         # pure JSON-serialisable dict

x       : GPU/CPU float tensor [N, 100, 38], all original pool windows
model   : frozen S1 exposing model.encode([B,100,38]) and model.classifier
y       : recovered full windows [N,100,38] for fill, [B,100,38] for step
idx     : long tensor [B] of pool starts (indices into x)
z       : model.encode(y), [B, D]; its graph is kept for the loss
logits  : model.classifier(z), [B, C]

cfg keys (defaults are TS5 A0):
    init='prefill'|'empty'   prefill requires fill(y); empty starts as the
                             official zero-sample / one-entropy full bank
    order='write'|'read'     write-before-read (TS5) or read-before-write
                             (official)
    valid_only=True          select anchors only from filled slots; if fewer
                             valid slots than the target k, use all valid
                             slots; with zero valid slots skip ARDM. With
                             valid_only=False an empty bank selects unfilled
                             zero windows/entropy ones exactly like official
    anchor='H'|'N'           lowest prediction entropy or highest normal-
                             class probability (class 0)
    fraction=0.1             anchor target count = max(1, int(size*frac))
    basis='pool'|'batch'     size is N (pool) or B (current batch)
    positive=False           True puts the anchor-positive in the softmax
                             denominator (official); False uses the TS5
                             logsumexp(negatives) - positive
    weighted=False           True multiplies per-sample loss by detached
                             author entropy H of the current batch
    temp=0.1                 similarity temperature

Tie policy: official strict alignment is init='empty', valid_only=False and
uses torch.topk on the full N-slot entropy bank. Every other selection uses
a stable GPU argsort over slot order (slots are original starts 0..N-1),
matching TS5/TS6 lexsort((start, score)).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


DEFAULT_CFG = {
    "init": "prefill",
    "order": "write",
    "valid_only": True,
    "anchor": "H",
    "fraction": 0.1,
    "basis": "pool",
    "positive": False,
    "weighted": False,
    "temp": 0.1,
}

_CHOICES = {
    "init": ("prefill", "empty"),
    "order": ("write", "read"),
    "anchor": ("H", "N"),
    "basis": ("pool", "batch"),
}
_BOOL_KEYS = ("valid_only", "positive", "weighted")
_KNOWN_KEYS = set(DEFAULT_CFG)


def _normalize_cfg(cfg):
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise TypeError("cfg must be a dict")
    unknown = set(cfg) - _KNOWN_KEYS
    if unknown:
        raise ValueError("unknown cfg keys: " + repr(sorted(unknown)))
    out = dict(DEFAULT_CFG)
    out.update(cfg)
    for key, choices in _CHOICES.items():
        if out[key] not in choices:
            raise ValueError("%s must be one of %r" % (key, choices))
    for key in _BOOL_KEYS:
        value = out[key]
        if not isinstance(value, (bool, int)) or isinstance(value, float):
            raise TypeError("%s must be bool" % key)
        out[key] = bool(value)
    out["fraction"] = float(out["fraction"])
    out["temp"] = float(out["temp"])
    if not (out["fraction"] > 0.0 and out["fraction"] <= 1.0):
        raise ValueError("fraction must be in (0, 1]")
    if not (out["temp"] > 0.0):
        raise ValueError("temp must be positive")
    return out


def _author_entropy(logits):
    """Author entropy: -sum p*log(p+1e-5), p=softmax(logits)."""
    p = torch.softmax(logits.detach().float(), dim=-1)
    ent = -(p * torch.log(p + 1e-5)).sum(dim=-1)
    return ent.detach(), p[:, 0].detach()


class Bank:
    def __init__(self, x, model, cfg=None):
        if not torch.is_tensor(x) or x.ndim != 3 or int(x.shape[1]) != 100 or int(x.shape[2]) < 1:
            raise ValueError("x must be [N,100,C]")
        if not x.is_floating_point():
            raise TypeError("x must be a floating tensor")
        if x.shape[0] <= 0:
            raise ValueError("x must contain at least one window")
        self.cfg = _normalize_cfg(cfg)
        self.x = x.detach()
        self.model = model
        model_device = None
        if hasattr(model, "parameters"):
            for _p in model.parameters():
                model_device = _p.device
                break
        self.device = model_device if model_device is not None else x.device
        self.dtype = x.dtype
        self.channels = int(x.shape[2])
        self.N = int(x.shape[0])
        self.fraction = self.cfg["fraction"]
        self.init = self.cfg["init"]
        self.order = self.cfg["order"]
        self.valid_only = self.cfg["valid_only"]
        self.anchor_mode = self.cfg["anchor"]
        self.basis = self.cfg["basis"]
        self.positive = self.cfg["positive"]
        self.weighted = self.cfg["weighted"]
        self.temp = self.cfg["temp"]
        self.model.eval()
        if hasattr(self.model, "parameters"):
            for p in self.model.parameters():
                p.requires_grad_(False)

        # One recovered-window bank, initialised exactly like official when empty.
        self._rec = torch.zeros(x.shape, dtype=x.dtype, device=self.device)
        self._entropy = torch.ones(self.N, dtype=torch.float32, device=self.device)
        self._normal = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        self._valid = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self._anchor_seen = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self._anchor_seen_valid = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self._anchor_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self._prefilled = False
        self._has_valid = False
        self._all_valid = False
        self._steps = 0
        self._write_steps = 0
        self._anchor_steps = 0
        self._skipped_steps = 0
        self._last_sel = torch.empty((0,), dtype=torch.long, device=self.device)
        self._last_used_mask = torch.empty((0,), dtype=torch.bool, device=self.device)
        self._last_anchor_filled = torch.empty((0,), dtype=torch.bool, device=self.device)
        self._last_anchor_entropy = torch.empty((0,), dtype=torch.float32, device=self.device)
        self._last_anchor_normal = torch.empty((0,), dtype=torch.float32, device=self.device)
        self._last_k = 0
        self._last_anchor_step = 0
        self._assert_tensor_devices()
        self._prepare_original_features()
        self._assert_tensor_devices()

    def _assert_tensor_devices(self):
        for _name in ("_rec", "_entropy", "_normal", "_valid", "_anchor_seen", "_anchor_seen_valid",
                      "_anchor_count", "_last_sel", "_last_used_mask", "_last_anchor_filled",
                      "_last_anchor_entropy", "_last_anchor_normal", "_orig_feat"):
            _attr = getattr(self, _name, None)
            if torch.is_tensor(_attr) and _attr.device != self.device:
                raise AssertionError("Bank device audit failed for %s: %s != %s" % (_name, _attr.device, self.device))

    @torch.no_grad()
    def _prepare_original_features(self):
        chunk = 256
        first = min(chunk, self.N)
        x0 = self.x[:first].to(self.device)
        f = self.model.encode(x0)
        if f.ndim != 2 or int(f.shape[0]) != first:
            raise ValueError("model.encode must return [B,D]")
        dim = int(f.shape[1])
        self.feat_dim = dim
        self._orig_feat = torch.empty((self.N, dim), dtype=torch.float32, device=self.device)
        self._orig_feat[:first].copy_(f.detach().float())
        for s in range(first, self.N, chunk):
            e = min(self.N, s + chunk)
            xe = self.x[s:e].to(self.device)
            f = self.model.encode(xe)
            if f.ndim != 2 or int(f.shape[0]) != (e - s) or int(f.shape[1]) != dim:
                raise ValueError("changing model.encode output shape")
            self._orig_feat[s:e].copy_(f.detach().float())

    @torch.no_grad()
    def _scores_windows(self, windows):
        """Entropy and normal-class probability of recovered windows, chunked."""
        n = int(windows.shape[0])
        entropy = torch.empty(n, dtype=torch.float32, device=self.device)
        normal = torch.empty(n, dtype=torch.float32, device=self.device)
        chunk = 256
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            z = self.model.encode(windows[s:e].to(self.device))
            logits = self.model.classifier(z)
            ent, pn = _author_entropy(logits)
            entropy[s:e].copy_(ent)
            normal[s:e].copy_(pn)
        return entropy, normal

    @torch.no_grad()
    def fill(self, y):
        """Prefill the whole pool library with recovered windows y [N,100,38]."""
        if self.init != "prefill":
            raise RuntimeError("fill() is only valid with init='prefill'")
        if self._prefilled or self._steps > 0:
            raise RuntimeError("fill() must be called once before any step()")
        if not torch.is_tensor(y) or y.shape != self.x.shape:
            raise ValueError("fill y must have shape [N,100,C]")
        if y.dtype != self.x.dtype:
            raise ValueError("fill y must match x dtype")
        entropy, normal = self._scores_windows(y)
        self._rec.copy_(y.detach().to(self.device))
        self._entropy.copy_(entropy)
        self._normal.copy_(normal)
        self._valid.fill_(True)
        self._prefilled = True
        self._has_valid = True
        self._all_valid = True
        self._assert_tensor_devices()
        return self

    @torch.no_grad()
    def fill_chunks(self, chunks):
        """Prefill in aligned chunks without materializing full recovered windows."""
        if self.init != "prefill":
            raise RuntimeError("fill_chunks() is only valid with init='prefill'")
        if self._prefilled or self._steps > 0:
            raise RuntimeError("fill_chunks() must be called once before any step()")
        s = 0
        for y in chunks:
            if not torch.is_tensor(y) or y.ndim != 3 or int(y.shape[1]) != 100 or int(y.shape[2]) != self.channels:
                raise ValueError("fill chunk must be [b,100,C]")
            if y.dtype != self.x.dtype:
                raise ValueError("fill chunk dtype mismatch")
            b = int(y.shape[0])
            e = s + b
            if e > self.N:
                raise ValueError("fill chunks exceed N")
            yc = y.to(self.device)
            entropy, normal = self._scores_windows(yc)
            self._rec[s:e].copy_(yc.detach())
            self._entropy[s:e].copy_(entropy)
            self._normal[s:e].copy_(normal)
            s = e
        if s != self.N:
            raise ValueError("fill chunks size mismatch")
        self._valid.fill_(True)
        self._prefilled = True
        self._has_valid = True
        self._all_valid = True
        self._assert_tensor_devices()
        return self

    def _write_batch(self, idx, y, entropy, normal):
        """Write detached batch; duplicates keep the last occurrence."""
        b = int(idx.shape[0])
        pos = torch.arange(b, device=idx.device, dtype=torch.long)
        eq = idx[:, None] == idx[None, :]
        neg = torch.full((b, b), -1, dtype=torch.long, device=idx.device)
        last_pos = torch.where(eq, pos[None, :], neg).max(dim=1).values
        y_last = y.index_select(0, last_pos)
        ent_last = entropy.index_select(0, last_pos)
        normal_last = normal.index_select(0, last_pos)
        with torch.no_grad():
            self._rec.index_copy_(0, idx, y_last.detach())
            self._entropy.index_copy_(0, idx, ent_last.detach())
            self._normal.index_copy_(0, idx, normal_last.detach())
            self._valid.index_fill_(0, idx, True)
        self._has_valid = True
        self._write_steps += 1

    def _clear_last_anchor(self, step):
        empty_long = torch.empty((0,), dtype=torch.long, device=self.device)
        empty_bool = torch.empty((0,), dtype=torch.bool, device=self.device)
        empty_float = torch.empty((0,), dtype=torch.float32, device=self.device)
        self._last_sel = empty_long
        self._last_used_mask = empty_bool
        self._last_anchor_filled = empty_bool
        self._last_anchor_entropy = empty_float
        self._last_anchor_normal = empty_float
        self._last_k = 0
        self._last_anchor_step = int(step)

    @torch.no_grad()
    def _select_anchor(self, batch_size, step):
        size = self.N if self.basis == "pool" else int(batch_size)
        k = max(1, int(size * self.fraction))
        if k > self.N:
            k = self.N
        official_topk = (self.init == "empty" and not self.valid_only)
        if official_topk:
            if self.anchor_mode == "H":
                sel = torch.topk(self._entropy, k, largest=False).indices
            else:
                sel = torch.topk(-self._normal, k, largest=False).indices
        elif self.valid_only:
            if self.anchor_mode == "H":
                score = self._entropy
            else:
                score = -self._normal
            masked = torch.where(self._valid, score, torch.full_like(score, torch.inf))
            order = torch.argsort(masked, stable=True)
            sel = order[:k]
        else:
            # Prefilled full bank: TS5 history selection, stable by start.
            if self.anchor_mode == "H":
                score = self._entropy
            else:
                score = -self._normal
            order = torch.argsort(score, stable=True)
            sel = order[:k]

        valid_sel = self._valid.index_select(0, sel)
        anchors = self._rec.index_select(0, sel)
        if self.valid_only:
            if self._all_valid:
                mean = anchors.mean(dim=0, keepdim=True)
                self._anchor_seen.index_fill_(0, sel, True)
                self._anchor_seen_valid.index_fill_(0, sel, True)
                self._anchor_count.add_(k)
            else:
                weights = valid_sel.to(anchors.dtype)
                mean = (anchors * weights[:, None, None]).sum(dim=0, keepdim=True)
                mean = mean / weights.sum().clamp_min(1.0)
                cur = self._anchor_seen.index_select(0, sel)
                self._anchor_seen.index_copy_(0, sel, cur | valid_sel)
                cur_v = self._anchor_seen_valid.index_select(0, sel)
                self._anchor_seen_valid.index_copy_(0, sel, cur_v | valid_sel)
                self._anchor_count.add_(valid_sel.to(torch.int64).sum())
            used_mask = valid_sel
        else:
            mean = anchors.mean(dim=0, keepdim=True)
            self._anchor_seen.index_fill_(0, sel, True)
            cur_v = self._anchor_seen_valid.index_select(0, sel)
            self._anchor_seen_valid.index_copy_(0, sel, cur_v | valid_sel)
            self._anchor_count.add_(k)
            used_mask = torch.ones_like(valid_sel)

        self._last_sel = sel.detach()
        self._last_used_mask = used_mask.detach()
        self._last_anchor_filled = valid_sel.detach()
        self._last_anchor_entropy = self._entropy.index_select(0, sel).detach()
        self._last_anchor_normal = self._normal.index_select(0, sel).detach()
        self._last_k = int(k)
        self._last_anchor_step = int(step)
        feat = self.model.encode(mean)
        if feat.ndim != 2 or int(feat.shape[0]) != 1:
            raise ValueError("model.encode(anchor_mean) must return [1,D]")
        return feat.detach().float()

    def _ardm(self, idx, z, anchor_feat, entropy_batch):
        z_n = F.normalize(z.float(), p=2, dim=1)
        a_n = F.normalize(anchor_feat.detach().float(), p=2, dim=1)
        o = self._orig_feat.index_select(0, idx)
        o_n = F.normalize(o.detach().float(), p=2, dim=1)
        b = int(z_n.shape[0])
        positive = (z_n @ a_n.t()).squeeze(1) / self.temp
        neg_orig = (z_n * o_n).sum(dim=1, keepdim=True) / self.temp
        sim = (z_n @ z_n.t()) / self.temp
        eye = torch.eye(b, dtype=torch.bool, device=z.device)
        neg_rec = sim.masked_fill(eye, float("-inf"))
        negative = torch.cat([neg_orig, neg_rec], dim=1)
        if self.positive:
            all_logits = torch.cat([positive.unsqueeze(1), negative], dim=1)
            per_sample = -F.log_softmax(all_logits, dim=1)[:, 0]
        else:
            per_sample = torch.logsumexp(negative, dim=1) - positive
        if self.weighted:
            return (entropy_batch.detach().float() * per_sample).mean()
        return per_sample.mean()

    def step(self, idx, y, z, logits):
        self._assert_tensor_devices()
        if not torch.is_tensor(idx) or idx.ndim != 1 or idx.dtype != torch.long:
            raise TypeError("idx must be a 1-D torch.long tensor")
        if idx.device != self.device:
            raise ValueError("idx device mismatch")
        b = int(idx.shape[0])
        if b <= 0:
            raise ValueError("empty batch")
        if self.init == "prefill" and not self._prefilled:
            raise RuntimeError("prefill bank requires fill(y) before step()")
        if not torch.is_tensor(y) or tuple(y.shape) != (b, 100, self.channels):
            raise ValueError("y must be [B,100,C]")
        if y.device != self.device or y.dtype != self.x.dtype:
            raise ValueError("y must match device and dtype")
        if not torch.is_tensor(z) or z.ndim != 2 or int(z.shape[0]) != b or int(z.shape[1]) != self.feat_dim:
            raise ValueError("z must be [B,D]")
        if z.device != self.device or not z.is_floating_point():
            raise ValueError("z device/dtype mismatch")
        if not torch.is_tensor(logits) or logits.ndim != 2 or int(logits.shape[0]) != b:
            raise ValueError("logits must be [B,C]")
        if logits.device != self.device:
            raise ValueError("logits device mismatch")

        entropy_batch, normal_batch = _author_entropy(logits)
        self._steps += 1
        if self.order == "write":
            self._write_batch(idx, y, entropy_batch, normal_batch)

        if self.valid_only and not self._has_valid:
            if self.order == "read":
                self._write_batch(idx, y, entropy_batch, normal_batch)
            self._skipped_steps += 1
            self._clear_last_anchor(self._steps)
            return None

        anchor_feat = self._select_anchor(b, self._steps)
        self._anchor_steps += 1
        loss = self._ardm(idx, z, anchor_feat, entropy_batch)
        if self.order == "read":
            self._write_batch(idx, y, entropy_batch, normal_batch)
        return loss

    @torch.no_grad()
    def stats(self):
        filled = int(self._valid.sum().item())
        seen_t = torch.nonzero(self._anchor_seen, as_tuple=False).flatten()
        seen = int(seen_t.numel())
        seen_valid_t = torch.nonzero(self._anchor_seen_valid, as_tuple=False).flatten()
        seen_valid = int(seen_valid_t.numel())
        anchor_slots = int(self._anchor_count.item())
        sel = self._last_sel
        if int(sel.numel()) == 0:
            used_sel = sel
            ent = torch.empty((0,), dtype=torch.float32, device=self.device)
            pn = torch.empty((0,), dtype=torch.float32, device=self.device)
            filled_flags = torch.empty((0,), dtype=torch.bool, device=self.device)
        else:
            used_pos = torch.nonzero(self._last_used_mask, as_tuple=False).flatten()
            used_sel = sel.index_select(0, used_pos)
            ent = self._last_anchor_entropy.index_select(0, used_pos)
            pn = self._last_anchor_normal.index_select(0, used_pos)
            filled_flags = self._last_anchor_filled.index_select(0, used_pos)
        starts_list = [int(v) for v in used_sel.detach().cpu().tolist()]
        ent_list = [float(v) for v in ent.detach().cpu().tolist()]
        pn_list = [float(v) for v in pn.detach().cpu().tolist()]
        filled_list = [bool(v) for v in filled_flags.detach().cpu().tolist()]
        out = {
            "cfg": dict(self.cfg),
            "slots": int(self.N),
            "filled_slots": filled,
            "unfilled_slots": int(self.N - filled),
            "prefilled": bool(self._prefilled),
            "steps": int(self._steps),
            "write_steps": int(self._write_steps),
            "anchor_steps": int(self._anchor_steps),
            "skipped_steps": int(self._skipped_steps),
            "anchor_slots_total": anchor_slots,
            "unique_anchor_count": seen,
            "anchor_coverage": float(seen) / float(self.N),
            "unique_valid_anchor_count": seen_valid,
            "valid_anchor_coverage": float(seen_valid) / float(self.N),
            "anchor_coverage_of_filled": (float(seen_valid) / float(filled)) if filled else 0.0,
            "anchor_starts": [int(v) for v in seen_t.detach().cpu().tolist()],
            "valid_anchor_starts": [int(v) for v in seen_valid_t.detach().cpu().tolist()],
            "last_step": int(self._steps),
            "last_anchor_step": int(self._last_anchor_step),
            "last_anchor_k": int(self._last_k),
            "last_anchor_count": int(used_sel.numel()),
            "last_anchor_starts": starts_list,
            "last_anchor_entropy": ent_list,
            "last_anchor_normal_prob": pn_list,
            "last_anchor_filled": filled_list,
        }
        return out


__all__ = ["Bank", "DEFAULT_CFG"]

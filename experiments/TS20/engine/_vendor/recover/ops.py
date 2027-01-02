"""TS13 masked-window recovery operators (torch/numpy/stdlib only).

Public API
----------
make(kind) -> nn.Module
    'conv': exact TS5 MaskRecoverer architecture (39->64->64->38, k=5,
            padding=2, ReLU after the first two convolutions), TS5 state_dict
            names (net.0.*, net.2.*, net.4.*) and default torch init.
    'lstm': official TemSR Signal_Recover (38->64->38, batch_first=True),
            official state_dict names (rnn_encoder.*, rnn_decoder.*).
mask(ids, mode)
    ids: torch.long [B,D] (mask shared by the 38 channels) or [B,38,D]
         (per-channel), each row a random permutation of 0..D-1.
    mode: number of leading ids entries to mask, 0 <= mode <= D.
    Returns bool [B,100,38].  The D contiguous segments have the TS5/TemSR
    first-remainder-long layout: lengths [base+1]*rem + [base]*(D-rem).
recover(net, x, m)
    x [B,100,38], m bool same shape.  Masks x, runs the net and returns the
    RAW whole-window prediction [B,100,38] (all positions).  Backfilling
    torch.where(m, pred, x) or whole-window rewriting pred is left to the
    caller.  For conv the 39th input channel is the per-time fraction of
    masked channels m.float().mean(-1); for a mask shared by all channels
    this is exactly TS5's binary mask input channel.  LSTM uses official
    zero-masked input, with no extra mask channel.
lca(model, y, m, ids, view, ab, marginal, mixed)
    y [B,100,38] is the backfilled or rewritten window.  Returns
    (loss, z, logits); z and logits are always the complete-window
    encode/classifier outputs for y.

    ab: HH, NH, HN, NN or CH.  First letter is the primary term a, second
    is the consistency term b.  H = TS5 entropy -sum_c p_c log(p_c + 1e-5),
    N = stable normal-class
    NLL -log p(class 0), C = cutoff normal CE relu(log(0.95)-log p(class 0))
    (the TS6 historical CH control).  Per window:
        mean_views(a) + 0.1 * mean_{i,j in 1..4} |b_i - b_j|
    The 4x4 mean includes the four zero diagonal terms (denominator 16).
    marginal subtracts the official batch marginal entropy computed from
    the full-window logits only: -(mean_B softmax(logits)) *
    log(mean_B softmax(logits) + 1e-5) summed over classes.  No extra CE is
    added.  The full window is always encoded separately; same-length local
    views are always concatenated in view order and encoded/classified as one
    mixed batch (3B when all three match).  mixed only changes the final
    pairing: mixed=True uses cat(full, random, first, last, dim=0).reshape(B,4,2),
    reproducing the official consecutive-group pairing (which mispairs samples
    for B>1); mixed=False uses stack(..., dim=1), the ID-correct pairing.

    view:
      crop     historical TS5 views: full100, prefix75, suffix75, gathered
               masked-point sequence (union of m over channels, temporal order).
      pad      the exact same point positions as crop, but kept in place and
               zeroed elsewhere (all views length 100).
      official full, random-last-r-id segments zeroed (v1), first r temporal
               segments zeroed, last r temporal segments zeroed.  r is inferred
               from the number of masked points (roll-invariant), so the matched
               control with a shifted input mask works.
      zero25   full, random-last-2-of-8 25-point view zeroed, first 25 points
               zeroed, last 25 points zeroed.  The random view uses the last two
               entries of ids (D=8): take the union over channels of those
               selected segment positions, then deterministically choose exactly
               25 time points (earliest selected positions first; if fewer than
               25 are selected, earliest remaining positions fill).
      crop25   full, the same 25-point random view cropped (gather the other 75
               points), suffix75 (complement of zero25's first-25 zero view),
               prefix75 (complement of zero25's last-25 zero view).  zero25 and
               crop25 therefore use exactly the same 25 random time points and
               the same boundary points in each corresponding view.
      maskzero full, input mask m zeroed in place, first 25 points zeroed, last
               25 points zeroed.
"""

from __future__ import annotations

import math
import operator

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "make", "mask", "recover", "lca",
    "ConvRecoverer", "LSTMRecoverer",
    "prediction_entropy", "normal_nll", "cutoff_normal_ce",
    "lca_from_logits",
]

WINDOW = 100
CHANNELS = 38
LSTM_HIDDEN = 64
NORMAL_CLASS = 0
CONSISTENCY_WEIGHT = 0.1
CUT_CONFIDENCE = 0.95
ENTROPY_EPS = 1e-5
MARGINAL_EPS = 1e-5
AB_MODES = ("HH", "NH", "HN", "NN", "CH")
VIEW_MODES = ("crop", "pad", "official", "zero25", "crop25", "maskzero")


def _require_int(value, name):
    if isinstance(value, bool):
        raise TypeError(name + " must be an integer, not bool")
    try:
        return int(operator.index(value))
    except TypeError as exc:
        raise TypeError(name + " must be an integer") from exc


def _require_bool(value, name):
    if not isinstance(value, bool):
        raise TypeError(name + " must be bool")
    return value


def _segment_lengths(length, num_splits):
    length = _require_int(length, "length")
    num_splits = _require_int(num_splits, "num_splits")
    if num_splits <= 0 or length < num_splits:
        raise ValueError("require 1 <= num_splits <= length")
    base, rem = divmod(length, num_splits)
    return (base + 1,) * rem + (base,) * (num_splits - rem)


def _segment_id_table(length, num_splits, device):
    lengths = _segment_lengths(length, num_splits)
    return torch.repeat_interleave(
        torch.arange(num_splits, dtype=torch.long, device=device),
        torch.tensor(lengths, dtype=torch.long, device=device),
    )


def _validate_ids(ids, batch=None):
    if not isinstance(ids, torch.Tensor):
        raise TypeError("ids must be a torch.Tensor")
    if ids.dtype is not torch.long:
        raise TypeError("ids must have dtype torch.long")
    if ids.ndim not in (2, 3):
        raise ValueError("ids must be [B,D] or [B,38,D]")
    if ids.shape[0] < 1:
        raise ValueError("ids batch dimension must be non-empty")
    if ids.ndim == 3 and ids.shape[1] != CHANNELS:
        raise ValueError("per-channel ids must be [B,38,D]")
    if batch is not None and int(ids.shape[0]) != int(batch):
        raise ValueError("ids batch size does not match y")
    D = int(ids.shape[-1])
    if D < 1 or D > WINDOW:
        raise ValueError("number of segments must be in [1, 100]")
    perm = torch.arange(D, dtype=torch.long, device=ids.device).expand_as(ids)
    if not torch.equal(ids.sort(dim=-1).values, perm):
        raise ValueError("every ids row must be a permutation of 0..D-1")
    return D


def mask(ids, mode):
    """Return bool [B,100,38], masking the first `mode` segment ids.

    ids [B,D] gives a mask shared by all channels; ids [B,38,D] gives a
    per-channel mask.  Segment lengths use the TS5/TemSR first-remainder-long
    grid.  The leading `mode` entries of each ids row are masked.
    """
    D = _validate_ids(ids)
    mode = _require_int(mode, "mode")
    if mode < 0 or mode > D:
        raise ValueError("mode must be in [0, D]")
    seg = _segment_id_table(WINDOW, D, ids.device)  # [T]
    selected = ids[..., :mode]  # [B,mode] or [B,C,mode]
    if mode == 0:
        if ids.ndim == 2:
            return torch.zeros((ids.shape[0], WINDOW, CHANNELS), dtype=torch.bool, device=ids.device)
        return torch.zeros((ids.shape[0], WINDOW, CHANNELS), dtype=torch.bool, device=ids.device)
    eq = seg.view(*([1] * (selected.ndim - 1)), WINDOW) == selected.unsqueeze(-1)
    per = eq.any(dim=-2)  # [B,T] or [B,C,T]
    if ids.ndim == 2:
        return per.unsqueeze(-1).expand(-1, -1, CHANNELS).contiguous()
    return per.permute(0, 2, 1).contiguous()


def _check_window_mask(x, m):
    if not torch.is_tensor(x):
        raise TypeError("x must be a torch.Tensor")
    if x.ndim != 3 or int(x.shape[1]) != WINDOW or int(x.shape[2]) < 1:
        raise ValueError("expected x [B,100,C], got " + str(tuple(x.shape)))
    if x.shape[0] < 1:
        raise ValueError("x batch dimension must be non-empty")
    if not x.is_floating_point():
        raise TypeError("x must be a floating-point tensor")
    if not torch.is_tensor(m):
        raise TypeError("m must be a torch.Tensor")
    if m.dtype is not torch.bool:
        raise TypeError("m must have dtype torch.bool")
    if m.shape != x.shape:
        raise ValueError("m must have the same shape as x")
    if m.device != x.device:
        raise ValueError("x and m must be on the same device")
    return x, m


def _conv_input(windows, m):
    """TS5 39-channel input: 38 zero-masked values + per-time masked-channel ratio."""
    masked = torch.where(m, torch.zeros_like(windows), windows)
    ratio = m.to(dtype=windows.dtype).mean(dim=-1, keepdim=True)  # [B,T,1]
    return torch.cat([masked.transpose(1, 2), ratio.transpose(1, 2)], dim=1)


class ConvRecoverer(nn.Module):
    """Exact TS5 MaskRecoverer structure and state_dict names.

    The module returns the raw whole-window prediction [B,T,38]; unlike the
    TS5 helper it does not perform the outer backfill.
    """

    def __init__(self, in_channels=39, hidden=(64, 64), out_channels=38,
                 kernel_size=5, padding=2, T=WINDOW, n_blocks=10):
        super().__init__()
        self.T = int(T)
        self.n_blocks = int(n_blocks)
        self.in_channels = int(in_channels)
        self.hidden = tuple(int(v) for v in hidden)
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
        self.kind = "conv"

    def forward(self, windows, mask):
        windows, mask = _check_window_mask(windows, mask)
        inp = _conv_input(windows, mask)
        return self.net(inp).transpose(1, 2)


class LSTMRecoverer(nn.Module):
    """Official TemSR Signal_Recover: 38->64->38 LSTMs, batch_first=True.

    forward accepts official channel-first [B,38,100] and returns [B,38,100].
    """

    def __init__(self, input_channels=CHANNELS, hidden=LSTM_HIDDEN,
                 output_channels=CHANNELS, seq_length=WINDOW):
        super().__init__()
        self.seq_length = int(seq_length)
        self.num_channels = int(input_channels)
        self.hid_dim = int(output_channels)
        self.rnn_encoder = nn.LSTM(input_size=self.num_channels,
                                   hidden_size=int(hidden), batch_first=True)
        self.rnn_decoder = nn.LSTM(input_size=int(hidden),
                                   hidden_size=self.hid_dim, batch_first=True)
        self.kind = "lstm"

    def forward(self, x):
        x = x.transpose(-1, -2)
        out, (h, c) = self.rnn_encoder(x)
        out, (h, c) = self.rnn_decoder(out)
        return out.transpose(-1, -2)


def make(kind, channels=CHANNELS):
    """Build the TS5 conv recoverer or the official TemSR LSTM recoverer."""
    channels = int(channels)
    if kind == "conv":
        return ConvRecoverer(in_channels=channels + 1, out_channels=channels)
    if kind == "lstm":
        return LSTMRecoverer(input_channels=channels, output_channels=channels)
    raise ValueError("kind must be 'conv' or 'lstm'")


def recover(net, x, m):
    """Run masked input through net and return raw whole-window prediction.

    The caller performs either backfill torch.where(m, pred, x) or rewrite pred.
    """
    if not isinstance(net, nn.Module):
        raise TypeError("net must be an nn.Module from make()")
    x, m = _check_window_mask(x, m)
    kind = getattr(net, "kind", None)
    if kind == "conv":
        return net(x, m)
    if kind == "lstm":
        masked = torch.where(m, torch.zeros_like(x), x)
        y = net(masked.transpose(1, 2))
        if y.ndim != 3 or y.shape[0] != x.shape[0] or y.shape[1] != int(x.shape[2]) or y.shape[2] != WINDOW:
            raise ValueError("LSTM recoverer returned an unexpected shape")
        return y.transpose(1, 2)
    raise TypeError("net must be created by make('conv') or make('lstm')")


def _log_probs(logits):
    return F.log_softmax(logits, dim=-1)


def prediction_entropy(logits):
    """TS5 prediction entropy: -sum_c p_c log(p_c + 1e-5), p=softmax."""
    p = torch.softmax(logits, dim=-1)
    return -(p * torch.log(p + ENTROPY_EPS)).sum(dim=-1)


def normal_nll(logits):
    """Stable normal-class NLL -log p(class 0) for two-class logits."""
    if logits.shape[-1] != 2:
        raise ValueError("normal_nll expects two logits")
    return -_log_probs(logits)[..., NORMAL_CLASS]


def cutoff_normal_ce(logits):
    """TS6 historical cutoff normal CE relu(log(0.95)-log pN)."""
    if logits.shape[-1] != 2:
        raise ValueError("cutoff_normal_ce expects two logits")
    return torch.relu(math.log(CUT_CONFIDENCE) - _log_probs(logits)[..., NORMAL_CLASS])


def _view_terms(logits_flat):
    if logits_flat.shape[-1] != 2:
        raise ValueError("lca expects two-class logits")
    lp = _log_probs(logits_flat)
    p = torch.softmax(logits_flat, dim=-1)
    h = -(p * torch.log(p + ENTROPY_EPS)).sum(dim=-1)
    n = -lp[..., NORMAL_CLASS]
    c = torch.relu(math.log(CUT_CONFIDENCE) - lp[..., NORMAL_CLASS])
    return {"H": h, "N": n, "C": c}


def _lca_parts_from_logits(logits4, ab):
    if not torch.is_tensor(logits4):
        raise TypeError("logits4 must be a torch.Tensor")
    if logits4.ndim != 3 or logits4.shape[1] != 4 or logits4.shape[2] != 2:
        raise ValueError("logits4 must be [B,4,2]")
    if ab not in AB_MODES:
        raise ValueError("ab must be one of " + repr(AB_MODES))
    B = int(logits4.shape[0])
    terms = _view_terms(logits4.reshape(B * 4, 2))
    a = terms[ab[0]].reshape(B, 4)
    b = terms[ab[1]].reshape(B, 4)
    primary = a.mean(dim=1)
    pair = (b.unsqueeze(2) - b.unsqueeze(1)).abs().mean(dim=(1, 2))
    base = (primary + CONSISTENCY_WEIGHT * pair).mean()
    return base, primary, pair, terms


def lca_from_logits(logits4, ab, marginal=False, full_logits=None):
    """LCA scalar from already-computed [B,4,2] full+three-local logits.

    full_logits may be supplied separately because with mixed=True the rows of
    logits4 are official consecutive groups, not per-sample full+local stacks;
    the official marginal entropy always uses the separate full-window logits.
    """
    marginal = _require_bool(marginal, "marginal")
    base, primary, pair, terms = _lca_parts_from_logits(logits4, ab)
    loss = base
    if marginal:
        if full_logits is None:
            full_logits = logits4[:, 0, :]
        if (not torch.is_tensor(full_logits) or full_logits.ndim != 2
                or full_logits.shape[0] != logits4.shape[0] or full_logits.shape[1] != 2):
            raise ValueError("full_logits must be [B,2]")
        p = torch.softmax(full_logits, dim=-1)
        mean_p = p.mean(dim=0)
        loss = loss + (mean_p * torch.log(mean_p + MARGINAL_EPS)).sum()
    return loss


def _zero_at_bool(y, full_mask):
    return torch.where(full_mask, torch.zeros_like(y), y)


def _zero_at_times(y, time_mask):
    return torch.where(time_mask.unsqueeze(-1), torch.zeros_like(y), y)


def _first_last25_masks(y):
    B, T, C = y.shape
    t = torch.arange(T, device=y.device).view(1, T, 1)
    first = (t < 25).expand(B, T, C)
    last = (t >= T - 25).expand(B, T, C)
    return first, last


def _segment_selection(ids, mode, take_last=False):
    """Bool [B,100,38] selecting `mode` segments (first or last ids entries)."""
    D = _validate_ids(ids)
    mode = _require_int(mode, "mode")
    if mode < 0 or mode > D:
        raise ValueError("mode must be in [0, D]")
    B = int(ids.shape[0])
    dtype, device = torch.bool, ids.device
    if mode == 0:
        return torch.zeros((B, WINDOW, CHANNELS), dtype=dtype, device=device)
    selected = ids[..., -mode:] if take_last else ids[..., :mode]
    seg = _segment_id_table(WINDOW, D, ids.device)
    eq = seg.view(*([1] * (selected.ndim - 1)), WINDOW) == selected.unsqueeze(-1)
    per = eq.any(dim=-2)  # [B,T] or [B,C,T]
    if ids.ndim == 2:
        return per.unsqueeze(1).expand(-1, CHANNELS, -1).permute(0, 2, 1).contiguous()
    return per.permute(0, 2, 1).contiguous()


def _segment_boundary_selection(ids, mode, last=False):
    """Bool [B,100,38] selecting first/last `mode` temporal segments (all channels)."""
    D = _validate_ids(ids)
    mode = _require_int(mode, "mode")
    if mode < 0 or mode > D:
        raise ValueError("mode must be in [0, D]")
    B = int(ids.shape[0])
    if mode == 0:
        return torch.zeros((B, WINDOW, CHANNELS), dtype=torch.bool, device=ids.device)
    seg = _segment_id_table(WINDOW, D, ids.device)
    if last:
        per_t = seg >= (D - mode)
    else:
        per_t = seg < mode
    return per_t.view(1, WINDOW, 1).expand(B, WINDOW, CHANNELS).contiguous()


def _infer_removed(ids, m):
    """Infer r = number of removed segments from masked point counts.

    The count is invariant to a cyclic time roll of m (the `matched` control)
    and also works with channel-independent masks.  Returns the unique r
    consistent with the D-segment length grid; if counts alone are ambiguous,
    exact unshifted mask comparison is used as a tie-breaker.
    """
    D = _validate_ids(ids)
    counts = m.to(torch.long).sum(dim=1)  # [B,38] or [B]
    min_count = int(counts.min().item())
    max_count = int(counts.max().item())
    base, rem = divmod(WINDOW, D)
    n_long, n_short = rem, D - rem
    candidates = []
    for r in range(D + 1):
        k_min = max(0, r - n_short)
        k_max = min(r, n_long)
        lo = r * base + k_min
        hi = r * base + k_max
        if lo <= min_count and max_count <= hi:
            candidates.append(r)
    if len(candidates) == 1:
        return candidates[0]
    exact = []
    for r in candidates:
        if torch.equal(mask(ids, r), m):
            exact.append(r)
    if len(exact) == 1:
        return exact[0]
    raise ValueError("cannot infer removed segment count uniquely: candidates=" + str(candidates))


def _random25_mask(ids):
    """Choose exactly 25 shared time points from the last-2-of-8 segments.

    ids D must be 8.  The selected segment positions are unioned over channels,
    then the earliest selected positions are taken first; if fewer than 25 are
    selected, earliest remaining positions fill the quota.  Returns bool [B,T].
    """
    D = _validate_ids(ids)
    if D != 8:
        raise ValueError("random25 requires ids with D=8")
    selected = _segment_selection(ids, 2, take_last=True)  # [B,T,C]
    union = selected.any(dim=-1)  # [B,T]
    B, T = union.shape
    t = torch.arange(T, dtype=torch.long, device=union.device).view(1, T).expand(B, T)
    priority = t + torch.where(union, torch.zeros_like(t), torch.full_like(t, T))
    remove_idx = torch.argsort(priority, dim=1, stable=True)[:, :25]
    removed = torch.zeros((B, T), dtype=torch.bool, device=union.device)
    removed.scatter_(1, remove_idx, True)
    return removed


def _crop25_third(y, ids):
    """Gather the complement of _random25_mask: exactly 75 retained points."""
    removed = _random25_mask(ids)  # [B,T], exactly 25 True per row
    keep_idx = torch.argsort(removed.to(dtype=torch.uint8), dim=1, stable=True)[:, :75]
    return torch.gather(y, 1, keep_idx.unsqueeze(-1).expand(-1, -1, y.shape[-1]))


def _build_views(y, m, ids, view, removed=None):
    B, T, C = y.shape
    if view == "crop":
        if m is None:
            raise ValueError("view='crop' requires m")
        selected_t = m.any(dim=-1)
        if not bool(selected_t.any(dim=1).all()):
            raise ValueError("view='crop' requires at least one masked point per sample")
        prefix = y[:, :75, :]
        suffix = y[:, 25:, :]
        points = [y[b][selected_t[b]] for b in range(B)]
        return [y, prefix, suffix, points]
    if view == "pad":
        if m is None:
            raise ValueError("view='pad' requires m")
        selected_t = m.any(dim=-1)
        keep = selected_t.unsqueeze(-1)
        points = torch.where(keep, y, torch.zeros_like(y))
        t = torch.arange(T, device=y.device).view(1, T, 1)
        prefix = torch.where(t < 75, y, torch.zeros_like(y))
        suffix = torch.where(t >= 25, y, torch.zeros_like(y))
        return [y, prefix, suffix, points]
    if view == "official":
        if ids is None or removed is None:
            raise ValueError("view='official' requires ids and m")
        random_mask = _segment_selection(ids, removed, take_last=True)
        first_mask = _segment_boundary_selection(ids, removed, last=False)
        last_mask = _segment_boundary_selection(ids, removed, last=True)
        return [y, _zero_at_bool(y, random_mask),
                _zero_at_bool(y, first_mask), _zero_at_bool(y, last_mask)]
    if view == "zero25":
        if ids is None or ids.shape[-1] != 8:
            raise ValueError("view='zero25' requires ids with D=8")
        first25, last25 = _first_last25_masks(y)
        random25 = _random25_mask(ids)
        return [y, _zero_at_times(y, random25),
                _zero_at_bool(y, first25), _zero_at_bool(y, last25)]
    if view == "maskzero":
        if m is None:
            raise ValueError("view='maskzero' requires m")
        first25, last25 = _first_last25_masks(y)
        return [y, _zero_at_bool(y, m),
                _zero_at_bool(y, first25), _zero_at_bool(y, last25)]
    if view == "crop25":
        if ids is None or ids.shape[-1] != 8:
            raise ValueError("view='crop25' requires ids with D=8")
        third = _crop25_third(y, ids)
        return [y, third, y[:, 25:, :], y[:, :75, :]]
    raise ValueError("unknown view: " + str(view))


def _apply_model(model, batch):
    feats = model.encode(batch)
    if not torch.is_tensor(feats) or feats.ndim != 2 or feats.shape[0] != batch.shape[0]:
        raise ValueError("model.encode must return [N,D]")
    logits = model.classifier(feats)
    if (not torch.is_tensor(logits) or logits.ndim != 2
            or logits.shape[0] != batch.shape[0] or logits.shape[1] != 2):
        raise ValueError("model.classifier must return [N,2]")
    return feats, logits


def _view_groups(view):
    if torch.is_tensor(view):
        if view.ndim != 3 or view.shape[1] < 1 or view.shape[2] != CHANNELS:
            raise ValueError("a fixed view must be [B,T,38]")
        B = int(view.shape[0])
        return [(int(view.shape[1]), torch.arange(B, dtype=torch.long, device=view.device), view)]
    if not isinstance(view, (list, tuple)) or len(view) == 0:
        raise ValueError("a ragged view must be a non-empty list of [T_i,38] tensors")
    by_len = {}
    for i, seq in enumerate(view):
        if (not torch.is_tensor(seq) or seq.ndim != 2 or seq.shape[1] != CHANNELS
                or seq.shape[0] < 1):
            raise ValueError("each ragged view item must be a non-empty [T_i,38] tensor")
        by_len.setdefault(int(seq.shape[0]), []).append(i)
    groups = []
    for length, idxs in by_len.items():
        idx = torch.tensor(idxs, dtype=torch.long, device=view[0].device)
        groups.append((length, idx, torch.stack([view[i] for i in idxs], dim=0)))
    return groups


def _is_arange(idx, B):
    return idx.numel() == B and torch.equal(idx, torch.arange(B, dtype=torch.long, device=idx.device))


def _encode_views(model, views):
    """Encode full separately and each same-length group of local views as one batch."""
    B = int(views[0].shape[0])
    full_feats, full_logits = _apply_model(model, views[0])
    locals_ = views[1:]
    buckets = {}
    for vi, view in enumerate(locals_):
        for length, idx, batch in _view_groups(view):
            buckets.setdefault(length, []).append((vi, idx, batch))
    parts = [None, None, None]
    for length, entries in buckets.items():
        batch = torch.cat([entry[2] for entry in entries], dim=0)
        _, logits = _apply_model(model, batch)
        off = 0
        for vi, idx, b in entries:
            n = int(b.shape[0])
            chunk = logits[off:off + n]
            if _is_arange(idx, B):
                parts[vi] = chunk
            else:
                if parts[vi] is None:
                    parts[vi] = [None] * B
                if isinstance(parts[vi], torch.Tensor):
                    raise RuntimeError("ragged group overlapped a full batch view")
                for row, sample in enumerate(idx.tolist()):
                    parts[vi][sample] = chunk[row]
            off += n
    local_logits = []
    for part in parts:
        if isinstance(part, list):
            local_logits.append(torch.stack(part, dim=0))
        elif isinstance(part, torch.Tensor):
            local_logits.append(part)
        else:
            raise RuntimeError("unassigned local view logits")
    return full_feats, full_logits, local_logits


def lca(model, y, m, ids, view, ab, marginal, mixed):
    """Four-view local loss with full-window outputs and optional official mixing.

    Returns (loss, z, logits), where z and logits are the full-window
    model.encode(y) and classifier(z) outputs.
    """
    if not torch.is_tensor(y):
        raise TypeError("y must be a torch.Tensor")
    if y.ndim != 3 or tuple(y.shape[1:]) != (WINDOW, CHANNELS):
        raise ValueError("expected y [B,100,38], got " + str(tuple(y.shape)))
    if not y.is_floating_point():
        raise TypeError("y must be a floating-point tensor")
    B = int(y.shape[0])
    if B < 1:
        raise ValueError("y batch dimension must be non-empty")
    if view not in VIEW_MODES:
        raise ValueError("view must be one of " + repr(VIEW_MODES))
    if ab not in AB_MODES:
        raise ValueError("ab must be one of " + repr(AB_MODES))
    marginal = _require_bool(marginal, "marginal")
    mixed = _require_bool(mixed, "mixed")
    for attr in ("encode", "classifier"):
        if not hasattr(model, attr) or not callable(getattr(model, attr)):
            raise AttributeError("model must expose encode and classifier")
    if m is not None:
        if not torch.is_tensor(m) or m.dtype is not torch.bool:
            raise TypeError("m must be a bool torch.Tensor")
        if m.shape != y.shape:
            raise ValueError("m must have the same shape as y")
        if m.device != y.device:
            raise ValueError("m and y must be on the same device")
    if ids is not None:
        _validate_ids(ids, B)
    if view in ("crop", "pad", "maskzero"):
        if m is None:
            raise ValueError("view='" + view + "' requires m")
    if view == "official":
        if m is None or ids is None:
            raise ValueError("view='official' requires ids and m")
    if view in ("zero25", "crop25"):
        if ids is None:
            raise ValueError("view='" + view + "' requires ids")
        if ids.shape[-1] != 8:
            raise ValueError("view='" + view + "' requires ids with D=8")
    removed = None
    if view == "official":
        removed = _infer_removed(ids, m)
    views = _build_views(y, m, ids, view, removed=removed)
    full_feats, full_logits, local_logits = _encode_views(model, views)
    all_logits = [full_logits] + list(local_logits)
    if mixed:
        logits4 = torch.cat(all_logits, dim=0).reshape(B, 4, 2)
    else:
        logits4 = torch.stack(all_logits, dim=1)
    loss = lca_from_logits(logits4, ab, marginal=marginal, full_logits=full_logits)
    return loss, full_feats, full_logits

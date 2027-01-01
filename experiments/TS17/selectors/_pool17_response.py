#!/usr/bin/env python3
"""TS11 cloud-side response module (no labels, no network).

responses(model, x, p, z, ref, blocks, seed)
-------------------------------------------
Inputs are per-window arrays in full sorted-start order (TS9 full A0 order):
  model  : frozen TS10/TS9 S1 model with encode() and classifier()
  x      : standardized input windows, numpy [N, 100, 38]
  p      : original frozen anomaly probability, numpy [N]
  z      : original frozen unit features, numpy [N, D] (D=512 in TS10)
  ref    : recovered A0 frozen unit features, numpy [N, D]
  blocks : numpy TS5 reference_state mask, key ref_blocks, shape [N, 3]
           (rows are sorted unique time-block ids in 0..9; each block is
           10 consecutive time steps, all 38 channels).  A boolean/int
           [N, 100] mask of the same 30 masked points is also accepted.
  seed   : integer seed; low-score L uses the exact TS9 stream
           numpy.random.default_rng(seed).random(N)

All model calls use eval mode, no gradients, and batch size <= 256.
The caller must have verified the A0 start order (0..N-1) and frozen
feature/probability summaries before calling; this module never trains,
never loads an adapted model, and never reads labels or result metrics.

Returned dict (all values are one-dimensional numpy arrays):
  P, V, Mask, Noise, V0, Drop, L
  P     : equal mean of the four ascending full-window percentile ranks
          (mask |dp|, mask 1-cos, noise |dp|, noise 1-cos)
  Mask  : equal mean of mask |dp| and mask 1-cos percentile ranks
  Noise : equal mean of noise |dp| and noise 1-cos percentile ranks
  V     : equal mean of Drop, 1-cos(z, ref), ||ref - center_L|| ranks
  V0    : same V formula on the same A0 masks zeroed-only (not recovered)
  Drop  : raw recovered p' - p (negative means a score decrease)
  L     : sorted int64 indices of the TS11 low-score pool: floor(0.40*N)
          lowest original p, ties broken by numpy.random.default_rng(seed).random(N),
          then window index (TS9 lexsort order)

Raw P terms (means over four independent draws of each perturbation):
  MaskDP, MaskCos, NoiseDP, NoiseCos
  MaskDPRank, MaskCosRank, NoiseDPRank, NoiseCosRank

Raw V terms (ref = recovered; zero = same A0 blocks zeroed only):
  RefP, RefCos, RefCenterDist, DropRank, RefCosRank, RefCenterDistRank
  ZeroP, ZeroDrop, ZeroCos, ZeroCenterDist,
  ZeroDropRank, ZeroCosRank, ZeroCenterDistRank

Ranks use average ranks for ties and the TS9 percentile convention
(average_rank - 0.5) / N.  Lower response is treated as more normal.
"""
from __future__ import annotations

import numpy as np
import torch


BATCH_SIZE = 256
WINDOW = 100
CHANNELS = 38
N_BLOCKS = 10
MASK_BLOCKS = 3
BLOCK_SIZE = 10
NOISE_STD = 0.02
N_PERTURB = 4
LOW_PERCENT = 40
_MASK_STREAM_TAG = 0x4D41534B
_NOISE_STREAM_TAG = 0x4E4F4953


def _percentile_rank(values):
    """Ascending full-window percentile rank in [0, 1), average ties."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1:
        raise ValueError("rank input must be 1-D")
    n = int(v.size)
    if n == 0 or not bool(np.isfinite(v).all()):
        raise ValueError("rank input must be non-empty and finite")
    order = np.argsort(v, kind='stable')
    sv = v[order]
    starts = np.concatenate(([0], np.flatnonzero(sv[1:] != sv[:-1]) + 1))
    ends = np.concatenate((starts[1:], [n]))
    average_1based = 0.5 * (starts + ends + 1.0)
    sorted_rank = np.repeat(average_1based, ends - starts)
    rank = np.empty(n, dtype=np.float64)
    rank[order] = sorted_rank
    return np.ascontiguousarray((rank - 0.5) / float(n), dtype=np.float64)


def _one_minus_cos(a, b):
    """1 - cosine similarity, computed in float64 with explicit norms."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.ndim != 2 or b64.ndim != 2 or a64.shape != b64.shape:
        raise ValueError("cosine inputs must be matching 2-D arrays")
    denom = np.linalg.norm(a64, axis=1) * np.linalg.norm(b64, axis=1)
    if not bool(np.isfinite(denom).all()) or bool((denom <= 0.0).any()):
        raise ValueError("features must be finite and non-zero")
    cos = np.einsum('ij,ij->i', a64, b64) / denom
    return np.ascontiguousarray(1.0 - np.clip(cos, -1.0, 1.0), dtype=np.float64)


def _model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        pass
    except AttributeError:
        pass
    try:
        return next(model.buffers()).device
    except (StopIteration, AttributeError):
        return torch.device('cpu')


def _blocks_to_mask(blocks, n):
    """Convert TS5 ref_blocks [N,3] (or an equivalent [N,100] mask) to bool."""
    b = np.asarray(blocks)
    if b.ndim != 2 or b.shape[0] != n:
        raise ValueError("blocks must be [N,3] or [N,100]")
    if b.shape == (n, WINDOW):
        if b.dtype.kind == 'b':
            mask = b.astype(bool, copy=True)
        else:
            if not bool(np.isfinite(b).all()):
                raise ValueError("blocks mask contains non-finite values")
            if not bool(np.isin(b, (0, 1)).all()):
                raise ValueError("blocks mask must be boolean or 0/1")
            mask = b.astype(bool, copy=False)
        if bool((mask.sum(axis=1) != BLOCK_SIZE * MASK_BLOCKS).any()):
            raise ValueError("blocks mask must select 30 time points per window")
        return np.ascontiguousarray(mask, dtype=bool)
    if b.shape != (n, MASK_BLOCKS):
        raise ValueError("blocks must be [N,3] (TS5 ref_blocks) or [N,100]")
    if b.dtype.kind in ('f', 'c'):
        if not bool(np.isfinite(b).all()):
            raise ValueError("blocks contains non-finite values")
        if not bool((b == np.floor(b)).all()):
            raise ValueError("blocks must contain integer block ids")
    elif b.dtype.kind not in ('i', 'u'):
        raise ValueError("blocks must contain integer block ids")
    bi = b.astype(np.int64, copy=False)
    if bool((bi < 0).any()) or bool((bi >= N_BLOCKS).any()):
        raise ValueError("block ids must be in 0..9")
    if not bool((np.diff(bi, axis=1) > 0).all()):
        raise ValueError("each block row must be strictly ascending and unique")
    ids = np.arange(WINDOW, dtype=np.int64) * N_BLOCKS // WINDOW
    mask = (ids[None, :, None] == bi[:, None, :]).any(axis=2)
    if bool((mask.sum(axis=1) != BLOCK_SIZE * MASK_BLOCKS).any()):
        raise ValueError("block mask does not cover exactly 30 time points")
    return np.ascontiguousarray(mask, dtype=bool)


def _infer_windows(model, windows, device):
    """Run model.encode -> model.classifier in batches of at most 256."""
    windows = np.asarray(windows, dtype=np.float32)
    n = int(windows.shape[0])
    probs = np.empty(n, dtype=np.float64)
    feats = None
    for start in range(0, n, BATCH_SIZE):
        stop = min(n, start + BATCH_SIZE)
        xb = torch.from_numpy(np.ascontiguousarray(windows[start:stop])).to(device=device, dtype=torch.float32)
        f = model.encode(xb)
        logits = model.classifier(f)
        if logits.ndim != 2 or int(logits.shape[1]) < 2:
            raise ValueError("classifier must return [B,2] logits")
        if not bool(torch.isfinite(f).all().item()) or not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("non-finite model output")
        prob = torch.softmax(logits.float(), dim=1)[:, 1]
        zc = f.detach().to(device='cpu', dtype=torch.float32).numpy()
        if feats is None:
            feats = np.empty((n, int(zc.shape[1])), dtype=np.float32)
        elif int(zc.shape[1]) != int(feats.shape[1]):
            raise ValueError("inconsistent encoder feature dimension")
        feats[start:stop] = zc
        probs[start:stop] = prob.detach().to(device='cpu', dtype=torch.float64).numpy()
    return probs, feats


def _classify_features(model, features, device):
    """Classify given unit features in batches of at most 256 (no encoding)."""
    features = np.asarray(features, dtype=np.float32)
    n = int(features.shape[0])
    probs = np.empty(n, dtype=np.float64)
    for start in range(0, n, BATCH_SIZE):
        stop = min(n, start + BATCH_SIZE)
        fb = torch.from_numpy(np.ascontiguousarray(features[start:stop])).to(device=device, dtype=torch.float32)
        logits = model.classifier(fb)
        if logits.ndim != 2 or int(logits.shape[1]) < 2:
            raise ValueError("classifier must return [B,2] logits")
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("non-finite classifier output")
        probs[start:stop] = torch.softmax(logits.float(), dim=1)[:, 1].detach().to(device='cpu', dtype=torch.float64).numpy()
    return probs


def _validate_inputs(x, p, z, ref, blocks, seed):
    x_arr = np.asarray(x)
    if x_arr.ndim != 3 or tuple(x_arr.shape[1:]) != (WINDOW, CHANNELS):
        raise ValueError("x must be [N,100,38]")
    n = int(x_arr.shape[0])
    if n <= 0:
        raise ValueError("x must contain at least one window")
    if not bool(np.isfinite(x_arr).all()):
        raise ValueError("x contains non-finite values")
    p_arr = np.asarray(p)
    if p_arr.shape != (n,):
        raise ValueError("p must be [N]")
    p_arr = p_arr.astype(np.float64, copy=False)
    if not bool(np.isfinite(p_arr).all()):
        raise ValueError("p contains non-finite values")
    if float(p_arr.min()) < 0.0 or float(p_arr.max()) > 1.0:
        raise ValueError("p must be in [0,1]")
    z_arr = np.asarray(z)
    ref_arr = np.asarray(ref)
    if z_arr.ndim != 2 or ref_arr.ndim != 2 or z_arr.shape != ref_arr.shape or z_arr.shape[0] != n:
        raise ValueError("z and ref must be matching [N,D] arrays")
    if int(z_arr.shape[1]) <= 0:
        raise ValueError("feature dimension must be positive")
    if not bool(np.isfinite(z_arr).all()) or not bool(np.isfinite(ref_arr).all()):
        raise ValueError("z/ref contain non-finite values")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)):
        raise ValueError("seed must be an integer")
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative for numpy.default_rng")
    mask = _blocks_to_mask(blocks, n)
    return n, np.ascontiguousarray(x_arr, dtype=np.float32), p_arr, np.ascontiguousarray(z_arr, dtype=np.float32), np.ascontiguousarray(ref_arr, dtype=np.float32), mask, seed


def responses(model, x, p, z, ref, blocks, seed):
    """Compute P (perturbation) and V/V0 (recovery) response arrays."""
    if not hasattr(model, 'encode') or not hasattr(model, 'classifier'):
        raise TypeError("model must expose encode() and classifier()")
    n, x32, p64, z32, ref32, mask, seed = _validate_inputs(x, p, z, ref, blocks, seed)
    device = _model_device(model)
    was_training = bool(model.training)
    model.eval()
    try:
        with torch.no_grad():
            # ---- TS11 low-score L (lowest 40%, TS9 tie order) and center ----
            tie_key = np.random.default_rng(seed).random(n)
            order = np.lexsort((np.arange(n, dtype=np.int64), tie_key, p64))
            low_count = (n * LOW_PERCENT) // 100
            l_index = np.sort(order[:low_count]).astype(np.int64)
            l_mask = np.zeros(n, dtype=bool)
            l_mask[l_index] = True
            if low_count > 0:
                center = z32[l_mask].astype(np.float64).mean(axis=0)
            else:
                center = z32.astype(np.float64).mean(axis=0)

            # ---- recovered probability from frozen recovered features ----
            p_ref = _classify_features(model, ref32, device)
            drop = np.ascontiguousarray(p_ref - p64, dtype=np.float64)
            ref_cos = _one_minus_cos(z32, ref32)
            ref_dist = np.linalg.norm(ref32.astype(np.float64) - center[None, :], axis=1).astype(np.float64)
            drop_rank = _percentile_rank(drop)
            ref_cos_rank = _percentile_rank(ref_cos)
            ref_dist_rank = _percentile_rank(ref_dist)
            v = np.ascontiguousarray((drop_rank + ref_cos_rank + ref_dist_rank) / 3.0, dtype=np.float64)

            # ---- P: 4 independent draws for each perturbation type ----
            rng_mask = np.random.default_rng(np.random.SeedSequence([seed, _MASK_STREAM_TAG]))
            starts = rng_mask.integers(0, WINDOW - BLOCK_SIZE + 1, size=(n, N_PERTURB))
            mask_dp_sum = np.zeros(n, dtype=np.float64)
            mask_cos_sum = np.zeros(n, dtype=np.float64)
            for draw in range(N_PERTURB):
                for s in range(0, n, BATCH_SIZE):
                    e = min(n, s + BATCH_SIZE)
                    xw = x32[s:e].copy()
                    for local, start_t in enumerate(starts[s:e, draw]):
                        xw[local, int(start_t):int(start_t) + BLOCK_SIZE, :] = 0.0
                    pp, zz = _infer_windows(model, xw, device)
                    mask_dp_sum[s:e] += np.abs(pp - p64[s:e])
                    mask_cos_sum[s:e] += _one_minus_cos(z32[s:e], zz)
            mask_dp = np.ascontiguousarray(mask_dp_sum / float(N_PERTURB), dtype=np.float64)
            mask_cos = np.ascontiguousarray(mask_cos_sum / float(N_PERTURB), dtype=np.float64)

            rng_noise = np.random.default_rng(np.random.SeedSequence([seed, _NOISE_STREAM_TAG]))
            noise_dp_sum = np.zeros(n, dtype=np.float64)
            noise_cos_sum = np.zeros(n, dtype=np.float64)
            for draw in range(N_PERTURB):
                for s in range(0, n, BATCH_SIZE):
                    e = min(n, s + BATCH_SIZE)
                    xw = x32[s:e]
                    active = (xw.max(axis=1) != xw.min(axis=1)).astype(np.float32)
                    try:
                        noise = rng_noise.standard_normal((e - s, WINDOW, CHANNELS), dtype=np.float32)
                    except TypeError:
                        noise = rng_noise.standard_normal((e - s, WINDOW, CHANNELS)).astype(np.float32)
                    noise *= np.float32(NOISE_STD)
                    noise *= active[:, None, :]
                    xp = xw + noise
                    pp, zz = _infer_windows(model, xp, device)
                    noise_dp_sum[s:e] += np.abs(pp - p64[s:e])
                    noise_cos_sum[s:e] += _one_minus_cos(z32[s:e], zz)
            noise_dp = np.ascontiguousarray(noise_dp_sum / float(N_PERTURB), dtype=np.float64)
            noise_cos = np.ascontiguousarray(noise_cos_sum / float(N_PERTURB), dtype=np.float64)

            mask_dp_rank = _percentile_rank(mask_dp)
            mask_cos_rank = _percentile_rank(mask_cos)
            noise_dp_rank = _percentile_rank(noise_dp)
            noise_cos_rank = _percentile_rank(noise_cos)
            mask_score = np.ascontiguousarray(0.5 * (mask_dp_rank + mask_cos_rank), dtype=np.float64)
            noise_score = np.ascontiguousarray(0.5 * (noise_dp_rank + noise_cos_rank), dtype=np.float64)
            p_score = np.ascontiguousarray(0.5 * (mask_score + noise_score), dtype=np.float64)

            # ---- V0: same A0 blocks, zeroed without recovery ----
            p0 = np.empty(n, dtype=np.float64)
            zero_cos = np.empty(n, dtype=np.float64)
            zero_dist = np.empty(n, dtype=np.float64)
            for s in range(0, n, BATCH_SIZE):
                e = min(n, s + BATCH_SIZE)
                x0 = x32[s:e].copy()
                x0[mask[s:e]] = 0.0
                pp, zz = _infer_windows(model, x0, device)
                p0[s:e] = pp
                zero_cos[s:e] = _one_minus_cos(z32[s:e], zz)
                zero_dist[s:e] = np.linalg.norm(zz.astype(np.float64) - center[None, :], axis=1)
            zero_drop = np.ascontiguousarray(p0 - p64, dtype=np.float64)
            zero_drop_rank = _percentile_rank(zero_drop)
            zero_cos_rank = _percentile_rank(zero_cos)
            zero_dist_rank = _percentile_rank(zero_dist)
            v0 = np.ascontiguousarray((zero_drop_rank + zero_cos_rank + zero_dist_rank) / 3.0, dtype=np.float64)

            return {
                'P': p_score,
                'V': v,
                'Mask': mask_score,
                'Noise': noise_score,
                'V0': v0,
                'Drop': drop,
                'L': np.ascontiguousarray(l_index, dtype=np.int64),
                'MaskDP': mask_dp,
                'MaskCos': mask_cos,
                'NoiseDP': noise_dp,
                'NoiseCos': noise_cos,
                'MaskDPRank': mask_dp_rank,
                'MaskCosRank': mask_cos_rank,
                'NoiseDPRank': noise_dp_rank,
                'NoiseCosRank': noise_cos_rank,
                'RefP': p_ref,
                'RefCos': ref_cos,
                'RefCenterDist': ref_dist,
                'DropRank': drop_rank,
                'RefCosRank': ref_cos_rank,
                'RefCenterDistRank': ref_dist_rank,
                'ZeroP': p0,
                'ZeroDrop': zero_drop,
                'ZeroCos': zero_cos,
                'ZeroCenterDist': zero_dist,
                'ZeroDropRank': zero_drop_rank,
                'ZeroCosRank': zero_cos_rank,
                'ZeroCenterDistRank': zero_dist_rank,
            }
    finally:
        if was_training:
            model.train()


__all__ = ['responses', 'BATCH_SIZE', 'N_PERTURB', 'NOISE_STD', 'LOW_PERCENT']

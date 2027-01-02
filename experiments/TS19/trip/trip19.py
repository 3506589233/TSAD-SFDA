"""TS19 target-triplet data builder (single-file, NumPy only).

Public entry point
------------------
build(x, anchors, seed) -> (pos, neg, stats)

* x       : raw, unstandardised target sequence, ndarray [N + 100, 38].  It is
            never modified.  The preprocessing is exactly TS6 raw6.Raw:
            float64, per-channel 1st/99th percentile clipping, population
            std, fallback to raw std when clipped std <= 1e-8, zero scale
            for constant channels, windows of 100 with stride 1.
* anchors : integer ndarray [200, 128] (any 2-D shape is accepted), window
            starts in 0 .. N-1.  Negative or >= N entries are invalid.
* seed    : non-negative Python integer used by the counter-based stream.

Returns
-------
* pos     : int64, anchors.shape.  pos[r, c] is the positive window start for
            anchor[r, c]; -1 marks an invalid sample.
* neg     : float32, anchors.shape + (100, 38), standardised with the same
            raw6.Raw statistics.  Valid rows are TS7 edit7.make
            background-preserving windows (kind 1..4 only, seasonal draws
            discarded).  The first 10 no-change redraws follow TS7 exactly;
            if a finite raw window exhausts TS7's cap, TS19 keeps drawing
            from the same local retry stream until an edit changes it, so
            every in-range finite anchor/positive gets a valid triplet.
            Invalid rows (anchor out of range, no admissible positive, or a
            non-finite window that no edit can change) are exactly all zero.
* stats   : JSON-serialisable dict with counts and type/retry histograms.

Positive sampling mirrors DACAD-R SMDDataset_trg:
    u ~ Uniform{1, ..., 10}; pid = abs(anchor - u); if pid == anchor or
    pid is outside 0 .. N-1, redraw u.  Equivalently u is drawn uniformly
    from the admissible set.  The complete window sequence is used; no
    label, anomaly mask or other filter is consulted.

Stream and reproducibility
--------------------------
Every (seed, anchor, ordinal) triple hashes with SplitMix64 to one 63-bit TS7
source seed and one 64-bit selector.  "ordinal" is the global row-major
sample number np.arange(h*w).reshape(h, w) over the whole anchor matrix
(0 .. h*w-1), so every (anchor, ordinal) is an independent stream and no
column repeats across rows.  The same (anchor, ordinal) under the same seed
reproduces the positive offset, injection class, edit parameters, strength
and retry path in every build/pool; unrelated entries of the anchor matrix
cannot change it.  No global NumPy or Python RNG is read or written.

The TS6 recipe cache is bounded (65,536 entries).  Recipes are bit-exact with
TS6 inj.inject6._recipe_for_key, but a thread-local RandomState is re-seeded
with RandomState.seed(words) instead of being reconstructed per key; this is
numerically identical and several times faster.  A bounded LRU makes repeated
builds with the same anchors avoid redrawing recipes.
"""

from __future__ import annotations

import functools
import threading
from typing import NamedTuple

import numpy as np

__all__ = [
    "build",
    "WINDOW_LEN",
    "N_FEATURES",
    "NUM_TYPES",
    "TYPE_NAMES",
    "MAX_RETRIES",
    "MARGIN",
    "clear_cache",
    "cache_info",
]

WINDOW_LEN = 100
N_FEATURES = 38
NUM_TYPES = 4
# Index 0 is the discarded TS6 seasonal class; public classes are 1..4.
TYPE_NAMES = ("seasonal", "trend", "global", "contextual", "shapelet")
MAX_RETRIES = 10
MARGIN = 2.0

_TS6_TYPES = 5
_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_MIX1 = 0xBF58476D1CE4E5B9
_MIX2 = 0x94D049BB133111EB
_ATTEMPT_KEY_HIGH = (1 << 63) - 1
_CACHE_MAXSIZE = 65536

# Independent SplitMix64 constants for the counter-based per-sample stream.
_D_SEED = 0xD6E8FEB86659FD93
_D_ANCHOR = 0xA5A3564E27F8862B
_D_SLOT = 0x9E3779B97F4A7C15
_D_BASE = 0x94D049BB133111EB
_D_SELECTOR = 0xBF58476D1CE4E5B9


class _Recipe(NamedTuple):
    kind: int
    length: int
    start: int
    channels: tuple
    trend_adds: tuple
    shape_noise: object | None


_TLS = threading.local()


def _thread_rng():
    rng = getattr(_TLS, "rng", None)
    if rng is None:
        rng = np.random.RandomState(0)
        _TLS.rng = rng
    return rng


def _mix64(z: int) -> int:
    z &= _MASK64
    z = ((z ^ (z >> 30)) * _MIX1) & _MASK64
    z = ((z ^ (z >> 27)) * _MIX2) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _seed_words(key: int) -> np.ndarray:
    """Same four uint32 words as TS6 inj.inject6._seed_words."""
    s0 = (int(key) + _GOLDEN) & _MASK64
    z0 = _mix64(s0)
    s1 = (s0 + _GOLDEN) & _MASK64
    z1 = _mix64(s1)
    return np.array(
        [z0 & 0xFFFFFFFF, (z0 >> 32) & 0xFFFFFFFF,
         z1 & 0xFFFFFFFF, (z1 >> 32) & 0xFFFFFFFF],
        dtype=np.uint32,
    )


def _mix64_array(z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = z + np.uint64(_GOLDEN)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(_MIX1)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(_MIX2)
        z = z ^ (z >> np.uint64(31))
    return z


def _stream_keys(seed: int, anchors: np.ndarray):
    """Return (63-bit TS7 source key, 64-bit selector), both anchors.shape.

    Counter-based SplitMix64 over (seed, anchor, global ordinal), where the
    ordinal is np.arange(h*w).reshape(h, w) (row-major over the full matrix).
    """
    arr = np.asarray(anchors)
    h, w = arr.shape
    safe = np.where(arr >= 0, arr, 0).astype(np.uint64)
    ordinal = np.arange(h * w, dtype=np.uint64).reshape(h, w)
    with np.errstate(over="ignore"):
        base = (np.uint64(int(seed) & _MASK64) * np.uint64(_D_SEED)
                + safe * np.uint64(_D_ANCHOR)
                + ordinal * np.uint64(_D_SLOT)
                + np.uint64(_D_BASE))
        h0 = _mix64_array(base)
        h1 = _mix64_array(base ^ np.uint64(_D_SELECTOR))
    keys = (h0 >> np.uint64(1)).astype(np.int64)
    return keys, h1


@functools.lru_cache(maxsize=_CACHE_MAXSIZE)
def _recipe_for_key(key: int) -> _Recipe:
    """Bit-exact recipe of TS6 inj.inject6._recipe_for_key(key)."""
    rng = _thread_rng()
    rng.seed(_seed_words(key))
    randint = rng.randint
    uniform = rng.uniform
    # Call order is fixed by TS6 / DACAD Injector.__call__.
    length = int(randint(20, 90))
    start = int(randint(0, WINDOW_LEN - length))
    num_dims = int(randint(1, int(N_FEATURES / 10)))  # 1 or 2 for 38
    last_add: dict[int, float] = {}
    last_noise: dict[int, np.ndarray] = {}
    for _ in range(num_dims):
        ch = int(randint(0, N_FEATURES))
        randint(2, 5)
        uniform()
        trend_factor = float(rng.normal(1.0, 0.5))
        coef = -1 if uniform() < 0.5 else 1
        # The three scalar uniform() calls consume the same MT19937 stream
        # as one vector call; checked bit-exactly in the self-test.
        uniform(size=3)
        last_add[ch] = coef * trend_factor
        last_noise[ch] = rng.rand(length)
    kind = int(randint(0, _TS6_TYPES))
    channels = tuple(sorted(last_add))
    if kind == 1:
        trend_adds = tuple(last_add[ch] for ch in channels)
    else:
        trend_adds = ()
    if kind == 4:
        shape_noise = np.stack([last_noise[ch] for ch in channels])
        shape_noise.setflags(write=False)
    else:
        shape_noise = None
    return _Recipe(kind, length, start, channels, trend_adds, shape_noise)


def clear_cache() -> None:
    """Drop cached TS6 recipes (results do not change)."""
    _recipe_for_key.cache_clear()


def cache_info():
    """Return functools cache statistics of the recipe LRU."""
    return _recipe_for_key.cache_info()


def _next_attempt_key(rng: np.random.RandomState, used: set[int]) -> int:
    while True:
        key = int(rng.randint(0, _ATTEMPT_KEY_HIGH, dtype=np.int64))
        if key not in used:
            used.add(key)
            return key


def _all_same(new: np.ndarray, old: np.ndarray) -> bool:
    return bool(np.all((new == old) | (np.isnan(new) & np.isnan(old))))


def _apply_recipe(row: np.ndarray, raw_row: np.ndarray, rec: _Recipe) -> bool:
    """Apply rec to row (a copy of raw_row); return numeric change vs raw."""
    kind = rec.kind
    start = rec.start
    changed = False
    if kind == 1:
        for ch, add in zip(rec.channels, rec.trend_adds):
            old = row[start:, ch]
            new = old + add
            if not changed and not _all_same(new, old):
                changed = True
            row[start:, ch] = new
    elif kind == 2:
        end = min(start + 3, WINDOW_LEN)
        for ch in rec.channels:
            old = row[start:end, ch]
            new = old * 5.0
            if not changed and not _all_same(new, old):
                changed = True
            row[start:end, ch] = new
    elif kind == 3:
        end = min(start + 5, WINDOW_LEN)
        for ch in rec.channels:
            old = row[start:end, ch]
            new = old * 2.0
            if not changed and not _all_same(new, old):
                changed = True
            row[start:end, ch] = new
    elif kind == 4:
        end = start + rec.length
        for j, ch in enumerate(rec.channels):
            old = row[start:end, ch]
            new = raw_row[start, ch] + rec.shape_noise[j] * 0.1
            if not changed and not _all_same(new, old):
                changed = True
            row[start:end, ch] = new
    else:  # pragma: no cover - callers never apply seasonal recipes
        raise ValueError(f"unexpected recipe kind {kind!r}")
    return changed


def _inject_chunk(rows, raw_view, anchor_idx, source_keys, active, retry_rng):
    """TS7 edit7.make logic on raw windows, writing accepted edits in rows.

    rows        : writable float64 [B, 100, 38], initially copies of raw_view
                  at anchor_idx.
    raw_view    : raw float64 window view [N, 100, 38].
    anchor_idx  : int64 [B] window starts (valid for active rows).
    source_keys : int64 [B] TS7 source seeds.
    active      : bool [B]; inactive rows are ignored.
    retry_rng   : reusable RandomState (re-seeded per row that retries).

    Returns (valid, kind, retries, seasonal, selected_channels, extended,
    extra_retries).  For invalid active rows the row is restored to raw.
    The first 10 no-change redraws are a direct port of TS7 inject/edit7.py,
    including its local retry stream; finite windows then continue the same
    stream beyond the TS7 cap until changed.
    """
    n = rows.shape[0]
    valid = np.zeros(n, dtype=bool)
    kind = np.zeros(n, dtype=np.int64)
    retries = np.zeros(n, dtype=np.int64)
    seasonal = np.zeros(n, dtype=np.int64)
    selected = np.zeros(n, dtype=np.int64)
    extended = np.zeros(n, dtype=bool)
    extra = np.zeros(n, dtype=np.int64)
    for j in np.flatnonzero(active):
        source = int(source_keys[j])
        raw_row = raw_view[int(anchor_idx[j])]
        row = rows[j]
        rec = _recipe_for_key(source)
        season = 0
        retry_started = False
        used: set[int] = set()
        if rec.kind == 0:
            retry_rng.seed(_seed_words(source))
            used = {source}
            retry_started = True
            season = 1
            while True:
                attempt = _next_attempt_key(retry_rng, used)
                rec = _recipe_for_key(attempt)
                if rec.kind != 0:
                    break
                season += 1
        changed = _apply_recipe(row, raw_row, rec)
        failures = 0
        while not changed:
            row[:] = raw_row
            if failures >= MAX_RETRIES:
                # TS7 edit7.make would mark the row invalid here.  TS19
                # guarantees a triplet for every finite raw window by
                # continuing the same local retry stream beyond its cap.
                # Non-finite windows can remain numerically unchanged and
                # are left invalid / zeroed instead of looping forever.
                if not np.isfinite(raw_row).all():
                    break
                extended[j] = True
                extra[j] += 1
            failures += 1
            if not retry_started:
                retry_rng.seed(_seed_words(source))
                used = {source}
                retry_started = True
            while True:
                attempt = _next_attempt_key(retry_rng, used)
                rec = _recipe_for_key(attempt)
                if rec.kind != 0:
                    break
                season += 1
            changed = _apply_recipe(row, raw_row, rec)
        seasonal[j] = season
        kind[j] = rec.kind
        if changed:
            valid[j] = True
            retries[j] = failures
            selected[j] = len(rec.channels)
        else:
            retries[j] = MAX_RETRIES
    return valid, kind, retries, seasonal, selected, extended, extra


def _raw_statistics(seq: np.ndarray):
    """Exact float64 preprocessing of TS6 raw6.RawInjection."""
    a = np.asarray(seq).astype(np.float64)
    q = np.quantile(a, [0.01, 0.99], axis=0)
    w = np.clip(a, q[0], q[1])
    st = w.std(0)
    raw_sd = a.std(0)
    mu = np.where(st > 1e-8, w.mean(0), a.mean(0))
    sd = np.where(st > 1e-8, st, np.where(raw_sd > 1e-8, raw_sd, 0.0))
    return a, mu, sd


def _validate_inputs(x, anchors, seed):
    if not isinstance(x, np.ndarray):
        raise TypeError("x must be a numpy.ndarray")
    if x.ndim != 2 or x.shape[1] != N_FEATURES:
        raise ValueError(f"x must have shape (N+100, 38), got {x.shape}")
    if x.shape[0] < WINDOW_LEN:
        raise ValueError(f"x must have at least 100 rows, got {x.shape[0]}")
    if x.dtype.kind not in "fiu":
        raise TypeError(f"x must be a real numeric array, got {x.dtype}")
    if not isinstance(anchors, np.ndarray):
        raise TypeError("anchors must be a numpy.ndarray")
    if anchors.ndim != 2:
        raise ValueError(f"anchors must be two-dimensional, got {anchors.shape}")
    if anchors.dtype.kind not in "iu":
        raise TypeError(f"anchors must be an integer array, got {anchors.dtype}")
    if anchors.dtype.kind == "u" and anchors.size and int(anchors.max()) > np.iinfo(np.int64).max:
        raise ValueError("anchors must fit int64")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    seed_int = int(seed)
    if seed_int < 0:
        raise ValueError("seed must be non-negative")
    return seed_int


def build(x, anchors, seed):
    """Build TS19 target triplets: (pos, neg_standardised, stats_jsonable)."""
    seed_int = _validate_inputs(x, anchors, seed)
    anchors64 = np.asarray(anchors).astype(np.int64, copy=True)
    h, w = anchors64.shape
    flat_anchor = anchors64.ravel()
    n_total = flat_anchor.size
    n_win = int(x.shape[0]) - WINDOW_LEN

    neg = np.zeros((h, w, WINDOW_LEN, N_FEATURES), dtype=np.float32)
    pos_flat = np.full(n_total, -1, dtype=np.int64)
    if n_total == 0:
        stats = {
            "version": "TS19-trip-v1", "seed": seed_int,
            "sequence_length": int(x.shape[0]), "windows": int(n_win),
            "anchors_shape": [int(h), int(w)], "window_len": WINDOW_LEN,
            "n_features": N_FEATURES, "total": 0, "valid": 0, "invalid": 0,
            "invalid_anchor": 0, "invalid_positive": 0, "invalid_edit": 0,
            "invalid_rows_zeroed": True,
            "positive_abs_offset_counts": [0] * 11,
            "kind_counts_1_to_4": [0] * NUM_TYPES,
            "retry_histogram_0_to_10_valid": [0] * (MAX_RETRIES + 1),
            "selected_channels_1_to_2": [0, 0],
            "seasonal_redraws": 0, "max_retries": MAX_RETRIES,
            "extended_valid": 0, "extended_redraws_total": 0,
            "extended_policy": "finite windows redraw beyond the TS7 10-retry cap until valid",
            "valid_mask": np.zeros((h, w), dtype=bool).tolist(),
        }
        return pos_flat.reshape(h, w), neg, stats

    a, mu, sd = _raw_statistics(x)
    # Same view/layout as raw6.RawInjection.x: starts 0 .. N-1 (T-100 rows).
    win_view = np.moveaxis(
        np.lib.stride_tricks.sliding_window_view(a, WINDOW_LEN, axis=0),
        -1, 1,
    )[:-1]
    anchor_ok = (flat_anchor >= 0) & (flat_anchor < n_win)
    key2d, sel2d = _stream_keys(seed_int, anchors64)
    keys_flat = key2d.ravel()
    sel_flat = sel2d.ravel()

    # Positive: u in {1..10}, pid=abs(anchor-u); redraw self / out-of-range.
    if n_win >= 2 and anchor_ok.any():
        ai = flat_anchor[anchor_ok]
        u = np.arange(1, 11, dtype=np.int64)[None, :]
        pids = np.abs(ai[:, None] - u)
        ok = (pids != ai[:, None]) & (pids >= 0) & (pids < n_win)
        cnt = ok.sum(axis=1)
        good = cnt > 0
        if good.any():
            dst = np.flatnonzero(anchor_ok)[good]
            sel = sel_flat[dst]
            k = (sel % cnt[good].astype(np.uint64)).astype(np.int64)
            ok_good = ok[good]
            cum = np.cumsum(ok_good, axis=1)
            rows = np.arange(k.size)
            col = np.argmax((cum > k[:, None]) & ok_good, axis=1)
            pos_flat[dst] = pids[good][rows, col]
    pos_before_edit = pos_flat.copy()

    kind_counts = np.zeros(NUM_TYPES + 1, dtype=np.int64)
    retry_hist = np.zeros(MAX_RETRIES + 1, dtype=np.int64)
    chan_hist = np.zeros(3, dtype=np.int64)
    seasonal_total = 0
    extended_valid = 0
    extended_redraws = 0
    retry_rng = np.random.RandomState(0)
    neg_flat = neg.reshape(n_total, WINDOW_LEN, N_FEATURES)
    chunk = 2048
    sd_positive = sd > 0
    zero_sd = ~sd_positive
    for start in range(0, n_total, chunk):
        stop = min(start + chunk, n_total)
        pos_chunk = pos_flat[start:stop]
        active = pos_chunk >= 0
        if n_win == 0 or not active.any():
            continue
        anchor_chunk = flat_anchor[start:stop]
        clip_idx = np.clip(anchor_chunk, 0, n_win - 1)
        # Advanced indexing makes a writable copy of the raw windows.
        rows = np.asarray(win_view[clip_idx], dtype=np.float64)
        valid_meta, kinds, retries, seasonal, selected, extended, extra = _inject_chunk(
            rows, win_view, anchor_chunk, keys_flat[start:stop], active, retry_rng)
        pos_chunk[active & ~valid_meta] = -1
        final_valid = pos_chunk >= 0
        if valid_meta.any():
            kind_counts += np.bincount(
                kinds[valid_meta], minlength=NUM_TYPES + 1).astype(np.int64)
            retry_hist += np.bincount(
                np.minimum(retries[valid_meta], MAX_RETRIES),
                minlength=MAX_RETRIES + 1).astype(np.int64)
            chan_hist += np.bincount(
                selected[valid_meta], minlength=3).astype(np.int64)
            extended_valid += int((extended & valid_meta).sum())
            extended_redraws += int(extra[valid_meta].sum())
        seasonal_total += int(seasonal[active].sum())
        # Standardise exactly like raw6.RawInjection.norm(keep), in place.
        rows -= mu
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            np.divide(rows, sd, out=rows, where=sd_positive[None, None, :])
        if zero_sd.any():
            rows[:, :, zero_sd] = 0.0
        # Any invalid / out-of-range sample is an exact all-zero window.
        rows[~final_valid] = 0.0
        neg_flat[start:stop] = rows.astype(np.float32)

    valid_mask = pos_flat >= 0
    invalid_anchor = int((~anchor_ok).sum())
    invalid_positive = int((anchor_ok & (pos_before_edit < 0)).sum())
    invalid_edit = int(((pos_before_edit >= 0) & ~valid_mask).sum())
    invalid_total = int((~valid_mask).sum())
    if invalid_total != invalid_anchor + invalid_positive + invalid_edit:  # pragma: no cover
        raise AssertionError("invalid sample accounting mismatch")
    if valid_mask.any():
        offsets = np.abs(flat_anchor[valid_mask] - pos_flat[valid_mask])
        pos_hist = np.bincount(offsets, minlength=11).tolist()
    else:
        pos_hist = [0] * 11

    stats = {
        "version": "TS19-trip-v1",
        "seed": seed_int,
        "sequence_length": int(x.shape[0]),
        "windows": int(n_win),
        "anchors_shape": [int(h), int(w)],
        "window_len": WINDOW_LEN,
        "n_features": N_FEATURES,
        "total": int(n_total),
        "valid": int(valid_mask.sum()),
        "invalid": invalid_total,
        "invalid_anchor": invalid_anchor,
        "invalid_positive": invalid_positive,
        "invalid_edit": invalid_edit,
        "invalid_rows_zeroed": True,
        "valid_mask": valid_mask.reshape(h, w).tolist(),
        "positive_abs_offset_counts": pos_hist,
        "kind_counts_1_to_4": [int(v) for v in kind_counts[1:]],
        "retry_histogram_0_to_10_valid": [int(v) for v in retry_hist],
        "selected_channels_1_to_2": [int(v) for v in chan_hist[1:3]],
        "seasonal_redraws": int(seasonal_total),
        "max_retries": MAX_RETRIES,
        "extended_valid": int(extended_valid),
        "extended_redraws_total": int(extended_redraws),
        "extended_policy": "finite windows redraw beyond the TS7 10-retry cap until valid",
    }
    return pos_flat.reshape(h, w), neg, stats

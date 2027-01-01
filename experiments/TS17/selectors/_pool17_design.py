"""TS12 design: label-free A-stage replacement plus label-aware B/C ablations.

Public entry point
------------------
build(machine, seed, p, key, pools, u, y=None, sig=None)
    -> (streams, extras, tables)

The module is deliberately pure with respect to the filesystem and network:
it never opens labels, historical metrics, TS11 result files, or the network.
The caller supplies the frozen TS11 objects (p, key, pools, u and optionally
window labels y and the TS11 signals.npz mapping sig).

Design summary (frozen, deterministic)
--------------------------------------
* N = len(p).  order = lexsort((start, key, p)); L is the first n40 starts and
  Q is the last n40 starts, n40 = floor(0.4*N).  L and Q are kept sorted by
  start.  The TS11 L in pools['L'] is checked against this reconstruction.
* stratum[start] = floor(rank0[start] * 50 / N), where rank0 is the position
  in order.  This is the 50-layer (2% per layer) stratum used by Qmatch and C.
* For S in {'TPV', 'TP'}: target_S = pool_S[floor(u * len(pool_S))].
  A = pool_S - L.  Positions whose target is in L are never changed.
* A-stage groups (r = 1,2,3):
    <S>_S            original TS11 replay (unchanged)
    <S>_L0_<r>       every original-A occurrence independently backfilled
                     from L with replacement (the same table is used by B)
    <S>_U_<r>        all distinct starts in A are mapped one-to-one in a
                     fixed random-key order to distinct starts outside L
    <S>_Qrand_<r>    same, candidates drawn without replacement from Q
    <S>_Qmatch_<r>   same, within each 50-layer stratum; candidates are Q
                     starts in that stratum (without replacement)
  For U/Qrand/Qmatch a repeated A start anywhere in the 200*128 stream uses
  the same mapping and all draws are retained.  Candidates may coincide with
  the original A window; if so that occurrence is unchanged.
* All random material for (machine, seed, S, r) is derived by PCG64 from a
  SHA-256 SeedSequence of canonical JSON parts.  The map_key for A is shared
  by U/Qrand/Qmatch for the same (machine, seed, S, r); the L0 table is shared
  between A and B.  Different r use independent material.  No random state is
  read from or written to global numpy RNGs.
* Fixed TS11 reference indices (TS3/TS7 u_ref_idx) are reconstructed from
  (machine, seed, N) by replaying the TS3 sampling RNG and stored in extras.

B-stage (only when y is provided)
--------------------------------
Labels are window-level TS11 labels y in {0,1}.  Only original-A positions are
split into true normal N (y==0) and true anomaly X (y==1); original L positions
stay untouched and sampling counts are never renormalised.  B reuses the exact
L0 backfill table from A.
    code 10 = <S>_N_<r>  keep N only (replace X by L0 backfill)
    code 01 = <S>_X_<r>  keep X only (replace N by L0 backfill)
    code 00 = <S>_L0_<r> (reused; not duplicated in streams)
    code 11 = <S>_S      (reused; not duplicated in streams)
If a class has no exposure in the A positions, the corresponding stream is
returned as an alias (same ndarray) of the equivalent 00/11 stream and the
empty-class exposure is recorded in b_summary/b_exposure.

C-stage (only when y and sig are provided; one set per machine/seed)
--------------------------------------------------------------------
Within Q and each 2% stratum, true normals and true anomalies are each sorted
by (p, key, start) and paired by the two-pointer rule: if |p_N-p_X| <= 0.01
pair and advance both, otherwise advance the smaller p.  No replacements, no
condition relaxation.  Pair ids are assigned by increasing stratum and then
by the two-pointer order inside that stratum.
If h > 0, the virtual pool is L sorted by start followed by pair ids 0..h-1.
The shared TS11 uniform stream u maps into this virtual pool.  At L positions
all three groups use the L window; at pair positions:
    CN = paired normal window
    CX = paired anomaly window
    CL = independent uniform draw from L with replacement
All three groups share the same virtual-pool mapping and reference stream.
If h == 0, CN/CX/CL are equivalent L-mapped streams and all pair diagnostics
are recorded as None (NA) without relaxing the threshold.
sig is used only after pairing/streams are sealed for the post-hoc ZeroP/P
normal-selection diagnostics and EventId concentration diagnostics.

Returned objects
----------------
streams : dict[str, np.ndarray]  group -> int64[200,128] actual target starts
extras  : dict[str, np.ndarray]  everything suitable for np.savez_compressed:
          ref_indices, order, rank0, strata, L, Q, pool__<S>, A__<S>,
          source__<S> (1=A,0=L), mapkey__<S>__r<r>,
          backfill__<S>__r<r> (L0 draws at original-A positions, -1 elsewhere),
          map__<S>__<U|Qrand|Qmatch>__r<r> ([original_A, mapped, stratum]),
          c__pair_normal/anomaly/stratum/absdiff/signed_diff,
          c__virtual_index, c__cl_backfill (independent CL L draws at pair
          positions, -1 at virtual-L positions), and meta (JSON scalar).
tables  : dict[str, list[dict]] compact sampling/matching diagnostics.  Every
          row carries machine and seed; NA is represented by None, never NaN.
          No per-window table is emitted.  'a_summary', 'a_qmatch_strata',
          'a_blocks', 'replay', 'groups', 'random_streams', 'b_exposure',
          'b_summary', 'b_reuse', 'c_summary', 'c_strata', 'c_signals',
          'c_contrasts', 'a_contrasts', 'b_contrasts', and 'aliases' are the
          table names (B/C tables appear only when requested).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCHEMA = 'ts12-design-v1'
STEPS = 200
BATCH = 128
LAYERS = 50
DIFF_LIMIT = 0.01
INSUFFICIENT_RATE = 0.01
S_NAMES: Tuple[str, ...] = ('TPV', 'TP')
A_VARIANTS: Tuple[str, ...] = ('L0', 'U', 'Qrand', 'Qmatch')
REPEATS: Tuple[int, ...] = (1, 2, 3)
BLOCK_SIZE = 1000


# ---------------------------------------------------------------------------
# small deterministic/validation helpers
# ---------------------------------------------------------------------------

def _arr_sha(arr: Any) -> str:
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()


def _str_sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _rng(*parts: Any) -> Tuple[np.random.Generator, str]:
    """PCG64 stream keyed by canonical JSON of (schema, *parts)."""
    payload = 'TS12|' + SCHEMA + '|' + json.dumps(
        [str(p) for p in parts], ensure_ascii=False, separators=(',', ':'))
    raw = payload.encode('utf-8')
    digest = hashlib.sha256(raw).digest()
    seed_seq = np.random.SeedSequence(
        [int.from_bytes(digest[i:i + 4], 'little') for i in range(0, 32, 4)])
    return np.random.Generator(np.random.PCG64(seed_seq)), hashlib.sha256(raw).hexdigest()


def _vec_float(name: str, value: Any, n: Optional[int] = None) -> np.ndarray:
    if np.iscomplexobj(value):
        raise TypeError('%s must be real' % name)
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError('%s must be convertible to float64' % name) from exc
    if arr.ndim != 1:
        raise ValueError('%s must be one-dimensional' % name)
    if n is not None and int(arr.size) != int(n):
        raise ValueError('%s length %d != N=%d' % (name, arr.size, n))
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError('%s contains NaN or Inf' % name)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _pool(name: str, value: Any, n: int) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError('%s must be a one-dimensional index array' % name)
    if raw.size == 0:
        return np.empty(0, dtype=np.int64)
    if raw.dtype.kind in 'iu':
        arr = raw.astype(np.int64, copy=False)
    elif raw.dtype.kind == 'f':
        if not bool(np.all(np.isfinite(raw))) or not bool(np.all(raw == np.floor(raw))):
            raise TypeError('%s must contain integer starts' % name)
        arr = raw.astype(np.int64)
    else:
        raise TypeError('%s must contain integer starts' % name)
    if int(arr.min()) < 0 or int(arr.max()) >= int(n):
        raise ValueError('%s contains out-of-range starts' % name)
    # TS11 stores sorted unique starts.  Normalising here is idempotent for a
    # valid TS11 pool and keeps replay deterministic for array/list inputs.
    return np.unique(arr).astype(np.int64, copy=False)


def _labels(value: Any, n: int) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1 or int(arr.size) != int(n):
        raise ValueError('y must be one-dimensional with length N=%d' % n)
    if arr.dtype.kind == 'b':
        out = arr.astype(np.int64)
    elif arr.dtype.kind in 'iu':
        out = arr.astype(np.int64)
    elif arr.dtype.kind == 'f':
        if not bool(np.all(np.isfinite(arr))) or not bool(np.all((arr == 0) | (arr == 1))):
            raise ValueError('y must contain only 0/1 window labels')
        out = arr.astype(np.int64)
    else:
        raise ValueError('y must contain only 0/1 window labels')
    if not bool(np.all((out == 0) | (out == 1))):
        raise ValueError('y must contain only 0/1 window labels')
    return np.ascontiguousarray(out, dtype=np.int64)


def _uniform(value: Any) -> np.ndarray:
    arr = np.asarray(value)
    if np.iscomplexobj(arr):
        raise TypeError('u must be real')
    try:
        arr = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError('u must be convertible to float64') from exc
    if arr.shape != (STEPS, BATCH):
        raise ValueError('u must have shape (%d,%d), got %r' % (STEPS, BATCH, (arr.shape,)))
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError('u contains NaN or Inf')
    if bool(np.any(arr < 0.0)) or bool(np.any(arr >= 1.0)):
        raise ValueError('u must lie in [0,1)')
    return np.ascontiguousarray(arr, dtype=np.float64)


def _optional_signal(sig: Any, name: str, n: int, kind: str = 'float') -> Optional[np.ndarray]:
    if sig is None:
        return None
    try:
        raw = sig[name]
    except (KeyError, IndexError, TypeError):
        return None
    arr = np.asarray(raw)
    if arr.ndim != 1 or int(arr.size) != int(n):
        raise ValueError('sig[%s] must be one-dimensional with length N=%d' % (name, n))
    if kind == 'int':
        if arr.dtype.kind not in 'iu':
            if arr.dtype.kind == 'f' and bool(np.all(np.isfinite(arr))) and bool(np.all(arr == np.floor(arr))):
                arr = arr.astype(np.int64)
            else:
                raise TypeError('sig[%s] must contain integer event ids' % name)
        return np.ascontiguousarray(arr, dtype=np.int64)
    if np.iscomplexobj(arr):
        raise TypeError('sig[%s] must be real' % name)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _ts11_reference_indices(machine: str, seed: int, n: int) -> np.ndarray:
    """Replay TS3/TS7/TS11 fixed reference alignment indices (u_ref_idx)."""
    if n <= 0:
        return np.empty((STEPS, BATCH), dtype=np.int64)
    material = ('ts3-sampling-v1|%s|%d' % (machine, int(seed))).encode('utf-8')
    digest = hashlib.sha256(material).digest()
    seed_seq = np.random.SeedSequence(
        [int.from_bytes(digest[i:i + 4], 'little') for i in range(0, 32, 4)])
    rng = np.random.default_rng(np.random.PCG64(seed_seq))
    # Order matters: it is exactly TS3 build_sampling's consumption order.
    R, RB, K, C = 500, 128, 10, 3
    rng.integers(0, n, size=(R, RB), dtype=np.int32)
    rng.random((R, RB, K), dtype=np.float32)
    rng.random((n, K), dtype=np.float32)
    rng.integers(0, n, size=(STEPS, BATCH), dtype=np.int32)
    ref = rng.integers(0, n, size=(STEPS, BATCH), dtype=np.int32)
    return np.ascontiguousarray(ref, dtype=np.int64)


def _map_pool(u: np.ndarray, pool: np.ndarray) -> np.ndarray:
    if int(pool.size) == 0:
        raise ValueError('cannot map a uniform stream into an empty pool')
    idx = np.floor(u * float(pool.size)).astype(np.int64)
    if bool(np.any(idx < 0)) or bool(np.any(idx >= int(pool.size))):
        raise RuntimeError('uniform mapping produced an out-of-range pool index')
    return np.ascontiguousarray(pool[idx], dtype=np.int64)


def _ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(np.asarray(a, dtype=np.float64).reshape(-1))
    b = np.sort(np.asarray(b, dtype=np.float64).reshape(-1))
    if a.size == 0 or b.size == 0:
        return float('nan')
    vals = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, vals, side='right') / float(a.size)
    cdf_b = np.searchsorted(b, vals, side='right') / float(b.size)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _stats_p(p: np.ndarray, stream: np.ndarray, target: np.ndarray,
             strata: np.ndarray) -> Dict[str, Any]:
    sv = p[stream].reshape(-1)
    tv = p[target].reshape(-1)
    q = np.quantile(sv, [0.05, 0.5, 0.95]) if sv.size else np.array([np.nan] * 3)
    if sv.size and tv.size:
        ca = np.bincount(strata[stream].reshape(-1), minlength=LAYERS).astype(np.float64)
        cb = np.bincount(strata[target].reshape(-1), minlength=LAYERS).astype(np.float64)
        ca /= float(sv.size)
        cb /= float(tv.size)
        tv_dist = float(0.5 * np.abs(ca - cb).sum())
        ks = _ks_stat(sv, tv)
        mean_vs = float(sv.mean() - tv.mean())
        shift = np.abs(sv - tv)
        mean_abs_shift = float(shift.mean())
        max_abs_shift = float(shift.max())
    else:
        tv_dist = None
        ks = None
        mean_vs = None
        mean_abs_shift = None
        max_abs_shift = None
    return dict(
        p_mean=float(sv.mean()) if sv.size else None,
        p_std=float(sv.std()) if sv.size else None,
        p_q05=float(q[0]) if sv.size else None,
        p_q50=float(q[1]) if sv.size else None,
        p_q95=float(q[2]) if sv.size else None,
        p_mean_vs_S=mean_vs,
        p_stratum_tv_vs_S=tv_dist,
        p_ks_vs_S=ks,
        p_mean_abs_shift_vs_S=mean_abs_shift,
        p_max_abs_shift_vs_S=max_abs_shift,
    )


def _insufficient_reason(a_draws: int, changed_occ: int,
                         replacement_rate: Optional[float]) -> Tuple[bool, str]:
    if a_draws == 0:
        return True, 'no_A_exposure'
    if changed_occ == 0:
        return True, 'no_windows_changed'
    if replacement_rate is not None and replacement_rate < INSUFFICIENT_RATE:
        return True, 'replacement_rate_below_0.01'
    return False, ''


def _replace_stream(target: np.ndarray, mask_a: np.ndarray, L: np.ndarray,
                    Q: np.ndarray, outside_L: np.ndarray,
                    q_by_stratum: List[np.ndarray], strata: np.ndarray,
                    map_key: np.ndarray, variant: str,
                    rng: np.random.Generator,
                    a_pool: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build one A-stage mapped stream with one global mapping table for A."""
    # All distinct starts in A, in the fixed random-key order (start breaks ties).
    aw = np.asarray(a_pool, dtype=np.int64).reshape(-1)
    aw = aw[np.lexsort((aw, map_key[aw]))]
    k = int(aw.size)
    assigned: List[Tuple[int, int]] = []
    if variant == 'U':
        cand = outside_L
        if k > int(cand.size):
            raise RuntimeError('U candidate pool is too small')
        rk = rng.random(int(cand.size), dtype=np.float64)
        chosen = cand[np.lexsort((cand, rk))[:k]]
        assigned = [(int(w), int(c)) for w, c in zip(aw, chosen)]
    elif variant == 'Qrand':
        cand = Q
        if k > int(cand.size):
            raise RuntimeError('Qrand candidate pool is too small')
        rk = rng.random(int(cand.size), dtype=np.float64)
        chosen = cand[np.lexsort((cand, rk))[:k]]
        assigned = [(int(w), int(c)) for w, c in zip(aw, chosen)]
    elif variant == 'Qmatch':
        for c in np.unique(strata[aw]):
            ci = int(c)
            ac = aw[strata[aw] == ci]
            qc = q_by_stratum[ci]
            if int(ac.size) > int(qc.size):
                raise RuntimeError('Qmatch stratum candidate pool is too small')
            rk = rng.random(int(qc.size), dtype=np.float64)
            chosen = qc[np.lexsort((qc, rk))[:int(ac.size)]]
            assigned.extend((int(w), int(cv)) for w, cv in zip(ac, chosen))
    else:
        raise ValueError('unknown A variant %r' % variant)
    if len(assigned) != k:
        raise RuntimeError('replacement mapping did not cover all distinct A starts')
    pair_map: Dict[int, int] = {}
    rows: List[Tuple[int, int, int]] = []
    for w, c in assigned:
        pair_map[w] = c
        rows.append((int(w), int(c), int(strata[w])))
    stream = target.copy()
    for t in range(STEPS):
        mrow = mask_a[t]
        if not bool(np.any(mrow)):
            continue
        pos = np.flatnonzero(mrow)
        vals = target[t, pos]
        mapped = np.fromiter((pair_map[int(v)] for v in vals),
                             dtype=np.int64, count=int(vals.size))
        stream[t, pos] = mapped
    map_arr = np.asarray(rows, dtype=np.int64).reshape(-1, 3)
    return np.ascontiguousarray(stream, dtype=np.int64), map_arr


def _a_summary_row(machine: str, seed: int, S: str, variant: str, r: int,
                   group: str, target: np.ndarray, stream: np.ndarray,
                   mask_a: np.ndarray, p: np.ndarray, strata: np.ndarray,
                   n: int, pool_size: int, L: np.ndarray, A_size: int,
                   map_pairs: Optional[int], a_batch_distinct: int) -> Dict[str, Any]:
    draws = int(stream.size)
    distinct_targets = int(np.unique(stream).size)
    a_mask = mask_a
    l_mask = ~a_mask
    a_draws = int(np.count_nonzero(a_mask))
    l_draws = int(np.count_nonzero(l_mask))
    changed = a_mask & (stream != target)
    changed_occ = int(np.count_nonzero(changed))
    replacement_rate = (float(changed_occ) / float(a_draws)) if a_draws > 0 else None
    a_original = target[a_mask]
    changed_windows = target[changed]
    stats = _stats_p(p, stream, target, strata)
    block_ids = stream // BLOCK_SIZE
    s_block_ids = target // BLOCK_SIZE
    blocks_total = ((n - 1) // BLOCK_SIZE + 1) if n > 0 else 0
    blocks_covered = int(np.unique(block_ids).size)
    bset = set(np.unique(block_ids).tolist())
    sset = set(np.unique(s_block_ids).tolist())
    insufficient, reason = _insufficient_reason(a_draws, changed_occ, replacement_rate)
    row: Dict[str, Any] = dict(
        machine=machine, seed=int(seed), S=S, variant=variant,
        repeat=int(r), group=group, base_group='%s_S' % S,
        pool_size=int(pool_size), L_size=int(L.size), A_size=int(A_size),
        draws=draws, distinct_targets=distinct_targets,
        L_draws=l_draws, A_draws=a_draws,
        L_draw_share=float(l_draws) / float(draws) if draws else None,
        A_draw_share=float(a_draws) / float(draws) if draws else None,
        A_distinct_original=int(np.unique(a_original).size) if a_original.size else 0,
        A_distinct_per_batch_sum=int(a_batch_distinct),
        mapping_pairs=None if map_pairs is None else int(map_pairs),
        changed_occurrences=changed_occ,
        replacement_rate=replacement_rate,
        changed_distinct_original=int(np.unique(changed_windows).size) if changed_windows.size else 0,
        control_insufficient=bool(insufficient),
        insufficient_reason=reason,
        blocks_total=int(blocks_total),
        blocks_covered=blocks_covered,
        block_coverage_rate=(float(blocks_covered) / float(blocks_total)) if blocks_total else None,
        blocks_new_vs_S=int(len(bset - sset)),
        blocks_missing_vs_S=int(len(sset - bset)),
        note='planned contrast; replacement streams are sealed before labels/scores',
    )
    row.update(stats)
    return row


def _win_rows(sig: Any, n: int, pair_normal: np.ndarray,
              pair_anomaly: np.ndarray, p: np.ndarray, machine: str,
              seed: int, h: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    specs = [
        ('ZeroP', 'low', 'ZeroP'),
        ('P', 'low', 'P'),
        ('P', 'high', 'P'),
        ('p_original', 'low', '__p__'),
    ]
    for label, direction, key in specs:
        if key == '__p__':
            vec = p
            available = True
        else:
            vec = _optional_signal(sig, key, n, 'float')
            available = vec is not None
        if not available:
            rows.append(dict(
                machine=machine, seed=int(seed), signal=label,
                direction=direction, valid_pairs=0, missing_pairs=int(h),
                strict_normal_wins=0, strict_anomaly_wins=0, ties=0,
                normal_selected_rate=None, posthoc_only=True,
                note='signal_missing'))
            continue
        if h == 0:
            rows.append(dict(
                machine=machine, seed=int(seed), signal=label,
                direction=direction, valid_pairs=0, missing_pairs=0,
                strict_normal_wins=0, strict_anomaly_wins=0, ties=0,
                normal_selected_rate=None, posthoc_only=True,
                note='no_pairs'))
            continue
        vn = vec[pair_normal]
        vx = vec[pair_anomaly]
        valid = np.isfinite(vn) & np.isfinite(vx)
        vp = int(np.count_nonzero(valid))
        if vp == 0:
            rows.append(dict(
                machine=machine, seed=int(seed), signal=label,
                direction=direction, valid_pairs=0,
                missing_pairs=int(h), strict_normal_wins=0,
                strict_anomaly_wins=0, ties=0,
                normal_selected_rate=None, posthoc_only=True,
                note='all_pairs_missing'))
            continue
        a = vn[valid]
        b = vx[valid]
        if direction == 'low':
            nw = int(np.count_nonzero(a < b))
            aw = int(np.count_nonzero(a > b))
        else:
            nw = int(np.count_nonzero(a > b))
            aw = int(np.count_nonzero(a < b))
        ties = int(np.count_nonzero(a == b))
        rate = (float(nw) + 0.5 * float(ties)) / float(vp)
        rows.append(dict(
            machine=machine, seed=int(seed), signal=label,
            direction=direction, valid_pairs=vp,
            missing_pairs=int(h - vp), strict_normal_wins=nw,
            strict_anomaly_wins=aw, ties=ties,
            normal_selected_rate=float(rate), posthoc_only=True,
            note='post-hoc diagnostic only; never used for pairing or selection'))
    return rows


# ---------------------------------------------------------------------------
# public build
# ---------------------------------------------------------------------------

def build(machine: str, seed: int, p: Any, key: Any, pools: Any, u: Any,
          y: Any = None, sig: Any = None) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, List[Dict[str, Any]]]]:
    machine = str(machine)
    if not machine:
        raise ValueError('machine must be a non-empty string')
    seed = int(seed)

    p_arr = _vec_float('p', p)
    n = int(p_arr.size)
    key_arr = _vec_float('key', key, n)
    if n < 3:
        raise ValueError('N must be at least 3 so that L and Q are non-empty')
    u_arr = _uniform(u)

    if not hasattr(pools, '__getitem__'):
        raise TypeError('pools must be a mapping or npz archive')
    for required in ('L', 'TPV', 'TP'):
        try:
            pools[required]
        except (KeyError, IndexError, TypeError) as exc:
            raise KeyError('pools is missing required key %r' % required) from exc

    # Frozen TS11 ordering and 50-layer strata.
    idx = np.arange(n, dtype=np.int64)
    order = np.ascontiguousarray(np.lexsort((idx, key_arr, p_arr)), dtype=np.int64)
    rank0 = np.empty(n, dtype=np.int64)
    rank0[order] = idx
    strata = np.ascontiguousarray((rank0 * LAYERS) // n, dtype=np.int64)
    n40 = (40 * n) // 100
    L = np.sort(order[:n40]).astype(np.int64, copy=False)
    Q = np.sort(order[n - n40:]).astype(np.int64, copy=False)
    L = np.ascontiguousarray(L, dtype=np.int64)
    Q = np.ascontiguousarray(Q, dtype=np.int64)
    nL = int(L.size)
    if nL <= 0:
        raise ValueError('L is empty for N=%d' % n)
    L_ts11 = _pool('pools[L]', pools['L'], n)
    if not np.array_equal(L_ts11, L):
        raise ValueError('TS11 L replay mismatch: pools[L] differs from floor-40%% L under (p,key,start)')
    outside_L = np.setdiff1d(idx, L, assume_unique=False).astype(np.int64)

    target_S: Dict[str, np.ndarray] = {}
    maskA: Dict[str, np.ndarray] = {}
    A_pool: Dict[str, np.ndarray] = {}
    S_pool: Dict[str, np.ndarray] = {}
    for S in S_NAMES:
        sp = _pool('pools[%s]' % S, pools[S], n)
        if not bool(np.all(np.isin(L, sp))):
            raise ValueError('TS11 pool %s does not contain L' % S)
        arr_a = np.setdiff1d(sp, L, assume_unique=False).astype(np.int64)
        if arr_a.size and not bool(np.all(np.isin(arr_a, Q))):
            raise ValueError('TS11 new set %s-L is not a subset of Q' % S)
        if not np.array_equal(np.union1d(L, arr_a), sp):
            raise ValueError('TS11 pool %s is not L union (S-L)' % S)
        target = _map_pool(u_arr, sp)
        in_l = np.isin(target, L)
        mA = ~in_l
        if not np.array_equal(mA, np.isin(target, arr_a)):
            raise RuntimeError('target start is neither in L nor in S-L')
        S_pool[S] = sp
        A_pool[S] = arr_a
        target_S[S] = target
        maskA[S] = np.ascontiguousarray(mA, dtype=bool)

    ref_indices = _ts11_reference_indices(machine, seed, n)
    if ref_indices.shape != (STEPS, BATCH) or bool(np.any(ref_indices < 0)) or bool(np.any(ref_indices >= n)):
        raise RuntimeError('TS11 reference replay produced out-of-range indices')

    q_by_stratum = [Q[strata[Q] == c].astype(np.int64, copy=False) for c in range(LAYERS)]
    blocks_total = ((n - 1) // BLOCK_SIZE + 1) if n > 0 else 0
    p_sha = _arr_sha(p_arr)
    key_sha = _arr_sha(key_arr)
    u_sha = _arr_sha(u_arr)
    order_sha = _arr_sha(order)
    L_sha = _arr_sha(L)
    Q_sha = _arr_sha(Q)
    ref_sha = _arr_sha(ref_indices)

    meta = {
        'schema': SCHEMA,
        'machine': machine,
        'seed': seed,
        'N': n,
        'n40': int(n40),
        'n60': int((60 * n) // 100),
        'L_size': nL,
        'Q_size': int(Q.size),
        'steps': STEPS,
        'batch_size': BATCH,
        'layers': LAYERS,
        'diff_limit': DIFF_LIMIT,
        'insufficient_rate': INSUFFICIENT_RATE,
        'group_naming': '<S>_S; <S>_L0_<r>; <S>_U_<r>; <S>_Qrand_<r>; <S>_Qmatch_<r>; <S>_N_<r>; <S>_X_<r>; CN; CX; CL',
        'rng': "PCG64(SeedSequence(sha256('TS12|" + SCHEMA + "|' + json(parts))))",
        'reference': "TS3 build_sampling replay using ts3-sampling-v1|machine|seed, returned as ref_indices",
        'extras': {
            'ref_indices': 'int64[200,128] fixed TS11 reference indices',
            'backfill__S__rR': 'int64[200,128] L0 table, L draws at A positions, -1 at L positions',
            'map__S__VARIANT__rR': 'int64[rows,4] columns step,original_A,mapped,stratum',
            'mapkey__S__rR': 'float64[N] shared random order key for A mappings',
            'c__pair_normal/anomaly/stratum/absdiff/signed_diff': 'C pairs (one row per pair)',
            'c__virtual_index': 'int64[200,128] floor(u*len(virtual_pool))',
            'c__cl_backfill': 'int64[200,128] independent CL L draw at pair positions, -1 at virtual L positions',
        },
    }
    extras: Dict[str, np.ndarray] = {
        'ref_indices': ref_indices,
        'order': order,
        'rank0': rank0,
        'strata': np.ascontiguousarray(strata, dtype=np.int64),
        'L': L,
        'Q': Q,
        'meta': np.asarray(json.dumps(meta, ensure_ascii=False, separators=(',', ':'))),
    }
    for S in S_NAMES:
        extras['pool__' + S] = S_pool[S]
        extras['A__' + S] = A_pool[S]
        extras['source__' + S] = np.ascontiguousarray(maskA[S].astype(np.int8))

    streams: Dict[str, np.ndarray] = {}
    group_order: List[str] = []
    groups_rows: List[Dict[str, Any]] = []
    replay_rows: List[Dict[str, Any]] = []
    random_rows: List[Dict[str, Any]] = []
    a_summary_rows: List[Dict[str, Any]] = []
    a_contrast_rows: List[Dict[str, Any]] = []

    def add_group(name: str, arr: np.ndarray, phase: str, S: Optional[str],
                  variant: str, r: Optional[int], label: str,
                  base_group: Optional[str], reused: bool, description: str) -> None:
        if name in streams:
            raise RuntimeError('duplicate stream name %s' % name)
        a = np.ascontiguousarray(arr, dtype=np.int64)
        if a.shape != (STEPS, BATCH):
            raise RuntimeError('stream %s has shape %r' % (name, (a.shape,)))
        streams[name] = a
        group_order.append(name)
        groups_rows.append(dict(
            machine=machine, seed=seed, phase=phase, S=S,
            variant=variant, repeat=r, group=name, label=label,
            base_group=base_group, reused=bool(reused),
            description=description))

    # Reference reconstruction row.
    ref_material = 'ts3-sampling-v1|%s|%d' % (machine, seed)
    random_rows.append(dict(
        machine=machine, seed=seed, phase='A', S=None, repeat=None,
        purpose='reference_ts3',
        rng_seed_sha256=_str_sha(ref_material),
        material_sha256=ref_sha, material_shape='(200, 128)',
        note='fixed TS11/TS7 reference stream, reconstructed from TS3 protocol'))

    for S in S_NAMES:
        target = target_S[S]
        mA = maskA[S]
        sp = S_pool[S]
        a_arr = A_pool[S]
        base_group = '%s_S' % S
        add_group(base_group, target.copy(), 'A', S, 'S', None, 'S', base_group, False,
                  'original TS11 pool S replay; unchanged reference for A/B')
        # Replay audit row.
        l_mask = ~mA
        target_l = target[l_mask]
        target_a = target[mA]
        a_draws = int(np.count_nonzero(mA))
        replay_rows.append(dict(
            machine=machine, seed=seed, S=S, group=base_group,
            pool_size=int(sp.size), L_size=nL, A_size=int(a_arr.size),
            draws=int(target.size), distinct_targets=int(np.unique(target).size),
            L_draws=int(np.count_nonzero(l_mask)), A_draws=a_draws,
            L_distinct=int(np.unique(target_l).size) if target_l.size else 0,
            A_distinct=int(np.unique(target_a).size) if target_a.size else 0,
            p_sha256=p_sha, key_sha256=key_sha, u_sha256=u_sha,
            order_sha256=order_sha, L_sha256=L_sha, Q_sha256=Q_sha,
            A_sha256=_arr_sha(a_arr), pool_sha256=_arr_sha(sp),
            target_sha256=_arr_sha(target), ref_sha256=ref_sha,
            ref_shape_ok=True, internal_replay_ok=True,
            note='sampling replay only; labels and historical metrics were not read'))
        a_batch_distinct = int(sum(np.unique(target[t][mA[t]]).size for t in range(STEPS)))
        for r in REPEATS:
            # Same map_key is shared by U/Qrand/Qmatch for this S/r.
            rng_mk, seed_mk = _rng('map_key', machine, seed, S, r)
            map_key = np.ascontiguousarray(rng_mk.random(n, dtype=np.float64))
            extras['mapkey__%s__r%d' % (S, r)] = map_key
            random_rows.append(dict(
                machine=machine, seed=seed, phase='A', S=S, repeat=int(r),
                purpose='map_key', rng_seed_sha256=seed_mk,
                material_sha256=_arr_sha(map_key), material_shape='(%d,)' % n,
                note='shared random order key for U/Qrand/Qmatch within this S,r'))
            # L0 backfill table, shared with B.
            rng_l0, seed_l0 = _rng('L0', machine, seed, S, r)
            draw_idx = rng_l0.integers(0, nL, size=(STEPS, BATCH), dtype=np.int64)
            backfill = np.full((STEPS, BATCH), -1, dtype=np.int64)
            if bool(np.any(mA)):
                backfill[mA] = L[draw_idx[mA]]
            stream_l0 = target.copy()
            stream_l0[mA] = backfill[mA]
            stream_l0 = np.ascontiguousarray(stream_l0, dtype=np.int64)
            extras['backfill__%s__r%d' % (S, r)] = backfill
            random_rows.append(dict(
                machine=machine, seed=seed, phase='A', S=S, repeat=int(r),
                purpose='L0', rng_seed_sha256=seed_l0,
                material_sha256=_arr_sha(backfill), material_shape='(200, 128)',
                note='with-replacement L draws at A positions; shared with B'))
            g_l0 = '%s_L0_%d' % (S, r)
            add_group(g_l0, stream_l0, 'A', S, 'L0', r, 'L0', base_group, False,
                      'all A occurrences backfilled independently from L')
            row_l0 = _a_summary_row(
                machine, seed, S, 'L0', r, g_l0, target, stream_l0, mA,
                p_arr, strata, n, int(sp.size), L, int(a_arr.size), None,
                a_batch_distinct)
            a_summary_rows.append(row_l0)
            for variant in ('U', 'Qrand', 'Qmatch'):
                rng_v, seed_v = _rng(variant, machine, seed, S, r)
                stream_v, map_arr = _replace_stream(
                    target, mA, L, Q, outside_L, q_by_stratum, strata,
                    map_key, variant, rng_v, a_arr)
                extras['map__%s__%s__r%d' % (S, variant, r)] = map_arr
                random_rows.append(dict(
                    machine=machine, seed=seed, phase='A', S=S, repeat=int(r),
                    purpose=variant, rng_seed_sha256=seed_v,
                    material_sha256=_arr_sha(map_arr),
                    material_shape='(%d, 3)' % int(map_arr.shape[0]),
                    note='one row per distinct original A -> candidate mapping; global over the stream'))
                g_v = '%s_%s_%d' % (S, variant, r)
                add_group(g_v, stream_v, 'A', S, variant, r, variant, base_group, False,
                          'A positions mapped without replacement to %s candidates' % variant)
                row_v = _a_summary_row(
                    machine, seed, S, variant, r, g_v, target, stream_v, mA,
                    p_arr, strata, n, int(sp.size), L, int(a_arr.size),
                    int(map_arr.shape[0]), a_batch_distinct)
                a_summary_rows.append(row_v)

    # A-stage contrast plan (outcomes are computed later, not in design.py).
    for S in S_NAMES:
        for r in REPEATS:
            a_contrast_rows.extend([
                dict(machine=machine, seed=seed, S=S, repeat=int(r),
                     contrast='U-L0', left_group='%s_U_%d' % (S, r),
                     right_group='%s_L0_%d' % (S, r), formula='U-L0',
                     kind='difference', note='specified difference order; not orthogonal attribution'),
                dict(machine=machine, seed=seed, S=S, repeat=int(r),
                     contrast='Qrand-U', left_group='%s_Qrand_%d' % (S, r),
                     right_group='%s_U_%d' % (S, r), formula='Qrand-U',
                     kind='difference', note='specified difference order; not orthogonal attribution'),
                dict(machine=machine, seed=seed, S=S, repeat=int(r),
                     contrast='Qmatch-Qrand', left_group='%s_Qmatch_%d' % (S, r),
                     right_group='%s_Qrand_%d' % (S, r), formula='Qmatch-Qrand',
                     kind='difference', note='specified difference order; not orthogonal attribution'),
                dict(machine=machine, seed=seed, S=S, repeat=int(r),
                     contrast='S-Qmatch', left_group='%s_S' % S,
                     right_group='%s_Qmatch_%d' % (S, r), formula='S-Qmatch',
                     kind='difference', note='specified difference order; not orthogonal attribution'),
                dict(machine=machine, seed=seed, S=S, repeat=int(r),
                     contrast='telescoping_identity', left_group=None, right_group=None,
                     formula='(U-L0)+(Qrand-U)+(Qmatch-Qrand)+(S-Qmatch)=S-L0',
                     kind='identity', note='must hold exactly by construction'),
                dict(machine=machine, seed=seed, S=S, repeat=int(r),
                     contrast='L0-historical_L', left_group='%s_L0_%d' % (S, r),
                     right_group='L(TS11)', formula='L0-L',
                     kind='difference', note='L is pools[L]/extras[L], not a new TS12 stream'),
            ])

    # Per-stratum Qmatch diagnostics.
    qmatch_rows: List[Dict[str, Any]] = []
    for S in S_NAMES:
        target = target_S[S]
        mA = maskA[S]
        a_arr = A_pool[S]
        for r in REPEATS:
            map_arr = extras['map__%s__Qmatch__r%d' % (S, r)]
            stream_q = streams['%s_Qmatch_%d' % (S, r)]
            for c in range(LAYERS):
                qc = q_by_stratum[c]
                q_avail = int(qc.size)
                a_total = int(np.count_nonzero(strata[a_arr] == c))
                pos = mA & (strata[target] == c)
                orig_occ = int(np.count_nonzero(pos))
                a_drawn = int(np.unique(target[pos]).size) if orig_occ else 0
                rows_c = map_arr[map_arr[:, 2] == c] if map_arr.shape[0] else map_arr.reshape(0, 3)
                mp = int(rows_c.shape[0])
                used = int(np.unique(rows_c[:, 1]).size) if mp else 0
                changed_mp = int(np.count_nonzero(rows_c[:, 0] != rows_c[:, 1])) if mp else 0
                changed_occ = int(np.count_nonzero(pos & (stream_q != target)))
                repl = (float(changed_occ) / float(orig_occ)) if orig_occ > 0 else None
                insuf, reason = _insufficient_reason(orig_occ, changed_occ, repl)
                qmatch_rows.append(dict(
                    machine=machine, seed=seed, S=S, repeat=int(r), stratum=int(c),
                    q_available=q_avail, a_distinct_total=a_total,
                    a_distinct_drawn=a_drawn, original_A_occurrences=orig_occ,
                    mapping_pairs=mp, used_candidates_distinct=used,
                    q_used_coverage=(float(used) / float(q_avail)) if q_avail else None,
                    changed_mapping_pairs=changed_mp,
                    changed_occurrences=changed_occ,
                    replacement_rate=repl,
                    control_insufficient=bool(insuf),
                    insufficient_reason=reason,
                ))

    # Thousand-step block coverage rows for A groups.
    block_rows: List[Dict[str, Any]] = []
    for gr in groups_rows:
        if gr['phase'] != 'A':
            continue
        S = gr['S']
        target = target_S[S]
        stream = streams[gr['group']]
        bid = stream // BLOCK_SIZE
        sid = target // BLOCK_SIZE
        for b in range(blocks_total):
            cnt = int(np.count_nonzero(bid == b))
            scnt = int(np.count_nonzero(sid == b))
            block_rows.append(dict(
                machine=machine, seed=seed, phase='A', S=S,
                variant=gr['variant'], repeat=gr['repeat'], group=gr['group'],
                block_id=int(b), block_start=int(b * BLOCK_SIZE),
                block_end=int(min(n, (b + 1) * BLOCK_SIZE)),
                draws=cnt, distinct_targets=int(np.unique(stream[bid == b]).size) if cnt else 0,
                S_draws=scnt, delta_draws_vs_S=int(cnt - scnt),
                covered=bool(cnt > 0)))

    tables: Dict[str, List[Dict[str, Any]]] = {
        'replay': replay_rows,
        'a_summary': a_summary_rows,
        'a_qmatch_strata': qmatch_rows,
        'a_blocks': block_rows,
        'a_contrasts': a_contrast_rows,
        'groups': groups_rows,
        'random_streams': random_rows,
    }

    # Seal A outputs before touching y or sig.  These snapshots are asserted
    # after B/C so that adding labels/signals cannot alter A by even one bit.
    a_group_names = [gr['group'] for gr in groups_rows if gr['phase'] == 'A']
    a_stream_hashes = {g: _arr_sha(streams[g]) for g in a_group_names}
    a_extra_keys = list(extras.keys())
    a_extra_hashes = {k: _arr_sha(extras[k]) for k in a_extra_keys}
    a_table_snapshot = {
        k: json.dumps(tables[k], sort_keys=True, ensure_ascii=False)
        for k in ('replay', 'a_summary', 'a_qmatch_strata', 'a_blocks', 'a_contrasts')
    }

    semantic_alias: Dict[str, Tuple[str, str]] = {}

    def _check_a_sealed() -> None:
        for g, h in a_stream_hashes.items():
            if _arr_sha(streams[g]) != h:
                raise RuntimeError('A stream %s changed after sealing' % g)
        for k, h in a_extra_hashes.items():
            if k not in extras or _arr_sha(extras[k]) != h:
                raise RuntimeError('A extra %s changed after sealing' % k)
        for k, s in a_table_snapshot.items():
            if json.dumps(tables[k], sort_keys=True, ensure_ascii=False) != s:
                raise RuntimeError('A table %s changed after sealing' % k)

    def _aliases_rows() -> List[Dict[str, Any]]:
        seen: Dict[str, str] = {}
        out: List[Dict[str, Any]] = []
        for g in group_order:
            h = _arr_sha(streams[g])
            if g in semantic_alias:
                wanted, reason = semantic_alias[g]
                if not np.array_equal(streams[g], streams[wanted]):
                    raise RuntimeError('semantic alias %s -> %s is not bitwise equal' % (g, wanted))
                canon = seen.get(h, wanted)
                out.append(dict(machine=machine, seed=seed, group=g,
                                alias_of=canon, reason=reason, is_stream=True))
                seen.setdefault(h, canon)
            elif h in seen:
                out.append(dict(machine=machine, seed=seed, group=g,
                                alias_of=seen[h], reason='identical_stream',
                                is_stream=True))
            else:
                seen[h] = g
        return out

    # A-only build.
    if y is None:
        tables['aliases'] = _aliases_rows()
        _check_a_sealed()
        return streams, extras, tables

    # ------------------------------------------------------------------
    # B stage: labels are read only now, after A streams/extras/tables seal.
    # ------------------------------------------------------------------
    y_arr = _labels(y, n)
    b_done = True
    b_exposure_rows: List[Dict[str, Any]] = []
    b_summary_rows: List[Dict[str, Any]] = []
    b_reuse_rows: List[Dict[str, Any]] = []
    b_contrast_rows: List[Dict[str, Any]] = []

    for S in S_NAMES:
        target = target_S[S]
        mA = maskA[S]
        a_arr = A_pool[S]
        sp = S_pool[S]
        a_labels = y_arr[a_arr]
        a_n = int(np.count_nonzero(a_labels == 0))
        a_x = int(np.count_nonzero(a_labels == 1))
        p_n = int(np.count_nonzero(y_arr[sp] == 0))
        p_x = int(np.count_nonzero(y_arr[sp] == 1))
        l_n = int(np.count_nonzero(y_arr[L] == 0))
        l_x = int(np.count_nonzero(y_arr[L] == 1))
        drawn_a = target[mA]
        a_draws = int(drawn_a.size)
        a_draw_n = int(np.count_nonzero(y_arr[drawn_a] == 0)) if a_draws else 0
        a_draw_x = int(np.count_nonzero(y_arr[drawn_a] == 1)) if a_draws else 0
        total_n = int(np.count_nonzero(y_arr[target] == 0))
        total_x = int(target.size - total_n)
        b_exposure_rows.append(dict(
            machine=machine, seed=seed, S=S,
            L_size=int(L.size), L_normal=l_n, L_anomaly=l_x,
            L_normal_share=(float(l_n) / float(L.size)) if L.size else None,
            add_size=int(a_arr.size), add_normal=a_n, add_anomaly=a_x,
            add_purity=(float(a_n) / float(a_arr.size)) if a_arr.size else None,
            pool_size=int(sp.size), pool_normal=p_n, pool_anomaly=p_x,
            pool_purity=(float(p_n) / float(sp.size)) if sp.size else None,
            A_draws=a_draws, A_N_draws=a_draw_n, A_X_draws=a_draw_x,
            A_N_share_of_all_draws=(float(a_draw_n) / float(target.size)) if target.size else None,
            A_X_share_of_all_draws=(float(a_draw_x) / float(target.size)) if target.size else None,
            A_N_share_of_A_draws=(float(a_draw_n) / float(a_draws)) if a_draws else None,
            A_X_share_of_A_draws=(float(a_draw_x) / float(a_draws)) if a_draws else None,
            total_normal_draws=total_n, total_anomaly_draws=total_x,
            total_normal_draw_share=(float(total_n) / float(target.size)) if target.size else None,
            total_anomaly_draw_share=(float(total_x) / float(target.size)) if target.size else None,
            note='doses of N and X differ; do not compare per-unit sample value'))

    for S in S_NAMES:
        target = target_S[S]
        mA = maskA[S]
        base_name = '%s_S' % S
        base_stream = streams[base_name]
        for r in REPEATS:
            backfill = extras['backfill__%s__r%d' % (S, r)]
            l0_name = '%s_L0_%d' % (S, r)
            l0_stream = streams[l0_name]
            a_vals = target[mA]
            y_a = y_arr[a_vals]
            n_occ = int(np.count_nonzero(y_a == 0))
            x_occ = int(np.count_nonzero(y_a == 1))
            for keep in ('N', 'X'):
                eq_name: Optional[str] = None
                eq_reason = ''
                if keep == 'N':
                    if n_occ == 0 and x_occ == 0:
                        arr, eq_name, eq_reason = l0_stream, l0_name, 'no_A_exposure'
                    elif x_occ == 0:
                        arr, eq_name, eq_reason = base_stream, base_name, 'no_X_exposure'
                    elif n_occ == 0:
                        arr, eq_name, eq_reason = l0_stream, l0_name, 'no_N_exposure'
                    else:
                        arr = target.copy()
                        repl = mA & (y_arr[target] == 1)
                        arr[repl] = backfill[repl]
                        arr = np.ascontiguousarray(arr, dtype=np.int64)
                else:
                    if n_occ == 0 and x_occ == 0:
                        arr, eq_name, eq_reason = l0_stream, l0_name, 'no_A_exposure'
                    elif n_occ == 0:
                        arr, eq_name, eq_reason = base_stream, base_name, 'no_N_exposure'
                    elif x_occ == 0:
                        arr, eq_name, eq_reason = l0_stream, l0_name, 'no_X_exposure'
                    else:
                        arr = target.copy()
                        repl = mA & (y_arr[target] == 0)
                        arr[repl] = backfill[repl]
                        arr = np.ascontiguousarray(arr, dtype=np.int64)
                gname = '%s_%s_%d' % (S, keep, r)
                code = '10' if keep == 'N' else '01'
                add_group(gname, arr, 'B', S, keep, r, code, base_name,
                          eq_name is not None,
                          'keep %s on A positions; backfill the other class from shared A L0 table' % keep)
                if eq_name is not None:
                    semantic_alias[gname] = (eq_name, eq_reason)
                if keep == 'N':
                    n_ret, x_ret, n_back, x_back = n_occ, 0, 0, x_occ
                else:
                    n_ret, x_ret, n_back, x_back = 0, x_occ, n_occ, 0
                normal_draws = int(np.count_nonzero(y_arr[arr] == 0))
                anomaly_draws = int(arr.size - normal_draws)
                a_draws = int(np.count_nonzero(mA))
                kept_mask = mA & ((y_arr[target] == 0) if keep == 'N' else (y_arr[target] == 1))
                retained_windows = np.unique(target[kept_mask]) if bool(np.any(kept_mask)) else np.empty(0, dtype=np.int64)
                joint_windows = np.union1d(L, retained_windows).astype(np.int64)
                retained_normal = int(np.count_nonzero(y_arr[retained_windows] == 0)) if retained_windows.size else 0
                retained_anomaly = int(np.count_nonzero(y_arr[retained_windows] == 1)) if retained_windows.size else 0
                joint_normal = int(np.count_nonzero(y_arr[joint_windows] == 0)) if joint_windows.size else 0
                joint_anomaly = int(joint_windows.size - joint_normal)
                b_summary_rows.append(dict(
                    machine=machine, seed=seed, S=S, repeat=int(r), group=gname,
                    code=code, keep_label=keep, base_group=base_name,
                    A_draws=a_draws, N_occ_on_A=n_occ, X_occ_on_A=x_occ,
                    N_retained_occ=n_ret, X_retained_occ=x_ret,
                    N_backfilled_occ=n_back, X_backfilled_occ=x_back,
                    N_retained_share_of_A=(float(n_ret) / float(a_draws)) if a_draws else None,
                    X_retained_share_of_A=(float(x_ret) / float(a_draws)) if a_draws else None,
                    L_draws=int(np.count_nonzero(~mA)),
                    distinct_targets=int(np.unique(arr).size),
                    normal_draws=normal_draws, anomaly_draws=anomaly_draws,
                    normal_draw_share=float(normal_draws) / float(arr.size),
                    anomaly_draw_share=float(anomaly_draws) / float(arr.size),
                    retained_add_distinct=int(retained_windows.size),
                    retained_add_normal=retained_normal,
                    retained_add_anomaly=retained_anomaly,
                    retained_add_purity=(float(retained_normal) / float(retained_windows.size)) if retained_windows.size else None,
                    joint_pool_size=int(joint_windows.size),
                    joint_pool_normal=joint_normal,
                    joint_pool_anomaly=joint_anomaly,
                    joint_pool_purity=(float(joint_normal) / float(joint_windows.size)) if joint_windows.size else None,
                    empty_class_N=(n_occ == 0), empty_class_X=(x_occ == 0),
                    equivalent_to=eq_name, reuse_reason=eq_reason,
                    note='10=keep N only; 01=keep X only; original L untouched; counts not renormalised'))
            b_reuse_rows.extend([
                dict(machine=machine, seed=seed, S=S, repeat=int(r), code='00',
                     keep_label='none', group_reused=l0_name,
                     note='all backfilled; reuse A L0 stream'),
                dict(machine=machine, seed=seed, S=S, repeat=int(r), code='11',
                     keep_label='both', group_reused=base_name,
                     note='all retained; reuse A S stream'),
            ])
            b_contrast_rows.extend([
                dict(machine=machine, seed=seed, S=S, repeat=int(r),
                     contrast='10-00', left_group='%s_N_%d' % (S, r),
                     right_group=l0_name, formula='10-00', kind='difference',
                     note='keep N vs all-backfilled; 00 reused L0'),
                dict(machine=machine, seed=seed, S=S, repeat=int(r),
                     contrast='11-01', left_group=base_name,
                     right_group='%s_X_%d' % (S, r), formula='11-01', kind='difference',
                     note='all retained vs keep X; 11 reused S'),
                dict(machine=machine, seed=seed, S=S, repeat=int(r),
                     contrast='01-00', left_group='%s_X_%d' % (S, r),
                     right_group=l0_name, formula='01-00', kind='difference',
                     note='keep X vs all-backfilled; 00 reused L0'),
                dict(machine=machine, seed=seed, S=S, repeat=int(r),
                     contrast='11-10', left_group=base_name,
                     right_group='%s_N_%d' % (S, r), formula='11-10',
                     kind='difference', note='net change when adding X while keeping N; focus contrast'),
                dict(machine=machine, seed=seed, S=S, repeat=int(r),
                     contrast='interaction', left_group=None, right_group=None,
                     formula='11-10-01+00', kind='interaction',
                     note='11-10-01+00; 00=L0, 11=S; additive interaction'),
            ])

    tables.update({
        'b_exposure': b_exposure_rows,
        'b_summary': b_summary_rows,
        'b_reuse': b_reuse_rows,
        'b_contrasts': b_contrast_rows,
    })

    # ------------------------------------------------------------------
    # C stage: only when sig is supplied; independent of S.
    # ------------------------------------------------------------------
    if sig is not None:
        pair_list: List[Tuple[int, int, int, float, float]] = []
        normal_Q = int(np.count_nonzero(y_arr[Q] == 0)) if Q.size else 0
        anomaly_Q = int(np.count_nonzero(y_arr[Q] == 1)) if Q.size else 0
        normal_full = int(np.count_nonzero(y_arr == 0))
        anomaly_full = int(np.count_nonzero(y_arr == 1))
        for c in range(LAYERS):
            qc = Q[strata[Q] == c]
            if qc.size == 0:
                continue
            nw = qc[y_arr[qc] == 0]
            aw = qc[y_arr[qc] == 1]
            if nw.size == 0 or aw.size == 0:
                continue
            nw = nw[np.lexsort((nw, key_arr[nw], p_arr[nw]))]
            aw = aw[np.lexsort((aw, key_arr[aw], p_arr[aw]))]
            i = 0
            j = 0
            while i < int(nw.size) and j < int(aw.size):
                ni = int(nw[i])
                ai = int(aw[j])
                diff = abs(float(p_arr[ni]) - float(p_arr[ai]))
                if diff <= DIFF_LIMIT:
                    pair_list.append((ni, ai, int(c), float(diff), float(p_arr[ai] - p_arr[ni])))
                    i += 1
                    j += 1
                elif float(p_arr[ni]) < float(p_arr[ai]):
                    i += 1
                else:
                    j += 1
        h = len(pair_list)
        if h:
            pair_normal = np.asarray([x[0] for x in pair_list], dtype=np.int64)
            pair_anomaly = np.asarray([x[1] for x in pair_list], dtype=np.int64)
            pair_stratum = np.asarray([x[2] for x in pair_list], dtype=np.int64)
            pair_absdiff = np.asarray([x[3] for x in pair_list], dtype=np.float64)
            pair_signed = np.asarray([x[4] for x in pair_list], dtype=np.float64)
        else:
            pair_normal = np.empty(0, dtype=np.int64)
            pair_anomaly = np.empty(0, dtype=np.int64)
            pair_stratum = np.empty(0, dtype=np.int64)
            pair_absdiff = np.empty(0, dtype=np.float64)
            pair_signed = np.empty(0, dtype=np.float64)
        extras['c__pair_normal'] = pair_normal
        extras['c__pair_anomaly'] = pair_anomaly
        extras['c__pair_stratum'] = pair_stratum
        extras['c__pair_absdiff'] = pair_absdiff
        extras['c__pair_signed_diff'] = pair_signed

        if h > 0:
            vlen = nL + h
            vidx = np.floor(u_arr * float(vlen)).astype(np.int64)
            if bool(np.any(vidx < 0)) or bool(np.any(vidx >= vlen)):
                raise RuntimeError('C virtual-pool mapping out of range')
            cn = np.empty((STEPS, BATCH), dtype=np.int64)
            cx = np.empty((STEPS, BATCH), dtype=np.int64)
            cl = np.empty((STEPS, BATCH), dtype=np.int64)
            base_pos = vidx < nL
            pair_pos = ~base_pos
            base_vals = L[vidx[base_pos]]
            cn[base_pos] = base_vals
            cx[base_pos] = base_vals
            cl[base_pos] = base_vals
            pid = vidx[pair_pos] - nL
            cn[pair_pos] = pair_normal[pid]
            cx[pair_pos] = pair_anomaly[pid]
            rng_cl, seed_cl = _rng('CL', machine, seed)
            cl_idx = rng_cl.integers(0, nL, size=(STEPS, BATCH), dtype=np.int64)
            cl_vals = L[cl_idx]
            cl_backfill = np.full((STEPS, BATCH), -1, dtype=np.int64)
            cl_backfill[pair_pos] = cl_vals[pair_pos]
            cl[pair_pos] = cl_backfill[pair_pos]
            cn = np.ascontiguousarray(cn, dtype=np.int64)
            cx = np.ascontiguousarray(cx, dtype=np.int64)
            cl = np.ascontiguousarray(cl, dtype=np.int64)
            extras['c__virtual_index'] = vidx
            extras['c__cl_backfill'] = cl_backfill
            random_rows.append(dict(
                machine=machine, seed=seed, phase='C', S=None, repeat=None,
                purpose='CL', rng_seed_sha256=seed_cl,
                material_sha256=_arr_sha(cl_backfill), material_shape='(200, 128)',
                note='independent uniform L backfill for CL at pair positions'))
        else:
            vidx = np.floor(u_arr * float(nL)).astype(np.int64)
            if bool(np.any(vidx < 0)) or bool(np.any(vidx >= nL)):
                raise RuntimeError('C L-pool mapping out of range')
            base_vals = L[vidx]
            cn = np.ascontiguousarray(base_vals, dtype=np.int64)
            cx = np.ascontiguousarray(base_vals.copy(), dtype=np.int64)
            cl = np.ascontiguousarray(base_vals.copy(), dtype=np.int64)
            extras['c__virtual_index'] = vidx
            extras['c__cl_backfill'] = np.full((STEPS, BATCH), -1, dtype=np.int64)
            semantic_alias['CX'] = ('CN', 'no_pairs_equivalent_L_stream')
            semantic_alias['CL'] = ('CN', 'no_pairs_equivalent_L_stream')
        add_group('CN', cn, 'C', None, 'CN', None, 'CN', None, False,
                  'C matched normal window at paired ids; L else')
        add_group('CX', cx, 'C', None, 'CX', None, 'CX', None, False,
                  'C matched anomaly window at paired ids; L else')
        add_group('CL', cl, 'C', None, 'CL', None, 'CL', None, False,
                  'C independent L backfill at paired ids; L else')

        pair_draws = int(np.count_nonzero(vidx >= nL))
        l_draws = int(vidx.size - pair_draws)
        if h:
            diff_stats = dict(
                mean_abs_diff=float(np.mean(pair_absdiff)),
                median_abs_diff=float(np.median(pair_absdiff)),
                min_abs_diff=float(np.min(pair_absdiff)),
                max_abs_diff=float(np.max(pair_absdiff)),
                mean_signed_diff=float(np.mean(pair_signed)),
            )
            pn = p_arr[pair_normal]
            pa = p_arr[pair_anomaly]
            ov_min = max(float(pn.min()), float(pa.min()))
            ov_max = min(float(pn.max()), float(pa.max()))
            overlap_min = ov_min if ov_min <= ov_max else None
            overlap_max = ov_max if ov_min <= ov_max else None
            support = dict(
                paired_normal_p_min=float(pn.min()), paired_normal_p_max=float(pn.max()),
                paired_anomaly_p_min=float(pa.min()), paired_anomaly_p_max=float(pa.max()),
                overlap_p_min=overlap_min, overlap_p_max=overlap_max,
            )
        else:
            diff_stats = dict(mean_abs_diff=None, median_abs_diff=None,
                              min_abs_diff=None, max_abs_diff=None,
                              mean_signed_diff=None)
            support = dict(paired_normal_p_min=None, paired_normal_p_max=None,
                           paired_anomaly_p_min=None, paired_anomaly_p_max=None,
                           overlap_p_min=None, overlap_p_max=None)
        event_ids = _optional_signal(sig, 'EventId', n, 'int')
        max_event_id: Optional[int] = None
        max_event_count: Optional[int] = None
        max_event_share: Optional[float] = None
        max_event_coverage: Optional[float] = None
        max_event_share_normal: Optional[float] = None
        max_event_share_anomaly: Optional[float] = None
        selected_in_events = 0
        events_used = 0
        event_available = event_ids is not None
        if h > 0 and event_ids is not None:
            selected = np.concatenate([pair_normal, pair_anomaly])
            ev = event_ids[selected]
            valid = ev[ev >= 0]
            selected_in_events = int(valid.size)
            if valid.size:
                ids_u, cnt_u = np.unique(valid, return_counts=True)
                pos = int(np.argmax(cnt_u))
                max_event_id = int(ids_u[pos])
                max_event_count = int(cnt_u[pos])
                max_event_share = float(max_event_count) / float(2 * h)
                event_size = int(np.count_nonzero(event_ids == max_event_id))
                max_event_coverage = (float(max_event_count) / float(event_size)) if event_size else None
                events_used = int(ids_u.size)
                evn = event_ids[pair_normal]
                eva = event_ids[pair_anomaly]
                vn_ev = evn[evn >= 0]
                va_ev = eva[eva >= 0]
                if vn_ev.size:
                    _, cn_u = np.unique(vn_ev, return_counts=True)
                    max_event_share_normal = float(np.max(cn_u)) / float(h)
                if va_ev.size:
                    _, ca_u = np.unique(va_ev, return_counts=True)
                    max_event_share_anomaly = float(np.max(ca_u)) / float(h)
        q_p = p_arr[Q] if Q.size else np.empty(0, dtype=np.float64)
        def _share(num: int, den: int) -> Optional[float]:
            return (float(num) / float(den)) if den else None
        c_row: Dict[str, Any] = dict(
            machine=machine, seed=seed,
            L_size=nL, Q_size=int(Q.size), virtual_pool_size=nL + h,
            draws=int(STEPS * BATCH), pair_count=int(h),
            normal_Q=normal_Q, anomaly_Q=anomaly_Q,
            normal_full=normal_full, anomaly_full=anomaly_full,
            normal_Q_coverage=_share(h, normal_Q),
            anomaly_Q_coverage=_share(h, anomaly_Q),
            normal_full_coverage=_share(h, normal_full),
            anomaly_full_coverage=_share(h, anomaly_full),
            diff_limit=DIFF_LIMIT, no_pairs=bool(h == 0),
            na_reason=('no_pairs_with_abs_p_diff_le_0.01' if h == 0 else None),
            Q_p_min=(float(q_p.min()) if q_p.size else None),
            Q_p_max=(float(q_p.max()) if q_p.size else None),
            pair_draws=pair_draws, L_draws=l_draws,
            pair_draw_share=_share(pair_draws, int(vidx.size)),
            L_draw_share=_share(l_draws, int(vidx.size)),
            CN_normal_draws=int(np.count_nonzero(y_arr[cn] == 0)),
            CN_anomaly_draws=int(np.count_nonzero(y_arr[cn] == 1)),
            CX_normal_draws=int(np.count_nonzero(y_arr[cx] == 0)),
            CX_anomaly_draws=int(np.count_nonzero(y_arr[cx] == 1)),
            CL_normal_draws=int(np.count_nonzero(y_arr[cl] == 0)),
            CL_anomaly_draws=int(np.count_nonzero(y_arr[cl] == 1)),
            CN_normal_draw_share=_share(int(np.count_nonzero(y_arr[cn] == 0)), int(cn.size)),
            CN_anomaly_draw_share=_share(int(np.count_nonzero(y_arr[cn] == 1)), int(cn.size)),
            CX_normal_draw_share=_share(int(np.count_nonzero(y_arr[cx] == 0)), int(cx.size)),
            CX_anomaly_draw_share=_share(int(np.count_nonzero(y_arr[cx] == 1)), int(cx.size)),
            CL_normal_draw_share=_share(int(np.count_nonzero(y_arr[cl] == 0)), int(cl.size)),
            CL_anomaly_draw_share=_share(int(np.count_nonzero(y_arr[cl] == 1)), int(cl.size)),
            event_ids_available=bool(event_available),
            events_used=int(events_used),
            selected_in_events=int(selected_in_events),
            selected_in_event_share=_share(selected_in_events, 2 * h) if h else None,
            max_event_id=max_event_id, max_event_count=max_event_count,
            max_event_share=max_event_share,
            max_event_coverage=max_event_coverage,
            max_event_share_normal=max_event_share_normal,
            max_event_share_anomaly=max_event_share_anomaly,
            posthoc_signals_not_used_for_selection=True,
            scope_note='interpret only paired overlapping p support; do not extrapolate to all Q',
        )
        c_row.update(diff_stats)
        c_row.update(support)

        c_strata_rows: List[Dict[str, Any]] = []
        for c in range(LAYERS):
            qc = Q[strata[Q] == c]
            n_q = int(np.count_nonzero(y_arr[qc] == 0)) if qc.size else 0
            a_q = int(np.count_nonzero(y_arr[qc] == 1)) if qc.size else 0
            m = pair_stratum == c
            pc = int(np.count_nonzero(m))
            if pc:
                d = pair_absdiff[m]
                dmean, dmin, dmax = float(d.mean()), float(d.min()), float(d.max())
            else:
                dmean = dmin = dmax = None
            c_strata_rows.append(dict(
                machine=machine, seed=seed, stratum=int(c),
                q_available=int(qc.size), normal_Q=n_q, anomaly_Q=a_q,
                pair_count=pc,
                normal_coverage=_share(pc, n_q),
                anomaly_coverage=_share(pc, a_q),
                mean_abs_diff=dmean, min_abs_diff=dmin, max_abs_diff=dmax,
            ))

        c_signal_rows = _win_rows(sig, n, pair_normal, pair_anomaly, p_arr,
                                  machine, seed, h)
        c_contrast_rows = [
            dict(machine=machine, seed=seed, contrast='CN-CL', left_group='CN',
                 right_group='CL', formula='CN-CL', kind='difference',
                 note='only paired overlapping p support; actual exposure in c_summary'),
            dict(machine=machine, seed=seed, contrast='CX-CL', left_group='CX',
                 right_group='CL', formula='CX-CL', kind='difference',
                 note='only paired overlapping p support; actual exposure in c_summary'),
            dict(machine=machine, seed=seed, contrast='CN-CX', left_group='CN',
                 right_group='CX', formula='CN-CX', kind='difference',
                 note='only paired overlapping p support; actual exposure in c_summary'),
        ]
        tables.update({
            'c_summary': [c_row],
            'c_strata': c_strata_rows,
            'c_signals': c_signal_rows,
            'c_contrasts': c_contrast_rows,
        })

    tables['aliases'] = _aliases_rows()
    _check_a_sealed()
    if len(groups_rows) != len(group_order) or len(streams) != len(group_order):
        raise RuntimeError('group table/stream count mismatch')
    return streams, extras, tables


# ---------------------------------------------------------------------------
# synthetic self-test (no files, no labels from disk, no network)
# ---------------------------------------------------------------------------

def _synthetic_self_test() -> Dict[str, Any]:
    rng = np.random.default_rng(20261229)
    n = 1203
    p = rng.random(n)
    key = rng.random(n)
    order = np.lexsort((np.arange(n, dtype=np.int64), key, p))
    rank0 = np.empty(n, dtype=np.int64)
    rank0[order] = np.arange(n, dtype=np.int64)
    strata = (rank0 * LAYERS) // n
    n40 = (40 * n) // 100
    L = np.sort(order[:n40]).astype(np.int64)
    Q = np.sort(order[n - n40:]).astype(np.int64)
    # Build deterministic pools containing L plus subsets of Q.
    add_tpv = np.sort(Q[rng.choice(Q.size, size=min(140, Q.size), replace=False)])
    add_tp = np.sort(Q[rng.choice(Q.size, size=min(90, Q.size), replace=False)])
    pools = {
        'L': L.copy(),
        'TPV': np.union1d(L, add_tpv).astype(np.int64),
        'TP': np.union1d(L, add_tp).astype(np.int64),
    }
    u = rng.random((STEPS, BATCH), dtype=np.float64)
    y = (rng.random(n) < 0.22).astype(np.int64)
    sig = {
        'ZeroP': rng.random(n),
        'P': p.copy(),
        'EventId': np.where(rng.random(n) < 0.2, rng.integers(0, 12, size=n), -1).astype(np.int64),
    }
    machine, seed = 'machine-1-2', 42
    streams_a, extras_a, tables_a = build(machine, seed, p, key, pools, u)
    assert 'CN' not in streams_a
    streams_full, extras_full, tables_full = build(machine, seed, p, key, pools, u, y=y, sig=sig)
    # A is bit-for-bit identical with and without labels/signals.
    a_names = [g for g in streams_a]
    assert set(a_names).issubset(streams_full)
    for g in a_names:
        assert np.array_equal(streams_a[g], streams_full[g]), g
        assert streams_a[g].dtype == np.int64 and streams_a[g].shape == (STEPS, BATCH)
    for k in extras_a:
        assert k in extras_full and np.array_equal(extras_a[k], extras_full[k]), k
    for t in ('replay', 'a_summary', 'a_qmatch_strata', 'a_blocks', 'a_contrasts'):
        assert tables_a[t] == tables_full[t], t
    # Fixed names and A-only table shape.
    for S in S_NAMES:
        assert '%s_S' % S in streams_full
        for r in REPEATS:
            for v in ('L0', 'U', 'Qrand', 'Qmatch'):
                assert '%s_%s_%d' % (S, v, r) in streams_full
            for v in ('N', 'X'):
                assert '%s_%s_%d' % (S, v, r) in streams_full
    for g in ('CN', 'CX', 'CL'):
        assert g in streams_full
    assert 'b_exposure' in tables_full and 'b_summary' in tables_full
    assert 'c_summary' in tables_full and 'c_signals' in tables_full
    # L0 is bitwise equal to B 00 by construction and can be checked against A extras.
    for S in S_NAMES:
        for r in REPEATS:
            backfill = extras_full['backfill__%s__r%d' % (S, r)]
            target = streams_full['%s_S' % S]
            l0 = streams_full['%s_L0_%d' % (S, r)]
            # L positions untouched; A positions equal backfill.
            source = extras_full['source__%s' % S].astype(bool)
            assert np.array_equal(l0[~source], target[~source])
            assert np.array_equal(l0[source], backfill[source])
            # All A positions in U/Qrand/Qmatch use the fixed mapping-of-mapping count.
            for v in ('U', 'Qrand', 'Qmatch'):
                arr = streams_full['%s_%s_%d' % (S, v, r)]
                assert np.array_equal(arr[~source], target[~source])
                assert arr.dtype == np.int64 and arr.shape == (STEPS, BATCH)
    # Exact reference reconstruction for the TS11 machine/seed/N shape is
    # covered by the external TS11 digest replay; here only shape/range.
    ref = extras_full['ref_indices']
    assert ref.shape == (STEPS, BATCH) and ref.dtype == np.int64
    assert int(ref.min()) >= 0 and int(ref.max()) < n
    # Determinism.
    streams_full2, extras_full2, tables_full2 = build(machine, seed, p, key, pools, u, y=y, sig=sig)
    for g in streams_full:
        assert np.array_equal(streams_full[g], streams_full2[g]), g
    assert tables_full['c_summary'] == tables_full2['c_summary']
    # No-pair C path: labels all normal gives h=0 and three equal streams.
    y0 = np.zeros(n, dtype=np.int64)
    s0, e0, t0 = build(machine, seed, p, key, pools, u, y=y0, sig=sig)
    assert t0['c_summary'][0]['pair_count'] == 0
    assert t0['c_summary'][0]['no_pairs'] is True
    assert t0['c_summary'][0]['mean_abs_diff'] is None
    assert np.array_equal(s0['CN'], s0['CX']) and np.array_equal(s0['CN'], s0['CL'])
    # B empty-class aliases on the all-normal labels (X has no exposure).
    assert np.array_equal(s0['TPV_N_1'], s0['TPV_S'])
    assert np.array_equal(s0['TPV_X_1'], s0['TPV_L0_1'])
    # B empty-A path: S == L makes all A variants equal S.
    pools_empty = {'L': L.copy(), 'TPV': L.copy(), 'TP': L.copy()}
    se, ee, te = build(machine, seed, p, key, pools_empty, u)
    for S in S_NAMES:
        for r in REPEATS:
            assert np.array_equal(se['%s_S' % S], se['%s_L0_%d' % (S, r)])
            row = [x for x in te['a_summary'] if x['S'] == S and x['repeat'] == r and x['variant'] == 'L0'][0]
            assert row['control_insufficient'] is True
            assert row['insufficient_reason'] == 'no_A_exposure'
    # Compare C pair count with an independent two-pointer count.
    h_ref = 0
    for c in range(LAYERS):
        qc = Q[strata[Q] == c]
        nw = qc[y[qc] == 0]
        aw = qc[y[qc] == 1]
        nw = nw[np.lexsort((nw, key[nw], p[nw]))]
        aw = aw[np.lexsort((aw, key[aw], p[aw]))]
        i = j = 0
        while i < nw.size and j < aw.size:
            d = abs(p[int(nw[i])] - p[int(aw[j])])
            if d <= DIFF_LIMIT:
                h_ref += 1
                i += 1
                j += 1
            elif p[int(nw[i])] < p[int(aw[j])]:
                i += 1
            else:
                j += 1
    assert extras_full['c__pair_normal'].size == h_ref == tables_full['c_summary'][0]['pair_count']
    return {
        'N': n,
        'A_streams': len(streams_a),
        'all_streams': len(streams_full),
        'tables': sorted(tables_full),
        'c_pairs': h_ref,
        'a_summary_rows': len(tables_full['a_summary']),
        'qmatch_strata_rows': len(tables_full['a_qmatch_strata']),
        'block_rows': len(tables_full['a_blocks']),
    }


if __name__ == '__main__':
    result = _synthetic_self_test()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))

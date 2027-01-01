'''等预算窗口筛选与仅筛选诊断（select9）。

公共接口
--------
select(z, p, seed) -> (pools, aux, checks)

- z: float ndarray, 形状 [N, d]，每行一个窗的特征。
- p: float ndarray, 形状 [N]，异常概率。
- seed: 非负整数，KMeans 的 random_state 和固定随机键的来源。

约束
----
- 只做等预算筛选和筛选诊断，不读取标签或历史指标，不训练模型。
- pools 的值均为升序、去重、int64 型的起点索引数组。
- aux 是可直接传给 numpy.savez 的字段字典。
- checks 可被 json.dumps(..., allow_nan=False) 序列化。
- 全部在 CPU 上计算，全局近邻距离按行分块精确计算，并限制 BLAS 线程。
'''
from __future__ import annotations

import json
import os
import warnings
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _env_name in (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'NUMEXPR_NUM_THREADS',
):
    os.environ.setdefault(_env_name, '1')

import numpy as np
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.exceptions import ConvergenceWarning

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except Exception:  # pragma: no cover
    _threadpool_limits = None

BUDGET_PERCENTS: Tuple[int, ...] = (20, 60, 80)
MAIN_METHODS: Tuple[str, ...] = ('R', 'L', 'G', 'D', 'CR', 'CL', 'CC', 'CH')
CLUSTER_METHODS: Tuple[str, ...] = ('CR', 'CL', 'CC', 'CH')
K_VALUES: Tuple[int, ...] = (3, 5, 10)
K_NEIGHBORS: int = 10
MIN_START_GAP: int = 100
N_DECILES: int = 10
ANOMALY_THRESHOLD: float = 0.5
_MONOTONE_TOL: float = 1e-12


@contextmanager
def _single_thread_blas():
    '''尽量把运行期间的 BLAS/OpenMP 池限制为单线程。'''
    limiter = None
    if _threadpool_limits is not None:
        try:
            limiter = _threadpool_limits(limits=1)
            limiter.__enter__()
        except Exception:
            limiter = None
    try:
        yield
    finally:
        if limiter is not None:
            try:
                limiter.__exit__(None, None, None)
            except Exception:
                pass


def _json_safe(value: Any) -> Any:
    '''递归转换为 json.dumps(..., allow_nan=False) 可接受的对象。'''
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if value is None or isinstance(value, str):
        return value
    return str(value)


def _validate_inputs(z: Any, p: Any, seed: Any) -> Tuple[np.ndarray, np.ndarray, int]:
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError('seed 必须是整数')
    seed_i = int(seed)
    if seed_i < 0 or seed_i >= 2 ** 32:
        raise ValueError('seed 必须在 [0, 2**32) 范围内')
    if np.iscomplexobj(z) or np.iscomplexobj(p):
        raise TypeError('z 和 p 必须是实数数组')
    try:
        z_arr = np.asarray(z, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError('z 必须可转换为浮点数组') from exc
    try:
        p_arr = np.asarray(p, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError('p 必须可转换为一维浮点数组') from exc
    if z_arr.ndim != 2:
        raise ValueError('z 必须是二维数组 [N, d]')
    if z_arr.shape[0] < 1 or z_arr.shape[1] < 1:
        raise ValueError('z 的 N 和 d 必须至少为 1')
    if p_arr.ndim != 1:
        raise ValueError('p 必须是一维数组')
    n = int(z_arr.shape[0])
    if p_arr.shape[0] != n:
        raise ValueError('p 的长度必须与 z 的行数一致')
    z_arr = np.ascontiguousarray(z_arr, dtype=np.float64)
    p_arr = np.ascontiguousarray(p_arr, dtype=np.float64)
    if not np.all(np.isfinite(z_arr)):
        raise ValueError('z 含有 NaN 或 Inf')
    if not np.all(np.isfinite(p_arr)):
        raise ValueError('p 含有 NaN 或 Inf')
    if np.any((p_arr < 0.0) | (p_arr > 1.0)):
        raise ValueError('p 必须在 [0, 1] 范围内')
    return z_arr, p_arr, seed_i


def _allocate_quotas(sizes: np.ndarray, budget: int) -> np.ndarray:
    '''最大余数法；余数相同则簇编号小者优先。全部用整数运算。'''
    sizes_i = np.asarray(sizes, dtype=np.int64)
    total = int(sizes_i.sum())
    budget_i = int(budget)
    if budget_i < 0 or budget_i > total:
        raise ValueError('预算超出样本数')
    if total <= 0:
        raise ValueError('簇规模之和必须为正')
    k = int(sizes_i.size)
    base = np.empty(k, dtype=np.int64)
    remainders = np.empty(k, dtype=np.int64)
    for c in range(k):
        size_c = int(sizes_i[c])
        product = budget_i * size_c
        base[c] = product // total
        remainders[c] = product % total
    left = budget_i - int(base.sum())
    if left > 0:
        order = np.lexsort((np.arange(k, dtype=np.int64), -remainders))
        base[order[:left]] += 1
    if int(base.sum()) != budget_i:
        raise RuntimeError('配额求和失败')
    if np.any(base < 0) or np.any(base > sizes_i):
        raise RuntimeError('配额超出簇规模')
    return base


def _fit_kmeans(z: np.ndarray, k: int, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    '''KMeans(K, n_init=20, random_state=seed)，必要时压缩为空簇标签。'''
    n = int(z.shape[0])
    n_clusters = min(int(k), n)
    if n_clusters <= 1:
        labels = np.zeros(n, dtype=np.int32)
        centers = z.mean(axis=0, keepdims=True)
        diff = z - centers[0]
        inertia = float(np.einsum('ij,ij->', diff, diff))
        info = {
            'requested_k': int(k),
            'n_clusters': int(n_clusters),
            'effective_k': 1,
            'n_init': 20,
            'seed': int(seed),
            'n_iter': 0,
            'max_iter': 0,
            'converged': True,
            'inertia': inertia,
            'warnings': [],
            'n_clusters_reduced_for_small_n': bool(n_clusters < int(k)),
            'fewer_clusters_than_requested': bool(1 < int(k)),
        }
        return labels, centers, info

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model = KMeans(
            n_clusters=n_clusters,
            n_init=20,
            random_state=seed,
            algorithm='lloyd',
            copy_x=True,
        )
        raw_labels = model.fit_predict(z)
    raw_labels = np.asarray(raw_labels, dtype=np.int64)
    unique_labels = np.unique(raw_labels)
    effective_k = int(unique_labels.size)
    labels = np.searchsorted(unique_labels, raw_labels).astype(np.int32)
    centers = np.vstack([z[labels == c].mean(axis=0) for c in range(effective_k)])
    diff = z - centers[labels]
    inertia = float(np.einsum('ij,ij->', diff, diff))
    warning_messages = [str(item.message) for item in caught]
    converged = bool(int(model.n_iter_) < int(model.max_iter))
    info = {
        'requested_k': int(k),
        'n_clusters': int(n_clusters),
        'effective_k': int(effective_k),
        'n_init': 20,
        'seed': int(seed),
        'n_iter': int(model.n_iter_),
        'max_iter': int(model.max_iter),
        'converged': converged,
        'inertia': inertia,
        'warnings': warning_messages,
        'n_clusters_reduced_for_small_n': bool(n_clusters < int(k)),
        'fewer_clusters_than_requested': bool(effective_k < int(k)),
    }
    return labels, centers, info


def _regularized_mahalanobis(pool: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    '''池均值 + LedoitWolf 收缩协方差；奇异时用伪逆，单样本距离记 0。'''
    n = int(pool.shape[0])
    d = int(pool.shape[1])
    info: Dict[str, Any] = {
        'n': n,
        'd': d,
        'single_sample': False,
        'lw_shrinkage': None,
        'covariance_rank': 0,
        'singular': False,
        'pinv_used': False,
        'fit_fallback': False,
        'fallback_euclidean': False,
        'negative_sq_count_clipped': 0,
        'finite': True,
        'warnings': [],
    }
    if n == 1:
        info['single_sample'] = True
        info['singular'] = True
        info['covariance_rank'] = 0
        return np.zeros(1, dtype=np.float64), pool[0].copy(), info

    fit_fallback = False
    try:
        model = LedoitWolf(assume_centered=False)
        model.fit(pool)
        center = np.asarray(model.location_, dtype=np.float64).reshape(d)
        cov = np.asarray(model.covariance_, dtype=np.float64).reshape(d, d)
        info['lw_shrinkage'] = float(model.shrinkage_)
    except Exception as exc:
        fit_fallback = True
        info['fit_fallback'] = True
        info['fit_error'] = '%s: %s' % (type(exc).__name__, exc)
        center = pool.mean(axis=0).astype(np.float64)
        cov = np.asarray(np.cov(pool, rowvar=False, bias=False), dtype=np.float64).reshape(d, d)
    cov = 0.5 * (cov + cov.T)
    finite_cov = bool(np.all(np.isfinite(cov)) and np.all(np.isfinite(center)))
    info['fit_fallback'] = fit_fallback
    if finite_cov:
        try:
            rank = int(np.linalg.matrix_rank(cov))
        except np.linalg.LinAlgError:
            finite_cov = False
            rank = 0
    else:
        rank = 0
    info['covariance_rank'] = int(rank)
    singular = (not finite_cov) or (rank < d)
    inv = None
    pinv_used = False
    if finite_cov and not singular:
        try:
            inv = np.linalg.inv(cov)
        except np.linalg.LinAlgError as exc:
            info['inv_error'] = '%s: %s' % (type(exc).__name__, exc)
            singular = True
    if inv is None:
        pinv_used = True
        if finite_cov:
            try:
                inv = np.linalg.pinv(cov, hermitian=True)
            except Exception as exc:
                info['pinv_error'] = '%s: %s' % (type(exc).__name__, exc)
                inv = None
    diff = pool - center[None, :]
    fallback_euclidean = False
    if inv is None:
        fallback_euclidean = True
    else:
        sq = np.einsum('ij,jk,ik->i', diff, inv, diff, optimize=True)
        if not np.all(np.isfinite(sq)):
            fallback_euclidean = True
        else:
            info['negative_sq_count_clipped'] = int(np.count_nonzero(sq < -_MONOTONE_TOL))
            dist = np.sqrt(np.maximum(sq, 0.0))
    if fallback_euclidean:
        dist = np.linalg.norm(diff, axis=1)
    info['lw_shrinkage'] = info['lw_shrinkage']
    info['singular'] = bool(singular)
    info['pinv_used'] = bool(pinv_used)
    info['fallback_euclidean'] = bool(fallback_euclidean)
    info['finite'] = bool(np.all(np.isfinite(dist)))
    return np.asarray(dist, dtype=np.float64), center, info


def _global_neighbor_density(
    z: np.ndarray,
    k: int = K_NEIGHBORS,
    gap: int = MIN_START_GAP,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    '''全局 10 近邻平均欧氏距离，排除 |i-j| < 100 的窗，按行分块精确计算。'''
    n = int(z.shape[0])
    k_use = min(int(k), max(n - 1, 0))
    density = np.full(n, np.inf, dtype=np.float64)
    neighbor_idx = np.full((n, int(k)), -1, dtype=np.int64)
    used = np.zeros(n, dtype=np.int64)
    eligible = np.zeros(n, dtype=np.int64)
    norms = np.einsum('ij,ij->i', z, z)
    target_bytes = 32 * 1024 * 1024
    chunk = max(16, min(2048, target_bytes // (8 * max(n, 1))))
    chunk = int(min(chunk, n))
    all_idx = np.arange(n, dtype=np.int64)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        rows = np.arange(start, end, dtype=np.int64)
        block = -2.0 * (z[start:end] @ z.T)
        block += norms[start:end, None]
        block += norms[None, :]
        np.maximum(block, 0.0, out=block)
        invalid = np.abs(rows[:, None] - all_idx[None, :]) < gap
        valid_mask = ~invalid
        eligible[start:end] = valid_mask.sum(axis=1)
        block[invalid] = np.inf
        if k_use == 0:
            continue
        part = np.argpartition(block, kth=k_use - 1, axis=1)[:, :k_use]
        part_dist = np.take_along_axis(block, part, axis=1)
        order = np.argsort(part_dist, axis=1, kind='stable')
        sel_idx = np.take_along_axis(part, order, axis=1)
        sel_dist = np.take_along_axis(part_dist, order, axis=1)
        sel_valid = np.take_along_axis(valid_mask, sel_idx, axis=1)
        sel_valid &= np.isfinite(sel_dist)
        counts = sel_valid.sum(axis=1)
        used[start:end] = counts
        neighbor_rows = np.full((end - start, int(k)), -1, dtype=np.int64)
        neighbor_rows[:, :k_use] = np.where(sel_valid, sel_idx, -1)
        neighbor_idx[start:end] = neighbor_rows
        if np.any(counts > 0):
            sel_euclid = np.sqrt(np.maximum(sel_dist, 0.0))
            sums = np.sum(np.where(sel_valid, sel_euclid, 0.0), axis=1)
            sub = density[start:end]
            has = counts > 0
            sub[has] = sums[has] / counts[has]

    sample_candidates = [0, n // 4, n // 2, (3 * n) // 4, n - 1]
    sample_indices = sorted(set(int(x) for x in sample_candidates))
    sample_errors: List[Optional[float]] = []
    sample_ok = True
    abs_idx = np.arange(n, dtype=np.int64)
    for i in sample_indices:
        j = np.flatnonzero(np.abs(abs_idx - i) >= gap)
        if j.size == 0:
            expected = float(np.inf)
        else:
            diff = z[j] - z[i]
            sq = np.einsum('ij,ij->i', diff, diff)
            kk = min(int(k), int(j.size))
            nth = np.partition(sq, kk - 1)[:kk]
            expected = float(np.mean(np.sqrt(np.maximum(nth, 0.0))))
        got = float(density[i])
        if np.isfinite(got) and np.isfinite(expected):
            error = abs(got - expected)
            if error > 1e-10 * max(1.0, abs(expected)):
                sample_ok = False
            sample_errors.append(float(error))
        elif (not np.isfinite(got)) and (not np.isfinite(expected)):
            sample_errors.append(0.0)
        else:
            sample_ok = False
            sample_errors.append(None)
    finite_errors = [float(x) for x in sample_errors if x is not None]
    sample_max = float(max(finite_errors)) if finite_errors else None

    valid_neighbors = neighbor_idx >= 0
    neighbor_count = int(valid_neighbors.sum())
    if neighbor_count:
        row_ids = np.repeat(np.arange(n, dtype=np.int64), int(k))[valid_neighbors.ravel()]
        col_ids = neighbor_idx[valid_neighbors]
        gaps = np.abs(row_ids - col_ids)
        min_observed_gap: Optional[int] = int(gaps.min())
        violations = int(np.sum(gaps < gap))
        self_neighbors = int(np.sum(gaps == 0))
    else:
        min_observed_gap = None
        violations = 0
        self_neighbors = 0
    short_used = int(np.sum(used < int(k)))
    short_eligible = int(np.sum(eligible < int(k)))
    no_eligible = int(np.sum(eligible == 0))
    nonfinite_density = int(np.sum(~np.isfinite(density)))
    neighbor_info: Dict[str, Any] = {
        'k': int(k),
        'min_start_gap': int(gap),
        'criterion': 'abs(start_i - start_j) >= %d' % int(gap),
        'windows_checked': n,
        'neighbors_checked': neighbor_count,
        'neighbor_rows_match_used': bool(neighbor_count == int(used.sum())),
        'min_observed_gap': min_observed_gap,
        'violations': violations,
        'self_neighbors': self_neighbors,
        'sample_indices': sample_indices,
        'sample_errors': sample_errors,
        'sample_max_abs_error': sample_max,
        'sample_ok': bool(sample_ok),
        'ok': bool(violations == 0 and self_neighbors == 0 and sample_ok and neighbor_count == int(used.sum())),
        'windows_with_fewer_than_k': short_used,
        'windows_with_fewer_than_k_eligible': short_eligible,
        'windows_with_no_eligible': no_eligible,
        'nonfinite_density_windows': nonfinite_density,
        'chunk_size': int(chunk),
    }
    return density, neighbor_idx, used, eligible, neighbor_info


def _decile_assign(
    distance: np.ndarray,
    tie_key: np.ndarray,
    p: np.ndarray,
    n_bins: int = N_DECILES,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    '''按距离由近到远排序后等数量切 n_bins 份；同距用固定随机键再按索引定序。'''
    n = int(distance.shape[0])
    labels = np.full(n, -1, dtype=np.int8)
    rates = np.full(n_bins, np.nan, dtype=np.float64)
    mean_p = np.full(n_bins, np.nan, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)
    order = np.lexsort((np.arange(n, dtype=np.int64), tie_key, distance))
    bins = np.array_split(order, n_bins)
    for b, members in enumerate(bins):
        m = int(members.size)
        if m == 0:
            continue
        labels[members] = b
        counts[b] = m
        rates[b] = float(np.mean(p[members] >= ANOMALY_THRESHOLD))
        mean_p[b] = float(np.mean(p[members]))
    return labels, rates, mean_p, counts


def _monotonicity_check(
    rates: np.ndarray,
    mean_p: np.ndarray,
    counts: np.ndarray,
) -> Dict[str, Any]:
    rates_arr = np.asarray(rates, dtype=np.float64)
    meanp_arr = np.asarray(mean_p, dtype=np.float64)
    counts_arr = np.asarray(counts, dtype=np.int64)
    all_rate_finite = bool(np.all(np.isfinite(rates_arr)))
    all_meanp_finite = bool(np.all(np.isfinite(meanp_arr)))
    if all_rate_finite and rates_arr.size >= 2:
        diffs = np.diff(rates_arr)
        nondecreasing: Optional[bool] = bool(np.all(diffs >= -_MONOTONE_TOL))
        strict_increase: Optional[bool] = bool(np.all(diffs > 0.0))
    else:
        nondecreasing = None
        strict_increase = None
    meanp_nondecreasing: Optional[bool] = None
    if all_meanp_finite and meanp_arr.size >= 2:
        meanp_nondecreasing = bool(np.all(np.diff(meanp_arr) >= -_MONOTONE_TOL))
    rho: Optional[float] = None
    if all_rate_finite and np.unique(rates_arr).size > 1:
        rho_val = np.corrcoef(
            rankdata(rates_arr, method='average'),
            np.arange(rates_arr.size, dtype=np.float64),
        )[0, 1]
        rho = float(rho_val) if np.isfinite(rho_val) else None
    rho_meanp: Optional[float] = None
    if all_meanp_finite and np.unique(meanp_arr).size > 1:
        rho_val = np.corrcoef(
            rankdata(meanp_arr, method='average'),
            np.arange(meanp_arr.size, dtype=np.float64),
        )[0, 1]
        rho_meanp = float(rho_val) if np.isfinite(rho_val) else None
    return {
        'counts': [int(x) for x in counts_arr],
        'rates': [float(x) if np.isfinite(x) else None for x in rates_arr],
        'mean_p': [float(x) if np.isfinite(x) else None for x in meanp_arr],
        'empty_bins': [int(i) for i, c in enumerate(counts_arr) if int(c) == 0],
        'nondecreasing': nondecreasing,
        'strict_increase': strict_increase,
        'mean_p_nondecreasing': meanp_nondecreasing,
        'spearman_rho': rho,
        'mean_p_spearman_rho': rho_meanp,
    }


def _all_three(values: Sequence[Optional[bool]]) -> Optional[bool]:
    if any(value is False for value in values):
        return False
    if values and all(value is True for value in values):
        return True
    return None


def _take_smallest(
    members: np.ndarray,
    score: np.ndarray,
    tie_key: np.ndarray,
    count: int,
) -> np.ndarray:
    members_i = np.asarray(members, dtype=np.int64)
    count_i = int(count)
    if count_i < 0 or count_i > int(members_i.size):
        raise RuntimeError('选择数量超出成员数')
    if count_i == 0:
        return np.empty(0, dtype=np.int64)
    primary = np.asarray(score)[members_i]
    order = np.lexsort((members_i, tie_key[members_i], primary))
    return members_i[order[:count_i]]


def _select_by_cluster(
    labels: np.ndarray,
    quotas: np.ndarray,
    p: np.ndarray,
    tie_key: np.ndarray,
    mahal: np.ndarray,
    ch_rank: np.ndarray,
    method: str,
) -> np.ndarray:
    if method == 'CR':
        score = tie_key
    elif method == 'CL':
        score = p
    elif method == 'CC':
        score = mahal
    elif method == 'CH':
        score = ch_rank
    else:
        raise ValueError('未知簇内方法: %s' % method)
    parts: List[np.ndarray] = []
    for c in range(int(np.asarray(quotas).size)):
        members = np.flatnonzero(labels == c).astype(np.int64)
        parts.append(_take_smallest(members, score, tie_key, int(quotas[c])))
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def _store_indices(
    pools: Dict[str, np.ndarray],
    key: str,
    indices: np.ndarray,
    n: int,
    expected: int,
) -> None:
    arr = np.asarray(indices, dtype=np.int64).reshape(-1)
    arr = np.sort(arr)
    if arr.size:
        if int(arr[0]) < 0 or int(arr[-1]) >= int(n):
            raise RuntimeError('池 %s 的索引越界' % key)
        if arr.size > 1 and bool(np.any(arr[1:] <= arr[:-1])):
            raise RuntimeError('池 %s 存在重复索引' % key)
    if int(arr.size) != int(expected):
        raise RuntimeError('池 %s 长度 %d，预期 %d' % (key, int(arr.size), int(expected)))
    if key in pools:
        raise RuntimeError('池键重复: %s' % key)
    pools[key] = arr


def select(z: Any, p: Any, seed: Any) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], Dict[str, Any]]:
    '''执行 20/60/80 等预算筛选和仅筛选诊断，返回 (pools, aux, checks)。'''
    z_arr, p_arr, seed_i = _validate_inputs(z, p, seed)
    with _single_thread_blas():
        return _select_impl(z_arr, p_arr, seed_i)


def _select_impl(
    z: np.ndarray,
    p: np.ndarray,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], Dict[str, Any]]:
    n = int(z.shape[0])
    d = int(z.shape[1])
    all_idx = np.arange(n, dtype=np.int64)
    tie_key = np.random.default_rng(seed).random(n).astype(np.float64)
    budget_counts = {q: (n * q) // 100 for q in BUDGET_PERCENTS}

    density, neighbor_idx, neighbor_used, neighbor_eligible, neighbor_info = (
        _global_neighbor_density(z, K_NEIGHBORS, MIN_START_GAP)
    )
    global_mahal, global_center, global_cov_info = _regularized_mahalanobis(z)
    global_euclid = np.linalg.norm(z - global_center[None, :], axis=1)

    cluster_arrays: Dict[int, Dict[str, Any]] = {}
    for k in K_VALUES:
        labels, centers, kmeans_info = _fit_kmeans(z, k, seed)
        effective_k = int(centers.shape[0])
        sizes = np.bincount(labels, minlength=effective_k).astype(np.int64)
        euclid = np.linalg.norm(z - centers[labels], axis=1)
        mahal = np.empty(n, dtype=np.float64)
        cluster_cov_info: List[Dict[str, Any]] = []
        for c in range(effective_k):
            members = np.flatnonzero(labels == c).astype(np.int64)
            dist_c, _, info_c = _regularized_mahalanobis(z[members])
            mahal[members] = dist_c
            info_c = dict(info_c)
            info_c['cluster'] = int(c)
            cluster_cov_info.append(info_c)
        pct_p = np.empty(n, dtype=np.float64)
        pct_mahal = np.empty(n, dtype=np.float64)
        for c in range(effective_k):
            members = np.flatnonzero(labels == c).astype(np.int64)
            m = int(members.size)
            if m == 1:
                pct_p[members] = 0.5
                pct_mahal[members] = 0.5
            else:
                pct_p[members] = (rankdata(p[members], method='average') - 0.5) / float(m)
                pct_mahal[members] = (rankdata(mahal[members], method='average') - 0.5) / float(m)
        ch_rank = 0.5 * (pct_p + pct_mahal)
        quotas = {q: _allocate_quotas(sizes, budget_counts[q]) for q in BUDGET_PERCENTS}
        cluster_arrays[k] = {
            'labels': labels,
            'centers': centers,
            'sizes': sizes,
            'kmeans': kmeans_info,
            'euclid': euclid,
            'mahal': mahal,
            'cluster_cov': cluster_cov_info,
            'pct_p': pct_p,
            'pct_mahal': pct_mahal,
            'ch_rank': ch_rank,
            'quotas': quotas,
        }

    decile_global: Dict[str, Dict[str, Any]] = {}
    for metric, values in (('euclid', global_euclid), ('mahal', global_mahal)):
        lab, rates, meanp, counts = _decile_assign(values, tie_key, p)
        decile_global[metric] = {
            'labels': lab,
            'rates': rates,
            'mean_p': meanp,
            'counts': counts,
            'check': _monotonicity_check(rates, meanp, counts),
        }

    decile_pooled: Dict[int, Dict[str, Dict[str, Any]]] = {}
    decile_within: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for k in K_VALUES:
        ca = cluster_arrays[k]
        labels = ca['labels']
        effective_k = int(ca['centers'].shape[0])
        decile_pooled[k] = {}
        decile_within[k] = {}
        for metric, values in (('euclid', ca['euclid']), ('mahal', ca['mahal'])):
            lab, rates, meanp, counts = _decile_assign(values, tie_key, p)
            decile_pooled[k][metric] = {
                'labels': lab,
                'rates': rates,
                'mean_p': meanp,
                'counts': counts,
                'check': _monotonicity_check(rates, meanp, counts),
            }
            within_labels = np.full(n, -1, dtype=np.int8)
            within_rates = np.full((effective_k, N_DECILES), np.nan, dtype=np.float64)
            within_meanp = np.full((effective_k, N_DECILES), np.nan, dtype=np.float64)
            within_counts = np.zeros((effective_k, N_DECILES), dtype=np.int64)
            per_cluster: List[Dict[str, Any]] = []
            for c in range(effective_k):
                members = np.flatnonzero(labels == c).astype(np.int64)
                local_lab, local_rates, local_meanp, local_counts = _decile_assign(
                    values[members], tie_key[members], p[members]
                )
                within_labels[members] = local_lab
                within_rates[c] = local_rates
                within_meanp[c] = local_meanp
                within_counts[c] = local_counts
                check_c = _monotonicity_check(local_rates, local_meanp, local_counts)
                check_c['cluster'] = int(c)
                check_c['n'] = int(members.size)
                per_cluster.append(check_c)
            within_all = _all_three([item['nondecreasing'] for item in per_cluster])
            decile_within[k][metric] = {
                'labels': within_labels,
                'rates': within_rates,
                'mean_p': within_meanp,
                'counts': within_counts,
                'per_cluster': per_cluster,
                'all_nondecreasing': within_all,
            }

    pools: Dict[str, np.ndarray] = {}
    expected_lengths: Dict[str, int] = {}

    def add_pool(key: str, indices: np.ndarray, expected: int) -> None:
        _store_indices(pools, key, indices, n, int(expected))
        expected_lengths[key] = int(expected)

    for q in BUDGET_PERCENTS:
        budget = int(budget_counts[q])
        add_pool('R%d' % q, _take_smallest(all_idx, tie_key, tie_key, budget), budget)
        add_pool('L%d' % q, _take_smallest(all_idx, p, tie_key, budget), budget)
        add_pool('G%d' % q, _take_smallest(all_idx, density, tie_key, budget), budget)
        add_pool('D%d' % q, _take_smallest(all_idx, global_mahal, tie_key, budget), budget)
        ca5 = cluster_arrays[5]
        for method in CLUSTER_METHODS:
            chosen = _select_by_cluster(
                ca5['labels'], ca5['quotas'][q], p, tie_key, ca5['mahal'], ca5['ch_rank'], method
            )
            add_pool('%s%d' % (method, q), chosen, budget)

    for k in (3, 10):
        ca = cluster_arrays[k]
        for q in BUDGET_PERCENTS:
            budget = int(budget_counts[q])
            for method in CLUSTER_METHODS:
                chosen = _select_by_cluster(
                    ca['labels'], ca['quotas'][q], p, tie_key, ca['mahal'], ca['ch_rank'], method
                )
                add_pool('K%d_%s%d' % (k, method, q), chosen, budget)

    for k in K_VALUES:
        ca = cluster_arrays[k]
        effective_k = int(ca['centers'].shape[0])
        for q in BUDGET_PERCENTS:
            budget = int(budget_counts[q])
            e_parts: List[np.ndarray] = []
            m_parts: List[np.ndarray] = []
            for c in range(effective_k):
                members = np.flatnonzero(ca['labels'] == c).astype(np.int64)
                quota_c = int(ca['quotas'][q][c])
                e_core = _take_smallest(members, ca['euclid'], tie_key, quota_c)
                m_core = _take_smallest(members, ca['mahal'], tie_key, quota_c)
                add_pool('EUC%d_C%d_%d' % (k, c, q), e_core, quota_c)
                add_pool('MAH%d_C%d_%d' % (k, c, q), m_core, quota_c)
                e_parts.append(e_core)
                m_parts.append(m_core)
            e_union = np.concatenate(e_parts) if e_parts else np.empty(0, dtype=np.int64)
            m_union = np.concatenate(m_parts) if m_parts else np.empty(0, dtype=np.int64)
            add_pool('EUC%d_%d' % (k, q), e_union, budget)
            add_pool('MAH%d_%d' % (k, q), m_union, budget)

    largest: Dict[int, Dict[str, Any]] = {}
    for k in K_VALUES:
        ca = cluster_arrays[k]
        sizes = ca['sizes']
        max_size = int(sizes.max())
        max_label = int(np.argmax(sizes))
        max_indices = np.flatnonzero(ca['labels'] == max_label).astype(np.int64)
        max_random = _take_smallest(all_idx, tie_key, tie_key, max_size)
        max_low = _take_smallest(all_idx, p, tie_key, max_size)
        add_pool('MAXC%d' % k, max_indices, max_size)
        add_pool('MAXC%d_RANDOM' % k, max_random, max_size)
        add_pool('MAXC%d_LOW' % k, max_low, max_size)
        largest[k] = {
            'label': max_label,
            'size': max_size,
            'size_ties': int(np.sum(sizes == max_size)),
            'tie_break': 'lowest_cluster_label',
            'random_overlap': int(np.intersect1d(max_indices, max_random, assume_unique=True).size),
            'low_overlap': int(np.intersect1d(max_indices, max_low, assume_unique=True).size),
        }

    aux: Dict[str, Any] = {
        'n_windows': np.asarray(n, dtype=np.int64),
        'dim': np.asarray(d, dtype=np.int64),
        'seed': np.asarray(seed, dtype=np.int64),
        'budgets': np.asarray(BUDGET_PERCENTS, dtype=np.int64),
        'budget_counts': np.asarray([budget_counts[q] for q in BUDGET_PERCENTS], dtype=np.int64),
        'start_index': all_idx.copy(),
        'p': p.copy(),
        'tie_key': tie_key.copy(),
        'anomaly_threshold': np.asarray(ANOMALY_THRESHOLD, dtype=np.float64),
        'g_density': density.copy(),
        'g_neighbor_idx': neighbor_idx.copy(),
        'g_neighbor_count': neighbor_used.copy(),
        'g_eligible_count': neighbor_eligible.copy(),
        'g_euclid': global_euclid.astype(np.float64).copy(),
        'g_mahal': global_mahal.astype(np.float64).copy(),
        'g_mean': global_center.astype(np.float64).copy(),
    }
    for k in K_VALUES:
        ca = cluster_arrays[k]
        suffix = str(k)
        aux['cluster' + suffix] = ca['labels'].astype(np.int32).copy()
        aux['cluster' + suffix + '_sizes'] = ca['sizes'].astype(np.int64).copy()
        aux['cluster' + suffix + '_centers'] = ca['centers'].astype(np.float64).copy()
        aux['cluster' + suffix + '_quota'] = np.vstack(
            [ca['quotas'][q] for q in BUDGET_PERCENTS]
        ).astype(np.int64)
        for q in BUDGET_PERCENTS:
            aux['cluster' + suffix + '_quota' + str(q)] = ca['quotas'][q].astype(np.int64).copy()
        for name in ('euclid', 'mahal', 'pct_p', 'pct_mahal', 'ch_rank'):
            aux[name + suffix] = ca[name].astype(np.float64).copy()
        km = ca['kmeans']
        aux['kmeans' + suffix + '_effective_k'] = np.asarray(km['effective_k'], dtype=np.int64)
        aux['kmeans' + suffix + '_n_iter'] = np.asarray(km['n_iter'], dtype=np.int64)
        aux['kmeans' + suffix + '_converged'] = np.asarray(km['converged'], dtype=np.bool_)
        aux['kmeans' + suffix + '_inertia'] = np.asarray(km['inertia'], dtype=np.float64)
        aux['maxc' + suffix + '_label'] = np.asarray(largest[k]['label'], dtype=np.int64)
        aux['maxc' + suffix + '_size'] = np.asarray(largest[k]['size'], dtype=np.int64)
        aux['maxc' + suffix + '_random_overlap'] = np.asarray(largest[k]['random_overlap'], dtype=np.int64)
        aux['maxc' + suffix + '_low_overlap'] = np.asarray(largest[k]['low_overlap'], dtype=np.int64)

    for metric in ('euclid', 'mahal'):
        gd = decile_global[metric]
        aux['decile_%s_global' % metric] = gd['labels'].astype(np.int8).copy()
        aux['decile_rate_%s_global' % metric] = gd['rates'].astype(np.float64).copy()
        aux['decile_meanp_%s_global' % metric] = gd['mean_p'].astype(np.float64).copy()
        aux['decile_count_%s_global' % metric] = gd['counts'].astype(np.int64).copy()
        for k in K_VALUES:
            pd = decile_pooled[k][metric]
            aux['decile_%s%d' % (metric, k)] = pd['labels'].astype(np.int8).copy()
            aux['decile_rate_%s%d' % (metric, k)] = pd['rates'].astype(np.float64).copy()
            aux['decile_meanp_%s%d' % (metric, k)] = pd['mean_p'].astype(np.float64).copy()
            aux['decile_count_%s%d' % (metric, k)] = pd['counts'].astype(np.int64).copy()
            wd = decile_within[k][metric]
            aux['within_decile_%s%d' % (metric, k)] = wd['labels'].astype(np.int8).copy()
            aux['within_rate_%s%d' % (metric, k)] = wd['rates'].astype(np.float64).copy()
            aux['within_meanp_%s%d' % (metric, k)] = wd['mean_p'].astype(np.float64).copy()
            aux['within_count_%s%d' % (metric, k)] = wd['counts'].astype(np.int64).copy()

    core_keys = ['%s%d' % (m, q) for q in BUDGET_PERCENTS for m in MAIN_METHODS]
    diag_keys = [
        'K%d_%s%d' % (k, m, q)
        for k in (3, 10)
        for q in BUDGET_PERCENTS
        for m in CLUSTER_METHODS
    ]
    all_lengths = all(int(pools[key].size) == int(expected_lengths[key]) for key in expected_lengths)
    all_int = all(pools[key].dtype.kind in 'iu' for key in pools)
    all_sorted_unique = all(
        pools[key].size <= 1 or bool(np.all(pools[key][1:] > pools[key][:-1])) for key in pools
    )
    all_in_range = all(
        pools[key].size == 0 or (int(pools[key][0]) >= 0 and int(pools[key][-1]) < n) for key in pools
    )
    key_set_ok = set(expected_lengths) == set(pools)

    mahal_equals_cc: Dict[str, bool] = {}
    for q in BUDGET_PERCENTS:
        mahal_equals_cc[str(q)] = bool(np.array_equal(pools['MAH5_%d' % q], pools['CC%d' % q]))
    euclid_union_ok = True
    mahal_union_ok = True
    for k in K_VALUES:
        effective_k = int(cluster_arrays[k]['centers'].shape[0])
        for q in BUDGET_PERCENTS:
            e_parts = [pools['EUC%d_C%d_%d' % (k, c, q)] for c in range(effective_k)]
            m_parts = [pools['MAH%d_C%d_%d' % (k, c, q)] for c in range(effective_k)]
            e_union = np.sort(np.concatenate(e_parts))
            m_union = np.sort(np.concatenate(m_parts))
            if not np.array_equal(e_union, pools['EUC%d_%d' % (k, q)]):
                euclid_union_ok = False
            if not np.array_equal(m_union, pools['MAH%d_%d' % (k, q)]):
                mahal_union_ok = False

    largest_checks: Dict[str, Any] = {}
    largest_ok = True
    for k in K_VALUES:
        entry = largest[k]
        random_size = int(pools['MAXC%d_RANDOM' % k].size)
        low_size = int(pools['MAXC%d_LOW' % k].size)
        whole_size = int(pools['MAXC%d' % k].size)
        same_size = (random_size == int(entry['size']) == low_size == whole_size)
        largest_ok = largest_ok and same_size
        largest_checks[str(k)] = {
            'label': int(entry['label']),
            'size': int(entry['size']),
            'size_ties': int(entry['size_ties']),
            'tie_break': entry['tie_break'],
            'whole_size': whole_size,
            'random_size': random_size,
            'low_size': low_size,
            'controls_same_size': bool(same_size),
            'random_overlap': int(entry['random_overlap']),
            'low_overlap': int(entry['low_overlap']),
        }

    quota_checks: Dict[str, Any] = {}
    quota_ok = True
    for k in K_VALUES:
        ca = cluster_arrays[k]
        quota_checks[str(k)] = {}
        for q in BUDGET_PERCENTS:
            quotas = ca['quotas'][q]
            budget = int(budget_counts[q])
            ok_q = (
                int(quotas.sum()) == budget
                and bool(np.all(quotas >= 0))
                and bool(np.all(quotas <= ca['sizes']))
            )
            quota_ok = quota_ok and ok_q
            quota_checks[str(k)][str(q)] = {
                'budget': budget,
                'sum': int(quotas.sum()),
                'ok': bool(ok_q),
                'per_cluster': [int(x) for x in quotas],
            }

    core_ok = bool(euclid_union_ok and mahal_union_ok and all(mahal_equals_cc.values()))
    selection_ok = bool(
        all_lengths and all_int and all_sorted_unique and all_in_range and key_set_ok
        and core_ok and largest_ok and quota_ok
    )
    hard_ok = bool(selection_ok and neighbor_info['ok'])

    reasons: List[str] = []
    constant_cols = [int(j) for j in range(d) if bool(np.all(z[:, j] == z[0, j]))]
    if constant_cols:
        reasons.append('constant_feature_columns')
    constant_p = bool(np.all(p == p[0]))
    if constant_p:
        reasons.append('constant_p')
    if n == 1:
        reasons.append('global_single_sample')
    if global_cov_info['fit_fallback']:
        reasons.append('global_covariance_fit_fallback')
    if global_cov_info['pinv_used']:
        reasons.append('global_covariance_pinv')
    if global_cov_info['fallback_euclidean']:
        reasons.append('global_distance_euclidean_fallback')
    if not global_cov_info['finite']:
        reasons.append('global_distance_nonfinite')

    single_sample_clusters: Dict[str, List[int]] = {}
    pinv_clusters: Dict[str, List[int]] = {}
    for k in K_VALUES:
        ca = cluster_arrays[k]
        km = ca['kmeans']
        if km['n_clusters_reduced_for_small_n']:
            reasons.append('K%d_kmeans_reduced_for_small_n' % k)
        if km['effective_k'] < k:
            reasons.append('K%d_kmeans_fewer_clusters_than_requested' % k)
        if not km['converged']:
            reasons.append('K%d_kmeans_not_converged' % k)
        if km['warnings']:
            reasons.append('K%d_kmeans_warnings' % k)
        singles: List[int] = []
        pinvs: List[int] = []
        for info_c in ca['cluster_cov']:
            c = int(info_c['cluster'])
            if info_c['single_sample']:
                singles.append(c)
                reasons.append('K%d_cluster%d_single_sample' % (k, c))
            if info_c['fit_fallback']:
                reasons.append('K%d_cluster%d_covariance_fit_fallback' % (k, c))
            if info_c['pinv_used']:
                pinvs.append(c)
                reasons.append('K%d_cluster%d_covariance_pinv' % (k, c))
            if info_c['fallback_euclidean']:
                reasons.append('K%d_cluster%d_distance_euclidean_fallback' % (k, c))
            if not info_c['finite']:
                reasons.append('K%d_cluster%d_distance_nonfinite' % (k, c))
        single_sample_clusters[str(k)] = singles
        pinv_clusters[str(k)] = pinvs

    if (neighbor_info['windows_with_fewer_than_k'] > 0
            or neighbor_info['windows_with_fewer_than_k_eligible'] > 0):
        reasons.append('density_fewer_than_k_neighbors')
    if neighbor_info['windows_with_no_eligible'] > 0:
        reasons.append('density_no_eligible_neighbors')
    if neighbor_info['nonfinite_density_windows'] > 0:
        reasons.append('density_nonfinite')
    if not neighbor_info['ok']:
        reasons.append('neighbor_exclusion_failed')

    empty_global: Dict[str, List[int]] = {}
    for metric in ('euclid', 'mahal'):
        empty_global[metric] = [
            int(i) for i, c in enumerate(decile_global[metric]['counts']) if int(c) == 0
        ]
    empty_pooled: Dict[str, Dict[str, List[int]]] = {}
    empty_within: Dict[str, Dict[str, List[List[int]]]] = {}
    any_empty_pooled = any(bool(v) for v in empty_global.values())
    any_empty_within = False
    for k in K_VALUES:
        empty_pooled[str(k)] = {}
        empty_within[str(k)] = {}
        for metric in ('euclid', 'mahal'):
            empty_pooled[str(k)][metric] = [
                int(i) for i, c in enumerate(decile_pooled[k][metric]['counts']) if int(c) == 0
            ]
            rows = decile_within[k][metric]['counts']
            empty_within[str(k)][metric] = [
                [int(i) for i, c in enumerate(row) if int(c) == 0] for row in rows
            ]
            any_empty_pooled = any_empty_pooled or bool(empty_pooled[str(k)][metric])
            any_empty_within = any_empty_within or any(bool(row) for row in empty_within[str(k)][metric])
    if any_empty_pooled:
        reasons.append('empty_decile_bins')
    if any_empty_within:
        reasons.append('within_cluster_empty_decile_bins')
    if not selection_ok:
        reasons.append('selection_invariants_failed')
    reasons = list(dict.fromkeys(reasons))

    degenerate: Dict[str, Any] = {
        'any': bool(reasons),
        'reasons': reasons,
        'kmeans': {str(k): cluster_arrays[k]['kmeans'] for k in K_VALUES},
        'covariance': {
            'global': global_cov_info,
            'clusters': {str(k): cluster_arrays[k]['cluster_cov'] for k in K_VALUES},
        },
        'single_sample_clusters': single_sample_clusters,
        'pseudo_inverse_used': {
            'global': bool(global_cov_info['pinv_used']),
            'clusters': pinv_clusters,
        },
        'constant_features': {'count': len(constant_cols), 'columns': constant_cols},
        'constant_p': constant_p,
        'density': {
            'windows_with_fewer_than_k': int(neighbor_info['windows_with_fewer_than_k']),
            'windows_with_fewer_than_k_eligible': int(neighbor_info['windows_with_fewer_than_k_eligible']),
            'windows_with_no_eligible': int(neighbor_info['windows_with_no_eligible']),
            'nonfinite_density_windows': int(neighbor_info['nonfinite_density_windows']),
        },
        'empty_deciles': {
            'global': empty_global,
            'pooled_by_cluster_center': empty_pooled,
            'within_cluster': empty_within,
        },
    }

    monotonicity: Dict[str, Any] = {
        'anomaly_threshold': float(ANOMALY_THRESHOLD),
        'anomaly_definition': 'rate of p >= threshold',
        'ordering': 'distance ascending (nearest to farthest), equal-count deciles; ties by fixed random key then index',
        'global': {metric: decile_global[metric]['check'] for metric in ('euclid', 'mahal')},
        'pooled_by_cluster_center': {},
        'within_cluster': {},
    }
    pooled_values: List[Optional[bool]] = []
    within_values: List[Optional[bool]] = []
    for metric in ('euclid', 'mahal'):
        pooled_values.append(decile_global[metric]['check']['nondecreasing'])
    for k in K_VALUES:
        k_name = 'K%d' % k
        monotonicity['pooled_by_cluster_center'][k_name] = {}
        monotonicity['within_cluster'][k_name] = {}
        for metric in ('euclid', 'mahal'):
            pooled_check = decile_pooled[k][metric]['check']
            monotonicity['pooled_by_cluster_center'][k_name][metric] = pooled_check
            pooled_values.append(pooled_check['nondecreasing'])
            wd = decile_within[k][metric]
            monotonicity['within_cluster'][k_name][metric] = {
                'per_cluster': wd['per_cluster'],
                'all_nondecreasing': wd['all_nondecreasing'],
            }
            within_values.append(wd['all_nondecreasing'])
    monotonicity['all_pooled_nondecreasing'] = _all_three(pooled_values)
    monotonicity['all_within_cluster_nondecreasing'] = _all_three(within_values)

    checks: Dict[str, Any] = {
        'schema_version': 1,
        'api': 'select9.select',
        'ok': hard_ok,
        'n_windows': n,
        'dim': d,
        'seed': int(seed),
        'budgets_percent': list(BUDGET_PERCENTS),
        'budget_counts': {str(q): int(budget_counts[q]) for q in BUDGET_PERCENTS},
        'methods': list(MAIN_METHODS),
        'cluster_methods': list(CLUSTER_METHODS),
        'k_values': list(K_VALUES),
        'pool_key_count': int(len(pools)),
        'aux_key_count': int(len(aux)),
        'compute': {
            'cpu_only': True,
            'blas_limit': 'threadpool_limits(limits=1)' if _threadpool_limits is not None else 'environment_only',
            'g_chunk_size': int(neighbor_info['chunk_size']),
        },
        'selection': {
            'all_lengths_match': bool(all_lengths),
            'all_sorted_unique': bool(all_sorted_unique),
            'all_in_range': bool(all_in_range),
            'all_int_dtype': bool(all_int),
            'key_set_matches_expected': bool(key_set_ok),
            'core_keys': core_keys,
            'cluster_diag_keys': diag_keys,
        },
        'core': {
            'mahal_equals_cc': mahal_equals_cc,
            'euclid_union_matches_parts': bool(euclid_union_ok),
            'mahal_union_matches_parts': bool(mahal_union_ok),
            'ok': core_ok,
        },
        'largest_cluster': largest_checks,
        'quotas': {
            'ok': quota_ok,
            'by_k': quota_checks,
        },
        'neighbor_exclusion': neighbor_info,
        'degenerate': degenerate,
        'degraded': bool(reasons),
        'monotonicity': monotonicity,
        'definitions': {
            'budget': 'floor(q*N/100) distinct start indices per pool',
            'g_density': 'mean Euclidean distance to 10 nearest windows with abs(start_i - start_j) >= 100',
            'd': 'global mean and LedoitWolf shrinkage covariance',
            'cc': 'within-cluster mean and LedoitWolf shrinkage covariance',
            'ch': 'mean of within-cluster average-rank percentiles of p and Mahalanobis distance; singleton percentile is 0.5',
            'core_keys': 'EUCk_Cc_q / MAHk_Cc_q are quota-sized per-cluster cores; EUCk_q / MAHk_q are their unions for k=3,5,10',
            'largest_cluster_keys': 'MAXCk is the whole largest cluster; MAXCk_RANDOM and MAXCk_LOW are global same-size controls',
            'training': 'selection-only diagnostics; no adaptation, training, labels, or historical metrics are used',
        },
    }
    checks_safe = _json_safe(checks)
    json.dumps(checks_safe, allow_nan=False)
    return pools, aux, checks_safe


def _synthetic_data(n: int = 240, d: int = 6, seed: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 5, size=n)
    centers = rng.normal(0.0, 2.5, size=(5, d))
    z = centers[labels] + 0.4 * rng.normal(size=(n, d))
    radial = np.linalg.norm(z - centers[labels], axis=1)
    logits = 0.8 * (radial - np.median(radial)) + 0.35 * rng.normal(size=n)
    p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    z = (z - z.mean(axis=0)) / np.maximum(z.std(axis=0), 1e-9)
    return z.astype(np.float64), p.astype(np.float64)


def _synthetic_self_test() -> Dict[str, Any]:
    import io
    z, p = _synthetic_data()
    n = int(z.shape[0])
    pools, aux, checks = select(z, p, seed=123)
    for q in BUDGET_PERCENTS:
        budget = (n * q) // 100
        for method in MAIN_METHODS:
            key = '%s%d' % (method, q)
            assert key in pools, key
            assert int(pools[key].size) == budget, key
    for key in ('K3_CR60', 'K3_CL60', 'K3_CC60', 'K3_CH60',
                'K10_CR60', 'K10_CL60', 'K10_CC60', 'K10_CH60',
                'MAXC5', 'MAXC5_RANDOM', 'MAXC5_LOW',
                'EUC5_C0_60', 'MAH5_C0_60', 'EUC5_60', 'MAH5_60'):
        assert key in pools, key
    for key, arr in pools.items():
        assert isinstance(arr, np.ndarray), key
        assert arr.ndim == 1, key
        assert arr.dtype == np.int64, key
        if arr.size > 1:
            assert bool(np.all(arr[1:] > arr[:-1])), key
        if arr.size:
            assert int(arr[0]) >= 0 and int(arr[-1]) < n, key
    assert np.array_equal(pools['MAH5_60'], pools['CC60'])
    assert bool(checks['ok'])
    assert checks['selection']['all_lengths_match']
    assert checks['selection']['all_sorted_unique']
    assert checks['selection']['all_in_range']
    assert checks['selection']['all_int_dtype']
    assert checks['core']['ok']
    assert checks['quotas']['ok']
    ne = checks['neighbor_exclusion']
    assert ne['ok'] and ne['violations'] == 0 and ne['self_neighbors'] == 0
    assert int(ne['min_observed_gap']) >= 100
    assert ne['sample_max_abs_error'] is not None
    assert float(ne['sample_max_abs_error']) < 1e-8
    for key in ('cluster3', 'cluster5', 'cluster10', 'cluster5_quota', 'cluster5_quota60',
                'p', 'tie_key', 'g_density', 'decile_euclid5', 'decile_mahal5',
                'within_rate_mahal5', 'maxc5_label', 'euclid5', 'mahal5'):
        assert key in aux, key
    assert np.array_equal(aux['cluster5'].shape, (n,))
    assert int(aux['cluster5_quota'].shape[0]) == len(BUDGET_PERCENTS)
    assert int(aux['g_neighbor_idx'].shape[1]) == K_NEIGHBORS
    json.dumps(checks, allow_nan=False)
    with io.BytesIO() as buffer:
        np.savez(buffer, **aux)
        buffer.seek(0)
        with np.load(buffer, allow_pickle=False) as data:
            aux_keys = set(data.files)
            assert 'cluster5' in aux_keys
            assert 'cluster3' in aux_keys and 'cluster10' in aux_keys
            assert 'decile_euclid5' in aux_keys

    pools_again, _, _ = select(z, p, seed=123)
    for key in pools:
        assert np.array_equal(pools[key], pools_again[key]), key

    n_small = 80
    z_small = np.zeros((n_small, 3), dtype=np.float64)
    p_small = np.full(n_small, 0.25, dtype=np.float64)
    pools_small, aux_small, checks_small = select(z_small, p_small, seed=0)
    assert checks_small['degraded'] is True
    assert checks_small['neighbor_exclusion']['ok'] is True
    assert checks_small['neighbor_exclusion']['violations'] == 0
    assert checks_small['neighbor_exclusion']['windows_with_no_eligible'] == n_small
    assert checks_small['neighbor_exclusion']['min_observed_gap'] is None
    assert bool(np.all(aux_small['cluster5'] == 0))
    assert bool(np.all(aux_small['mahal5'] == 0.0))
    for q in BUDGET_PERCENTS:
        budget = (n_small * q) // 100
        for method in MAIN_METHODS:
            assert int(pools_small['%s%d' % (method, q)].size) == budget
    json.dumps(checks_small, allow_nan=False)

    z_tiny = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    p_tiny = np.array([0.2, 0.8], dtype=np.float64)
    _, aux_tiny, checks_tiny = select(z_tiny, p_tiny, seed=3)
    assert checks_tiny['degraded'] is True
    json.dumps(checks_tiny, allow_nan=False)
    with io.BytesIO() as buffer:
        np.savez(buffer, **aux_tiny)
        buffer.seek(0)
        with np.load(buffer, allow_pickle=False) as data:
            assert 'cluster5' in data.files

    summary = {
        'status': 'ok',
        'n_windows': n,
        'pool_key_count': len(pools),
        'aux_key_count': len(aux),
        'checks_ok': bool(checks['ok']),
        'normal_degraded': bool(checks['degraded']),
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return summary


if __name__ == '__main__':
    _synthetic_self_test()

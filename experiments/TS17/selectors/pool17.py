"""TS17 无标签选择器（pool17）。

公共接口
--------
build(machine, seed, model, x, p, z) -> (pools, flows)

- machine: 机器名字符串，任意后缀整数（含 machine-2-2..9、machine-3-2..11）；
  后缀完整解析，不截取末位。
- seed: 整数种子（42/1234/2026 等）。
- model: 设备上的冻结 TS5_v2/run5.make_s1_model 模型（需 encode/classifier）。
- x: GPU torch.Tensor，[N, 100, 38]，标准化目标窗。
- p: 一维 numpy 概率 [N]。
- z: 二维 numpy 特征 [N, D]（全窗末步冻结特征）。
- 返回值 pools, flows 均为 dict[str, numpy.ndarray]，值全部 int64。
  pools 含 L、Q，并与 flows 同样含：
  UU, D60, G60, TP, TPr, G_TP, MatchTP_1..3, MatchTPr_1..3。
  flows 每个数组形状为 (200, 128)；参考索引不由本模块返回。

严格复用
--------
- 依赖以唯一模块名从同目录复制件加载，避免主程序 sys.path.insert(0, "selectors") 后
  与其他包名冲突：
  _pool17_select9.py  = TS9/selection/select9.py（原样复制）
  _pool17_response.py = TS11/sig/response.py（原样复制）
  _pool17_temporal.py = TS11/fit/temporal.py（原样复制）
  _pool17_design.py   = TS12/design/design.py（原样复制）
- TS9 D60/G60/g_density 直接调用复制件中的 _validate_inputs、_global_neighbor_density、
  _regularized_mahalanobis、_take_smallest（与 select9 内部构造完全相同的调用），
  仅跳过本次输出不需要的 KMeans/分层诊断计算。
- TS11 P 复用 response.py 的 Mask/Noise 四次扰动、SeedSequence 标签、批大小 256、
  百分位秩与 P 公式；模型前向调用 response._infer_windows（设备上 eval/no_grad）。
  因接口没有 ref/blocks 且 TS16 不需要恢复项 V/V0，未计算 V/V0/Zero/Drop 部分。
  输入 x 为 GPU tensor，按 256 批在 CPU 上执行与原实现相同的 float32 扰动/加噪算术，
  再交回 GPU 前向，避免整窗 CPU 前向或一次性整窗拷贝。
- TS11 T 调用复制的 temporal.temporal(p, tie_key, z)["T"]。
- TS16 的 pct/top/L/Q/count/等量 target 计算逐行复用；Qmatch 与 Match 流直接调用
  复制件 design.build 的 TP_Qmatch_1..3 及 map__TP__Qmatch__r1..3。
- flows 的基准整数流按 TS3 build_sampling 的 alignment_orig_idx 精确生成，再按
  TS16/TS13 的 u=(orig + default_rng(seed+完整后缀*100000).random((200,128)))/N。
- 参考索引 ref 由主程序处理，本模块不读取、不返回。
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys

import numpy as np
from scipy.stats import rankdata

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_dependency(module_name, filename):
    path = os.path.join(_HERE, filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load TS17 dependency: " + path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_select9 = _load_dependency("_pool17_select9", "_pool17_select9.py")
_response = _load_dependency("_pool17_response", "_pool17_response.py")
_temporal = _load_dependency("_pool17_temporal", "_pool17_temporal.py")
_design = _load_dependency("_pool17_design", "_pool17_design.py")

GROUP_NAMES = (
    "UU", "D60", "G60", "TP", "TPr", "G_TP",
    "MatchTP_1", "MatchTP_2", "MatchTP_3",
    "MatchTPr_1", "MatchTPr_2", "MatchTPr_3",
)
POOL_NAMES = ("L", "Q") + GROUP_NAMES


def _machine_suffix(machine):
    text = str(machine)
    parts = text.rsplit("-", 1)
    if len(parts) != 2 or not parts[1].isdigit():
        raise ValueError("machine name must end with a full integer suffix: %r" % (machine,))
    value = int(parts[1])
    if value < 0:
        raise ValueError("machine suffix must be non-negative: %r" % (machine,))
    return value


def _compute_p_signal(model, x, p, z, seed):
    """TS11 response.py 的扰动 P 分支；模型前向在设备上，扰动与 RNG 严格同式。"""
    import torch

    if model is None or x is None:
        raise ValueError("model and x are required when P response is not supplied")
    if not hasattr(model, "encode") or not hasattr(model, "classifier"):
        raise TypeError("model must expose encode() and classifier()")
    n = int(p.shape[0])
    if isinstance(x, torch.Tensor):
        if x.ndim != 3 or tuple(x.shape[1:]) != (_response.WINDOW, _response.CHANNELS):
            raise ValueError("x must be [N,100,38]")
        if int(x.shape[0]) != n:
            raise ValueError("x and p must have the same N")
        x_tensor = x
        x_np = None
    else:
        x_np = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
        if x_np.ndim != 3 or tuple(x_np.shape[1:]) != (_response.WINDOW, _response.CHANNELS):
            raise ValueError("x must be [N,100,38]")
        if int(x_np.shape[0]) != n:
            raise ValueError("x and p must have the same N")
        x_tensor = None

    p64 = np.asarray(p, dtype=np.float64).reshape(-1)
    z32 = np.ascontiguousarray(np.asarray(z, dtype=np.float32))
    if p64.shape != (n,) or z32.ndim != 2 or int(z32.shape[0]) != n:
        raise ValueError("p/z shape mismatch")
    device = _response._model_device(model)
    was_training = bool(model.training)
    model.eval()
    try:
        with torch.no_grad():
            def batch_input(start, stop):
                if x_tensor is not None:
                    return np.ascontiguousarray(
                        x_tensor[start:stop].detach().to(device="cpu", dtype=torch.float32).numpy(),
                        dtype=np.float32)
                return np.ascontiguousarray(x_np[start:stop], dtype=np.float32)

            batch_size = int(_response.BATCH_SIZE)
            window = int(_response.WINDOW)
            block_size = int(_response.BLOCK_SIZE)
            n_perturb = int(_response.N_PERTURB)
            noise_std = np.float32(_response.NOISE_STD)

            rng_mask = np.random.default_rng(np.random.SeedSequence(
                [int(seed), int(_response._MASK_STREAM_TAG)]))
            starts = rng_mask.integers(0, window - block_size + 1, size=(n, n_perturb))
            mask_dp_sum = np.zeros(n, dtype=np.float64)
            mask_cos_sum = np.zeros(n, dtype=np.float64)
            for draw in range(n_perturb):
                for start in range(0, n, batch_size):
                    stop = min(n, start + batch_size)
                    xw = batch_input(start, stop).copy()
                    for local, start_t in enumerate(starts[start:stop, draw]):
                        xw[local, int(start_t):int(start_t) + block_size, :] = 0.0
                    pp, zz = _response._infer_windows(model, xw, device)
                    mask_dp_sum[start:stop] += np.abs(pp - p64[start:stop])
                    mask_cos_sum[start:stop] += _response._one_minus_cos(z32[start:stop], zz)
            mask_dp = np.ascontiguousarray(mask_dp_sum / float(n_perturb), dtype=np.float64)
            mask_cos = np.ascontiguousarray(mask_cos_sum / float(n_perturb), dtype=np.float64)

            rng_noise = np.random.default_rng(np.random.SeedSequence(
                [int(seed), int(_response._NOISE_STREAM_TAG)]))
            noise_dp_sum = np.zeros(n, dtype=np.float64)
            noise_cos_sum = np.zeros(n, dtype=np.float64)
            for draw in range(n_perturb):
                for start in range(0, n, batch_size):
                    stop = min(n, start + batch_size)
                    xw = batch_input(start, stop)
                    active = (xw.max(axis=1) != xw.min(axis=1)).astype(np.float32)
                    try:
                        noise = rng_noise.standard_normal(
                            (stop - start, window, int(_response.CHANNELS)), dtype=np.float32)
                    except TypeError:
                        noise = rng_noise.standard_normal(
                            (stop - start, window, int(_response.CHANNELS))).astype(np.float32)
                    noise *= noise_std
                    noise *= active[:, None, :]
                    xp = xw + noise
                    pp, zz = _response._infer_windows(model, xp, device)
                    noise_dp_sum[start:stop] += np.abs(pp - p64[start:stop])
                    noise_cos_sum[start:stop] += _response._one_minus_cos(z32[start:stop], zz)
            noise_dp = np.ascontiguousarray(noise_dp_sum / float(n_perturb), dtype=np.float64)
            noise_cos = np.ascontiguousarray(noise_cos_sum / float(n_perturb), dtype=np.float64)

            mask_dp_rank = _response._percentile_rank(mask_dp)
            mask_cos_rank = _response._percentile_rank(mask_cos)
            noise_dp_rank = _response._percentile_rank(noise_dp)
            noise_cos_rank = _response._percentile_rank(noise_cos)
            mask_score = np.ascontiguousarray(0.5 * (mask_dp_rank + mask_cos_rank), dtype=np.float64)
            noise_score = np.ascontiguousarray(0.5 * (noise_dp_rank + noise_cos_rank), dtype=np.float64)
            p_score = np.ascontiguousarray(0.5 * (mask_score + noise_score), dtype=np.float64)
            return {
                "P": p_score,
                "Mask": mask_score,
                "Noise": noise_score,
                "MaskDP": mask_dp,
                "MaskCos": mask_cos,
                "NoiseDP": noise_dp,
                "NoiseCos": noise_cos,
                "MaskDPRank": mask_dp_rank,
                "MaskCosRank": mask_cos_rank,
                "NoiseDPRank": noise_dp_rank,
                "NoiseCosRank": noise_cos_rank,
            }
    finally:
        if was_training:
            model.train()


def _ts9_pools(z, p, seed):
    """TS9 select9 精确代码路径：仅 D60/G60/g_density，跳过未使用的 KMeans 诊断。"""
    z_arr, p_arr, seed_i = _select9._validate_inputs(z, p, seed)
    with _select9._single_thread_blas():
        n = int(z_arr.shape[0])
        all_idx = np.arange(n, dtype=np.int64)
        tie_key = np.random.default_rng(seed_i).random(n).astype(np.float64)
        density, _, _, _, _ = _select9._global_neighbor_density(
            z_arr, _select9.K_NEIGHBORS, _select9.MIN_START_GAP)
        global_mahal, _, _ = _select9._regularized_mahalanobis(z_arr)
        budget = int((n * 60) // 100)
        d60 = np.sort(_select9._take_smallest(
            all_idx, global_mahal, tie_key, budget).astype(np.int64))
        g60 = np.sort(_select9._take_smallest(
            all_idx, density, tie_key, budget).astype(np.int64))
    return d60, g60, np.ascontiguousarray(density, dtype=np.float64)


def _ts3_alignment_orig(machine, seed, n):
    """TS3 build_sampling 的 alignment_orig_idx（逐行同 RNG 消耗与 dtype）。"""
    h = hashlib.sha256(("ts3-sampling-v1|" + str(machine) + "|" + str(int(seed))).encode("utf-8")).digest()
    seedseq = np.random.SeedSequence(
        [int.from_bytes(h[i:i + 4], "little") for i in range(0, 32, 4)])
    rng = np.random.default_rng(np.random.PCG64(seedseq))
    R, RB, K, A, B = 500, 128, 10, 200, 128
    rng.integers(0, int(n), size=(R, RB), dtype=np.int32)
    rng.random((R, RB, K), dtype=np.float32)
    rng.random((int(n), K), dtype=np.float32)
    ali_orig = rng.integers(0, int(n), size=(A, B), dtype=np.int32)
    return np.ascontiguousarray(ali_orig, dtype=np.int64)


def _build(machine, seed, model, x, p, z, _signals=None, _ts9=None):
    signals = {} if _signals is None else _signals
    p_arr = np.asarray(p)
    if p_arr.ndim != 1 or p_arr.shape[0] < 3:
        raise ValueError("p must be one-dimensional with N >= 3")
    p_arr = np.ascontiguousarray(p_arr, dtype=np.float32 if p_arr.dtype == np.float32 else np.float64)
    n = int(p_arr.shape[0])
    z_arr = np.asarray(z)
    if z_arr.ndim != 2 or int(z_arr.shape[0]) != n or int(z_arr.shape[1]) < 1:
        raise ValueError("z must be [N, D] matching p")
    if not bool(np.isfinite(z_arr).all()) or not bool(np.isfinite(p_arr).all()):
        raise ValueError("p/z contain non-finite values")
    if float(p_arr.min()) < 0.0 or float(p_arr.max()) > 1.0:
        raise ValueError("p must lie in [0, 1]")
    seed_i = int(seed)
    if seed_i != seed or seed_i < 0:
        raise ValueError("seed must be a non-negative integer")
    suffix = _machine_suffix(machine)

    key = np.random.default_rng(seed_i).random(n).astype(np.float64)
    ids = np.arange(n, dtype=np.int64)

    if "T" in signals:
        t_raw = np.asarray(signals["T"], dtype=np.float64)
    else:
        t_raw = np.asarray(_temporal.temporal(p_arr, key, z_arr)["T"], dtype=np.float64)
    if "P" in signals:
        p_raw = np.asarray(signals["P"], dtype=np.float64)
    else:
        p_raw = np.asarray(_compute_p_signal(model, x, p_arr, z_arr, seed_i)["P"], dtype=np.float64)
    if t_raw.shape != (n,) or p_raw.shape != (n,):
        raise ValueError("signal shape mismatch")

    if _ts9 is None:
        d60, g60, g_density = _ts9_pools(z_arr, p_arr, seed_i)
    else:
        d60 = np.asarray(_ts9["D60"], dtype=np.int64)
        g60 = np.asarray(_ts9["G60"], dtype=np.int64)
        g_density = np.asarray(_ts9["g_density"], dtype=np.float64)

    # TS16/prepare.py: pct and top 逐行同式。
    def pct(values):
        a = np.isfinite(values)
        y = np.full(len(values), np.nan)
        y[a] = (rankdata(values[a]) - 0.5) / sum(a)
        return y

    T = pct(t_raw)
    P = pct(p_raw)
    TP = (T + P) / 2
    Pr = 1 - P
    TPr = (T + Pr) / 2

    o = np.lexsort((ids, key, p_arr))
    rank = o.argsort()
    L = np.sort(o[:n * 2 // 5]).astype(np.int64)
    Q = np.sort(o[n - n * 2 // 5:]).astype(np.int64)

    def top(values, index, number):
        i = index[np.isfinite(values[index])]
        assert len(i) >= number
        return i[np.lexsort((i, key[i], values[i]))[:number]]

    def dyn(values):
        return np.union1d(L, np.intersect1d(Q, top(values, ids, n * 3 // 5)))

    dyn_tp = dyn(TP)
    count = len(dyn_tp) - len(L)
    target = {"TP": dyn_tp, "TPr": np.union1d(L, top(TPr, Q, count)),
              "G_TP": np.union1d(L, top(g_density, Q, count))}
    # 与 TS16/prepare.py 相同的目标成员恒等检查（新机同样成立）。
    if not np.array_equal(target["TP"], np.union1d(L, top(TP, Q, count))):
        raise RuntimeError("dynamic TP count replay mismatch")
    target.update(L=L, Q=Q, UU=ids, D60=d60.astype(np.int64), G60=g60.astype(np.int64))

    # TS13/prepare.py 与 TS16/prepare.py 的基准整数流 + 机器完整后缀流。
    orig = _ts3_alignment_orig(machine, seed_i, n)
    jitter = np.random.default_rng(seed_i + suffix * 100000).random((200, 128))
    u = (orig.astype(np.int64) + jitter) / float(n)
    flows = {}
    for g in ("UU", "D60", "G60", "TP", "TPr", "G_TP"):
        pool = np.asarray(target[g], dtype=np.int64)
        flows[g] = pool[(u * len(pool)).astype(np.int64)].astype(np.int64)

    # TS16/prepare.py: design.build 的 Qmatch 与 Match 池/流。
    for g in ("TP", "TPr"):
        base_pools = {"L": L, "TPV": target[g], "TP": target[g]}
        streams, extra, _ = _design.build(
            str(machine), seed_i, p_arr, key, base_pools, u)
        if not np.array_equal(streams["TP_S"], flows[g]):
            raise RuntimeError("design TP_S replay mismatch for " + g)
        for r in (1, 2, 3):
            h = "Match" + g + "_" + str(r)
            v = "TP_Qmatch_" + str(r)
            flows[h] = np.asarray(streams[v], dtype=np.int64)
            before, after, binid = extra["map__TP__Qmatch__r" + str(r)].T
            if not np.array_equal(np.sort(before), np.setdiff1d(target[g], L)):
                raise RuntimeError("Qmatch before mismatch")
            if len(np.unique(after)) != count or not np.isin(after, Q).all():
                raise RuntimeError("Qmatch after mismatch")
            if not np.array_equal(rank[before] * 50 // n, rank[after] * 50 // n):
                raise RuntimeError("Qmatch stratum mismatch")
            mapping = ids.copy()
            mapping[before] = after
            if not np.array_equal(mapping[flows[g]], flows[h]):
                raise RuntimeError("Qmatch stream mapping mismatch")
            target[h] = np.union1d(L, after)

    pools = {g: np.ascontiguousarray(target[g], dtype=np.int64) for g in ("L", "Q") + GROUP_NAMES}
    flows = {g: np.ascontiguousarray(flows[g], dtype=np.int64) for g in GROUP_NAMES}
    return pools, flows


def build(machine, seed, model, x, p, z):
    """TS17 接口：返回 (pools, flows)，全部 numpy int64。"""
    return _build(machine, seed, model, x, p, z)


__all__ = ["build", "GROUP_NAMES", "POOL_NAMES"]

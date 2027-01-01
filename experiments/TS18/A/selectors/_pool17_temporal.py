"""TS11 跨时段重复性评分（fit/temporal.py，无标签、无联网）。

temporal(p, key, z) -> dict[str, np.ndarray]

输入
----
p   : 一维 numpy [N]，冻结异常概率。
key : 一维 numpy [N]，TS9 固定随机键；仅在分数/距离同分时破同分。
z   : 二维 numpy [N, 512]（也接受任意 d>=1），逐窗单位特征。

主距离（越小越好，缺失为 NaN）
------------------------------
Q 为按 (p, key, 起点) 升序后的最高 n(40)=floor(40N/100) 个窗（与 TS11
plan/pools.py 完全一致）；T30/T50 分别使用全窗 N 的最高 n(30)/n(50) 个窗
（n(30)=floor(30N/100)、n(50)=floor(50N/100)，绝非 Q 内再取），并各自
重建候选事件。候选事件：把选中起点升序排列，
相邻选中起点的差 <= W=100 就连成同一事件，记录 [a,b]、成员数和跨度
b-a；不使用真值事件。事件成员按时间跨度 [a,b] 对全部窗起点定义。

对查询窗 i：始终排除 |i-j| < W 的近邻 j；若 i 属于某候选事件 [a,b]，
再排除起点在 [a-W, b+W] 内的 j。T 在剩余候选中按 (欧氏距离, key, 起点)
升序贪心取 3 个：每个 10W=1000 固定块最多 1 个、入选起点两两差 >=1000、
同一候选事件最多 1 个。T 为 3 个距离的均值；不足 3 个记 NaN，且整行索引
不入选（全部 -1）。T30/T50 分别用 Q30/Q50 重建的事件集合、重复同一过程。

对照：T0 只排除 |i-j|<W 后取最近 3 个；T1 在 T0 基础上若 i 属于主 Q 的
候选事件则再排除 [a-W,b+W]，但不限块、不加间隔/事件去重约束；G 复用
TS9 的全局 10 近邻平均欧氏距离（只排除 |i-j|<W，取最多 10 个可用近邻，
可用数为 0 时在本模块用 NaN 表示；可用数不足 10 仍按 TS9 对可用数求均值）。
正式实验的 G 信号直接复用 TS9 aux 中已缓存的 g_density，本函数返回的 G
仅作同公式审计对照，不用于正式 G。

距离使用 double 精度分块矩阵乘精确计算；有 CUDA torch 时按行块在 GPU
计算（float64），否则用 numpy 分块，不产生近似检索。

返回键（全部为 numpy 数组，均按起点 0..N-1 排列）
-------------------------------------------------
主结果: T, T0, T1, T30, T50, G  [N] float64，缺失 NaN。
近邻索引: IdxT, IdxT0, IdxT1, IdxT30, IdxT50 [N,3] int64（按距离升序，
          不足 3 个时整行 -1）；IdxG [N,10] int64（-1 填充）。
近邻距离: DistT, DistT0, DistT1, DistT30, DistT50 [N,3] float64；
          DistG [N,10] float64（NaN 填充）。
块: BlocksT, BlocksT0, BlocksT1, BlocksT30, BlocksT50, BlocksG [N] int64=
    所选近邻占用的不同固定块数（无有效近邻时 0）；BlockCount [6,N]；
    BlockId [N]=起点//1000；BlockSize=1000；BlockNum=ceil(N/1000)。
有效: ValidT, ValidT0, ValidT1, ValidT30, ValidT50, ValidG [N] bool；
      UsedT,...,UsedG [N] int64（实际接受数，T 不足 3 时也记录部分数）；
      ValidMask [6,N] bool；ValidCount [6]/ValidRate [6]，顺序为
      MetricNames=['T','T0','T1','T30','T50','G']。
事件: QIndex, Q30Index, Q50Index 为升序起点索引；Events, Events30, Events50
      shape [E,4] int64，列 [start, end, q_member_count, span=end-start]；
      EventId, EventId30, EventId50 [N] int64 为跨度成员事件号（不在事件中 -1）；
      EventCounts [3] 对应 Q/Q30/Q50 的事件数。
事件排除审计（分别对应 Q/Q30/Q50；Before 为仅排除重叠后的最近距离，
After 为再排除当前事件缓冲后的最近距离）:
      BeforeEventDist, AfterEventDist, EventDistDelta 及 30/50 后缀版本 [N]；
      EventExcluded/30/50 [N] bool；RemovedEvent/30/50 [N] 为额外排除的
      重叠外候选数；Eligible0 [N] 为仅排除重叠后的候选数，EligibleEvent/30/50
      [N] 为事件排除后候选数。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

try:  # torch 可选；CPU/无 torch 时纯 numpy 分块。
    import torch as _torch
except Exception:  # pragma: no cover
    _torch = None

W = 100
BLOCK = 10 * W
K = 3
G_K = 10
METRICS = ("T", "T0", "T1", "T30", "T50", "G")
__all__ = ["temporal", "W", "BLOCK", "K", "G_K", "METRICS"]


def _as_vector(name: str, value: Any, n: int | None = None) -> np.ndarray:
    if np.iscomplexobj(value):
        raise TypeError("%s 必须是实数数组" % name)
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("%s 必须可转换为一维浮点数组" % name) from exc
    if arr.ndim != 1:
        raise ValueError("%s 必须是一维数组" % name)
    if n is not None and int(arr.size) != int(n):
        raise ValueError("%s 长度 %d 与 N=%d 不一致" % (name, arr.size, n))
    if arr.size and not bool(np.all(np.isfinite(arr))):
        raise ValueError("%s 含有 NaN 或 Inf" % name)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_features(z: Any, n: int) -> np.ndarray:
    if np.iscomplexobj(z):
        raise TypeError("z 必须是实数数组")
    try:
        arr = np.asarray(z, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("z 必须可转换为浮点数组") from exc
    if arr.ndim != 2:
        raise ValueError("z 必须是二维数组 [N, d]")
    if int(arr.shape[0]) != int(n):
        raise ValueError("z 行数 %d 与 N=%d 不一致" % (arr.shape[0], n))
    if int(arr.shape[1]) < 1:
        raise ValueError("z 的 d 必须至少为 1")
    if arr.size and not bool(np.all(np.isfinite(arr))):
        raise ValueError("z 含有 NaN 或 Inf")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _build_events(selected: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """按选中起点相邻间隔 <= W 连事件；返回 [E,4] 和 [N] 跨度事件号。"""
    sel = np.unique(np.asarray(selected, dtype=np.int64).reshape(-1))
    if sel.size == 0:
        return np.zeros((0, 4), dtype=np.int64), np.full(n, -1, dtype=np.int64)
    cuts = np.flatnonzero(np.diff(sel) > W) + 1
    groups = np.split(sel, cuts)
    events = np.zeros((len(groups), 4), dtype=np.int64)
    event_id = np.full(n, -1, dtype=np.int64)
    for e, group in enumerate(groups):
        a = int(group[0])
        b = int(group[-1])
        events[e] = (a, b, int(group.size), b - a)
        event_id[a:b + 1] = e
    return events, event_id


def _greedy_three(part_row: np.ndarray, dist_row: np.ndarray,
                  tie_order: np.ndarray, finite_count: int,
                  event_ids: np.ndarray, events: np.ndarray,
                  i: int) -> tuple[int, list[int], list[float], float]:
    """单查询窗的块/间隔/事件去重贪心；返回 used、索引、距离、事件排除后最近距。"""
    eid = int(event_ids[i])
    if eid >= 0:
        lo = int(events[eid, 0]) - W
        hi = int(events[eid, 1]) + W
    else:
        lo, hi = 1, 0  # 空区间
    acc_idx: list[int] = []
    acc_dist: list[float] = []
    used_blocks: set[int] = set()
    used_events: set[int] = set()
    after = math.nan
    for rank in range(finite_count):
        pos = int(part_row[rank])
        j = int(tie_order[pos])
        if lo <= j <= hi:
            continue
        d = float(dist_row[pos])
        if math.isnan(after):
            after = d
        bid = j // BLOCK
        if bid in used_blocks:
            continue
        ej = int(event_ids[j])
        if ej >= 0 and ej in used_events:
            continue
        bad = False
        for s in acc_idx:
            if abs(j - s) < BLOCK:
                bad = True
                break
        if bad:
            continue
        acc_idx.append(j)
        acc_dist.append(d)
        used_blocks.add(bid)
        if ej >= 0:
            used_events.add(ej)
        if len(acc_idx) == K:
            break
    return len(acc_idx), acc_idx, acc_dist, after


def _greedy_fill_outputs(used: int, idxs: list[int], dists: list[float],
                         i: int, metric: np.ndarray, idx_out: np.ndarray,
                         dist_out: np.ndarray, blocks_out: np.ndarray,
                         valid_out: np.ndarray) -> None:
    if used != K:
        return
    metric[i] = (dists[0] + dists[1] + dists[2]) / 3.0
    idx_out[i] = idxs
    dist_out[i] = dists
    blocks_out[i] = int(np.unique(np.asarray(idxs, dtype=np.int64) // BLOCK).size)
    valid_out[i] = True


def temporal(p: Any, key: Any, z: Any) -> dict[str, np.ndarray]:
    p_arr = _as_vector("p", p)
    n = int(p_arr.size)
    key_arr = _as_vector("key", key, n)
    z_arr = _as_features(z, n)

    all_idx = np.arange(n, dtype=np.int64)
    block_id = all_idx // BLOCK if n else np.empty(0, dtype=np.int64)
    block_num = (n + BLOCK - 1) // BLOCK if n else 0

    # Q 与 Q30/Q50：与 plan/pools.py 相同的 (p, key, 起点) 升序。
    order_p = np.lexsort((all_idx, key_arr, p_arr))
    n40 = (40 * n) // 100
    n30 = (30 * n) // 100
    n50 = (50 * n) // 100
    if n40 > 0:
        q_rank = order_p[n - n40:].astype(np.int64, copy=False)
        q = np.sort(q_rank)
    else:
        q = np.empty(0, dtype=np.int64)
    q30 = np.sort(order_p[n - n30:].astype(np.int64, copy=False)) if n30 else np.empty(0, dtype=np.int64)
    q50 = np.sort(order_p[n - n50:].astype(np.int64, copy=False)) if n50 else np.empty(0, dtype=np.int64)
    events, event_id = _build_events(q, n)
    events30, event_id30 = _build_events(q30, n)
    events50, event_id50 = _build_events(q50, n)

    def fvec() -> np.ndarray:
        return np.full(n, np.nan, dtype=np.float64)

    def ivec(fill: int = 0) -> np.ndarray:
        return np.full(n, fill, dtype=np.int64)

    T, T0, T1, T30, T50, G = (fvec() for _ in range(6))
    idx3 = lambda: np.full((n, K), -1, dtype=np.int64)
    dist3 = lambda: np.full((n, K), np.nan, dtype=np.float64)
    IdxT, IdxT0, IdxT1, IdxT30, IdxT50 = (idx3() for _ in range(5))
    DistT, DistT0, DistT1, DistT30, DistT50 = (dist3() for _ in range(5))
    IdxG = np.full((n, G_K), -1, dtype=np.int64)
    DistG = np.full((n, G_K), np.nan, dtype=np.float64)
    BlocksT, BlocksT0, BlocksT1, BlocksT30, BlocksT50, BlocksG = (ivec() for _ in range(6))
    UsedT, UsedT0, UsedT1, UsedT30, UsedT50, UsedG = (ivec() for _ in range(6))
    ValidT = np.zeros(n, dtype=bool)
    ValidT0 = np.zeros(n, dtype=bool)
    ValidT1 = np.zeros(n, dtype=bool)
    ValidT30 = np.zeros(n, dtype=bool)
    ValidT50 = np.zeros(n, dtype=bool)
    ValidG = np.zeros(n, dtype=bool)
    BeforeEventDist, AfterEventDist, EventDistDelta = fvec(), fvec(), fvec()
    BeforeEventDist30, AfterEventDist30, EventDistDelta30 = fvec(), fvec(), fvec()
    BeforeEventDist50, AfterEventDist50, EventDistDelta50 = fvec(), fvec(), fvec()
    EventExcluded = np.zeros(n, dtype=bool)
    EventExcluded30 = np.zeros(n, dtype=bool)
    EventExcluded50 = np.zeros(n, dtype=bool)
    Eligible0, EligibleEvent = ivec(), ivec()
    EligibleEvent30, EligibleEvent50 = ivec(), ivec()
    RemovedEvent, RemovedEvent30, RemovedEvent50 = ivec(), ivec(), ivec()

    if n > 0:
        norms = np.einsum("ij,ij->i", z_arr, z_arr)
        tie_order = np.argsort(key_arr, kind="stable")
        use_torch = False
        z_t = None
        norm_t = None
        if _torch is not None:
            try:
                if bool(_torch.cuda.is_available()):
                    device = _torch.device("cuda")
                    z_t = _torch.as_tensor(z_arr, dtype=_torch.float64, device=device)
                    norm_t = (z_t * z_t).sum(dim=1)
                    use_torch = True
            except Exception:
                use_torch = False
        target_bytes = 32 * 1024 * 1024
        chunk = max(1, min(256, target_bytes // (8 * n)))
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            rows = all_idx[start:end]
            if use_torch:
                with _torch.no_grad():
                    zc = z_t[start:end]
                    d2 = norm_t[start:end, None] + norm_t[None, :] - 2.0 * (zc @ z_t.T)
                    d2.clamp_(min=0.0)
                    d2.sqrt_()
                    dist_block = np.array(d2.cpu().numpy(), dtype=np.float64, copy=True)
            else:
                dist_block = z_arr[start:end] @ z_arr.T
                dist_block *= -2.0
                dist_block += norms[start:end, None]
                dist_block += norms[None, :]
                np.maximum(dist_block, 0.0, out=dist_block)
                np.sqrt(dist_block, out=dist_block)
            invalid = np.abs(rows[:, None] - all_idx[None, :]) < W
            dist_block[invalid] = np.inf
            # 列先按 (key, 起点) 排序，再做稳定距离排序 => (距离,key,起点)。
            dk = np.ascontiguousarray(dist_block[:, tie_order])
            part = np.argsort(dk, axis=1, kind="stable")
            del dist_block
            for rr in range(end - start):
                i = start + rr
                part_row = part[rr]
                dk_row = dk[rr]
                overlap_lo = max(0, i - W + 1)
                overlap_hi = min(n - 1, i + W - 1)
                overlap_count = overlap_hi - overlap_lo + 1
                finite_count = n - overlap_count
                Eligible0[i] = finite_count
                before = float(dk_row[part_row[0]]) if finite_count > 0 else math.nan
                BeforeEventDist[i] = before
                BeforeEventDist30[i] = before
                BeforeEventDist50[i] = before

                # T0：仅排除重叠，最近 3 个。
                used0 = K if finite_count >= K else finite_count
                UsedT0[i] = used0
                if used0 == K:
                    pos = part_row[:K]
                    idx = tie_order[pos]
                    dist = dk_row[pos]
                    T0[i] = float(dist.mean())
                    IdxT0[i] = idx
                    DistT0[i] = dist
                    ValidT0[i] = True
                    BlocksT0[i] = int(np.unique(idx // BLOCK).size)

                # G：TS9 全局最多 10 近邻平均距离，仅排除重叠。
                takeg = G_K if finite_count >= G_K else finite_count
                UsedG[i] = takeg
                if takeg > 0:
                    pos = part_row[:takeg]
                    idx = tie_order[pos]
                    dist = dk_row[pos]
                    G[i] = float(dist.mean())
                    IdxG[i, :takeg] = idx
                    DistG[i, :takeg] = dist
                    ValidG[i] = True
                    BlocksG[i] = int(np.unique(idx // BLOCK).size)

                # 主 Q 事件：查询事件排除区间、T1 与事件审计。
                eid_q = int(event_id[i])
                EventExcluded[i] = eid_q >= 0
                if eid_q >= 0:
                    a_q = int(events[eid_q, 0])
                    b_q = int(events[eid_q, 1])
                    lo_i = max(0, a_q - W)
                    hi_i = min(n - 1, b_q + W)
                    interval_len = max(0, hi_i - lo_i + 1)
                    removed = max(0, interval_len - overlap_count)
                    RemovedEvent[i] = removed
                    EligibleEvent[i] = finite_count - removed
                    lo_q, hi_q = a_q - W, b_q + W
                else:
                    EligibleEvent[i] = finite_count
                    lo_q, hi_q = 1, 0

                if eid_q < 0:
                    UsedT1[i] = used0
                    if used0 == K:
                        T1[i] = T0[i]
                        IdxT1[i] = IdxT0[i]
                        DistT1[i] = DistT0[i]
                        BlocksT1[i] = BlocksT0[i]
                        ValidT1[i] = True
                else:
                    acc_idx: list[int] = []
                    acc_dist: list[float] = []
                    for rank in range(finite_count):
                        pos = int(part_row[rank])
                        j = int(tie_order[pos])
                        if lo_q <= j <= hi_q:
                            continue
                        acc_idx.append(j)
                        acc_dist.append(float(dk_row[pos]))
                        if len(acc_idx) == K:
                            break
                    UsedT1[i] = len(acc_idx)
                    if len(acc_idx) == K:
                        T1[i] = sum(acc_dist) / 3.0
                        IdxT1[i] = acc_idx
                        DistT1[i] = acc_dist
                        BlocksT1[i] = int(np.unique(np.asarray(acc_idx, dtype=np.int64) // BLOCK).size)
                        ValidT1[i] = True

                # T：Q 事件上的贪心；After 距离取事件排除后的最近候选。
                used, idxs, dists, after_q = _greedy_three(
                    part_row, dk_row, tie_order, finite_count, event_id, events, i)
                UsedT[i] = used
                AfterEventDist[i] = after_q
                _greedy_fill_outputs(used, idxs, dists, i, T, IdxT, DistT, BlocksT, ValidT)

                # T30/T50：用 Q30/Q50 重建的事件。
                used30, idxs30, dists30, after30 = _greedy_three(
                    part_row, dk_row, tie_order, finite_count, event_id30, events30, i)
                UsedT30[i] = used30
                AfterEventDist30[i] = after30
                _greedy_fill_outputs(used30, idxs30, dists30, i, T30, IdxT30, DistT30, BlocksT30, ValidT30)
                eid30 = int(event_id30[i])
                EventExcluded30[i] = eid30 >= 0
                if eid30 >= 0:
                    a30 = int(events30[eid30, 0])
                    b30 = int(events30[eid30, 1])
                    lo30 = max(0, a30 - W)
                    hi30 = min(n - 1, b30 + W)
                    removed30 = max(0, (hi30 - lo30 + 1) - overlap_count)
                    RemovedEvent30[i] = removed30
                    EligibleEvent30[i] = finite_count - removed30
                else:
                    EligibleEvent30[i] = finite_count

                used50, idxs50, dists50, after50 = _greedy_three(
                    part_row, dk_row, tie_order, finite_count, event_id50, events50, i)
                UsedT50[i] = used50
                AfterEventDist50[i] = after50
                _greedy_fill_outputs(used50, idxs50, dists50, i, T50, IdxT50, DistT50, BlocksT50, ValidT50)
                eid50 = int(event_id50[i])
                EventExcluded50[i] = eid50 >= 0
                if eid50 >= 0:
                    a50 = int(events50[eid50, 0])
                    b50 = int(events50[eid50, 1])
                    lo50 = max(0, a50 - W)
                    hi50 = min(n - 1, b50 + W)
                    removed50 = max(0, (hi50 - lo50 + 1) - overlap_count)
                    RemovedEvent50[i] = removed50
                    EligibleEvent50[i] = finite_count - removed50
                else:
                    EligibleEvent50[i] = finite_count
            del dk, part

    EventDistDelta = AfterEventDist - BeforeEventDist
    EventDistDelta30 = AfterEventDist30 - BeforeEventDist30
    EventDistDelta50 = AfterEventDist50 - BeforeEventDist50
    valid_arrays = [ValidT, ValidT0, ValidT1, ValidT30, ValidT50, ValidG]
    if n:
        ValidMask = np.stack(valid_arrays, axis=0)
        ValidCount = ValidMask.sum(axis=1).astype(np.int64)
        ValidRate = ValidCount.astype(np.float64) / float(n)
    else:
        ValidMask = np.zeros((len(METRICS), 0), dtype=bool)
        ValidCount = np.zeros(len(METRICS), dtype=np.int64)
        ValidRate = np.zeros(len(METRICS), dtype=np.float64)
    if n:
        BlockCount = np.stack([BlocksT, BlocksT0, BlocksT1, BlocksT30, BlocksT50, BlocksG], axis=0)
    else:
        BlockCount = np.zeros((len(METRICS), 0), dtype=np.int64)

    out = {
        "T": T, "T0": T0, "T1": T1, "T30": T30, "T50": T50, "G": G,
        "IdxT": IdxT, "IdxT0": IdxT0, "IdxT1": IdxT1, "IdxT30": IdxT30, "IdxT50": IdxT50,
        "IdxG": IdxG,
        "DistT": DistT, "DistT0": DistT0, "DistT1": DistT1, "DistT30": DistT30,
        "DistT50": DistT50, "DistG": DistG,
        "BlocksT": BlocksT, "BlocksT0": BlocksT0, "BlocksT1": BlocksT1,
        "BlocksT30": BlocksT30, "BlocksT50": BlocksT50, "BlocksG": BlocksG,
        "BlockCount": BlockCount, "BlockId": block_id,
        "BlockSize": np.asarray(BLOCK, dtype=np.int64),
        "BlockNum": np.asarray(block_num, dtype=np.int64),
        "UsedT": UsedT, "UsedT0": UsedT0, "UsedT1": UsedT1,
        "UsedT30": UsedT30, "UsedT50": UsedT50, "UsedG": UsedG,
        "ValidT": ValidT, "ValidT0": ValidT0, "ValidT1": ValidT1,
        "ValidT30": ValidT30, "ValidT50": ValidT50, "ValidG": ValidG,
        "ValidMask": ValidMask, "ValidCount": ValidCount, "ValidRate": ValidRate,
        "MetricNames": np.asarray(METRICS),
        "QIndex": q, "Q30Index": q30, "Q50Index": q50,
        "Events": events, "Events30": events30, "Events50": events50,
        "EventId": event_id, "EventId30": event_id30, "EventId50": event_id50,
        "EventCounts": np.asarray(
            [events.shape[0], events30.shape[0], events50.shape[0]], dtype=np.int64),
        "BeforeEventDist": BeforeEventDist, "AfterEventDist": AfterEventDist,
        "EventDistDelta": EventDistDelta,
        "BeforeEventDist30": BeforeEventDist30, "AfterEventDist30": AfterEventDist30,
        "EventDistDelta30": EventDistDelta30,
        "BeforeEventDist50": BeforeEventDist50, "AfterEventDist50": AfterEventDist50,
        "EventDistDelta50": EventDistDelta50,
        "EventExcluded": EventExcluded, "EventExcluded30": EventExcluded30,
        "EventExcluded50": EventExcluded50,
        "Eligible0": Eligible0, "EligibleEvent": EligibleEvent,
        "EligibleEvent30": EligibleEvent30, "EligibleEvent50": EligibleEvent50,
        "RemovedEvent": RemovedEvent, "RemovedEvent30": RemovedEvent30,
        "RemovedEvent50": RemovedEvent50,
        "W": np.asarray(W, dtype=np.int64),
    }
    return out

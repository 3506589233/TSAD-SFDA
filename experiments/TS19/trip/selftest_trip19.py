r"""Synthetic-only self-test for TS19 trip19.build.

No target data or labels are read; all arrays are generated with NumPy.  Local
reference checks import TS6 raw6.RawInjection and TS7 inject.edit7 from the
sibling experiment directories.  Run with:
    D:\Tools\venvs\ts6\Scripts\python.exe -B -X utf8 selftest_trip19.py
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trip19  # noqa: E402

EXPERIMENTS = HERE.parents[1]
TS6 = EXPERIMENTS / "TS6"
TS7_INJECT = EXPERIMENTS / "TS7" / "inject"
for p in (str(TS6), str(TS7_INJECT)):
    if p not in sys.path:
        sys.path.insert(0, p)
import edit7  # noqa: E402
from raw6 import RawInjection  # noqa: E402

CHECKS = 0


def check(cond, msg=""):
    global CHECKS
    CHECKS += 1
    if not bool(cond):
        raise AssertionError(msg)


def normal(rows, cols, seed):
    return np.random.default_rng(seed).standard_normal((rows, cols))


def test_contract_and_validation():
    x = normal(612, 38, 1001)  # N = 512 windows
    anchors = np.random.default_rng(1002).integers(0, 512, size=(5, 7), dtype=np.int64)
    anchors[:, 0] = 0
    anchors[:, 1] = 1
    anchors[2] = anchors[0]
    x_before = x.copy()
    a_before = anchors.copy()
    pos, neg, stats = trip19.build(x, anchors, 17)
    check(pos.shape == anchors.shape and pos.dtype == np.int64)
    check(neg.shape == anchors.shape + (100, 38) and neg.dtype == np.float32)
    check(isinstance(stats, dict))
    payload = json.dumps(stats, ensure_ascii=False, allow_nan=False)
    reloaded = json.loads(payload)
    check(reloaded["total"] == anchors.size)
    check(reloaded["valid"] + reloaded["invalid"] == anchors.size)
    check(reloaded["invalid"] == reloaded["invalid_anchor"] + reloaded["invalid_positive"] + reloaded["invalid_edit"])
    check(reloaded["valid_mask"] == (pos >= 0).tolist())
    check(np.array_equal(x, x_before) and np.array_equal(anchors, a_before))
    check(reloaded["version"] == "TS19-trip-v1" and reloaded["max_retries"] == 10)
    check(reloaded["positive_abs_offset_counts"][0] == 0)
    check(sum(reloaded["positive_abs_offset_counts"]) == reloaded["valid"])

    # Read-only inputs and statistics copy.
    ro = x_before.copy()
    ro.setflags(write=False)
    ra = a_before.copy()
    ra.setflags(write=False)
    pos_ro, neg_ro, stats_ro = trip19.build(ro, ra, 17)
    check(np.array_equal(pos_ro, pos) and np.array_equal(neg_ro, neg) and stats_ro == stats)

    # Empty batch.
    xe = normal(112, 38, 1003)
    pe, ne, se = trip19.build(xe, np.empty((0, 5), dtype=np.int64), 3)
    check(pe.shape == (0, 5) and pe.dtype == np.int64)
    check(ne.shape == (0, 5, 100, 38) and ne.dtype == np.float32)
    check(se["total"] == 0 and se["valid"] == 0 and se["valid_mask"] == [])

    bad = [
        (lambda: trip19.build(x.tolist(), anchors, 1), TypeError),
        (lambda: trip19.build(x[:, :37], anchors, 1), ValueError),
        (lambda: trip19.build(x[:, :, None], anchors, 1), ValueError),
        (lambda: trip19.build(normal(99, 38, 1), anchors, 1), ValueError),
        (lambda: trip19.build(x.astype(np.complex128), anchors, 1), TypeError),
        (lambda: trip19.build(x, anchors.tolist(), 1), TypeError),
        (lambda: trip19.build(x, anchors.astype(np.float64), 1), TypeError),
        (lambda: trip19.build(x, anchors.ravel(), 1), ValueError),
        (lambda: trip19.build(x, anchors, 1.5), TypeError),
        (lambda: trip19.build(x, anchors, True), TypeError),
        (lambda: trip19.build(x, anchors, -1), ValueError),
    ]
    for fn, exc in bad:
        got = False
        try:
            fn()
        except exc:
            got = True
        check(got, "expected " + exc.__name__)
    return {"shape": list(neg.shape), "valid": stats["valid"], "invalid": stats["invalid"]}


def _compare_recipe(k):
    ref = edit7._inject6._recipe_for_key(int(k))
    got = trip19._recipe_for_key(int(k))
    check((ref.kind, ref.length, ref.start, ref.channels, ref.trend_adds)
          == (got.kind, got.length, got.start, got.channels, got.trend_adds),
          "recipe metadata mismatch at key %d" % int(k))
    if ref.shape_noise is None:
        check(got.shape_noise is None)
    else:
        check(got.shape_noise is not None and np.array_equal(ref.shape_noise, got.shape_noise),
              "shape_noise mismatch at key %d" % int(k))


def test_reference_fidelity():
    # The recipe must be bit-exact with TS6 on arbitrary keys (cache cold path).
    trip19.clear_cache()
    ks = np.arange(7_000_000_000, 7_000_000_000 + 512, dtype=np.int64)
    for k in ks:
        _compare_recipe(int(k))
    for k in [0, 1, 2**31, 2**40, 2**62, (1 << 63) - 1]:
        check(np.array_equal(trip19._seed_words(k), edit7._inject6._seed_words(k)))
        _compare_recipe(k)
    # Three scalar uniform() calls vs one size=3 call inside the recipe.
    # The bit-exact comparison above covers this across 518 keys.

    rng = np.random.default_rng(20271231)
    N = 300
    x = rng.standard_normal((N + 100, 38))
    anchors = rng.integers(0, N, size=(9, 13), dtype=np.int64)
    pos, neg, stats = trip19.build(x, anchors, 99)
    raw = RawInjection(x)
    mu, sd = trip19._raw_statistics(x)[1:]
    check(np.array_equal(mu, raw.mu) and np.array_equal(sd, raw.std))
    check(raw.x.shape == (N, 100, 38))
    keys, sel = trip19._stream_keys(99, anchors)
    check(keys.shape == anchors.shape and keys.dtype == np.int64)
    check(int(keys.min()) >= 0 and int(keys.max()) < (1 << 63))
    keep, zero, kind, valid, retries = edit7.make(raw.x[anchors.ravel()], keys.ravel())
    valid2 = valid.reshape(anchors.shape)
    ref_neg = raw.norm(keep)
    ref_neg[~valid] = 0.0
    flat_neg = neg.reshape(-1, 100, 38)
    check(np.array_equal(flat_neg, ref_neg), "neg is not bit-exact TS7 keep.norm")
    check(np.array_equal(pos >= 0, valid2), "valid mask differs from TS7 edit7.make")
    check(stats["valid_mask"] == valid2.tolist())
    check(stats["valid"] == int(valid.sum()) and stats["invalid_edit"] == int((~valid).sum()))
    check(stats["invalid_anchor"] == 0 and stats["invalid_positive"] == 0)
    check(stats["kind_counts_1_to_4"] ==
          np.bincount(kind[valid], minlength=5)[1:].tolist())
    check(stats["retry_histogram_0_to_10_valid"] ==
          np.bincount(retries[valid], minlength=11).tolist())
    changed_ch = np.any(keep.reshape(-1, 100, 38) != raw.x[anchors.ravel()], axis=1)
    sel_count = changed_ch.sum(axis=1)
    check(stats["selected_channels_1_to_2"] ==
          np.bincount(sel_count[valid], minlength=3)[1:].tolist())
    anchor_norm = raw.norm(raw.x[anchors.ravel()])
    for b in np.flatnonzero(valid):
        check(1 <= int(sel_count[b]) <= 2)
        unsel = ~changed_ch[b]
        if unsel.any():
            check(np.array_equal(flat_neg[b][:, unsel], anchor_norm[b][:, unsel]),
                  "unselected background was not preserved")
        check(not np.array_equal(flat_neg[b], anchor_norm[b]), "valid edit equals anchor")
    # Every valid positive is a nearby non-self window in the complete sequence.
    for b in range(anchors.size):
        if pos.ravel()[b] >= 0:
            a = int(anchors.ravel()[b])
            p = int(pos.ravel()[b])
            check(0 <= p < N and p != a and 1 <= abs(a - p) <= 10)
    # float32 raw sequence is cast to float64 exactly like raw6.RawInjection.
    x32 = x[:412].astype(np.float32)  # N=312
    a32 = anchors[:4, :6] % 312
    p32, n32, s32 = trip19.build(x32, a32, 5)
    raw32 = RawInjection(x32)
    k32, _ = trip19._stream_keys(5, a32)
    keep32, z32, kind32, valid32, ret32 = edit7.make(raw32.x[a32.ravel()], k32.ravel())
    rn32 = raw32.norm(keep32)
    rn32[~valid32] = 0.0
    check(np.array_equal(n32.reshape(-1, 100, 38), rn32))
    check(np.array_equal(p32 >= 0, valid32.reshape(a32.shape)))
    return {"reference_rows": int(anchors.size),
            "kind_counts_1_to_4": stats["kind_counts_1_to_4"],
            "valid": stats["valid"]}


def _chi2_positive(anchor_value, shape, seed, x):
    anchors = np.full(shape, anchor_value, dtype=np.int64)
    pos, neg, stats = trip19.build(x, anchors, seed)
    allowed_u = np.array([u for u in range(1, 11)
                          if abs(anchor_value - u) != anchor_value], dtype=np.int64)
    pids = np.abs(anchor_value - allowed_u)
    obs = np.bincount(pos.ravel(), minlength=20)
    support = np.unique(pids)
    check(np.count_nonzero(obs) == len(support), "positive support mismatch")
    check(set(np.flatnonzero(obs).tolist()) == set(support.tolist()))
    check(not np.any(pos == anchor_value), "positive equals anchor")
    exp = np.array([np.sum(pids == v) / len(pids) * pos.size for v in support])
    chi2 = float(np.sum((obs[support] - exp) ** 2 / exp))
    return chi2, len(support) - 1, stats


def test_positive_sampling():
    N = 200
    x = normal(N + 100, 38, 2001)
    # Self-redraw conditional distributions: U{1..10} rejected when pid == i.
    # One row with 4096 distinct slots: the stream is (anchor, slot), so
    # repeating a row would repeat draws rather than add independent ones.
    chi0, df0, s0 = _chi2_positive(0, (1, 4096), 3001, x)
    chi1, df1, s1 = _chi2_positive(1, (1, 4096), 3002, x)
    chi5, df5, s5 = _chi2_positive(5, (1, 4096), 3003, x)
    check(chi0 < 27.877 and df0 == 9, "anchor 0 chi2=%.3f" % chi0)
    check(chi1 < 26.124 and df1 == 8, "anchor 1 chi2=%.3f" % chi1)
    check(chi5 < 18.467 and df5 == 4, "anchor 5 chi2=%.3f" % chi5)

    # Tiny sequence: abs(i-u) can leave every admissible positive in N=2.
    xt = normal(102, 38, 2002)
    at = np.zeros((4, 8), dtype=np.int64)
    at[1::2] = 1
    pt, nt, st = trip19.build(xt, at, 4)
    check(np.all(pt[0::2] == 1) and np.all(pt[1::2] == 0))
    check(st["valid"] == at.size)

    # N=5 and out-of-range anchors.
    xs = normal(105, 38, 2003)
    A = np.array([[0, 1, 2, 3, 4, -1, 5, 9],
                  [4, 3, 2, 1, 0, 5, 6, 100],
                  [2, 2, 2, 2, 2, -7, 4, 4]], dtype=np.int64)
    ps, ns, ss = trip19.build(xs, A, 6)
    ok = (A >= 0) & (A < 5)
    check(np.array_equal(ps >= 0, ok), "N=5 validity")
    for idx in np.argwhere(ok):
        a = int(A[tuple(idx)])
        p = int(ps[tuple(idx)])
        check(0 <= p < 5 and p != a)
    check(np.all(ps[~ok] == -1) and np.all(ns[~ok] == 0))
    check(ss["invalid_anchor"] == int((~ok).sum()) and ss["invalid_positive"] == 0)
    # N=1 (anchor 0 has no admissible positive) and N=0.
    p1, n1, s1b = trip19.build(normal(101, 38, 2004), np.zeros((3, 4), dtype=np.int64), 7)
    check(np.all(p1 == -1) and np.all(n1 == 0))
    check(s1b["invalid"] == 12 and s1b["invalid_positive"] == 12 and s1b["invalid_anchor"] == 0)
    p0, n0, s0b = trip19.build(normal(100, 38, 2005),
                               np.array([[0, 1, -1], [3, 4, 5]], dtype=np.int64), 8)
    check(np.all(p0 == -1) and np.all(n0 == 0))
    check(s0b["invalid"] == 6 and s0b["invalid_anchor"] == 6 and s0b["invalid_positive"] == 0)
    return {"anchor0_chi2_df9": [round(chi0, 3), df0],
            "anchor1_chi2_df8": [round(chi1, 3), df1],
            "anchor5_chi2_df4": [round(chi5, 3), df5]}


def test_reproducibility_and_stream():
    rng = np.random.default_rng(3001)
    N = 180
    x = rng.standard_normal((N + 100, 38))
    anchors = rng.integers(0, N, size=(6, 9), dtype=np.int64)
    anchors[1] = anchors[0]
    anchors[4] = anchors[0]  # duplicate values at different ordinals

    old_np = np.random.get_state()
    old_py = random.getstate()
    np.random.seed(999)
    random.seed(777)
    state_np = np.random.get_state()
    state_py = random.getstate()
    pos, neg, stats = trip19.build(x, anchors, 42)
    after_np = np.random.get_state()
    after_py = random.getstate()
    check(all(np.array_equal(a, b) if hasattr(a, "__len__") else a == b
              for a, b in zip(state_np, after_np)), "np.random state changed")
    check(state_py == after_py, "Python random state changed")
    np.random.set_state(old_np)
    random.setstate(old_py)

    pos2, neg2, stats2 = trip19.build(x, anchors, 42)
    check(np.array_equal(pos, pos2) and np.array_equal(neg, neg2) and stats == stats2)
    # Identical anchor values at different global ordinals must draw fresh
    # streams (rows/columns can never make a column repeat mechanically).
    check(not (np.array_equal(pos[0], pos[1]) and np.array_equal(neg[0], neg[1])),
          "different ordinals repeated the same samples")
    check(not (np.array_equal(pos[0], pos[4]) and np.array_equal(neg[0], neg[4])))

    # Changing an unrelated (anchor, ordinal) entry cannot perturb another
    # entry's stream; only ordinal 0 (cell [0,0]) is allowed to change.
    changed = anchors.copy()
    changed[0, 0] = (int(changed[0, 0]) + 1) % N
    pc, nc, sc = trip19.build(x, changed, 42)
    check(np.array_equal(pc[0, 1:], pos[0, 1:]) and np.array_equal(nc[0, 1:], neg[0, 1:]))
    check(np.array_equal(pc[1:], pos[1:]) and np.array_equal(nc[1:], neg[1:]))
    check(sc["kind_counts_1_to_4"] != stats["kind_counts_1_to_4"] or
          not np.array_equal(pc[0, 0], pos[0, 0]) or not np.array_equal(nc[0, 0], neg[0, 0]))
    # A leading-row subset keeps the same global ordinals for those rows.
    ph, nh, sh = trip19.build(x, anchors[:3], 42)
    check(np.array_equal(ph, pos[:3]) and np.array_equal(nh, neg[:3]))
    check(sh["valid_mask"] == stats["valid_mask"][:3])

    # Reversing columns relabels global ordinals; seed changes outputs.
    pr, nr, sr = trip19.build(x, anchors[:, ::-1], 42)
    check(not np.array_equal(pr, pos[:, ::-1]) or not np.array_equal(nr, neg[:, ::-1]))
    ps_, ns_, ss_ = trip19.build(x, anchors, 43)
    check(not np.array_equal(ps_, pos) or not np.array_equal(ns_, neg))

    # Clearing the recipe cache must not change results.
    trip19.clear_cache()
    pos3, neg3, stats3 = trip19.build(x, anchors, 42)
    check(np.array_equal(pos, pos3) and np.array_equal(neg, neg3) and stats == stats3)

    return {"global_ordinal": "row-major arange(h*w)",
            "same_value_different_ordinal_distinct": True,
            "unrelated_entry_invariant": True}


def test_invalid_zeroing_and_background():
    rng = np.random.default_rng(4001)
    N = 300
    x = rng.standard_normal((N + 100, 38))
    x[50:150] = 0.0  # exact zero windows in a non-constant sequence
    raw = RawInjection(x)
    anchor_norm_zero = raw.norm(raw.x[50])
    check(np.any(anchor_norm_zero != 0), "test setup: normalized zero window should be nonzero")
    anchors = np.random.default_rng(1042).integers(50, 150, size=(200, 128), dtype=np.int64)
    t0 = time.perf_counter()
    pos, neg, stats = trip19.build(x, anchors, 42)
    dt = time.perf_counter() - t0
    check(stats["invalid_anchor"] == 0 and stats["invalid_positive"] == 0)
    # TS7 would exhaust its 10-retry cap on a few zero windows; TS19 extends
    # the same retry stream for finite windows, so all 200*128 triplets stay
    # valid and none of them is an all-zero negative.
    check(stats["valid"] == anchors.size and stats["invalid"] == 0,
          "finite windows must produce 200*128 valid triplets")
    check(stats["invalid_edit"] == 0 and stats["invalid"] == 0)
    check(stats["extended_valid"] > 0, "test setup needs >10-retry rows")
    check(stats["extended_redraws_total"] >= stats["extended_valid"])
    check(sum(stats["retry_histogram_0_to_10_valid"]) == anchors.size)
    check(stats["valid_mask"] == np.ones(anchors.shape, dtype=bool).tolist())
    check(np.all(pos >= 0) and np.isfinite(neg).all())
    flat_neg = neg.reshape(-1, 100, 38)
    check(bool(np.all(np.any(flat_neg != anchor_norm_zero[None, :, :], axis=(1, 2)))),
          "every zero-window row must be an actually changed negative")
    # Cross-check the full 25600-row batch against the actual TS7 reference.
    keys, _ = trip19._stream_keys(42, anchors)
    keep, zero, kind, ref_valid, ref_ret = edit7.make(
        raw.x[anchors.ravel()], keys.ravel())
    check(int((~ref_valid).sum()) == stats["extended_valid"],
          "extended_valid must equal the number of TS7-exhausted rows")
    check(np.array_equal(flat_neg[ref_valid], raw.norm(keep)[ref_valid]),
          "rows within TS7's 10-retry cap must stay bit-exact")
    check(bool(np.all(np.any(flat_neg[~ref_valid] != anchor_norm_zero[None, :, :],
                              axis=(1, 2)))),
          "extended rows must be real changed negatives, not anchor copies")
    check(np.all((kind >= 1) & (kind <= 4)))
    check(stats["retry_histogram_0_to_10_valid"][10] >= int((~ref_valid).sum()))
    return {"rows": int(anchors.size), "extended_valid": stats["extended_valid"],
            "extended_redraws_total": stats["extended_redraws_total"],
            "kind_counts_1_to_4": stats["kind_counts_1_to_4"],
            "retry_histogram_0_to_10_valid": stats["retry_histogram_0_to_10_valid"],
            "seconds": round(dt, 3)}


def test_full_interface_and_performance():
    rng = np.random.default_rng(5001)
    N = 512
    x32 = np.ascontiguousarray(rng.standard_normal((N + 100, 38)).astype(np.float32))
    anchors = rng.integers(0, N, size=(200, 128), dtype=np.int64)
    trip19.clear_cache()
    t0 = time.perf_counter()
    pos, neg, stats = trip19.build(x32, anchors, 42)
    cold = time.perf_counter() - t0
    check(pos.shape == (200, 128) and pos.dtype == np.int64)
    check(neg.shape == (200, 128, 100, 38) and neg.dtype == np.float32)
    check(np.isfinite(neg).all())
    check(stats["total"] == 25600 and stats["valid"] == 25600 and stats["invalid"] == 0)
    check(stats["extended_valid"] == 0 and stats["invalid_edit"] == 0)
    check(sum(stats["kind_counts_1_to_4"]) == 25600)
    check(sum(stats["retry_histogram_0_to_10_valid"]) == 25600)
    check(stats["positive_abs_offset_counts"][0] == 0)
    check(sum(stats["positive_abs_offset_counts"]) == 25600)
    json.dumps(stats, ensure_ascii=False, allow_nan=False)
    check(bool(np.array_equal(stats["valid_mask"], (pos >= 0).tolist())))
    del neg
    t0 = time.perf_counter()
    pos2, neg2, stats2 = trip19.build(x32, anchors, 42)
    warm = time.perf_counter() - t0
    check(np.array_equal(pos, pos2) and stats == stats2)
    check(neg2.shape == (200, 128, 100, 38) and neg2.dtype == np.float32)
    del neg2
    return {"rows": 25600, "cold_seconds": round(cold, 3),
            "warm_seconds": round(warm, 3),
            "cold_us_per_injection": round(cold / 25600 * 1e6, 2),
            "warm_us_per_injection": round(warm / 25600 * 1e6, 2),
            "kind_counts_1_to_4": stats["kind_counts_1_to_4"],
            "seasonal_redraws": stats["seasonal_redraws"]}


def main():
    tests = [
        test_contract_and_validation,
        test_reference_fidelity,
        test_positive_sampling,
        test_reproducibility_and_stream,
        test_invalid_zeroing_and_background,
        test_full_interface_and_performance,
    ]
    results = {}
    t0 = time.perf_counter()
    for fn in tests:
        ts = time.perf_counter()
        print("[RUN]", fn.__name__, flush=True)
        info = fn() or {}
        info["seconds"] = round(time.perf_counter() - ts, 3)
        results[fn.__name__] = info
        print("[OK] ", fn.__name__, "(%.3fs)" % info["seconds"], flush=True)
    payload = {
        "status": "ok",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "checks": CHECKS,
        "seconds": round(time.perf_counter() - t0, 3),
        "seed_data": "synthetic NumPy arrays only; no target data or labels read",
        "reference": "bit-exact TS6 inject6 recipes and TS7 edit7.make keep/validity checked",
        "results": results,
    }
    out = HERE / "selftest_trip19_results.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("OK: %d checks, %.3fs -> %s" % (CHECKS, payload["seconds"], out.name))


if __name__ == "__main__":
    main()

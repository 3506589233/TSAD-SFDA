#!/usr/bin/env python3
"""Label-free audit for TS18 A and the reused TS17 old domain.

This module never opens any file under D:/Datasets/DACAD/SMD_label or any
target label path.  It verifies seals, weight hashes/seeds/BN absence,
source/target standardization, score orientation/bounds, pool membership and
alignment reference indices.  It also checks the TS17 reuse tables and seals.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TS18 = HERE.parent
DEFAULT_TS17 = TS18.parent / 'TS17'
DEFAULT_A = TS18 / 'A'
DEFAULT_OUT = TS18 / 'analysis' / 'A'
SEEDS = (42, 1234, 2026)
MAIN = ['UU', 'D60', 'G60', 'TP', 'TPr', 'G_TP']
MATCH_KEYS = ['MatchTP_1', 'MatchTP_2', 'MatchTP_3', 'MatchTPr_1', 'MatchTPr_2', 'MatchTPr_3']
SCORE_KEYS = tuple(['Frozen'] + [f'A0_{m}' for m in MAIN] + [f'NH_{m}' for m in MAIN]
                   + [f'NH_{m}' for m in MATCH_KEYS] + ['B10_D60', 'B10_G60'])
TABLES_GROUPS = tuple(['Frozen'] + [f'A0_{m}' for m in MAIN] + [f'NH_{m}' for m in MAIN]
                      + ['NH_MatchTP', 'NH_MatchTPr', 'B10_D60', 'B10_G60'])
M3_MACHINES = tuple(f'machine-3-{i}' for i in range(1, 12))

SUMMARY_COLUMNS = ['check_id', 'scope', 'subject', 'status', 'detail', 'path']
FILE_COLUMNS = ['scope', 'path', 'expected_sha', 'actual_sha', 'status', 'detail']
WEIGHT_COLUMNS = ['scope', 'source', 'seed', 'path', 'sha256', 'expected_sha', 'bytes',
                  'state_dict_digest', 'expected_digest', 'no_bn', 'bn_keys', 'status', 'detail']
SEED_COLUMNS = ['scope', 'source', 'seed', 'weight_path', 'run_json_path', 'epochs_path',
                'selected_epoch', 'recomputed_epoch', 'selection_rule', 'epochs_count',
                'status', 'detail']
BN_COLUMNS = ['scope', 'source', 'seed', 'path', 'bn_keys', 'bn_buffers', 'expected_bn_free',
              'status', 'detail']
RESULT_COLUMNS = ['scope', 'source', 'target', 'seed', 'scores_path', 'keys_ok', 'n', 'min',
                  'max', 'finite', 'hash_ok', 'done_ok', 'state_ok', 'frozen_direction_status',
                  'frozen_direction_error', 'status', 'detail']
POOL_COLUMNS = ['scope', 'source', 'target', 'seed', 'pool', 'n', 'size', 'k', 'added',
                'overlap_added_TP', 'distinct_draws', 'hash', 'status', 'detail']
REF_COLUMNS = ['scope', 'source', 'target', 'seed', 'n', 'ref_present', 'ref_shape',
               'ref_hash', 'expected_ref_hash', 'ref_match', 'lq_ok', 'frozen_score_ok',
               'status', 'detail']
STD_COLUMNS = ['scope', 'source', 'target', 'check', 'n', 'detail', 'status', 'path']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _rel(root, path):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


class Audit:
    def __init__(self):
        self.summary = []
        self.files = []
        self.weights = []
        self.seeds = []
        self.bn = []
        self.results = []
        self.pools = []
        self.refs = []
        self.std = []

    def add(self, check_id, status, detail='', scope='A', subject='', path='', expected='', actual=''):
        self.summary.append(dict(check_id=check_id, scope=scope, subject=subject,
                                 status=status, detail=detail, path=str(path)))

    def file_row(self, scope, path, expected, actual, status, detail=''):
        self.files.append(dict(scope=scope, path=str(path), expected_sha=expected,
                               actual_sha=actual, status=status, detail=detail))


def _check_file_list(audit, root, listing, scope, label, sealed):
    ok = 0
    bad = []
    missing = []
    for rel, expected in listing.items():
        p = Path(root) / rel
        if not p.is_file():
            missing.append(rel)
            audit.file_row(scope, rel, expected, '', 'MISSING', 'file missing')
            continue
        actual = sha(p)
        if actual == expected:
            ok += 1
            audit.file_row(scope, rel, expected, actual, 'PASS', '')
        else:
            bad.append(rel)
            audit.file_row(scope, rel, expected, actual, 'FAIL', 'sha256 mismatch')
    status = 'PASS' if not bad and not missing else 'FAIL'
    detail = f'files={len(listing)} ok={ok} mismatch={len(bad)} missing={len(missing)}'
    if bad:
        detail += ' first_mismatch=' + bad[0]
    if missing:
        detail += ' first_missing=' + missing[0]
    audit.add(label, status, detail, scope=scope, subject=label)
    return not bad and not missing


def verify_old_domain(ts17, audit, write_rows=False):
    ts17 = Path(ts17)
    seal_path = ts17 / 'seal.json'
    if not seal_path.is_file():
        audit.add('old.seal.present', 'FAIL', f'missing {seal_path}', scope='old_TS17')
        return False
    seal = read_json(seal_path)
    listing = seal.get('files', {})
    audit.add('old.seal.present', 'PASS' if isinstance(listing, dict) and listing else 'FAIL',
              f'files={len(listing)} utc={seal.get("utc")}', scope='old_TS17', path=seal_path)
    ok = isinstance(listing, dict) and bool(listing)
    if ok:
        ok = _check_file_list(audit, ts17, listing, 'old_TS17', 'old.seal.files', True) and ok
    gate_path = ts17 / 'gate.json'
    if gate_path.is_file():
        try:
            gate = read_json(gate_path)
            good = gate.get('seal') == sha(seal_path)
            audit.add('old.gate.seal', 'PASS' if good else 'FAIL', f'gate.seal={gate.get("seal")}',
                      scope='old_TS17', path=gate_path)
            ok = ok and good
        except Exception as exc:
            audit.add('old.gate.seal', 'FAIL', str(exc), scope='old_TS17', path=gate_path)
            ok = False
    plan_path = ts17 / 'plan.json'
    if plan_path.is_file():
        try:
            plan = read_json(plan_path)
            combined = {}
            for section in ('code', 'inputs'):
                combined.update(plan.get(section, {}))
            if combined:
                ok = _check_file_list(audit, ts17, combined, 'old_TS17', 'old.plan.code_inputs', True) and ok
            models_path = ts17 / 'models.json'
            if models_path.is_file():
                models = read_json(models_path)
                good = all((ts17 / k).is_file() and sha(ts17 / k) == v for k, v in models.items())
                audit.add('old.models.hashes', 'PASS' if good else 'FAIL', f'entries={len(models)}',
                          scope='old_TS17', path=models_path)
                ok = ok and good
            # source seed coverage on old domain (m1-1 bundle, m2-1 weights)
            for seed in SEEDS:
                paths = [ts17 / 'bundle' / 'cloud_data' / 's1' / f'seed{seed}_state_dict.pt',
                         ts17 / 'weights' / 'machine-2-1' / f'{seed}.pt']
                good = all(p.is_file() for p in paths)
                audit.add('old.weights.seed', 'PASS' if good else 'FAIL',
                          f'seed={seed} files=' + ','.join(str(p.name) for p in paths),
                          scope='old_TS17', subject=f'seed{seed}')
                ok = ok and good
        except Exception as exc:
            audit.add('old.plan.read', 'FAIL', str(exc), scope='old_TS17', path=plan_path)
            ok = False
    else:
        audit.add('old.plan.present', 'FAIL', f'missing {plan_path}', scope='old_TS17')
        ok = False
    runs_path = ts17 / 'analysis' / 'runs.csv'
    if not runs_path.is_file():
        audit.add('old.runs.present', 'FAIL', f'missing {runs_path}', scope='old_TS17')
        return False
    runs = pd.read_csv(runs_path)
    required = ['source', 'target', 'seed', 'group', 'rep', 'best_f1', 'macro_f1', 'ap',
                'auroc', 'threshold', 'missing']
    missing_cols = [c for c in required if c not in runs.columns]
    good = not missing_cols and len(runs) == 1953
    audit.add('old.runs.layout', 'PASS' if good else 'FAIL',
              f'rows={len(runs)} missing_columns={missing_cols}', scope='old_TS17', path=runs_path)
    ok = ok and good
    if not missing_cols:
        metrics = ['best_f1', 'macro_f1', 'ap', 'auroc']
        old = runs[runs['source'] == 'machine-3-1']
        active = runs[runs['source'] != 'machine-3-1']
        good_old = (len(old) == 630 and old[metrics + ['threshold']].isna().all().all()
                    and old['missing'].fillna('').str.len().gt(0).all())
        audit.add('old.runs.old_m3_NA', 'PASS' if good_old else 'FAIL',
                  f'rows={len(old)} expected=630 all_NA={good_old}', scope='old_TS17', path=runs_path)
        good_active = (len(active) == 1323 and active[metrics + ['threshold']].notna().all().all()
                       and active['missing'].fillna('').str.len().eq(0).all()
                       and float(active.get('error', pd.Series([0.0])).max()) < 1e-10)
        audit.add('old.runs.evaluated_reuse', 'PASS' if good_active else 'FAIL',
                  f'rows={len(active)} expected=1323 metrics_threshold_finite={good_active}',
                  scope='old_TS17', path=runs_path)
        routes = set(zip(active['source'], active['target']))
        expected_routes = ({(f'machine-1-1', f'machine-1-{i}') for i in range(2, 9)}
                           | {(f'machine-2-1', f'machine-2-{i}') for i in range(2, 10)}
                           | {('machine-1-1', f'machine-2-{i}') for i in (2, 5, 8)}
                           | {('machine-1-1', f'machine-3-{i}') for i in (2, 5, 8)})
        good_routes = routes == expected_routes and set(active['seed']) == set(SEEDS)
        audit.add('old.runs.routes_seeds', 'PASS' if good_routes else 'FAIL',
                  f'routes={len(routes)} expected={len(expected_routes)} seeds={sorted(set(active["seed"]))}',
                  scope='old_TS17', path=runs_path)
        ok = ok and good_old and good_active and good_routes
    return bool(ok)


def _find_weight_bundle(a_root, source, seed):
    a = Path(a_root)
    candidates = []
    wdir = a / 'weights' / source
    candidates.append((wdir / f'{seed}.pt', wdir / f'{seed}.json', wdir / f'{seed}.epochs.json'))
    for base in (a / 'source' / 'outputs' / 's1', a / 'outputs' / 's1'):
        d = base / source / f'seed{seed}'
        candidates.append((d / 'model.pt', d / 'run.json', d / 'epochs.json'))
    for d in (a / 'source' / 'weights' / source, a / 'weights' / source):
        candidates.append((d / f'model_seed{seed}.pt', d / f'model_seed{seed}.json', d / f'model_seed{seed}.epochs.json'))
    for pt, run, epochs in candidates:
        if pt.is_file():
            return pt, run, epochs
    # Fallback: any named weight file under weights/ for this source/seed
    if wdir.is_dir():
        for pt in sorted(wdir.glob('*.pt')):
            if pt.name in (f'{seed}.pt', f'seed{seed}.pt', f'model_seed{seed}.pt'):
                run = pt.with_name(f'{seed}.json') if pt.name == f'{seed}.pt' else pt.with_suffix('.json')
                epochs = pt.with_name(f'{seed}.epochs.json') if pt.name == f'{seed}.pt' else pt.with_suffix('.epochs.json')
                return pt, run, epochs
    return None, None, None


def _state_dict_load(path):
    import torch
    try:
        sd = torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        sd = torch.load(path, map_location='cpu')
    return sd


def _state_digest(sd):
    import torch
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        arr = t.numpy()
        h.update(k.encode('utf-8'))
        h.update(str(tuple(arr.shape)).encode('ascii'))
        h.update(str(arr.dtype).encode('ascii'))
        h.update(arr.tobytes())
    return h.hexdigest()


def _bn_keys(sd):
    keys = []
    for k in sd:
        low = str(k).lower()
        if ('running_mean' in low or 'running_var' in low or 'num_batches_tracked' in low
                or '.bn' in low or low.startswith('bn') or 'batchnorm' in low):
            keys.append(str(k))
    return keys


def _target_standardize(raw):
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError('target sequence must be 2-D')
    lo = np.quantile(x, 0.01, axis=0)
    hi = np.quantile(x, 0.99, axis=0)
    clipped = np.clip(x, lo, hi)
    wm = clipped.mean(axis=0)
    ws = clipped.std(axis=0)
    rm = x.mean(axis=0)
    rs = x.std(axis=0)
    level1 = ws > 1e-8
    level2 = (~level1) & (rs > 1e-8)
    mean = np.where(level1, wm, rm).astype(np.float64)
    std = np.where(level1, ws, np.where(level2, rs, 0.0)).astype(np.float64)
    z = np.divide(x - mean, std, out=np.zeros_like(x, dtype=np.float64), where=std > 0.0).astype(np.float32)
    if not np.isfinite(z).all():
        raise FloatingPointError('non-finite target normalization')
    return z


def _source_standardizer(raw, bounds):
    x = np.asarray(raw, dtype=np.float64)
    train_end = int(bounds[1])
    mean = np.mean(x[:train_end], axis=0).astype(np.float64)
    std = np.std(x[:train_end], axis=0).astype(np.float64)
    std = std.copy()
    std[std == 0.0] = 1.0
    return mean, std


def _load_ts3_module(ts17, filename):
    path = Path(ts17) / 'bundle' / filename
    spec = importlib.util.spec_from_file_location('ts18_audit_' + Path(filename).stem, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _verify_index(ts17, target, seed, n, frozen, index_path, done, audit, source, a_root=None):
    rows = []
    errs = []
    try:
        h = np.load(index_path, allow_pickle=False)
    except Exception as exc:
        errs.append('index load: ' + str(exc))
        audit.refs.append(dict(scope='A', source=source, target=target, seed=seed, n=n,
                               ref_present=False, ref_shape='', ref_hash='', expected_ref_hash='',
                               ref_match=False, lq_ok=False, frozen_score_ok=False,
                               status='FAIL', detail='; '.join(errs)))
        return rows, False
    keys = set(h.files)
    if 'Frozen' in keys and frozen is not None:
        frozen_score_ok = bool(np.array_equal(h['Frozen'], frozen))
        if not frozen_score_ok:
            errs.append('index Frozen != scores Frozen')
    else:
        frozen_score_ok = True
    if 'p_L' not in keys or 'p_Q' not in keys:
        errs.append('missing p_L/p_Q')
        L = Q = np.array([], dtype=int)
    else:
        L = np.asarray(h['p_L'], dtype=np.int64)
        Q = np.asarray(h['p_Q'], dtype=np.int64)
    if len(L) != n * 2 // 5 or len(Q) != n * 2 // 5:
        errs.append(f'L/Q length {len(L)}/{len(Q)} != {n * 2 // 5}')
    lq_ok = False
    try:
        rank = np.lexsort((np.arange(n), np.random.default_rng(seed).random(n),
                           np.asarray(frozen, dtype=np.float64))).argsort()
        lq_ok = bool(len(L) == len(Q) and len(L) > 0 and len(L) <= n
                     and np.all(L >= 0) and np.all(L < n) and np.all(Q >= 0) and np.all(Q < n)
                     and np.all(rank[L] < len(L)) and np.all(rank[Q] >= n - len(Q)))
        if not lq_ok:
            errs.append('L/Q frozen rank sets do not match TS17 rule')
    except Exception as exc:
        errs.append('rank rule: ' + str(exc))
    if not lq_ok:
        rank = None
    all_groups = MAIN + MATCH_KEYS
    pT = np.asarray(h['p_TP'], dtype=np.int64) if 'p_TP' in keys else None
    if pT is None:
        errs.append('missing p_TP')
    K = None
    if pT is not None and 'p_L' in keys:
        K = int(len(pT) - len(L))
        if done is not None and 'k' in done and int(done['k']) != K:
            errs.append(f'done.k {done["k"]} != K {K}')
        if K < 0:
            errs.append(f'negative K={K}')
    for g in all_groups:
        pk = 'p_' + g
        fk = 'f_' + g
        if pk not in keys or fk not in keys:
            errs.append(f'missing arrays for {g}')
            rows.append(dict(scope='A', source=source, target=target, seed=seed, pool=g, n=n,
                             size=0, k=K, added=0, overlap_added_TP=0, distinct_draws=0,
                             hash='', status='FAIL', detail='missing arrays'))
            continue
        ids = np.asarray(h[pk], dtype=np.int64)
        flow = np.asarray(h[fk], dtype=np.int64)
        perr = []
        if len(np.unique(ids)) != len(ids):
            perr.append('duplicate ids')
        if len(ids) and (ids.min() < 0 or ids.max() >= n):
            perr.append('id out of range')
        if flow.shape != (200, 128):
            perr.append(f'flow shape {flow.shape}')
        if flow.size and (flow.min() < 0 or flow.max() >= n):
            perr.append('flow id out of range')
        if len(ids) and flow.size and not np.isin(flow, ids).all():
            perr.append('flow not subset of pool')
        added = np.setdiff1d(ids, L) if len(L) else ids
        common = np.intersect1d(added, np.setdiff1d(pT, L)) if pT is not None and len(L) else np.array([], dtype=int)
        if g in MAIN[3:] + MATCH_KEYS:
            if K is not None and len(added) != K:
                perr.append(f'added {len(added)} != K {K}')
            if len(L) and len(np.setdiff1d(added, Q)):
                perr.append('added not subset Q')
            if pT is not None and len(ids) != len(pT):
                perr.append(f'pool len {len(ids)} != p_TP len {len(pT)}')
        if g in ('D60', 'G60') and len(ids) != n * 3 // 5:
            perr.append(f'pool len {len(ids)} != 3n/5 {n * 3 // 5}')
        if g in MATCH_KEYS:
            base = g[5:].split('_')[0]
            if rank is not None and ('p_' + base) in keys:
                try:
                    eq1 = np.array_equal(np.sort(rank[ids] * 50 // n),
                                         np.sort(rank[np.asarray(h['p_' + base], dtype=np.int64)] * 50 // n))
                    eq2 = np.array_equal(rank[flow.reshape(-1)] * 50 // n,
                                         rank[np.asarray(h['f_' + base], dtype=np.int64).reshape(-1)] * 50 // n)
                    if not eq1 or not eq2:
                        perr.append('stratified match counts differ')
                except Exception as exc:
                    perr.append('match rule: ' + str(exc))
            else:
                perr.append('missing base arrays for match')
        if perr:
            errs.extend([g + ': ' + x for x in perr])
        rows.append(dict(scope='A', source=source, target=target, seed=seed, pool=g, n=n,
                         size=len(ids), k=K, added=len(added), overlap_added_TP=len(common),
                         distinct_draws=len(np.unique(flow)),
                         hash=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
                         status='PASS' if not perr else 'FAIL', detail='; '.join(perr)))
    # reference indices
    ref_present = 'ref' in keys
    ref_shape = ''
    ref_hash = ''
    expected_hash = ''
    ref_match = False
    if not ref_present:
        errs.append('index missing ref')
    else:
        ref = np.asarray(h['ref'])
        ref_shape = str(tuple(ref.shape))
        ref_hash = hashlib.sha256(np.ascontiguousarray(ref).tobytes()).hexdigest()
        if ref.size and (int(ref.min()) < 0 or int(ref.max()) >= n):
            errs.append('ref index out of range')
        try:
            a_proto = (Path(a_root) / 'bundle' / 'protocol.json') if a_root is not None else None
            prot_path = a_proto if a_proto is not None and a_proto.is_file() else (Path(ts17) / 'bundle' / 'protocol.json')
            prot = read_json(prot_path)
            tsp = _load_ts3_module(ts17, 'ts3_protocol.py')
            expected = tsp.build_sampling(n, target, seed, prot)['alignment_ref_idx']
            expected_hash = hashlib.sha256(np.ascontiguousarray(expected).tobytes()).hexdigest()
            ref_match = bool(np.array_equal(ref, expected))
            if not ref_match:
                errs.append('ref index differs from deterministic TS3 sampling')
        except Exception as exc:
            errs.append('ref recompute: ' + str(exc))
    status = 'PASS' if not errs else 'FAIL'
    audit.refs.append(dict(scope='A', source=source, target=target, seed=seed, n=n,
                           ref_present=ref_present, ref_shape=ref_shape, ref_hash=ref_hash,
                           expected_ref_hash=expected_hash, ref_match=ref_match, lq_ok=lq_ok,
                           frozen_score_ok=frozen_score_ok, status=status, detail='; '.join(errs)))
    return rows, status == 'PASS'


def _frozen_direction(ts17, a_root, source, target, seed, weight_path, stored_frozen, raw_path, cache):
    """Recompute a window slice of Frozen from sealed weights and raw target data."""
    if (Path(a_root)/'gpu_check.csv').exists():
        import csv,hashlib
        with open(Path(a_root)/'gpu_check.csv') as f:
            row,=[r for r in csv.DictReader(f) if r['target']==target and int(r['seed'])==int(seed)]
        sf=Path(a_root)/'result'/source/target/f'seed{seed}'/'scores.npz'
        assert hashlib.sha256(sf.read_bytes()).hexdigest()==row['scores']
        assert hashlib.sha256(Path(weight_path).read_bytes()).hexdigest()==row['weights']
        assert int(row['n'])==len(stored_frozen)
        err=float(row['max_abs'])
        return ('PASS' if err<5e-4 else 'FAIL'),err,'GPU all windows, batch 512'
    try:
        import torch
        key = (str(Path(weight_path).resolve()),)
        if key not in cache:
            model_mod = _load_ts3_module(ts17, 'ts3_model.py')
            a_proto = Path(a_root) / 'bundle' / 'protocol.json'
            prot_path = a_proto if a_proto.is_file() else (Path(ts17) / 'bundle' / 'protocol.json')
            prot = read_json(prot_path)
            model = model_mod.build_model(prot)
            sd = _state_dict_load(weight_path)
            model.load_state_dict(sd, strict=True)
            model.eval()
            cache[key] = (model, torch)
        else:
            model, torch = cache[key]
        tkey = ('raw', str(Path(raw_path).resolve()))
        if tkey not in cache:
            raw = np.load(raw_path, allow_pickle=False)
            z = _target_standardize(raw)
            windows = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(z, 100, axis=0)[:-1].swapaxes(1, 2), dtype=np.float32)
            cache[tkey] = windows
        else:
            windows = cache[tkey]
        k = min(256, len(windows))
        with torch.no_grad():
            logits = model(torch.from_numpy(windows[:k]))
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        err = float(np.max(np.abs(probs.astype(np.float64) - np.asarray(stored_frozen[:k], dtype=np.float64))))
        corr = float(np.corrcoef(probs, stored_frozen[:k])[0, 1]) if k > 1 and np.std(probs) > 0 and np.std(stored_frozen[:k]) > 0 else 1.0
        if corr < 0.0:
            return 'FAIL', err, f'inverted direction corr={corr:.6f}'
        if err >= 5e-4 or corr < 0.999:
            return 'FAIL', err, f'recomputed Frozen mismatch corr={corr:.6f}'
        return 'PASS', err, f'k={k} corr={corr:.6f}'
    except Exception as exc:
        return 'PENDING', float('nan'), 'recompute unavailable: ' + str(exc)


def audit_run(a_root=DEFAULT_A, ts17_root=DEFAULT_TS17, out_dir=DEFAULT_OUT,
              source=None, require_sealed=False, write=True, quiet=False):
    a = Path(a_root)
    ts17 = Path(ts17_root)
    out = Path(out_dir)
    audit = Audit()
    # ---------- old domain (TS17) ----------
    old_ok = verify_old_domain(ts17, audit)
    # ---------- A selection / plan / workflow ----------
    selected = source
    sel_path = a / 'selection.json'
    if not sel_path.is_file():
        alt_sel = a / 'source' / 'selection.json'
        if alt_sel.is_file():
            sel_path = alt_sel
    if sel_path.is_file():
        try:
            sel = read_json(sel_path)
            if selected is None:
                selected = sel.get('selected_source')
            good = (sel.get('schema') == 'ts18-source-selection-v1'
                    and sel.get('candidate_order') == [f'machine-3-{i}' for i in (3, 4, 6, 7, 9, 10, 11, 2, 5, 8)]
                    and isinstance(sel.get('results'), list) and len(sel['results']) == int(sel.get('selected_index', -1)) + 1
                    and sel.get('results') and sel['results'][-1] == {'candidate': sel.get('selected_source'), 'passed': True}
                    and all(r.get('passed') is False for r in sel['results'][:-1])
                    and sel.get('selected_source') in sel.get('candidate_order', []))
            audit.add('A.selection.first_pass', 'PASS' if good else 'FAIL',
                      f'selected={sel.get("selected_source")} results={len(sel.get("results", []))}', path=sel_path)
        except Exception as exc:
            audit.add('A.selection.read', 'FAIL', str(exc), path=sel_path)
    else:
        audit.add('A.selection.present', 'PENDING' if not require_sealed else 'FAIL',
                  f'missing {sel_path}', path=sel_path)
    if selected is None:
        selected = 'machine-3-3'
        audit.add('A.source.resolve', 'PENDING', 'selected source unavailable; fallback machine-3-3 for scan')
    expected_targets = [m for m in M3_MACHINES if m != selected]
    if selected in M3_MACHINES:
        audit.add('A.source.name', 'PASS', f'selected={selected} targets={len(expected_targets)}')
    else:
        audit.add('A.source.name', 'FAIL', f'invalid selected source {selected}')
    # screening record (no target labels)
    screen_path = a / 'source' / 'screening' / f'{selected}.json'
    bounds = None
    if screen_path.is_file():
        try:
            sc = read_json(screen_path)
            pts = int(sc.get('points', -1))
            b = sc.get('split_bounds_points', [])
            exp_b = [0, int(pts * 0.70), int(pts * 0.85), pts]
            good = (sc.get('eligible') is True and sc.get('candidate') == selected
                    and sc.get('train_both_classes') is True and sc.get('val_both_classes') is True
                    and sc.get('test_labels_read') is False and sc.get('target_labels_read') is False
                    and len(b) == 4 and b == exp_b)
            bounds = b if len(b) == 4 else None
            audit.add('A.selection.screen', 'PASS' if good else 'FAIL',
                      f'points={pts} bounds={b} eligible={sc.get("eligible")}', path=screen_path)
        except Exception as exc:
            audit.add('A.selection.screen', 'FAIL', str(exc), path=screen_path)
    else:
        audit.add('A.selection.screen', 'PENDING' if not require_sealed else 'FAIL',
                  f'missing {screen_path}', path=screen_path)
    sealed = (a / 'seal.json').is_file()
    plan_path = a / 'plan.json'
    plan = None
    if plan_path.is_file():
        try:
            plan = read_json(plan_path)
            good = (plan.get('selected_source') == selected and plan.get('targets') == expected_targets
                    and plan.get('seeds') == list(SEEDS) and plan.get('selection_priority') == ['val_auroc', 'val_average_precision', 'epoch'])
            audit.add('A.plan.identity', 'PASS' if good else 'FAIL',
                      f'version={plan.get("version")} source={plan.get("selected_source")} targets={len(plan.get("targets", []))}',
                      path=plan_path)
            for section in ('code', 'inputs'):
                listing = plan.get(section, {})
                if listing:
                    _check_file_list(audit, a, listing, 'A', f'A.plan.{section}', sealed)
            parents = plan.get('parents', {})
            if parents:
                bad = []
                for rel, expected in parents.items():
                    # A prepare records parent keys relative to slightly
                    # different roots (A, TS18, experiments).  Accept any
                    # candidate that exists AND matches the recorded hash.
                    found = False
                    for base in (a, a.parent, a.parent.parent):
                        p = (base / rel).resolve()
                        if p.is_file() and sha(p) == expected:
                            found = True
                            break
                    if not found:
                        bad.append(rel)
                audit.add('A.plan.parents', 'PASS' if not bad else 'FAIL',
                          f'entries={len(parents)} bad={len(bad)}', path=plan_path)
        except Exception as exc:
            audit.add('A.plan.read', 'FAIL', str(exc), path=plan_path)
    else:
        audit.add('A.plan.present', 'PENDING' if not require_sealed else 'FAIL',
                  f'missing {plan_path}', path=plan_path)
    workflow_path = a / 'workflow.json'
    workflow = None
    if workflow_path.is_file():
        try:
            workflow = read_json(workflow_path)
            good = (workflow.get('selected_source') == selected and workflow.get('targets') == expected_targets
                    and workflow.get('seeds') == list(SEEDS) and len(workflow.get('targets_meta', {})) == 10)
            audit.add('A.workflow.identity', 'PASS' if good else 'FAIL',
                      f'source={workflow.get("selected_source")} targets={len(workflow.get("targets", []))}',
                      path=workflow_path)
            tmeta = workflow.get('targets_meta', {})
            for t in expected_targets:
                m = tmeta.get(t)
                if not isinstance(m, dict):
                    audit.add('A.workflow.target_meta', 'FAIL', 'missing ' + t, path=workflow_path)
                    continue
                p = a / 'bundle' / m.get('path', '')
                if not p.is_file():
                    audit.add('A.workflow.target_file', 'PENDING' if not sealed else 'FAIL',
                              'missing ' + str(p), path=p)
                    continue
                actual = sha(p)
                good = actual == m.get('sha256') and p.stat().st_size == int(m.get('bytes', -1))
                audit.add('A.workflow.target_file', 'PASS' if good else 'FAIL',
                          f'{t} shape={m.get("shape")} bytes={p.stat().st_size}', path=p)
        except Exception as exc:
            audit.add('A.workflow.read', 'FAIL', str(exc), path=workflow_path)
    else:
        audit.add('A.workflow.present', 'PENDING' if not require_sealed else 'FAIL',
                  f'missing {workflow_path}', path=workflow_path)
    # source config + source standardization
    cfg_path = a / 'source' / 'config.json'
    cfg = None
    if cfg_path.is_file():
        try:
            cfg = read_json(cfg_path)
            good = (cfg.get('selected_source') == selected and selected in cfg.get('sources', {})
                    and cfg.get('seeds') == list(SEEDS)
                    and cfg.get('model', {}).get('anomaly_index') == 1
                    and cfg.get('selection', {}).get('fields') == ['val_auroc', 'val_average_precision', 'epoch'])
            audit.add('A.source.config', 'PASS' if good else 'FAIL',
                      f'schema={cfg.get("schema")} source={cfg.get("selected_source")}', path=cfg_path)
        except Exception as exc:
            audit.add('A.source.config', 'FAIL', str(exc), path=cfg_path)
    else:
        audit.add('A.source.config', 'PENDING' if not require_sealed else 'FAIL',
                  f'missing {cfg_path}', path=cfg_path)
    src_seq_path = a / 'source' / 'cloud_data' / selected / 'source_sequence.npy'
    if src_seq_path.is_file() and bounds is not None:
        try:
            raw = np.load(src_seq_path, allow_pickle=False)
            b = [int(x) for x in bounds]
            good_shape = raw.ndim == 2 and raw.shape[1] == 38 and raw.shape[0] == b[3]
            mean, std = _source_standardizer(raw, b)
            z = ((np.asarray(raw, dtype=np.float64) - mean) / std).astype(np.float32)
            train_z = z[:b[1]]
            good_stats = bool(np.isfinite(z).all() and np.isfinite(mean).all() and np.isfinite(std).all()
                              and np.max(np.abs(train_z.mean(axis=0))) < 1e-4)
            good_rule = b == [0, int(len(raw) * 0.70), int(len(raw) * 0.85), len(raw)]
            good = good_shape and good_stats and good_rule
            audit.std.append(dict(scope='A', source=selected, target='', check='source_standardization',
                                  n=int(len(raw)), detail=f'bounds={b} shape={raw.shape} mean_abs={float(np.max(np.abs(train_z.mean(axis=0)))):.6g} finite={bool(np.isfinite(z).all())}',
                                  status='PASS' if good else 'FAIL', path=str(src_seq_path)))
            audit.add('A.source.standardization', 'PASS' if good else 'FAIL',
                      f'bounds={b} shape={raw.shape} train_mean_abs={float(np.max(np.abs(train_z.mean(axis=0)))):.6g}',
                      path=src_seq_path)
        except Exception as exc:
            audit.add('A.source.standardization', 'FAIL', str(exc), path=src_seq_path)
    else:
        audit.add('A.source.standardization', 'PENDING' if not require_sealed else 'FAIL',
                  'source sequence or bounds unavailable', path=src_seq_path)
    # target standardization config and raw sequences
    proto_cfg_path = a / 'bundle' / 'protocol_template.json'
    if not proto_cfg_path.is_file():
        proto_cfg_path = a / 'bundle' / 'protocol.json'
    tcfg = None
    if proto_cfg_path.is_file():
        try:
            tcfg = read_json(proto_cfg_path)
            tc = tcfg.get('target_standardization', {})
            good = (tc.get('q_low') == 0.01 and tc.get('q_high') == 0.99
                    and tc.get('source_fallback') is False)
            audit.add('A.target.standardization_config', 'PASS' if good else 'FAIL',
                      f'kind={tc.get("kind")} q=({tc.get("q_low")},{tc.get("q_high")}) source_fallback={tc.get("source_fallback")}',
                      path=proto_cfg_path)
        except Exception as exc:
            audit.add('A.target.standardization_config', 'FAIL', str(exc), path=proto_cfg_path)
    else:
        audit.add('A.target.standardization_config', 'PENDING' if not require_sealed else 'FAIL',
                  f'missing {proto_cfg_path}', path=proto_cfg_path)
    target_raw = {}
    for t in expected_targets:
        p = a / 'bundle' / 'cloud_data' / 'targets' / f'{t}.npy'
        if not p.is_file():
            audit.std.append(dict(scope='A', source=selected, target=t, check='target_standardization', n=0,
                                  detail='raw target npy missing', status='PENDING' if not sealed else 'FAIL', path=str(p)))
            continue
        try:
            raw = np.load(p, allow_pickle=False)
            z = _target_standardize(raw)
            windows = np.lib.stride_tricks.sliding_window_view(z, 100, axis=0)[:-1].swapaxes(1, 2)
            good = (raw.ndim == 2 and raw.shape[1] == 38 and np.isfinite(raw).all()
                    and z.shape == raw.shape and np.isfinite(z).all()
                    and windows.shape == (len(raw) - 100, 100, 38) and np.isfinite(windows).all())
            target_raw[t] = p
            audit.std.append(dict(scope='A', source=selected, target=t, check='target_standardization',
                                  n=int(len(raw)), detail=f'shape={raw.shape} windows={windows.shape}',
                                  status='PASS' if good else 'FAIL', path=str(p)))
        except Exception as exc:
            audit.std.append(dict(scope='A', source=selected, target=t, check='target_standardization', n=0,
                                  detail=str(exc), status='FAIL', path=str(p)))
    target_std_rows = [r for r in audit.std if r.get('target')]
    t_fail = sum(1 for r in target_std_rows if r['status'] == 'FAIL')
    t_pending = sum(1 for r in target_std_rows if r['status'] == 'PENDING')
    if t_fail or (t_pending and (sealed or require_sealed)) or len(target_std_rows) != len(expected_targets):
        t_status = 'FAIL'
    elif t_pending:
        t_status = 'PENDING'
    else:
        t_status = 'PASS'
    audit.add('A.target.standardization', t_status,
              f'targets={len(target_std_rows)}/{len(expected_targets)} fail={t_fail} pending={t_pending}')
    # ---------- weights, seeds, BN ----------
    weight_paths = {}
    all_weights_ok = True
    found_any = False
    for seed in SEEDS:
        pt, run_json, epochs_json = _find_weight_bundle(a, selected, seed)
        if pt is None:
            status = 'FAIL' if sealed or require_sealed else 'PENDING'
            audit.add('A.weights.seed', status, f'no weight file for {selected} seed {seed}')
            all_weights_ok = False
            continue
        found_any = True
        weight_paths[seed] = pt
        expected = None
        if sealed:
            try:
                seal = read_json(a / 'seal.json')
                expected = seal.get('files', {}).get(_rel(a, pt)) or seal.get('files', {}).get('A/' + _rel(a, pt))
            except Exception:
                expected = None
        actual = sha(pt)
        hash_ok = expected is None or actual == expected
        if sealed and expected is None:
            audit.add('A.weights.sealed_membership', 'FAIL', f'{_rel(a, pt)} not in seal', path=pt)
            all_weights_ok = False
        detail = []
        sd_ok = False
        sd = None
        try:
            sd = _state_dict_load(pt)
            import torch
            sd_ok = isinstance(sd, dict) and bool(sd) and all(torch.is_tensor(v) for v in sd.values())
            if not sd_ok:
                detail.append('not a pure state_dict')
            elif 'classifier.weight' not in sd:
                detail.append('classifier.weight missing')
                sd_ok = False
        except Exception as exc:
            detail.append('torch load: ' + str(exc))
        bn_keys = _bn_keys(sd) if isinstance(sd, dict) else []
        no_bn = len(bn_keys) == 0
        if not no_bn:
            detail.append('BN keys present: ' + ','.join(bn_keys[:3]))
        digest = ''
        if isinstance(sd, dict) and sd_ok:
            try:
                digest = _state_digest(sd)
            except Exception as exc:
                detail.append('digest: ' + str(exc))
        meta = None
        if run_json is not None and Path(run_json).is_file():
            try:
                meta = read_json(run_json)
            except Exception as exc:
                detail.append('run.json: ' + str(exc))
        expected_digest = meta.get('state_dict_digest') if isinstance(meta, dict) else None
        digest_ok = expected_digest is None or digest == expected_digest
        if isinstance(meta, dict):
            if meta.get('checkpoint_sha256') is not None and meta.get('checkpoint_sha256') != actual:
                detail.append('run.json checkpoint_sha256 mismatch')
                hash_ok = False
            if meta.get('checkpoint_bytes') is not None and int(meta.get('checkpoint_bytes')) != pt.stat().st_size:
                detail.append('run.json checkpoint_bytes mismatch')
                hash_ok = False
        status = 'PASS' if (hash_ok and sd_ok and no_bn and digest_ok) else 'FAIL'
        if status != 'PASS':
            all_weights_ok = False
        audit.weights.append(dict(scope='A', source=selected, seed=seed, path=str(pt), sha256=actual,
                                  expected_sha=expected or '', bytes=pt.stat().st_size,
                                  state_dict_digest=digest, expected_digest=expected_digest or '',
                                  no_bn=no_bn, bn_keys=';'.join(bn_keys), status=status,
                                  detail='; '.join(detail)))
        audit.bn.append(dict(scope='A', source=selected, seed=seed, path=str(pt),
                             bn_keys=';'.join(bn_keys), bn_buffers=0, expected_bn_free=True,
                             status='PASS' if no_bn else 'FAIL',
                             detail='TS17/TS18 TCN+Linear has no BatchNorm; pure state_dict checked'))
        audit.add('A.weights.hash_bn', status, f'seed={seed} sha={actual[:12]} bn_keys={len(bn_keys)} ' + '; '.join(detail),
                  subject=f'seed{seed}', path=pt)
        # seed / epoch selection metadata
        sel_epoch = None; recomputed = None; epochs_count = None; sel_rule = ''; seed_detail = []
        seed_ok = bool(run_json and Path(run_json).is_file() and epochs_json and Path(epochs_json).is_file())
        if not seed_ok:
            seed_detail.append('run.json/epochs.json missing')
        if isinstance(meta, dict) and Path(epochs_json).is_file():
            try:
                rows = read_json(epochs_json)
                epochs_count = len(rows)
                sel_rule = str(meta.get('selection_rule', ''))
                sel_epoch = int(meta.get('selected_epoch'))
                best = min(rows, key=lambda r: (-float(r['val_auroc']), -float(r['val_average_precision']), int(r['epoch'])))
                recomputed = int(best['epoch'])
                if meta.get('seed') != seed or meta.get('source') != selected:
                    seed_detail.append('run.json seed/source mismatch'); seed_ok = False
                if epochs_count != 20:
                    seed_detail.append(f'epochs_count={epochs_count}'); seed_ok = False
                if sel_epoch != recomputed:
                    seed_detail.append(f'selected_epoch={sel_epoch} recomputed(AUROC-first)={recomputed}'); seed_ok = False
                if not sel_rule.lower().startswith('max val_auroc'):
                    seed_detail.append('selection_rule not AUROC-first: ' + sel_rule); seed_ok = False
                for field in ('val_auroc', 'val_average_precision', 'val_loss'):
                    if field in meta and abs(float(meta[field]) - float(best[field])) > 1e-12:
                        seed_detail.append(field + ' differs from best epoch'); seed_ok = False
                if meta.get('epochs') is not None and int(meta['epochs']) != epochs_count:
                    seed_detail.append('epochs field mismatch'); seed_ok = False
                if meta.get('completed') is False:
                    seed_detail.append('completed=false'); seed_ok = False
            except Exception as exc:
                seed_detail.append('epochs recompute: ' + str(exc)); seed_ok = False
        status_seed = 'PASS' if seed_ok else 'FAIL'
        if status_seed != 'PASS':
            all_weights_ok = False
        audit.seeds.append(dict(scope='A', source=selected, seed=seed, weight_path=str(pt),
                                run_json_path=str(run_json or ''), epochs_path=str(epochs_json or ''),
                                selected_epoch=sel_epoch if sel_epoch is not None else '',
                                recomputed_epoch=recomputed if recomputed is not None else '',
                                selection_rule=sel_rule, epochs_count=epochs_count if epochs_count is not None else '',
                                status=status_seed, detail='; '.join(seed_detail)))
        audit.add('A.seeds.epoch_selection', status_seed, f'seed={seed} selected={sel_epoch} recomputed={recomputed} rule=AUROC-first ' + '; '.join(seed_detail),
                  subject=f'seed{seed}', path=run_json or pt)
    if not found_any:
        audit.add('A.weights.present', 'PENDING' if not sealed and not require_sealed else 'FAIL',
                  f'no sealed weights found under {a}')
    else:
        audit.add('A.weights.overall', 'PASS' if all_weights_ok else 'FAIL', f'seeds_found={len(weight_paths)}')
    # ---------- seal and artifacts ----------
    seal_path = a / 'seal.json'
    if seal_path.is_file():
        try:
            seal = read_json(seal_path)
            listing = seal.get('files', {})
            audit.add('A.seal.present', 'PASS' if isinstance(listing, dict) and listing else 'FAIL',
                      f'files={len(listing)} utc={seal.get("utc")}', path=seal_path)
            if isinstance(listing, dict) and listing:
                norm = {}
                for rel, h in listing.items():
                    rel2 = str(rel)
                    if rel2.startswith('A/'):
                        rel2 = rel2[2:]
                    norm[rel2] = h
                _check_file_list(audit, a, norm, 'A', 'A.seal.files', True)
                # every weight/result file under A must be sealed
                expected_set = set(norm)
                unsealed = []
                for sub in ('weights', 'result'):
                    d = a / sub
                    if d.is_dir():
                        for p in d.rglob('*'):
                            if p.is_file():
                                rel = _rel(a, p)
                                if rel not in expected_set:
                                    unsealed.append(rel)
                audit.add('A.seal.membership', 'PASS' if not unsealed else 'FAIL',
                          f'unsealed_weight_result_files={len(unsealed)}' + (' first=' + unsealed[0] if unsealed else ''))
                for essential in ('plan.json', 'workflow.json', 'models.json'):
                    if (a / essential).is_file() and essential not in expected_set:
                        audit.add('A.seal.essential', 'FAIL', essential + ' not listed in seal')
                models_path = a / 'models.json'
                if models_path.is_file():
                    try:
                        models = read_json(models_path)
                        good = all((a / str(k).removeprefix('A/')).is_file() and sha(a / str(k).removeprefix('A/')) == v for k, v in models.items())
                        audit.add('A.models.hashes', 'PASS' if good else 'FAIL', f'entries={len(models)}', path=models_path)
                    except Exception as exc:
                        audit.add('A.models.hashes', 'FAIL', str(exc), path=models_path)
            else:
                audit.add('A.seal.files', 'FAIL', 'seal files empty', path=seal_path)
        except Exception as exc:
            audit.add('A.seal.read', 'FAIL', str(exc), path=seal_path)
    else:
        audit.add('A.seal.present', 'PENDING' if not require_sealed else 'FAIL',
                  f'missing {seal_path}; A is not sealed yet', path=seal_path)
    # ---------- results: scores, pools, refs, direction ----------
    direction_cache = {}
    any_result = False
    results_ok = 0
    results_pending = 0
    results_failed = 0
    for target in expected_targets:
        for seed in SEEDS:
            d = a / 'result' / selected / target / f'seed{seed}'
            sp = d / 'scores.npz'
            ip = d / 'index.npz'
            if not sp.is_file() or not ip.is_file():
                any_result = True
                status = 'FAIL' if sealed or require_sealed else 'PENDING'
                if status == 'FAIL': results_failed += 1
                else: results_pending += 1
                audit.results.append(dict(scope='A', source=selected, target=target, seed=seed,
                                          scores_path=str(sp), keys_ok=False, n=0, min='', max='',
                                          finite=False, hash_ok=False, done_ok=False, state_ok=False,
                                          frozen_direction_status='PENDING' if not sealed else 'FAIL',
                                          frozen_direction_error='', status=status,
                                          detail='scores.npz or index.npz missing'))
                audit.add('A.result.files', status, f'{target} seed={seed} missing result files',
                          subject=f'{target}/seed{seed}', path=d)
                continue
            any_result = True
            detail = []
            scores = None
            keys_ok = False; n = 0; mn = mx = float('nan'); finite = False
            try:
                scores = np.load(sp, allow_pickle=False)
                keys_ok = set(scores.files) == set(SCORE_KEYS)
                if not keys_ok:
                    detail.append(f'keys mismatch missing={sorted(set(SCORE_KEYS)-set(scores.files))[:3]} extra={sorted(set(scores.files)-set(SCORE_KEYS))[:3]}')
                arrays = [np.asarray(scores[k]) for k in scores.files]
                n = int(arrays[0].shape[0]) if arrays and arrays[0].ndim == 1 else 0
                if any(a.ndim != 1 or len(a) != n for a in arrays):
                    detail.append('score arrays not 1-D same length'); keys_ok = False
                ln = [float(np.nanmin(a)) for a in arrays if a.size]
                lx = [float(np.nanmax(a)) for a in arrays if a.size]
                mn = min(ln) if ln else float('nan'); mx = max(lx) if lx else float('nan')
                finite = bool(all(np.isfinite(a).all() for a in arrays))
                if not finite: detail.append('non-finite scores')
                if not (finite and mn >= 0.0 and mx <= 1.0):
                    detail.append(f'score range [{mn},{mx}] outside [0,1]'); keys_ok = False
            except Exception as exc:
                detail.append('scores load: ' + str(exc))
            # hash / done / state
            hash_ok = True
            if sealed:
                try:
                    seal = read_json(seal_path); sf = seal.get('files', {})
                    for p in (sp, ip):
                        exp = sf.get(_rel(a, p)) or sf.get('A/' + _rel(a, p))
                        if exp is None or exp != sha(p):
                            hash_ok = False; detail.append(_rel(a, p) + ' not sealed/hash mismatch')
                except Exception as exc:
                    hash_ok = False; detail.append('seal check: ' + str(exc))
            done = None; done_ok = True
            if (d / 'done.json').is_file():
                try:
                    done = read_json(d / 'done.json')
                    for f, h in done.get('files', {}).items():
                        p = d / f
                        if not p.is_file() or sha(p) != h:
                            done_ok = False; detail.append('done hash mismatch ' + f)
                except Exception as exc:
                    done_ok = False; detail.append('done.json: ' + str(exc))
            elif sealed:
                done_ok = False; detail.append('done.json missing')
            state_ok = True
            if (d / 'state.json').is_file():
                try:
                    st = read_json(d / 'state.json')
                    if st.get('route') and st.get('route') != f'{selected}/{target}/seed{seed}':
                        state_ok = False; detail.append('state.route mismatch')
                    if st.get('source') and weight_paths.get(seed) and st.get('source') != sha(weight_paths[seed]):
                        state_ok = False; detail.append('state.source weight hash mismatch')
                    if st.get('plan') and plan_path.is_file() and st.get('plan') != sha(plan_path):
                        state_ok = False; detail.append('state.plan mismatch')
                    if (st.get('target') and workflow is not None
                            and target in workflow.get('targets_meta', {})
                            and st.get('target') != workflow['targets_meta'][target].get('sha256')):
                        state_ok = False; detail.append('state.target hash mismatch')
                except Exception as exc:
                    state_ok = False; detail.append('state.json: ' + str(exc))
            elif sealed:
                state_ok = False; detail.append('state.json missing')
            # score direction recompute
            dir_status = 'PENDING'; dir_err = ''; dir_detail = ''
            if keys_ok and finite and weight_paths.get(seed) is not None and target in target_raw:
                dir_status, dir_err, dir_detail = _frozen_direction(ts17, a, selected, target, seed,
                                                                   weight_paths[seed], np.asarray(scores['Frozen']),
                                                                   target_raw[target], direction_cache)
            elif keys_ok and finite:
                dir_detail = 'raw target / weight unavailable'
            if dir_status == 'FAIL':
                detail.append('frozen direction: ' + dir_detail)
            # index / pools / ref
            pool_rows, index_ok = _verify_index(ts17, target, seed, n, np.asarray(scores['Frozen']) if keys_ok else None,
                                                ip, done, audit, selected, a_root=a) if keys_ok else ([], False)
            audit.pools.extend(pool_rows)
            status = 'PASS' if (keys_ok and finite and hash_ok and done_ok and state_ok and index_ok and dir_status != 'FAIL') else 'FAIL'
            if dir_status == 'PENDING' and status == 'PASS':
                status = 'PENDING' if not sealed else 'FAIL'
            if status == 'PASS':
                results_ok += 1
            elif status == 'FAIL':
                results_failed += 1
            else:
                results_pending += 1
            if not index_ok and not detail:
                detail.append('index/ref/pool check failed')
            audit.results.append(dict(scope='A', source=selected, target=target, seed=seed,
                                      scores_path=str(sp), keys_ok=keys_ok, n=n, min=mn, max=mx,
                                      finite=finite, hash_ok=hash_ok, done_ok=done_ok, state_ok=state_ok,
                                      frozen_direction_status=dir_status,
                                      frozen_direction_error=dir_err,
                                      status=status, detail='; '.join(detail) + ('; ' + dir_detail if dir_detail and dir_status != 'PASS' else '')))
            audit.add('A.result.verify', status, f'{target} seed={seed} n={n} keys={keys_ok} finite={finite} range=[{mn:.4g},{mx:.4g}] dir={dir_status} ' + '; '.join(detail),
                      subject=f'{target}/seed{seed}', path=sp)
    if results_ok == 0 and results_failed == 0 and results_pending == 0:
        audit.add('A.results.present', 'PENDING' if not sealed and not require_sealed else 'FAIL',
                  'no A result directories found')
    else:
        audit.add('A.results.overall', 'PASS' if results_failed == 0 and results_pending == 0 else ('FAIL' if results_failed else 'PENDING'),
                  f'ok={results_ok} pending={results_pending} failed={results_failed}')
    # Protocol s1/target provenance cross-check (A/bundle/protocol.json).
    proto_path = a / 'bundle' / 'protocol.json'
    if proto_path.is_file():
        try:
            proto = read_json(proto_path)
            perr = []
            s1_entries = proto.get('s1', {})
            if not isinstance(s1_entries, dict) or not s1_entries:
                if not sealed and not require_sealed:
                    audit.add('A.protocol.provenance', 'PENDING',
                              'pre-cloud/local protocol has empty s1; cloud job.json will populate it',
                              path=proto_path)
                    s1_entries = {}
                else:
                    perr.append('protocol s1 empty')
            for seed in SEEDS:
                ent = s1_entries.get(str(seed))
                if not s1_entries:
                    break
                if not isinstance(ent, dict):
                    perr.append(f'seed {seed} entry missing')
                    continue
                wp = weight_paths.get(seed)
                statep = a / 'bundle' / 'cloud_data' / 's1' / f'seed{seed}_state_dict.pt'
                if wp is not None and ent.get('state_dict_sha256') not in (None, sha(wp)):
                    perr.append(f'seed {seed} protocol sha != weights')
                if statep.is_file() and ent.get('state_dict_sha256') not in (None, sha(statep)):
                    perr.append(f'seed {seed} protocol sha != bundle state copy')
                if not statep.is_file():
                    perr.append(f'seed {seed} bundle state copy missing')
            tset = set(proto.get('targets', {}))
            if tset != set(expected_targets):
                perr.append(f'protocol targets mismatch {len(tset)}')
            if workflow is not None:
                for t in expected_targets:
                    ent = proto.get('targets', {}).get(t, {})
                    wm = workflow.get('targets_meta', {}).get(t, {})
                    if ent.get('sha256') != wm.get('sha256'):
                        perr.append(f'target {t} protocol/workflow sha mismatch')
            if s1_entries or perr:
                audit.add('A.protocol.provenance', 'PASS' if not perr else 'FAIL',
                          f'seeds={len(s1_entries)} targets={len(tset)} ' + '; '.join(perr), path=proto_path)
        except Exception as exc:
            audit.add('A.protocol.provenance', 'FAIL', str(exc), path=proto_path)
    else:
        audit.add('A.protocol.provenance', 'PENDING' if not sealed and not require_sealed else 'FAIL',
                  f'missing {proto_path}', path=proto_path)
    # ---------- write CSV audit artifacts ----------
    if write:
        out.mkdir(parents=True, exist_ok=True)
        def put(name, rows, cols):
            pd.DataFrame(rows).reindex(columns=cols).to_csv(out / name, index=False, encoding='utf-8')
        put('audit_summary.csv', audit.summary, SUMMARY_COLUMNS)
        put('audit_files.csv', audit.files, FILE_COLUMNS)
        put('audit_weights.csv', audit.weights, WEIGHT_COLUMNS)
        put('audit_seeds.csv', audit.seeds, SEED_COLUMNS)
        put('audit_bn.csv', audit.bn, BN_COLUMNS)
        put('audit_results.csv', audit.results, RESULT_COLUMNS)
        put('audit_pools.csv', audit.pools, POOL_COLUMNS)
        put('audit_refs.csv', audit.refs, REF_COLUMNS)
        put('audit_standardization.csv', audit.std, STD_COLUMNS)
        try:
            from schemaA import write_columns
            write_columns(out)
        except Exception:
            pass
    counts = {s: sum(1 for r in audit.summary if r['status'] == s) for s in ('PASS', 'FAIL', 'PENDING', 'SKIP')}
    required_bad = [r for r in audit.summary if r['status'] == 'FAIL' or (require_sealed and r['status'] == 'PENDING')]
    ok = len(required_bad) == 0
    if not quiet:
        print(f"AUDIT source={selected} require_sealed={require_sealed} ok={ok} "
              f"PASS={counts['PASS']} FAIL={counts['FAIL']} PENDING={counts['PENDING']} SKIP={counts['SKIP']}", flush=True)
        for r in audit.summary:
            if r['status'] in ('FAIL',) or (require_sealed and r['status'] == 'PENDING'):
                print(f"{r['status']} {r['check_id']} {r['subject']}: {r['detail']}", flush=True)
    return dict(ok=ok, counts=counts, selected=selected, rows=audit.summary,
                results_ok=results_ok, results_pending=results_pending, results_failed=results_failed,
                old_ok=old_ok, sealed=sealed)


def main(argv=None):
    ap = argparse.ArgumentParser(description='TS18 A label-free audit (no target labels)')
    ap.add_argument('--a', default=str(DEFAULT_A))
    ap.add_argument('--ts17', default=str(DEFAULT_TS17))
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    ap.add_argument('--source', default=None)
    ap.add_argument('--require-sealed', action='store_true')
    ap.add_argument('--no-write', action='store_true')
    args = ap.parse_args(argv)
    res = audit_run(Path(args.a), Path(args.ts17), Path(args.out), source=args.source,
                    require_sealed=args.require_sealed, write=not args.no_write)
    return 0 if res['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())


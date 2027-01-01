#!/usr/bin/env python3
"""TS18 A post-seal evaluation entry.

Usage (only after the user has sealed A):
    python evalA.py machine-3-3

Before touching any target label it verifies the A seal and runs the
label-free audit (seal, weights, seeds, BN, score direction, standardization,
pools/reference indices) and also verifies the reused TS17 old-domain seal.
Labels are then loaded only for the 10 m3 targets of the new source from
D:/Datasets/DACAD/SMD_label; m1/m2 within and all cross routes reuse the
already evaluated TS17 metrics (no label re-read for those routes).  Old 3-1
within routes remain NA and are retained explicitly.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import tablesA
import audit as auditmod

TS18 = HERE.parent
TS17 = TS18.parent / 'TS17'
A_DIR = TS18 / 'A'
OUT_DIR = TS18 / 'analysis' / 'A'
DEFAULT_LABEL_DIR = Path('D:/Datasets/DACAD/SMD_label')
METRICS = ['best_f1', 'macro_f1', 'ap', 'auroc']
RUN_COLUMNS = ['source', 'target', 'seed', 'group', 'rep', 'best_f1', 'macro_f1',
               'ap', 'auroc', 'threshold', 'error', 'missing', 'origin']


def _score_key_to_group_rep(key):
    if 'Match' in key:
        base, rep = key.rsplit('_', 1)
        return base, int(rep)
    return key, 1


def _reuse_routes():
    m1 = [(f'machine-1-1', f'machine-1-{i}') for i in range(2, 9)]
    m2 = [(f'machine-2-1', f'machine-2-{i}') for i in range(2, 10)]
    cross = [('machine-1-1', f'machine-2-{i}') for i in (2, 5, 8)] + \
            [('machine-1-1', f'machine-3-{i}') for i in (2, 5, 8)]
    return m1 + m2 + cross


def _expected_keys(routes):
    keys = set()
    for source, target in routes:
        for seed in auditmod.SEEDS:
            for score_key in auditmod.SCORE_KEYS:
                group, rep = _score_key_to_group_rep(score_key)
                keys.add((source, target, int(seed), group, int(rep)))
    return keys


def load_ts17_reuse(ts17):
    runs_path = Path(ts17) / 'analysis' / 'runs.csv'
    runs = pd.read_csv(runs_path)
    required = ['source', 'target', 'seed', 'group', 'rep', *METRICS, 'threshold']
    missing = [c for c in required if c not in runs.columns]
    if missing:
        raise ValueError(f'TS17 runs 缺少列: {missing}')
    reuse_routes = set(_reuse_routes())
    mask = [(str(s), str(t)) in reuse_routes for s, t in zip(runs['source'], runs['target'])]
    reused = runs.loc[mask].copy()
    expected = _expected_keys(reuse_routes)
    actual = set(zip(reused['source'].astype(str), reused['target'].astype(str),
                     reused['seed'].astype(int), reused['group'].astype(str),
                     reused['rep'].astype(int)))
    if actual != expected or len(reused) != len(expected):
        raise ValueError(f'TS17 复用行不完整/重复: rows={len(reused)} expected={len(expected)} missing={len(expected-actual)} extra={len(actual-expected)}')
    if not reused[METRICS + ['threshold']].notna().all().all():
        raise ValueError('TS17 复用行含 NA 指标或阈值')
    if 'error' in reused.columns:
        err = float(reused['error'].max())
        if not np.isfinite(err) or err >= 1e-10:
            raise ValueError(f'TS17 复用行双实现误差超限: {err}')
    else:
        reused['error'] = np.nan
    reused['missing'] = ''
    reused['origin'] = 'TS17_reused'
    for c in RUN_COLUMNS:
        if c not in reused.columns:
            reused[c] = np.nan
    reused = reused.loc[:, RUN_COLUMNS]
    old_path = runs_path
    old = runs.loc[runs['source'].astype(str) == 'machine-3-1'].copy()
    if len(old) != 630:
        raise ValueError(f'TS17 旧 3-1 行数量异常: {len(old)} != 630')
    if not old[METRICS + ['threshold']].isna().all().all():
        raise ValueError('TS17 旧 3-1 行应全部为 NA')
    old['missing'] = old['missing'].fillna('single-class source validation').replace('', 'single-class source validation')
    old['origin'] = 'TS17_old_3_1_NA'
    if 'error' not in old.columns:
        old['error'] = np.nan
    for c in RUN_COLUMNS:
        if c not in old.columns:
            old[c] = np.nan
    old = old.loc[:, RUN_COLUMNS]
    return reused, old, runs_path


def _load_metric_modules(ts17):
    exp = Path(ts17).parent
    p7 = str(exp / 'TS7' / 'eval')
    p5 = str(exp / 'TS5_v2' / 'post')
    for p in (p7, p5):
        if p not in sys.path:
            sys.path.insert(0, p)
    import post7
    import metrics5
    return post7, metrics5


def _load_target_window_labels(label_dir, target, expected_len=None, expected_windows=None):
    path = Path(label_dir) / (target + '.txt')
    y = np.loadtxt(path)
    if y.ndim != 1:
        raise ValueError(f'{target}: labels must be 1-D')
    if not np.isfinite(y).all() or not np.isin(y, (0, 1)).all():
        raise ValueError(f'{target}: labels outside {{0,1}}')
    if expected_len is not None and len(y) != int(expected_len):
        raise ValueError(f'{target}: label length {len(y)} != expected {expected_len}')
    y = y.astype(np.int64)
    w = np.lib.stride_tricks.sliding_window_view(y, 100)[:-1].max(axis=1).astype(int)
    c = np.r_[0, y.cumsum()]
    if not np.array_equal(w, c[100:-1] > c[:-101]):
        raise AssertionError(f'{target}: TS17 window-label cumsum check failed')
    if expected_windows is not None and len(w) != int(expected_windows):
        raise ValueError(f'{target}: window labels {len(w)} != expected {expected_windows}')
    return y, w


def _validate_a_scores(a_root, source, targets, workflow_meta):
    a = Path(a_root)
    loaded = {}
    for target in targets:
        for seed in auditmod.SEEDS:
            d = a / 'result' / source / target / f'seed{seed}'
            sp = d / 'scores.npz'
            ip = d / 'index.npz'
            if not sp.is_file() or not ip.is_file():
                raise FileNotFoundError(f'A result missing: {sp} / {ip}')
            z = np.load(sp, allow_pickle=False)
            keys = set(z.files)
            if keys != set(auditmod.SCORE_KEYS):
                raise ValueError(f'{sp}: score keys mismatch')
            n_expected = None
            if workflow_meta and target in workflow_meta:
                n_expected = int(workflow_meta[target]['shape'][0]) - 100
            scores = {}
            for key in auditmod.SCORE_KEYS:
                arr = np.asarray(z[key])
                if arr.ndim != 1 or not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1:
                    raise ValueError(f'{sp}: invalid score array {key}')
                if n_expected is not None and len(arr) != n_expected:
                    raise ValueError(f'{sp}: score length {len(arr)} != {n_expected}')
                scores[key] = arr
            n = len(scores['Frozen'])
            if any(len(v) != n for v in scores.values()):
                raise ValueError(f'{sp}: score lengths differ')
            loaded[(target, seed)] = scores
    return loaded


def evaluate_new_m3(source, a_root, ts17, label_dir, out_dir, quiet=False):
    a = Path(a_root)
    out = Path(out_dir)
    tablesA.configure(source)
    targets = [t for s, t in tablesA.M3_WITHIN]
    reused, old_na, reuse_path = load_ts17_reuse(ts17)
    workflow = auditmod.read_json(a / 'workflow.json')
    workflow_meta = workflow.get('targets_meta', {})
    if list(workflow.get('targets', [])) != targets:
        raise ValueError(f'A workflow targets differ from tablesA M3_WITHIN: {workflow.get("targets")} vs {targets}')
    scores_by_unit = _validate_a_scores(a, source, targets, workflow_meta)
    post7, metrics5 = _load_metric_modules(ts17)
    new_rows = []
    target_counts = {}
    for target in targets:
        meta = workflow_meta.get(target, {})
        expected_len = meta.get('shape', [None])[0]
        expected_windows = int(expected_len) - 100 if expected_len is not None else None
        y, w = _load_target_window_labels(label_dir, target, expected_len, expected_windows)
        target_counts[target] = dict(negative=int(np.sum(w == 0)), positive=int(np.sum(w == 1)))
        single = len(np.unique(w)) < 2
        for seed in auditmod.SEEDS:
            scores = scores_by_unit[(target, seed)]
            if any(len(x) != len(w) for x in scores.values()):
                raise ValueError(f'{target} seed={seed}: score length != window labels')
            for key in auditmod.SCORE_KEYS:
                group, rep = _score_key_to_group_rep(key)
                row = dict(source=source, target=target, seed=int(seed), group=group,
                           rep=int(rep), best_f1=np.nan, macro_f1=np.nan, ap=np.nan,
                           auroc=np.nan, threshold=np.nan, error=np.nan, missing='',
                           origin='TS18A_new')
                if single:
                    row['missing'] = 'single-class target'
                else:
                    x = scores[key]
                    v = post7._compute_score_metrics(w, x)
                    b = metrics5._independent_metrics(w, x)
                    error = max(abs(v[m] - b[m]) for m in METRICS)
                    if not np.isfinite(error) or error >= 1e-10:
                        raise AssertionError(f'{source}/{target}/seed{seed}/{key}: dual metric error {error}')
                    row.update({m: float(v[m]) for m in METRICS},
                               threshold=float(v['best_threshold']), error=float(error))
                new_rows.append(row)
        if not quiet:
            print(f'evaluated new {source} -> {target} single={single} windows={len(w)}', flush=True)
    new_df = pd.DataFrame(new_rows, columns=RUN_COLUMNS)
    runs = pd.concat([reused, old_na, new_df], ignore_index=True)
    return runs, target_counts, targets, reused, old_na, new_df


def write_eval_tables(out_dir, source, a_root, ts17, runs, target_counts, targets, reused, old_na, new_df):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / 'runs.csv', index=False, encoding='utf-8')
    # counts.csv: reuse TS17 already-known target counts; compute only new targets.
    ts17_counts_path = Path(ts17) / 'analysis' / 'counts.csv'
    old_counts = {}
    if ts17_counts_path.is_file():
        cdf = pd.read_csv(ts17_counts_path)
        for row in cdf.itertuples(index=False):
            old_counts[(str(row.source), str(row.target))] = dict(negative=int(row.negative), positive=int(row.positive))
    count_rows = []
    active_tasks = _reuse_routes() + [(source, t) for t in targets]
    for src, tgt in active_tasks:
        if (src, tgt) in old_counts:
            c = old_counts[(src, tgt)]
        elif tgt in target_counts:
            c = target_counts[tgt]
        else:
            raise KeyError(f'no target counts for {src}->{tgt}')
        if tgt in target_counts and (src, tgt) not in old_counts:
            pass
        count_rows.append(dict(source=src, target=tgt, negative=c['negative'], positive=c['positive']))
    pd.DataFrame(count_rows, columns=['source', 'target', 'negative', 'positive']).to_csv(
        out / 'counts.csv', index=False, encoding='utf-8')
    # DACAD-R: reuse TS15 records where target suffix exists; all others NA.
    dacad_path = Path(ts17).parent / 'TS15' / 'analysis' / 'dacadr.csv'
    dacad = pd.read_csv(dacad_path).set_index('target')
    dacad_rows = []
    all_tasks = active_tasks + [(s, t) for s, t in tablesA.OLD_M3_WITHIN]
    for src, tgt in all_tasks:
        key = tgt[len('machine-'):]
        available = key in dacad.index
        row = dict(source=src, target=tgt, protocol='code-margin2 Best', available=bool(available),
                   best_f1=np.nan, macro_f1=np.nan, ap=np.nan, auroc=np.nan)
        if available:
            rec = dacad.loc[key]
            row.update({m: float(rec[m]) for m in METRICS})
        dacad_rows.append(row)
    pd.DataFrame(dacad_rows, columns=['source', 'target', 'protocol', 'available', *METRICS]).to_csv(
        out / 'dacadr.csv', index=False, encoding='utf-8')
    frames = tablesA.summarize(runs, out, source)
    try:
        from schemaA import write_columns
        write_columns(out)
    except Exception:
        pass
    gate = dict(schema='ts18-a-gate-v1', source=source, seal=auditmod.sha(Path(a_root) / 'seal.json'),
                ts17_seal=auditmod.sha(Path(ts17) / 'seal.json'),
                ts17_runs_sha=auditmod.sha(Path(ts17) / 'analysis' / 'runs.csv'),
                time=time.time(), n_rows=len(runs), n_new_rows=len(new_df),
                reused_rows=len(reused), old_3_1_na_rows=len(old_na),
                new_targets=targets, label_dir='D:/Datasets/DACAD/SMD_label')
    (out / 'gateA.json').write_text(json.dumps(gate, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return frames


def run(source, a_root=A_DIR, ts17=TS17, out_dir=OUT_DIR, label_dir=DEFAULT_LABEL_DIR,
        require_audit=True, quiet=False):
    source = str(source)
    a = Path(a_root)
    ts17 = Path(ts17)
    out = Path(out_dir)
    if require_audit:
        result = auditmod.audit_run(a, ts17, out, source=source, require_sealed=True,
                                    write=True, quiet=True)
        if not result['ok']:
            bad = [r for r in result['rows'] if r['status'] == 'FAIL' or r['status'] == 'PENDING']
            msg = '; '.join(f"{r['status']} {r['check_id']} {r['subject']}: {r['detail']}" for r in bad[:8])
            raise RuntimeError('封存/无标签审计未通过，未加载任何目标标签: ' + msg)
        if not quiet:
            print(f"LABEL-FREE AUDIT PASS: source={source} PASS={result['counts']['PASS']} "
                  f"requirements={result['old_ok']} old_domain={result['old_ok']}", flush=True)
    runs, target_counts, targets, reused, old_na, new_df = evaluate_new_m3(
        source, a, ts17, label_dir, out, quiet=quiet)
    frames = write_eval_tables(out, source, a, ts17, runs, target_counts, targets,
                               reused, old_na, new_df)
    if not quiet:
        valid = int(runs['ap'].notna().sum())
        print(f'DONE source={source} rows={len(runs)} valid_metric_rows={valid} '
              f'reused={len(reused)} old3_1_NA={len(old_na)} new={len(new_df)} out={out}', flush=True)
    return frames


def main(argv=None):
    ap = argparse.ArgumentParser(description='TS18 A evaluation after sealing (loads target labels only after audit)')
    ap.add_argument('source', help='selected m3 source, e.g. machine-3-3')
    ap.add_argument('--a', default=str(A_DIR))
    ap.add_argument('--ts17', default=str(TS17))
    ap.add_argument('--out', default=str(OUT_DIR))
    ap.add_argument('--label-dir', default=str(DEFAULT_LABEL_DIR))
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args(argv)
    run(args.source, Path(args.a), Path(args.ts17), Path(args.out), Path(args.label_dir),
        require_audit=True, quiet=args.quiet)
    return 0


if __name__ == '__main__':
    sys.exit(main())


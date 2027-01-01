#!/usr/bin/env python3
"""Synthetic validation for TS18 A post-processing and label-free audit.

Never opens D:/Datasets/DACAD/SMD_label or any real target label file.
Builds all synthetic labels under a temporary directory and removes them.
Run: D:/Tools/venvs/ts6/Scripts/python.exe -B -X utf8 validateA.py
"""
from __future__ import annotations

import contextlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import tablesA
import audit as auditmod
import evalA

TS17 = HERE.parent.parent / 'TS17'
SEEDS = (42, 1234, 2026)
METRICS = ['best_f1', 'macro_f1', 'ap', 'auroc']


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def expect_error(fn, text):
    try:
        fn()
    except ValueError as exc:
        check(text in str(exc), f'wrong error {exc!r}, expected {text!r}')
        return
    raise AssertionError('expected ValueError: ' + text)


def _group_rep(key):
    if 'Match' in key:
        b, r = key.rsplit('_', 1)
        return b, int(r)
    return key, 1


def _synth_value(route_index, seed, group, rep, metric, m3_source):
    mi = METRICS.index(metric)
    si = SEEDS.index(seed)
    gi = list(tablesA.GROUPS).index(group)
    phase = math.sin((route_index + 1) * (si + 2) * (mi + 3) * 0.173)
    group_phase = math.cos((gi + 1) * (mi + 2) * (si + 1) * 0.091)
    value = 0.42 + 0.035 * phase + 0.04 * group_phase
    if group == 'Frozen':
        value -= 0.02
    elif group.startswith('NH_'):
        value += 0.025
    elif group.startswith('A0_'):
        value += 0.012
    if 'Match' in group:
        value += 0.003 * (rep - 1)
    value += 0.002 * rep
    return float(np.clip(value, 0.01, 0.99))


def make_synthetic_df(m3_source='machine-3-3'):
    tablesA.configure(m3_source)
    rows = []
    old_set = set(tablesA.OLD_M3_WITHIN)
    active = [(s, t) for s, t in tablesA.ALL_ROUTES if (s, t) not in old_set]
    for ri, (s, t) in enumerate(active):
        for seed in SEEDS:
            for key in auditmod.SCORE_KEYS:
                group, rep = _group_rep(key)
                row = dict(source=s, target=t, seed=seed, group=group, rep=rep,
                           threshold=0.5, missing='', origin='synthetic')
                for metric in METRICS:
                    row[metric] = _synth_value(ri, seed, group, rep, metric, m3_source)
                rows.append(row)
    for s, t in tablesA.OLD_M3_WITHIN:
        for seed in SEEDS:
            for key in auditmod.SCORE_KEYS:
                group, rep = _group_rep(key)
                rows.append(dict(source=s, target=t, seed=seed, group=group, rep=rep,
                                 best_f1=np.nan, macro_f1=np.nan, ap=np.nan, auroc=np.nan,
                                 threshold=np.nan, missing='single-class source validation',
                                 origin='synthetic_old_NA'))
    return pd.DataFrame(rows), active


def build_cells(df):
    cells = {}
    for (s, t, seed, group), sub in df.groupby(['source', 'target', 'seed', 'group'], dropna=False):
        if sub[METRICS].isna().any().any():
            continue
        if not set(sub['rep'].astype(int)) == set(tablesA.EXPECTED_REPS[group]):
            continue
        cells[(str(s), str(t), int(seed), str(group))] = {m: float(sub[m].mean()) for m in METRICS}
    target_map = {}
    for s, t in tablesA.ALL_ROUTES:
        for g in tablesA.GROUPS:
            vals = [cells[(s, t, seed, g)] for seed in SEEDS if (s, t, seed, g) in cells]
            if vals:
                target_map[(s, t, g)] = {m: float(np.mean([v[m] for v in vals])) for m in METRICS}
    return cells, target_map


def scope_weight(scope, target_values, exclude=None):
    exclude = exclude or set()
    sw = 0.0; tw = 0.0; n = 0; nc = 0
    for comp in tablesA.SCOPES[scope]['components']:
        vals = []
        for route in comp['routes']:
            if route in exclude:
                continue
            v = target_values.get(route, float('nan'))
            if np.isfinite(v):
                vals.append(v)
        if vals:
            sw += float(comp['weight']) * float(np.mean(vals))
            tw += float(comp['weight'])
            n += len(vals); nc += 1
    if tw <= 0 or n == 0:
        return float('nan'), 0, 0
    return sw / tw, n, nc


def pair_stats(cells, scope, first, second, metric):
    routes = tablesA._scope_routes(scope)
    units = []; target_vals = {}; seed_vals = {s: {} for s in SEEDS}
    missing = []
    for s, t in routes:
        ds = []
        for seed in SEEDS:
            a = cells.get((s, t, seed, first)); b = cells.get((s, t, seed, second))
            if a is None or b is None:
                missing.append(f'{s}->{t}:{seed}'); continue
            d = float(a[metric] - b[metric])
            ds.append(d); units.append(d); seed_vals[seed][(s, t)] = d
        if ds:
            target_vals[(s, t)] = float(np.mean(ds))
    arr = np.asarray(units, dtype=float)
    if len(arr):
        wins = int(np.sum(arr > 1e-12)); losses = int(np.sum(arr < -1e-12))
        ties = int(len(arr) - wins - losses); med = float(np.median(arr))
        worst_i = int(np.argmin(arr))
        worst = float(arr[worst_i])
    else:
        wins = ties = losses = 0; med = worst = float('nan')
    mean, nv, nc = scope_weight(scope, target_vals)
    seed_d = {seed: scale_seed for seed, scale_seed in [(seed, scope_weight(scope, seed_vals[seed])[0]) for seed in SEEDS]}
    return dict(mean=mean, median=med, wins=wins, ties=ties, losses=losses,
                worst=worst, seed=seed_d, n_units=len(units), n_valid_targets=nv,
                n_components=nc, target_vals=target_vals)


def test_tables():
    source = 'machine-3-3'
    df, active = make_synthetic_df(source)
    check(len(df) == 2583, f'synthetic rows {len(df)} != 2583')
    check(len(active) == 31, 'active routes != 31')
    cells, target_map = build_cells(df)
    check(len(cells) == 31 * 3 * 17, 'cells count wrong')
    with tempfile.TemporaryDirectory(prefix='ts18a_tables_') as td:
        out = Path(td)
        frames = tablesA.summarize(df, out, source)
        # Shape and NA retention checks
        check(len(frames['runs']) == 0 if 'runs' in frames else True, 'unexpected')
        check(len(frames['summary']) == 12 * 17, 'summary rows wrong')
        check(len(frames['coverage']) == 12 * 17, 'coverage rows wrong')
        check(len(frames['availability']) == 41 * 3 * 17, 'availability rows wrong')
        check(len(frames['cells']) == 31 * 3 * 17, 'cells frame rows wrong')
        check(len(frames['target_scores']) == 31 * 17, 'target_scores rows wrong')
        old_scope = frames['summary'][frames['summary']['scope'] == 'old_m3_3_1']
        check(len(old_scope) == 17 and old_scope[METRICS].isna().all().all(), 'old_m3 scope not all NA')
        check((old_scope['n_valid_targets'] == 0).all(), 'old_m3 valid targets should be 0')
        check(set(frames['scopes']['scope']) == set(tablesA.SCOPES), 'scopes mismatch')
        scope_rows = frames['scopes'].set_index('scope')
        check(scope_rows.loc['within_all_machines', 'n_targets'] == 25, 'within 25 wrong')
        check(scope_rows.loc['within_group_equal', 'n_components'] == 3, 'group equal comps wrong')
        check('cross' not in scope_rows.loc['within_all_machines', 'routes'], 'cross merged into 25')
        check('machine-3-1' in scope_rows.loc['m3_within', 'routes'], 'new m3 target 3-1 missing')
        check('->machine-3-3' not in scope_rows.loc['m3_within', 'routes'], 'new source in own targets')
        # Summary values and ranks
        s_idx = frames['summary'].set_index(['scope', 'group'])
        for scope in tablesA.SCOPES:
            for group in tablesA.GROUPS:
                for metric in METRICS:
                    tv = {route: target_map[(route[0], route[1], group)][metric]
                          for route in tablesA._scope_routes(scope)
                          if (route[0], route[1], group) in target_map}
                    exp, nv, nc = scope_weight(scope, tv)
                    got = float(s_idx.loc[(scope, group), metric])
                    check((np.isnan(exp) and np.isnan(got)) or abs(exp - got) < 1e-12,
                          f'summary {scope}/{group}/{metric} {got} != {exp}')
                    check(int(s_idx.loc[(scope, group), 'n_valid_targets']) == nv,
                          f'summary valid targets {scope}/{group}')
            for metric in METRICS:
                vals = s_idx.loc[scope, metric].astype(float)
                ranks = vals.rank(ascending=False, method='average')
                got_ranks = s_idx.loc[scope, metric + '_rank'].astype(float)
                check(np.allclose(ranks.fillna(-1), got_ranks.fillna(-1), atol=1e-12),
                      f'ranks wrong {scope}/{metric}')
        # Paired stats: check every row of paired_frozen / paired_uu / contrasts
        pair_cache = {}
        for table in ('paired_frozen', 'paired_uu', 'contrasts'):
            fr = frames[table]
            for row in fr.itertuples(index=False):
                ex = pair_stats(cells, row.scope, row.group, row.base, row.metric)
                pair_cache[(row.scope, row.group, row.base, row.metric)] = ex
                check((np.isnan(ex['mean']) and np.isnan(row.mean_delta)) or abs(ex['mean'] - row.mean_delta) < 1e-12,
                      f'{table} mean {row.scope}/{row.group}/{row.metric}')
                check((np.isnan(ex['median']) and np.isnan(row.median_delta)) or abs(ex['median'] - row.median_delta) < 1e-12,
                      f'{table} median {row.scope}/{row.group}/{row.metric}')
                check((ex['wins'], ex['ties'], ex['losses']) == (int(row.wins), int(row.ties), int(row.losses)),
                      f'{table} w/t/l {row.scope}/{row.group}/{row.metric}')
                check((np.isnan(ex['worst']) and np.isnan(row.worst_degradation)) or abs(ex['worst'] - row.worst_degradation) < 1e-12,
                      f'{table} worst {row.scope}/{row.group}/{row.metric}')
                check(int(row.n_valid_units) == ex['n_units'], f'{table} n units')
                for seed in SEEDS:
                    got = float(getattr(row, f'delta_seed_{seed}'))
                    exp = ex['seed'][seed]
                    check((np.isnan(got) and np.isnan(exp)) or abs(got - exp) < 1e-12,
                          f'{table} seed delta {row.scope}/{row.group}/{row.metric}/{seed}')
                if table == 'paired_frozen':
                    check(row.reference == 'Frozen' and row.base == 'Frozen', 'paired_frozen reference')
                if table == 'paired_uu':
                    check(row.reference == 'UU' and row.base.endswith('_UU'), 'paired_uu reference')
        # Per-route per-seed and route summary
        for row in frames['paired_route_seed'].itertuples(index=False):
            a = cells.get((row.source, row.target, int(row.seed), row.group))
            b = cells.get((row.source, row.target, int(row.seed), row.base))
            if a is None or b is None:
                check(not bool(row.valid), 'invalid unit marked valid')
            else:
                d = a[row.metric] - b[row.metric]
                check(bool(row.valid) and abs(row.delta - d) < 1e-12, 'route_seed delta wrong')
                outcome = 'win' if d > 1e-12 else ('loss' if d < -1e-12 else 'tie')
                check(row.outcome == outcome, 'route_seed outcome wrong')
        # Leave-one-out paired
        for row in frames['paired_leave_one_out'].itertuples(index=False):
            full = pair_cache[(row.scope, row.group, row.base, row.metric)]['target_vals']
            excluded_routes = {tuple(row.excluded_route.split('->'))}
            exp, nv, nc = scope_weight(row.scope, full, exclude=excluded_routes)
            check((np.isnan(exp) and np.isnan(row.delta)) or abs(exp - row.delta) < 1e-12,
                  f'paired LOO delta wrong {row.scope}/{row.group}/{row.metric}/{row.excluded_route}')
            check(int(row.n_valid_targets_left) == nv, 'paired LOO n targets wrong')
        # Decomposition per seed
        dec = frames['decomposition'].set_index(['scope', 'metric', 'seed'])
        for scope in tablesA.SCOPES:
            for metric in METRICS:
                for seed in SEEDS:
                    routes = tablesA._scope_routes(scope)
                    common = []
                    vals = {g: {} for g in ('Frozen', 'NH_UU', 'NH_G60')}
                    for s, t in routes:
                        cs = {g: cells.get((s, t, seed, g)) for g in vals}
                        if all(c is not None for c in cs.values()):
                            common.append((s, t))
                            for g, c in cs.items():
                                vals[g][(s, t)] = c[metric]
                    exp_vals = {g: scope_weight(scope, vals[g])[0] for g in vals}
                    row = dec.loc[(scope, metric, seed)]
                    check(int(row.n_valid_targets) == len(common), f'decomp n valid {scope}/{metric}/{seed}')
                    for g, col in (('Frozen', 'frozen'), ('NH_UU', 'nh_uu'), ('NH_G60', 'nh_g60')):
                        got = float(row[col]); exp = exp_vals[g]
                        check((np.isnan(got) and np.isnan(exp)) or abs(got - exp) < 1e-12,
                              f'decomp value {scope}/{metric}/{seed}/{g}')
                    if len(common):
                        check(abs(float(row.additivity_error)) < 1e-12, 'decomp additivity')
                        check(abs(float(row.delta_frozen_nh_uu) + float(row.delta_nh_uu_nh_g60) - float(row.delta_frozen_nh_g60)) < 1e-12,
                              'decomp increments')
        for row in frames['decomposition_route_seed'].itertuples(index=False):
            fs = [cells.get((row.source, row.target, int(row.seed), g)) for g in ('Frozen', 'NH_UU', 'NH_G60')]
            comp = all(x is not None for x in fs)
            check(bool(row.complete) == comp, 'decomp route complete wrong')
            if comp:
                check(abs(row.delta_frozen_nh_uu - (fs[1][row.metric] - fs[0][row.metric])) < 1e-12,
                      'decomp route d1')
        # Source change and dual source semantics
        sc = frames['source_change']
        check(len(sc) == 6 * 17 * 4, 'source_change rows wrong')
        for row in sc.itertuples(index=False):
            if row.target.startswith('machine-3-'):
                check(row.after_source == source and row.before_source == 'machine-3-1', 'source_change m3 source')
                check(np.isnan(row.before_frozen) and np.isnan(row.before_score) and np.isnan(row.old_3_1_score),
                      'source_change old 3-1 should be NA')
            else:
                check(row.after_source == row.before_source == 'machine-2-1', 'source_change m2 source')
                if np.isfinite(row.before_score) and np.isfinite(row.after_score):
                    check(abs(row.gain_change) < 1e-12, 'm2 source unchanged gain_change should be 0')
        ds = frames['dual_source_machine']
        check(len(ds) == 6 * 17 * 4, 'dual_source_machine rows wrong')
        for row in ds.itertuples(index=False):
            if row.target.startswith('machine-3-'):
                check(row.own_source == source, 'dual m3 own source wrong')
            else:
                check(row.own_source == 'machine-2-1', 'dual m2 own source wrong')
        # availability old NA rows retained
        av = frames['availability']
        old_av = av[av['source'] == 'machine-3-1']
        exp_reps = old_av['expected_reps'].astype(str).str.split(';').str.len()
        check(len(old_av) == 10 * 3 * 17 and (~old_av['complete']).all()
              and (old_av['nonfinite_rows'].to_numpy() == exp_reps.to_numpy()).all(),
              'old availability wrong')
        # error paths
        expect_error(lambda: tablesA.configure('machine-3-1'), 'machine-3-1')
        bad = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        expect_error(lambda: tablesA._validate_and_pool(bad), '重复')
        bad = df.copy(); bad.loc[0, 'group'] = 'NOPE'
        expect_error(lambda: tablesA._validate_and_pool(bad), '未定义')
        bad = df.copy(); bad.loc[0, 'target'] = 'machine-9-9'
        expect_error(lambda: tablesA._validate_and_pool(bad), '路线')
        bad = df.copy(); bad.loc[0, 'seed'] = 7
        expect_error(lambda: tablesA._validate_and_pool(bad), 'seed')
        bad = df.copy(); bad.loc[0, 'ap'] = np.inf
        expect_error(lambda: tablesA._validate_and_pool(bad), '无穷')
    print('OK tables: summary/ranks/paired/LOO/decomposition/source-change/dual/NA/errors', flush=True)


def _make_fixture(root, source='machine-3-3'):
    import torch
    torch.set_num_threads(1)
    tablesA.configure(source)
    root = Path(root)
    a = root / 'A'
    (a / 'weights' / source).mkdir(parents=True, exist_ok=True)
    (a / 'result').mkdir(parents=True, exist_ok=True)
    (a / 'source' / 'screening').mkdir(parents=True, exist_ok=True)
    (a / 'source' / 'cloud_data' / source).mkdir(parents=True, exist_ok=True)
    (a / 'bundle' / 'cloud_data' / 'targets').mkdir(parents=True, exist_ok=True)
    (a / 'bundle' / 'cloud_data' / 's1').mkdir(parents=True, exist_ok=True)
    targets = [t for s, t in tablesA.M3_WITHIN]
    ts3_model = auditmod._load_ts3_module(TS17, 'ts3_model.py')
    ts3_proto = auditmod._load_ts3_module(TS17, 'ts3_protocol.py')
    protocol17 = auditmod.read_json(TS17 / 'bundle' / 'protocol.json')
    # Tiny TCN for fast synthetic fixture; production A protocol keeps the
    # full TS17 architecture.  audit.py reads the A protocol architecture.
    proto_small = json.loads(json.dumps(protocol17))
    tc = proto_small['model']['temporal_conv']
    tc['num_channels'] = [4, 4]
    tc['kernel_size'] = 2
    tc['dilation_factor'] = 2
    tc['dropout'] = 0.0
    selection = dict(schema='ts18-source-selection-v1', selected_source=source,
                     selected_index=0, results=[dict(candidate=source, passed=True)],
                     candidate_order=[f'machine-3-{i}' for i in (3, 4, 6, 7, 9, 10, 11, 2, 5, 8)],
                     rule='first candidate whose train and val windows both have normal and anomaly classes')
    auditmod_read = lambda p, v: Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    auditmod_read(a / 'selection.json', selection)
    points = 800; bounds = [0, int(points * .7), int(points * .85), points]
    screen = dict(schema='ts18-source-screen-v1', candidate=source, points=points, channels=38,
                  split_bounds_points=bounds, eligible=True, train_both_classes=True, val_both_classes=True,
                  test_labels_read=False, target_labels_read=False,
                  train_window_counts=[400, 60], val_window_counts=[90, 30])
    auditmod_read(a / 'source' / 'screening' / f'{source}.json', screen)
    cfg = dict(schema='ts18-source-s1-config-v1', selected_source=source, sources={source: {}},
               seeds=list(SEEDS), model=dict(anomaly_index=1),
               selection=dict(fields=['val_auroc', 'val_average_precision', 'epoch']))
    auditmod_read(a / 'source' / 'config.json', cfg)
    rng = np.random.default_rng(20260101)
    src_raw = rng.normal(size=(points, 38)).astype(np.float64)
    np.save(a / 'source' / 'cloud_data' / source / 'source_sequence.npy', src_raw)
    shutil.copyfile(HERE.parent / 'A' / 'bundle' / 'protocol_template.json', a / 'bundle' / 'protocol_template.json')
    # raw targets and workflow
    targets_meta = {}
    raw = {}
    for j, t in enumerate(targets):
        x = np.random.default_rng(500 + j).normal(size=(200, 38)).astype(np.float64)
        p = a / 'bundle' / 'cloud_data' / 'targets' / f'{t}.npy'
        np.save(p, x)
        raw[t] = x
        targets_meta[t] = dict(path=f'cloud_data/targets/{t}.npy', sha256=auditmod.sha(p), bytes=p.stat().st_size,
                               shape=[200, 38], dtype='float64')
    workflow = dict(schema='ts18-a-workflow-v1', selected_source=source, targets=targets, seeds=list(SEEDS),
                    targets_meta=targets_meta, units=[f'{source}/{t}/seed{s}' for t in targets for s in SEEDS])
    auditmod_read(a / 'workflow.json', workflow)
    plan = dict(version='TS18.A.1', experiment='TS18-A', selected_source=source, targets=targets,
                seeds=list(SEEDS), selection_priority=['val_auroc', 'val_average_precision', 'epoch'])
    auditmod_read(a / 'plan.json', plan)
    plan_sha = auditmod.sha(a / 'plan.json')
    # weights and metadata
    weight_paths = {}
    sd_by_seed = {}
    run_by_seed = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = ts3_model.build_model(proto_small)
        model.eval()
        sd = model.state_dict()
        pt = a / 'weights' / source / f'{seed}.pt'
        torch.save(sd, pt)
        weight_paths[seed] = pt
        sd_by_seed[seed] = sd
        rows = []
        vals = np.random.default_rng(seed).random((20, 2))
        for e in range(1, 21):
            rows.append(dict(epoch=e, val_auroc=float(vals[e - 1, 0]),
                             val_average_precision=float(vals[e - 1, 1]),
                             val_loss=float(vals[e - 1, 0] * 0.3 + 0.1)))
        best = min(rows, key=lambda r: (-r['val_auroc'], -r['val_average_precision'], r['epoch']))
        run = dict(schema='ts18-s1-run-v1', experiment='TS18', source=source, seed=seed,
                   epochs=20, selected_epoch=best['epoch'],
                   selection_rule='max val_auroc, then max val_average_precision, then earliest epoch',
                   val_auroc=best['val_auroc'], val_average_precision=best['val_average_precision'],
                   val_loss=best['val_loss'], checkpoint_sha256=auditmod.sha(pt),
                   checkpoint_bytes=pt.stat().st_size, state_dict_digest=auditmod._state_digest(sd),
                   completed=True)
        auditmod_read(a / 'weights' / source / f'{seed}.json', run)
        auditmod_read(a / 'weights' / source / f'{seed}.epochs.json', rows)
        shutil.copyfile(pt, a / 'bundle' / 'cloud_data' / 's1' / f'seed{seed}_state_dict.pt')
        run_by_seed[seed] = run
    models = {}
    for p in sorted((a / 'weights' / source).glob('*')):
        if p.is_file():
            models[p.relative_to(a).as_posix()] = auditmod.sha(p)
    auditmod_read(a / 'models.json', models)
    proto = json.loads(json.dumps(proto_small))
    proto['experiment'] = 'TS18-A'
    proto['s1'] = {str(seed): {'state_dict_sha256': auditmod.sha(weight_paths[seed])} for seed in SEEDS}
    proto['targets'] = {t: {'sha256': targets_meta[t]['sha256']} for t in targets}
    auditmod_read(a / 'bundle' / 'protocol.json', proto)
    # target Frozen scores using the actual saved model architecture
    raw_windows = {}; frozen_scores = {}
    model_cache = {}
    for seed in SEEDS:
        model = ts3_model.build_model(proto_small)
        model.load_state_dict(sd_by_seed[seed], strict=True)
        model.eval()
        model_cache[seed] = model
    with torch.no_grad():
        for t in targets:
            z = auditmod._target_standardize(raw[t])
            w = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(z, 100, axis=0)[:-1].swapaxes(1, 2), dtype=np.float32)
            raw_windows[t] = w
            for seed in SEEDS:
                logits = model_cache[seed](torch.from_numpy(w))
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy().astype(np.float32)
                frozen_scores[(t, seed)] = probs
    # results
    main_groups = ['UU', 'D60', 'G60', 'TP', 'TPr', 'G_TP']
    match_groups = ['MatchTP_1', 'MatchTP_2', 'MatchTP_3', 'MatchTPr_1', 'MatchTPr_2', 'MatchTPr_3']
    all_groups = main_groups + match_groups
    for t in targets:
        n = len(raw_windows[t])
        for seed in SEEDS:
            d = a / 'result' / source / t / f'seed{seed}'
            d.mkdir(parents=True, exist_ok=True)
            fr = frozen_scores[(t, seed)]
            rng2 = np.random.default_rng(seed * 17 + len(t))
            scores = {'Frozen': fr}
            for key in auditmod.SCORE_KEYS:
                if key != 'Frozen':
                    scores[key] = np.clip(fr.astype(np.float64) + rng2.normal(0, 0.05, size=n), 0, 1).astype(np.float32)
            rank = np.lexsort((np.arange(n), np.random.default_rng(seed).random(n), fr)).argsort()
            L = np.sort(np.where(rank < n * 2 // 5)[0])
            Q = np.sort(np.where(rank >= n - n * 2 // 5)[0])
            p_uu = np.arange(n, dtype=np.int64)
            p_d = np.sort(np.r_[L, Q[:n * 3 // 5 - len(L)]])
            p_tp = np.sort(np.r_[L, Q[:2]])
            p_tpr = np.sort(np.r_[L, Q[2:4]])
            p_gtp = np.sort(np.r_[L, Q[4:6]])
            def flow(ids):
                return rng2.choice(ids, size=(200, 128), replace=True).astype(np.int64)
            pools = dict(UU=p_uu, D60=p_d, G60=p_d, TP=p_tp, TPr=p_tpr, G_TP=p_gtp)
            flows = {g: flow(pools[g]) for g in main_groups}
            for g in match_groups:
                base = g[5:].split('_')[0]
                pools[g] = pools[base].copy()
                flows[g] = flows[base].copy()
            ref = ts3_proto.build_sampling(n, t, seed, proto_small)['alignment_ref_idx'].astype(np.int64)
            arrays = dict(ref=ref, Frozen=fr)
            arrays['p_L'] = L
            arrays['p_Q'] = Q
            for g in main_groups + match_groups:
                arrays['p_' + g] = pools[g]
                arrays['f_' + g] = flows[g]
            np.savez_compressed(d / 'index.npz', **arrays)
            np.savez_compressed(d / 'scores.npz', **scores)
            state = dict(route=f'{source}/{t}/seed{seed}', source=auditmod.sha(weight_paths[seed]),
                         target=targets_meta[t]['sha256'], plan=plan_sha)
            auditmod_read(d / 'state.json', state)
            files = {'scores.npz': auditmod.sha(d / 'scores.npz'),
                     'index.npz': auditmod.sha(d / 'index.npz'),
                     'state.json': auditmod.sha(d / 'state.json')}
            auditmod_read(d / 'done.json', dict(files=files, k=2, refs={}, time=0.0))
    # seal every file under A
    seal_files = {}
    for p in sorted(a.rglob('*')):
        if p.is_file() and p.name != 'seal.json':
            seal_files[p.relative_to(a).as_posix()] = auditmod.sha(p)
    seal = dict(schema='ts18-a-seal-v1', selected_source=source, targets=targets,
                files=seal_files, utc=0.0)
    auditmod_read(a / 'seal.json', seal)
    # synthetic labels (temp only; one target deliberately single-class)
    labels = root / 'labels'; labels.mkdir(parents=True, exist_ok=True)
    single_target = targets[-1]
    for j, t in enumerate(targets):
        if t == single_target:
            y = np.zeros(200, dtype=int)
        else:
            y = np.zeros(200, dtype=int)
            y[5:15] = 1
            y[150:160] = 1
        (labels / f'{t}.txt').write_text('\n'.join(map(str, y.tolist())) + '\n', encoding='utf-8')
    return a, labels, single_target


def test_end_to_end():
    import torch
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='ts18a_e2e_') as td:
        root = Path(td)
        a, labels, single = _make_fixture(root)
        out = root / 'out'
        # audit passes on the valid sealed fixture
        res = auditmod.audit_run(a, TS17, out, source='machine-3-3', require_sealed=True, write=True, quiet=True)
        check(res['ok'], 'valid synthetic audit failed: ' + str([r for r in res['rows'] if r['status'] in ('FAIL', 'PENDING')][:5]))
        frames = evalA.run('machine-3-3', a_root=a, ts17=TS17, out_dir=out, label_dir=labels, require_audit=True, quiet=True)
        runs = pd.read_csv(out / 'runs.csv')
        check(len(runs) == 2583, f'eval runs rows {len(runs)} != 2583')
        check(len(runs[runs['origin'] == 'TS17_reused']) == 1323, 'reuse rows != 1323')
        check(len(runs[runs['origin'] == 'TS17_old_3_1_NA']) == 630, 'old 3-1 NA rows != 630')
        check(len(runs[runs['origin'] == 'TS18A_new']) == 630, 'new rows != 630')
        single_rows = runs[(runs['target'] == single) & (runs['origin'] == 'TS18A_new')]
        check(len(single_rows) == 63 and single_rows[['best_f1', 'macro_f1', 'ap', 'auroc', 'threshold']].isna().all().all(),
              'single-class target/trheshold NA failed')
        check(single_rows['missing'].eq('single-class target').all(), 'single-class missing reason')
        new_valid = runs[(runs['origin'] == 'TS18A_new') & (runs['target'] != single)]
        check(new_valid[['best_f1', 'macro_f1', 'ap', 'auroc', 'threshold']].notna().all().all(), 'new valid rows have NA')
        check(new_valid['error'].max() < 1e-10, 'dual metric error too high')
        summary = frames['summary'].set_index(['scope', 'group'])
        m3row = summary.loc[('m3_within', 'Frozen')]
        check(int(m3row['n_valid_targets']) == 9 and int(m3row['n_expected_targets']) == 10, 'single-class m3 summary valid count wrong')
        check(int(summary.loc[('old_m3_3_1', 'Frozen'), 'n_valid_targets']) == 0, 'old 3-1 scope should be NA')
        check(np.isnan(summary.loc[('old_m3_3_1', 'Frozen'), 'ap']), 'old 3-1 ap should be NA')
        check(int(summary.loc[('within_all_machines', 'Frozen'), 'n_valid_targets']) == 24, 'within 25 with single-class target should have 24 valid')
        check(int(summary.loc[('within_group_equal', 'Frozen'), 'n_valid_components']) == 3, 'within_group_equal valid comps')
        check((out / 'paired_route_seed.csv').is_file() and (out / 'paired_leave_one_out.csv').is_file(), 'detailed paired tables missing')
        check((out / 'decomposition.csv').is_file() and (out / 'source_change.csv').is_file(), 'decomposition/source_change missing')
        check((out / 'paired_route_seed.csv').stat().st_size > 0, 'empty paired route seed')
        dec = pd.read_csv(out / 'decomposition.csv')
        check(dec['additivity_error'].abs().max() < 1e-12, 'decomposition additivity in eval output')
        sc = pd.read_csv(out / 'source_change.csv')
        m3 = sc[sc['target'].str.startswith('machine-3-')]
        check(m3['old_3_1_score'].isna().all(), 'old 3-1 column should be NA')
        check(m3['after_score'].notna().any(), 'new m3 after scores missing')
        check((out / 'dacadr.csv').is_file() and (out / 'columns.csv').is_file(), 'dacadr/columns missing')
        dac = pd.read_csv(out / 'dacadr.csv')
        check(dac['available'].sum() == 7, 'DACAD-R should have 7 available m1 targets')
        check(dac.loc[~dac['available'], METRICS].isna().all().all(), 'DACAD-R non-available should be NA')
        # tamper detection: wrong weight hash must fail sealed audit
        pt = a / 'weights' / 'machine-3-3' / '42.pt'
        old_bytes = pt.read_bytes()
        with open(pt, 'ab') as f:
            f.write(b'x')
        try:
            bad = auditmod.audit_run(a, TS17, root / 'out_bad', source='machine-3-3', require_sealed=True, write=False, quiet=True)
            check(not bad['ok'], 'tampered weight should fail audit')
        finally:
            pt.write_bytes(old_bytes)
    print('OK end-to-end: seal audit, Frozen direction, pools/ref, reuse, single-class NA, eval tables, tamper', flush=True)


if __name__ == '__main__':
    test_tables()
    test_end_to_end()
    print('ALL SYNTHETIC VALIDATION PASSED (no real target labels read)', flush=True)

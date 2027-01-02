"""Additional offline verification. Run after the three seals and evaluation."""
from pathlib import Path
from collections import Counter
import csv, hashlib, json, math
import pandas as pd
import numpy as np

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def audit():
    counts=Counter()
    for p in sorted(Path('result').glob('*/*/*/seed*/trajectory.jsonl')):
        meta=json.loads(p.with_name('meta.json').read_text(encoding='utf-8'))
        assert meta['plan_file_sha256']==sha(Path('plan.json'))
        assert meta['source_weights']['sha256']==sha(Path(meta['source_weights']['path']))
        steps=Counter()
        with p.open(encoding='utf8') as f:
            for line in f:
                r=json.loads(line)
                g=r['group']
                steps[g]+=1
                assert r['step']==steps[g] and r['unit']==meta['unit'], p
                assert r['classifier_grad_none'] and not r['model_training']
                assert r['lr']==1e-5 and r['batch']==128
                assert all(math.isfinite(v) for v in r.values() if isinstance(v,float))
                assert math.isfinite(r['grad_norm_total']) and math.isfinite(r['loss_total'])
                assert r['protection_requires_grad']==('_0' not in g)
                if g.startswith('J_'):
                    assert r['reference_requires_grad'] and r['target_requires_grad'] and r['shared_two_branch_grad_ok']
                if g.startswith('F_'):
                    assert r['fixed_reference_detached'] and not r['reference_requires_grad'] and r['target_requires_grad']
                if g=='Only_A':
                    assert r['loss_M'] is None
                counts['steps']+=1
                counts['zero_grad_steps']+=int(r['grad_norm_total']==0)
        assert steps==Counter({g:200 for g in meta['trained_groups']})
        counts['units']+=1
        counts['adaptations']+=len(steps)
    assert counts['units']==135 and counts['steps']==386400
    print(counts,flush=True)
    return counts

def check_tables():
    runs=pd.read_csv('runs.csv')
    assert len(runs)==2067 and runs.missing.isna().all()
    keys=['dataset','source','target']
    vals=['best_f1','macro_f1','ap','auroc']
    avg=runs.groupby(keys+['method','seed'])[vals].mean().groupby(keys+['method']).mean()
    official=pd.read_csv('machines.csv').set_index(keys+['method'])[vals]
    np.testing.assert_allclose(avg,official.loc[avg.index],rtol=0,atol=1e-12)
    tab=pd.read_csv('paired.csv')
    scopes=pd.read_csv('scopes.csv')
    for sc in scopes.itertuples():
        routes=[(sc.dataset,*pair.split('->')) for pair in sc.tasks.split(';')]
        matrices={v:avg[v].unstack('method').loc[routes].to_dict('list') for v in vals}
        for r in tab[tab.scope==sc.scope].itertuples():
            delta=np.zeros(len(routes))
            for term in r.terms.split():
                c,m=term.split('*')
                delta+=float(c)*np.asarray(matrices[r.metric][m])
            assert np.isfinite(delta).sum()==r.n_machines_valid
            assert (delta>1e-12).sum()==r.wins_machines and (delta< -1e-12).sum()==r.losses_machines
            if not r.n_machines_valid:
                assert np.isnan(r.mean_delta)
                continue
            assert abs(np.nanmean(delta)-r.mean_delta)<1e-12,(r.comparison_id,sc.scope)
    assert len(tab[tab.family=='path_x_protect'])==4*4*len(scopes)
    return dict(scores=len(runs),machine_rows=len(avg),contrast_rows=len(tab),valid_contrasts=int(tab.mean_delta.notna().sum()))

def inventory():
    files=[p for folder in ['inputs','weights','result','data/blind_src'] for p in Path(folder).rglob('*') if p.is_file()]
    files+=list(Path('.').glob('*.zip'))+list(Path('.').glob('seal_*.json'))
    files+=[Path(s) for s in ('data/sources.json','data/local_validation.json','plan.json','unlock.json','validation.json')]
    with open('artifacts.csv','w',newline='',encoding='utf-8') as f:
        rows=csv.writer(f)
        rows.writerow(['path','bytes','sha256'])
        for p in sorted(files):
            rows.writerow([p.as_posix(),p.stat().st_size,sha(p)])

    local_index()

def local_index():
    records={}
    with open('artifacts.csv',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            key=row['path'].split('/')[0]
            records.setdefault(key,[]).append(row)
    with open('local_index.csv','w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['relative_path','files','bytes','sha256_file_or_sorted_manifest'])
        for key,rows in sorted(records.items()):
            lines=sorted(r['path']+' '+r['sha256']+'\n' for r in rows)
            digest=hashlib.sha256(''.join(lines).encode()).hexdigest() if len(rows)>1 else rows[0]['sha256']
            w.writerow([key,len(rows),sum(int(r['bytes']) for r in rows),digest])

if __name__=='__main__':
    import sys
    if '--tables' not in sys.argv:
        Path('training_checks.json').write_text(json.dumps(audit(),indent=2))
    if '--steps' not in sys.argv:
        print(check_tables())
        inventory()

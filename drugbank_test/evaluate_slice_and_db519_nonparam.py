"""Read-only replay of archived models. Run with Python -B from the project environment."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score

import evaluate_mechanism_ablation_refit as a
from evaluate_db519_tail import db, verified_case

ROOT = a.ROOT
OUT = ROOT / 'paper-rebuttal-audit/slices'
SEEDS = (42, 1002, 1005)
LD = 'MetaStack[ldam-drw]'
META, NON = 'MetaStack[ce]', 'NonparamStack'
METRICS = ('macro_f1', 'macro_ap', 'accuracy')
DRAWS = 1000
TAB = a.SA_DDI / 'data/drugbank.tab'


def aligned(path, test, *keys):
    with np.load(path) as data:
        np.testing.assert_array_equal(data['row'], test.index)
        np.testing.assert_array_equal(data['y'], test.Y)
        return [data[key] for key in keys]


def db86(targets):
    sys.path.insert(1, str(a.SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    rows, _, _ = load_drug_type_data(TAB, TAB.parent/'preprocessed/drugbank/drug_data.pkl')
    fps, sizes = a.outer.chemistry(a.outer.drug_ids(rows))
    fusion = a.read_json(a.outer.P10/'fusion-lock.json')
    for seed in SEEDS:
        print('DB86 replay', seed)
        name = f'seed-{seed}'
        parts, source = split_single_cold_drug_types(rows, seed)
        assert a.refit.audit_split(parts, source) == a.read_json(a.outer.frozen_split(seed))
        train, _, test = parts
        frame, _ = a.gate.group_test_drugs(train, test, fps, sizes)
        path = a.outer.FROZEN/name/'hdn-arms/test-scores.npz'
        hdn, p10 = aligned(path, test, 'HDN', 'P10')
        ce, = aligned(ROOT/'ce-refit/db86'/name/'ce/test-scores.npz', test, a.KEY)
        ld, = aligned(ROOT/'metastack-long-tail-three-seeds/tail-only'/name/'ldam-drw/test-scores.npz',
                      test, 'meta_stack_linear[ldam-drw]')
        with np.load(a.gate.BASE/name/'test-scores.npz') as z:
            a.gate.aligned_arrays(z, test, frame)
            has = z['target_neighbor'].astype(bool)
        selected = a.read_json(a.gate.BASE/name/'results.json')['validation']
        coverage = a.read_json(a.OUT/name/'results.json')['coverage']
        counts = np.bincount(train.Y, minlength=86)
        low, high = np.quantile(counts, [.25, .75])
        freq = np.where(counts <= low, 'tail', np.where(counts >= high, 'head', 'middle'))
        for condition, mapping in [('target', targets), ('no_mechanism', {})]:
            gates, = [r['gates'] for r in coverage if r['panel']=='full' and r['condition']==condition]
            streams = a.gate.replay(train, test[['ID1','ID2']], hdn, fps, sizes, mapping, selected, fusion, frame)
            scores = {key: a.gate.StackInputs(streams, family).predict(slice(None), gates[key]['model'])
                      for key, family in [(a.NON, 'nonparam_stack'), (a.META, 'meta_stack')]}
            if condition == 'target':
                np.testing.assert_array_equal(has, streams.target)
                np.testing.assert_allclose(scores[a.META], ce, atol=1e-7, rtol=0)
                scores.update({a.META: ce, LD: ld, a.HDN: hdn, 'P10[ce]': p10})
            else:
                assert not streams.target.any()
            yield dict(seed=seed, condition=condition, row=test.index.to_numpy(), y=test.Y.to_numpy(),
                       drug=frame.drug.to_numpy(str), group=frame.group.to_numpy(str), has=has,
                       freq=freq[test.Y], scores=scores)


def db519(targets):
    rows, mols, _ = db.dataset()
    generator = db.rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fps = {d: generator.GetFingerprint(m) for d, m in mols.items()}
    old = db.drug_ids(pd.read_csv(TAB, sep='\t', usecols=['ID1','ID2']))
    for seed in SEEDS:
        print('DB519 extract', seed)
        (parts, _, grid, _), _ = verified_case(rows, seed)
        base = db.OUT/f'seed-{seed}'
        test = parts['cold_test']
        pos = db.positions(grid, test)
        ids = pos // grid.width
        drugs = grid.cold[ids]
        hdn, = aligned(base/'cold_test-ce-closed.npz', test, 'p')
        np.testing.assert_array_equal(hdn, np.load(base/'cold_test-ce.npy', mmap_mode='r')[pos])
        scores = {k: np.load(base/f'conditional-{i}.npy', mmap_mode='r')[pos]
                  for i,k in enumerate(('knn', NON, 'P10[ce]', META))}
        scores[a.HDN] = hdn
        _, sim = db.similarities(grid, fps, targets)
        best = sim[0].max(1)[ids]
        votes = db.Votes(grid, sim, db.partner_bank(parts['train'], grid), np.ones(db.C)/db.C, pos)
        has = np.zeros(len(pos), bool)
        for offsets, ix, _ in votes.groups:
            has[offsets] = sim[1][ix].max(1) > 0
        yield dict(seed=seed, condition='target', y=test.Y.to_numpy(), drug=drugs, has=has,
                   group=np.where(best>=.6,'G1',np.where(best>=.4,'G2','G3')),
                   new=~np.isin(drugs, list(old)), scores=scores)


def load_cases():
    lock = a.read_json(a.outer.P10/'split-lock.json')
    files = lock['mechanism_files']
    channels, prov, _ = a.bio2rdf(Path(files[0]['path']).parent)
    assert prov['files'] == files == db.read_json(db.OUT/'summary.json')['inputs']['target_files']
    assert a.outer.fingerprint(TAB)['sha256'] == lock['source_data_sha256']
    targets = channels['bio2rdf_target']['profiles']
    return list(db86(targets)), list(db519(targets))


def metrics(y, p, ix, w):
    """Exact tied AP using cluster counts at positive score thresholds only."""
    n = w.shape[1]
    events = np.unique(y)
    pred = p.argmax(1)
    correct = y == pred

    def mass(v, mask):
        indices = ix[mask]*p.shape[1]+v[mask]
        return w @ np.bincount(indices, minlength=n*p.shape[1]).reshape(n,-1)[:,events]

    actual = mass(y, slice(None))
    tp = mass(y, correct)
    f1 = (2*tp/(actual+mass(pred, slice(None)))).mean(1)
    acc = tp.sum(1)/actual.sum(1)
    ap = np.zeros(len(w))
    for j,c in enumerate(events):
        s = p[:,c]
        hit = y == c
        thresholds, inverse = np.unique(s[hit], return_inverse=True)
        buckets = np.searchsorted(thresholds, s, side='right')
        k = len(thresholds)
        total = np.bincount(buckets*n+ix, minlength=(k+1)*n).reshape(-1,n)[:0:-1]
        pos = np.bincount(inverse*n+ix[hit], minlength=k*n).reshape(-1,n)[::-1]
        # Limit temporary memory for high-frequency classes.
        for start in range(0, len(w), 256):
            part = slice(start,start+256)
            rows = (w[part] @ total.T).cumsum(1)
            inc = w[part] @ pos.T
            ap[part] += (inc.cumsum(1)/rows*inc).sum(1)/actual[part,j]
    return 100*np.column_stack((f1, ap/len(events), acc))


def verify(cases, external):
    ref = pd.read_csv((db.OUT if external else a.OUT)/'comparison.csv')
    ref = ref[ref.layer=='stage2'] if external else ref[(ref.panel=='full') & (ref.subset=='all')]
    points = {}
    for case in cases:
        y = case['y']
        for key,p in case['scores'].items():
            assert p.shape == (len(y), 142 if external else 86)
            assert np.isfinite(p).all() and p.min() >= 0
            np.testing.assert_allclose(p.sum(1),1,atol=2e-5,rtol=0)
            point = metrics(y,p,np.zeros(len(y),int),np.ones((1,1)))[0]
            audit = np.mean([average_precision_score(y==c,p[:,c]) for c in np.unique(y)])
            np.testing.assert_allclose(point[1],100*audit,atol=1e-8,rtol=0)
            condition = case['condition']
            points.setdefault((condition,key),[]).append(point)
            if key == LD:
                continue
            rows = ref[ref.arm==key] if external else ref[(ref.model==key)&(ref.condition==condition)]
            for scope, val in [(f"seed-{case['seed']}",point),('mean',np.mean(points[condition,key],0))]:
                if scope=='mean' and case['seed']!=SEEDS[-1]:
                    continue
                for i,m in enumerate(METRICS[:2]):
                    expected, = rows.loc[(rows.scope==scope)&(rows.metric==m),'point'].unique()
                    np.testing.assert_allclose(val[i],expected if external else expected*100,
                                               atol=1e-4,rtol=0,err_msg=f'{scope} {key} {condition} {m}')
    targets = ({NON:(66.42,74.13), META:(67.49,75.21), a.HDN:(53.70,59.25)} if external else
               {a.NON:(73.93,80.67), a.META:(74.82,81.53), a.HDN:(62.71,67.88),
                'P10[ce]':(72.74,78.62), LD:(74.96,81.58)})
    for (cond,key),values in points.items():
        mean = np.mean(values,0)
        print('verified',cond,key,mean)
        if cond=='no_mechanism':
            assert abs(mean[0]-{a.META:69.80,a.NON:67.53}[key]) < .02
        elif key in targets:
            assert np.max(abs(mean[:2]-targets[key])) < (.01 if external else .02)


def masks(case):
    g,h = case['group'], case['has']
    if case['condition']=='no_mechanism':
        yield 'no_mechanism', np.ones(len(g),bool)
        return
    yield 'All', np.ones(len(g),bool)
    for group in ('G1','G2','G3'):
        if 'new' in case or group=='G3':
            yield group, g==group
    for flag in (True,False):
        yield f'has_target={flag}', h==flag
    if 'new' in case:
        yield 'G3 & has_target=False', (g=='G3') & ~h
        yield 'new519', case['new']
        return
    for group in ('G1','G2','G3'):
        for flag in (True,False):
            name = f'{group} & has_target={flag}'
            take = (g==group)&(h==flag)
            yield name, take
            for freq in ('head','middle','tail'):
                yield name+' & '+freq, take & (case['freq']==freq)


def analyze(cases, external):
    meta, non = (META, NON) if external else (a.META, a.NON)
    rng = [5190 if external else 4078,0]
    # Include also held-out drugs with zero eligible records, as in the archived draws.
    ids = sorted(set().union(*[
        set(db.read_json(db.OUT/f'seed-{s}/protocol.json')['split']['cold_test'] if external
            else a.read_json(a.outer.frozen_split(s))['held_out_drug_ids']) for s in SEEDS]))
    weights = np.vstack((np.ones(len(ids)),np.random.default_rng(rng).exponential(size=(DRAWS,len(ids)))))
    groups = {}
    for case in cases:
        print('slices',case['seed'],case['condition'])
        for name, take in masks(case):
            y = case['y'][take]
            drugs, ix = np.unique(case['drug'][take],return_inverse=True)
            idx = np.searchsorted(ids,drugs)
            np.testing.assert_array_equal(np.asarray(ids)[idx], drugs)
            entry = groups.setdefault(name,[])
            counts = [len(y),len(drugs),len(np.unique(y))]
            vals = {}
            if len(y):
                for k,p in case['scores'].items():
                    w = weights[:,idx] if k in (meta,non) else weights[:1,idx]
                    vals[k] = metrics(y,p[take],ix,w)
            entry.append((case['seed'],counts,vals))
    results, details = [], []
    for name, items in groups.items():
        assert [s for s,_,_ in items]==list(SEEDS)
        counts = np.mean([c for _,c,_ in items],0)
        valid = [v for _,_,v in items if v]
        sparse = counts[0]<100 or counts[1]<10 or counts[2]<5 or len(valid)<3
        record = dict(slice=name,mean_rows=counts[0],mean_drugs=counts[1],mean_classes=counts[2],
                      sparse=bool(sparse),valid_seeds=len(valid))
        for seed,c,v in items:
            details.append(dict(slice=name,seed=seed,rows=c[0],drugs=c[1],classes=c[2],
                                scores={k:dict(zip(METRICS,arr[0])) for k,arr in v.items()}))
        delta = {}
        if valid:
            diff = np.mean([v[meta]-v[non] for v in valid],0)
            for j,m in enumerate(METRICS):
                lo,hi = np.percentile(diff[1:,j],[2.5,97.5])
                delta.update({f'delta_{m}_pp':diff[0,j],f'{m}_low_pp':lo,f'{m}_high_pp':hi})
        for k in ([meta,non] if name=='no_mechanism' else cases[0]['scores']):
            point = np.mean([v[k][0] for v in valid],0) if valid else [None]*3
            results.append(dict(**record,model=k,**dict(zip(METRICS,point)),**delta))
    return dict(seeds=SEEDS,draws=DRAWS,rng=rng,units='percent, differences in percentage points',
                contrast=[meta,non],results=results,per_seed=details)


def report(packet, title):
    meta, non = packet['contrast']
    lines = ['## '+title,'', '|切片|记录 / 冷药 / 类别|有效种子|Nonparam F1 / AP|Meta F1 / AP|ΔF1 [95% CI]|ΔAP [95% CI]|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in packet['results']:
        if r['model']!=meta:
            continue
        ref = next(x for x in packet['results'] if x['slice']==r['slice'] and x['model']==non)
        def score(x):
            return f"{x['macro_f1']:.2f} / {x['macro_ap']:.2f}" if r['valid_seeds'] else '—'
        def diff(m):
            if not r['valid_seeds']:
                return '—'
            return f"{r['delta_'+m+'_pp']:+.2f} [{r[m+'_low_pp']:+.2f}, {r[m+'_high_pp']:+.2f}]"
        counts = ' / '.join(f"{r['mean_'+k]:.1f}" for k in ('rows','drugs','classes'))
        lines.append(f"|{r['slice']}{' †' if r['sparse'] else ''}|{counts}|{r['valid_seeds']}|"
                     f"{score(ref)}|{score(r)}|{diff('macro_f1')}|{diff('macro_ap')}|")
    return lines+['']


def main():
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    cases, external = load_cases()
    verify(cases,False)
    verify(external,True)
    OUT.mkdir(parents=True,exist_ok=True)
    for c in cases:
        if c['condition']=='target':
            np.savez_compressed(OUT/f"nonparam_refit_seed-{c['seed']}.npz",row=c['row'],y=c['y'],
                                p=c['scores'][a.NON],cold_drug=c['drug'],group=c['group'],
                                has_target=c['has'],frequency=c['freq'])
    lines = ['# 单冷闭集测试切片','',
             '分数为百分比，差值为 MetaStack CE 减 NonparamStack 的百分点。两者均使用各自已拟合的门控。完整指标与 Accuracy 见 CSV，逐种子结果见 JSON。',
             '按各切片观测类别计算宏指标，种子等权。计数包含空种子，分数仅取非空种子。† 表示平均记录少于 100、冷药少于 10、类别少于 5 或存在空种子。',
             '采用 1000 次冷药簇配对指数加权 Bootstrap，同一冷药跨模型和种子共享权重。区间为种子平均差值的 2.5% 和 97.5% 分位数，条件于已拟合模型，未校正多重比较。',
             'G1 ≥ 0.60，G2 为 [0.40, 0.60)，G3 < 0.40。has_target 表示同搭档同方向有正相似靶点邻居。频次按外层训练 Q25 和 Q75 划分。new519 指冷药未在 DB86 出现。no_mechanism 使用无机制通道下分别重拟合的归档参数。','']
    for data,flag,stem,csv in [(cases,False,'db86','db86_slices'),(external,True,'db519','db519_nonparam_vs_metastack')]:
        packet = analyze(data,flag)
        pd.DataFrame(packet['results']).to_csv(OUT/(csv+'.csv'),index=False)
        (OUT/(stem+'_slices.json')).write_text(json.dumps(packet,indent=2,allow_nan=False),encoding='utf8')
        lines.extend(report(packet,'DB 5.1.9' if flag else 'DB 5.0.3'))
    (OUT/'summary.md').write_text('\n'.join(lines),encoding='utf8')
    print('All assertions passed',OUT)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()

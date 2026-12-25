"""Stage 2 only. Refit linear gates on each outer training set's inner cold split."""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import evaluate_mechanism_ablation as old
import evaluate_refit_single_cold as refit
from audit_refit_single_cold import pairs
from evaluate_refit_single_cold import SA_DDI, gate, outer, read_json
from p8_mechanism_sources import fingerprint, bio2rdf

ROOT = outer.ARCHIVE
OUT = ROOT / 'mechanism-ablation-refit'
META = 'MetaStack[ce, refit]'
FROZEN = 'MetaStack[ce, target-frozen]'
NON = 'NonparamStack[refit]'
HDN = 'HDN[ce]'
KEY = 'meta_stack_linear[ce]'
FILES = {}


def track(path):
    path = path.resolve()
    if path not in FILES:
        FILES[path] = fingerprint(path)
    return FILES[path]


def read(path):
    track(path)
    return read_json(path)


def load_p(path, rows, field='p'):
    track(path)
    with np.load(path) as z:
        np.testing.assert_array_equal(z['row'], rows.index)
        np.testing.assert_array_equal(z['y'], rows.Y)
        p = z[field]
    gate.check_probabilities({field: p}, len(rows))
    return p


def permute(grid, target, seed, r, inner):
    if not inner:
        return old.shuffled(grid, target, seed, r)
    result, audit = {}, {}
    for side, ids in enumerate((grid.known, grid.cold)):
        drugs = ids[old.annotated(ids, target)]
        key = [202604, seed, 10 + side, r]
        order = np.random.default_rng(key).permutation(len(drugs))
        if len(drugs) >= 2 and np.array_equal(order, np.arange(len(drugs))):
            order = np.roll(order, 1)
        result.update((d, target[s]) for d, s in zip(drugs, drugs[order]))
        np.testing.assert_array_equal(old.annotated(ids, result), old.annotated(ids, target))
        assert sorted(len(result[d]) for d in drugs) == sorted(len(target[d]) for d in drugs)
        audit[('known', 'cold')[side]] = dict(rng=key, order_sha256=old.hash_array(order),
            unchanged_profiles=sum(result[d] == target[d] for d in drugs))
    return result, audit


def mapping_for(grid, profiles, seed, condition, r, inner, strict):
    target = profiles['target']
    mapping, audit = (permute(grid, target, seed, r, inner) if condition == old.RANDOM
                      else (profiles[condition], {}))
    for name, ids in [('known', grid.known), ('cold', grid.cold)]:
        mask = old.annotated(ids, mapping)
        digest = old.hash_array(mask)
        if strict and condition != old.EMPTY:
            expected = old.annotated(ids, target)
            np.testing.assert_array_equal(mask, expected)
            assert digest == old.hash_array(expected)
        audit.update({name+'_annotated': int(mask.sum()), name+'_total': len(ids),
                      name+'_mask_sha256': digest, name+'_ids_sha256': old.hash_array(ids)})
    if condition == old.EMPTY:
        sim = old.mechanism_matrix(np.r_[grid.known, grid.cold], grid.known, mapping)[0]
        sim = np.nan_to_num(sim)
        assert not sim.any()
        audit['max_similarity'] = float(sim.max())
    return mapping, audit


def predict(streams, calibration, labels, counts, folds, frozen):
    s = streams.scores
    scores = {HDN: s['HDN'], 'knn': s['target_then_morgan_knn'],
              'p10_diff': s['p10_diffusion_backoff'], 'P10[ce]': s['P10']}
    fits = {}
    for name, family in [(NON, 'nonparam_stack'), (META, 'meta_stack'), (FROZEN, 'meta_stack')]:
        if name == FROZEN:
            model, cv = frozen, None
        else:
            model, cv = refit.fit_gate(gate.StackInputs(calibration, family), labels, counts, folds, 'linear')
            assert model['l2'] == max(cv, key=cv.get)
        x = gate.StackInputs(streams, family)
        design = x.design(slice(None), np.asarray(model['center']), np.asarray(model['scale']))
        weights = softmax(np.where(x.active, design @ model['coefficients'], -np.inf), axis=1)
        scores[name] = x.predict(slice(None), model)
        np.testing.assert_allclose(weights.sum(1), 1, atol=1e-12, rtol=0)
        fits[name] = dict(l2=model['l2'], mean_weights=dict(zip(model['experts'], weights.mean(0).tolist())),
                          model=model, oof_f1=cv)
    gate.check_probabilities(scores, len(s['HDN']))
    return scores, fits


def measure(y, p, cluster, w, tail, g3, full):
    # Retain archived GPU bootstrap semantics, recompute points in float64.
    values = old.type_draws(y, p, cluster, w, tail, g3, full)
    for prefix, take in [('', slice(None)), ('G3_', g3)]:
        if not len(y[take]):
            continue
        labels, prob = y[take], p[take]
        events = old.CLASSES if full and not prefix else np.unique(labels)
        pred = prob.argmax(1)
        tp = gate.class_counts(labels[pred == labels])
        denom = gate.class_counts(labels) + gate.class_counts(pred)
        values[prefix+'macro_f1'][0] = (2*tp / np.maximum(denom, 1))[events].mean()
        values[prefix+'macro_ap'][0] = gate.point_ap(labels, prob, events)
    values['accuracy'][0] = (p.argmax(1) == y).mean()
    return values


def parity(data, reference, previous):
    errors = {}
    for name in [META, FROZEN, 'knn', 'p10_diff', 'P10[ce]']:
        stack = name in (META, FROZEN)
        expected = (reference['metrics'][KEY] if stack else
                    previous['layers']['all/stage2/'+name]['target']['metrics'])
        for metric, value in expected.items():
            key = 'tail_macro_recall' if metric == 'tail_recall' else metric
            error = abs(float(data[name][key][0]) - value)
            assert error < (1e-10 if stack else 1e-6), (name, metric, error)
            errors[name+'/'+metric] = error
    return errors


def evaluate(seed, case, profiles, fps, sizes, fusion, shared, repeats, dest):
    start = perf_counter()
    (train, warm, test), split, grid = case
    name = f'seed-{seed}'
    ce = ROOT/'ce-refit/db86'/name/'ce'
    reference = read(ce/'results.json')
    previous = read(old.OUT/name/'results.json')
    selected = read(ROOT/'nonparam-rerun/db86'/name/'results.json')['validation']
    assert selected == read(gate.BASE/name/'results.json')['validation']
    assert selected == read(gate.BASE/name/'protocol.json')['validation']
    bank, _, cold, inner = refit.make_inner_split(train, warm, test, seed)
    inner['outer_split_lock'] = track(outer.frozen_split(seed))
    arm = (refit.OUT if seed == 42 else ROOT/'ce-refit/inner')/name/'ce'
    assert read(arm/'inner-split.json') == inner
    assert read(arm/'metrics.json') == reference['inner']
    assert read(arm/'training-loss.json')['name'] == 'ce'
    known = outer.drug_ids(bank)
    keep = (cold.ID1.isin(known) ^ cold.ID2.isin(known)).to_numpy()
    rows = cold.loc[keep]
    assert int((~keep).sum()) == reference['excluded_inner_rows']
    assert not set(grid.cold) & outer.drug_ids(rows)
    assert not set(rows.index) & set(test.index)
    assert not pairs(test) & (pairs(train) | pairs(warm))
    assert (test.ID1.isin(grid.known) ^ test.ID2.isin(grid.known)).all()
    frame, _ = gate.group_test_drugs(bank, rows[['ID1', 'ID2']], fps, sizes)
    ig = old.Grid(np.array(sorted(known)), np.unique(frame.drug.to_numpy(dtype=str)))
    folds = gate.drug_folds(frame, seed)
    assert len(folds) == 4 and gate.audit_folds(rows, frame, folds) == reference['folds']
    labels = rows.Y.to_numpy()
    np.testing.assert_array_equal(np.unique(bank.Y), old.CLASSES)
    inner_p = load_p(arm/'inner-cold-val-scores.npz', cold)[keep].astype(float)
    archive = outer.FROZEN/name/'hdn-arms/test-scores.npz'
    assert track(archive)['sha256'] == read(archive.parent/'metrics.json')['scores_sha256']
    hdn = load_p(archive, test, 'HDN')
    raw = reference['outer']['files']['test-scores.npz']
    assert track(Path(raw['path'])) == raw
    np.testing.assert_array_equal(hdn, load_p(Path(raw['path']), test))
    saved = load_p(ce/'test-scores.npz', test, KEY)
    outer_frame, _ = gate.group_test_drugs(train, test[['ID1', 'ID2']], fps, sizes)
    with np.load(archive) as z:
        gate.aligned_arrays(z, test, outer_frame)
        p10 = z['P10']
    counts = gate.class_counts(test.Y.to_numpy())
    assert counts.min() > 0
    counts = gate.class_counts(train.Y.to_numpy())
    tail = counts <= np.quantile(counts, .25)
    draws = len(shared)
    weights = np.vstack([np.ones(len(grid.cold)),
        np.random.default_rng([4078, seed]).exponential(size=shared.shape), shared])
    samples = defaultdict(lambda: defaultdict(list))
    records, support, cache = [], {}, {}
    for retained, profiles_panel, subsets in old.panels(seed, grid, profiles):
        strict = 'common3_strict' in subsets
        panel = 'strict' if strict else 'full'
        local = old.Grid(grid.known, grid.cold[retained])
        take = outer_frame.drug.isin(local.cold).to_numpy()
        query = test.loc[take]
        context = outer_frame.loc[take].reset_index(drop=True)
        ix = np.searchsorted(local.cold, context.drug.to_numpy())
        np.testing.assert_array_equal(local.cold[ix], context.drug)
        for condition in old.CONDITIONS:
            for r in range(repeats if condition == old.RANDOM else 1):
                tick = perf_counter()
                mi, ai = mapping_for(ig, profiles_panel, seed, condition, r, True, strict)
                mo, ao = mapping_for(local, profiles_panel, seed, condition, r, False, strict)
                calibration = gate.replay(bank, rows[['ID1', 'ID2']], inner_p, fps, sizes, mi, selected, fusion, frame)
                streams = gate.replay(train, query[['ID1', 'ID2']], hdn[take], fps, sizes, mo, selected, fusion, context)
                if condition == old.EMPTY:
                    assert not calibration.target.any() and not streams.target.any()
                scores, fits = predict(streams, calibration, labels, gate.class_counts(bank.Y.to_numpy()),
                                       folds, reference['fits'][KEY]['model'])
                del calibration, streams
                assert scores[HDN].tobytes() == hdn[take].tobytes()
                baseline = not strict and condition == 'target'
                if baseline:
                    np.testing.assert_allclose(scores['P10[ce]'], p10, atol=1e-7, rtol=0)
                    scores['P10[ce]'] = p10
                    for model in [META, FROZEN]:
                        np.testing.assert_allclose(scores[model], saved, atol=1e-10, rtol=0)
                for subset, mask in subsets.items():
                    use = mask[ix]
                    y = query.Y.to_numpy()[use]
                    cluster = mask.cumsum()[ix[use]] - 1
                    g3 = context.chemical_similarity.to_numpy()[use] < .4
                    support[subset] = dict(rows=len(y), cold=int(mask.sum()), observed_cold=len(np.unique(cluster)), classes=len(np.unique(y)),
                        tail_classes=int(tail[np.unique(y)].sum()), g3_cold=len(np.unique(cluster[g3])))
                    data = {}
                    for model, p in scores.items():
                        key = (subset, old.hash_array(p[use]))
                        if key not in cache:
                            cache[key] = measure(y, p[use], cluster, weights[:, retained][:, mask],
                                                 tail, g3, subset == 'all')
                        data[model] = cache[key]
                        samples[f'{subset}/stage2/{model}'][condition].append(cache[key])
                    if baseline and subset == 'all':
                        errors = parity(data, reference, previous)
                        print('Parity', errors, flush=True)
                records.append(dict(panel=panel, condition=condition, repeat=r, inner=ai, outer=ao,
                                    hdn_sha256=old.hash_array(scores[HDN]), gates=fits, seconds=perf_counter()-tick))
                print(seed, panel, condition, r, round(perf_counter()-tick, 2), 's', flush=True)
    layers, boot = old.collapse(samples, draws)
    packet = dict(seed=seed, split=split, inner=inner, folds=reference['folds'], calibration_rows=len(rows),
                  calibration_classes=len(np.unique(labels)), missing_calibration_classes=np.setdiff1d(old.CLASSES, labels).tolist(), outer_test_row_overlap=0, outer_test_cold_overlap=0,
                  tail=np.flatnonzero(tail).tolist(), validation=selected, coverage=records, support=support,
                  parity_errors=errors, layers=layers, seconds=perf_counter()-start)
    folder = dest/name
    gate.save_json(folder/'results.json', packet)
    np.savez_compressed(folder/'shared-bootstrap.npz', **boot)
    return packet, boot


def report(packet, dest):
    results, mean = packet['results'], packet['mean']
    historical = read(old.OUT/'summary.json')['mean']
    tables = {f'seed-{s}': record['layers'] for s, record in results.items()}
    for layer, conditions in mean.items():
        for condition, result in conditions.items():
            records = [layers[layer][condition] for layers in tables.values()]
            result['sample_sd'] = {k: float(np.std([x['metrics'][k] for x in records], ddof=1))
                                   for k in result['metrics']}
            for ref, contrasts in result['paired_differences'].items():
                for metric, ci in contrasts.items():
                    estimates = [x['paired_differences'][ref][metric]['estimate'] for x in records]
                    ci['sample_sd_pp'] = float(np.std(estimates, ddof=1))
    with (dest/'comparison.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow('scope panel subset stage model condition metric point sample_sd perm_std reference difference_pp sample_sd_pp ci_low_pp ci_high_pp'.split())
        for scope, layers in dict(tables, mean=mean).items():
            for layer, conditions in layers.items():
                subset, stage, model = layer.split('/')
                panel = 'strict' if subset.endswith('strict') else 'full'
                for condition, result in conditions.items():
                    for ref, contrasts in result['paired_differences'].items():
                        for metric, ci in contrasts.items():
                            writer.writerow([scope, panel, subset, stage, model, condition, metric,
                                result['metrics'][metric], result.get('sample_sd', {}).get(metric),
                                result.get('perm_std', {}).get(metric), ref, ci['estimate'],
                                ci.get('sample_sd_pp'), *ci['confidence_interval']])

    lines = ['# DrugBank 5.0.3 · Stage 2 单冷药物机制消融 / Single-cold ablation', '',
        'Primary model **'+META+'**. Each seed, panel and mapping uses fresh four-fold cold-drug grouped '
        'CV on eligible inner validation rows. The linear gate chooses L2 by out-of-fold macro F1. '
        'The frozen comparator uses the same per-seed full target CE refit without adaptation.', '',
        'The locked table contains 191,808 rows and 1,706 drugs. The supplied upstream count of 192,284 '
        'was not independently verified. The graph pickle hash comes from each frozen HDN manifest. '
        'The split lock covers the table and both Bio2RDF files.', '',
        'Points are percentages. SD across seeds uses ddof=1. Differences are percentage points with '
        '95% percentile intervals from 1,000 paired Exp(1) draws per cold drug. The mean uses shared '
        'drug weights across seeds. Intervals condition on the fitted models. Random mappings average '
        'five independently shuffled results and draws. CSV points and SD are fractions. perm_std is '
        'the within-seed population SD of the five points (ddof=0).', '',
        'All uses 86 labels. Matched subsets and G3 (maximum Morgan similarity < 0.4) use observed labels. '
        'Tail labels have outer training counts at or below the 25th percentile. Strict restricts known '
        'and cold profiles in both splits while retaining every eligible calibration row. '
        'The inner bank contains 86 classes. Missing validation labels remain in the fixed CV denominator.', '',
        '## 核查 / Split and coverage audit', '',
        '|Seed|Calibration rows|Observed labels|Strict inner known|Strict inner cold|Strict outer known|Strict outer cold|Max CE error|Max baseline error|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def row(*items):
        lines.append('|'+'|'.join(map(str, items))+'|')

    for seed, record in results.items():
        strict = next(x for x in record['coverage'] if x['panel']=='strict' and x['condition']=='target')
        errors = record['parity_errors']
        row(seed, record['calibration_rows'], record['calibration_classes'],
            *(str(strict[k][side+'_annotated'])+'/'+str(strict[k][side+'_total'])
              for k in ['inner','outer'] for side in ['known','cold']),
            *(f'{max(v for k,v in errors.items() if k.startswith("Meta") == flag):.2g}' for flag in [True, False]))
    lines += ['', 'Zero overlap in outer cold IDs, row IDs and unordered pairs. Known partners may recur. '
              'Strict masks match for all nonempty channels. Empty similarity is zero. HDN arrays are '
              'bit-identical within panels. Held-out IDs with no eligible rows retain their original RNG positions.','']
    for subset in ['common3_strict', 'all', 'common3_cold', 'common2_te_cold']:
        base = subset+'/stage2/'
        main = mean[base+META]
        support = [r['support'][subset] for r in results.values()]
        lines += ['## '+subset, '', 'Seeds 42 / 1002 / 1005 · '+ ' · '.join(
            key+' '+ ' / '.join(str(s[key]) for s in support) for key in ['cold','observed_cold','rows','classes','g3_cold']), '',
            '### MetaStack CE refit · mean ± SD', '',
            '|Input|Macro F1|Macro AP|Accuracy|Tail recall|Tail F1|G3 F1|G3 AP|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for c, rec in main.items():
            row(c, *(f"{100*v:.2f} ± {100*rec['sample_sd'][k]:.2f}" for k,v in rec['metrics'].items()))
        lines += ['', '### Paired differences · input minus reference', '',
                  '|Input|Reference|Macro F1 [95% CI]|Macro AP [95% CI]|Accuracy [95% CI]|',
                  '|---|---|---:|---:|---:|']
        def interval(ci):
            lo, hi = ci['confidence_interval']
            return f"{ci['estimate']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        for c, rec in main.items():
            for ref, ci in rec['paired_differences'].items():
                row(c, ref, *(interval(ci[k]) for k in ['macro_f1','macro_ap','accuracy']))
        lines += ['', '### Macro F1 · comparison with Dec 14', '',
            'The historical frozen gate had overlapping outer cold drugs and is included for context only. '
            'The last column subtracts the new target-frozen score from the new refit score.', '',
            '|Input|HDN|kNN|Diffusion|P10|Nonparam refit|Dec 14 frozen|Target-frozen|Refit|Adaptation (pp)|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for c in main:
            values = [100*mean[base+m][c]['metrics']['macro_f1'] for m in
                      (HDN,'knn','p10_diff','P10[ce]',NON,FROZEN,META)]
            values.insert(5, 100*historical[base+'MetaStack[ce]'][c]['metrics']['macro_f1'])
            row(c, *(f'{v:.2f}' for v in values), f'{values[-1]-values[-2]:+.2f}')
        lines.append('')
    lines += ['## 门控权重 / MetaStack refit weights (%)', '',
        'Weights average outer rows in each panel, then repeats. L2 values follow repeat order. '
        'The JSON includes all coefficients, fold scores and four-way weights.', '',
        '|Seed|Panel|Input|Target kNN|Morgan kNN|Propagation|Partner|HDN|Meta L2|Nonparam L2|',
        '|---|---|---|---:|---:|---:|---:|---:|---|---|']
    for seed, record in results.items():
        for panel in ['full','strict']:
            for c in old.CONDITIONS:
                fits = [x['gates'] for x in record['coverage'] if x['panel']==panel and x['condition']==c]
                weights = np.mean([[f[META]['mean_weights'][k] for k in gate.EXPERTS] for f in fits], axis=0)
                row(seed, panel, c, *(f'{100*v:.2f}' for v in weights),
                    *(', '.join(str(f[m]['l2']) for f in fits) for m in [META,NON]))
    (dest/'results.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    packet['historical_source'] = track(old.OUT/'summary.json')
    packet['outputs'] = [fingerprint(dest/f) for f in ('comparison.csv','results.md')]
    gate.save_json(dest/'summary.json', packet)


def run(smoke):
    if not __debug__ or not torch.cuda.is_available():
        raise RuntimeError('Requires enabled assertions and CUDA')
    sys.path.insert(1, str(SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    start = perf_counter()
    seeds = (42,) if smoke else (42, 1002, 1005)
    draws, repeats = (4, 1) if smoke else (1000, 5)
    dest = OUT/'smoke' if smoke else OUT
    lock = read(outer.P10/'split-lock.json')
    fusion = read(outer.P10/'fusion-lock.json')
    tab = SA_DDI/'data/drugbank.tab'
    pkl = SA_DDI/'data/preprocessed/drugbank/drug_data.pkl'
    assert track(tab)['sha256'] == lock['source_data_sha256']
    for seed in seeds:
        prov = read(outer.FROZEN/f'seed-{seed}/hdn-arms/metrics.json')['provenance']
        assert track(pkl) == prov['dataset']['drug_data.pkl']
        for label in ['split', 'fusion']:
            assert track(outer.P10/f'{label}-lock.json') == prov['locks']['p10_'+label]
    files = lock['mechanism_files']
    channels, provenance, _ = bio2rdf(Path(files[0]['path']).parent)
    assert provenance['files'] == files
    profiles = old.channels_for(channels)
    rows, _, _ = load_drug_type_data(tab, pkl)
    with tab.open('rb') as f:
        raw = sum(1 for _ in f)-1
    print(raw, len(rows), len(outer.drug_ids(rows)), rows.Y.nunique(), flush=True)
    assert (raw, len(rows), len(outer.drug_ids(rows)), rows.Y.nunique()) == (191808, 191808, 1706, 86)
    fps, sizes = outer.chemistry(outer.drug_ids(rows))
    cases = {}
    for seed in seeds:
        parts, source = split_single_cold_drug_types(rows, seed)
        split = read(outer.frozen_split(seed))
        assert refit.audit_split(parts, source) == split
        grid = old.Grid(np.array(sorted(outer.drug_ids(parts[0]))), np.array(sorted(split['held_out_drug_ids'])))
        assert outer.drug_ids(parts[2])-set(grid.known) <= set(grid.cold)
        assert not set(grid.cold) & set(grid.known)
        cases[seed] = parts, split, grid
    drugs = sorted(set().union(*(set(case[2].cold) for case in cases.values())))
    shared = np.random.default_rng([4078, 0]).exponential(size=(draws, len(drugs)))
    results, samples = {}, {}
    for seed, case in cases.items():
        w = shared[:, np.searchsorted(drugs, case[2].cold)]
        results[seed], samples[seed] = evaluate(seed, case, profiles, fps, sizes, fusion, w, repeats, dest)
    for module in list(sys.modules.values()):
        path = getattr(module, '__file__', None)
        if path and Path(path).resolve().parent == Path(__file__).resolve().parent:
            track(Path(path))
    track(SA_DDI/'dataset.py')
    track(old.OUT/'summary.json')
    packet = dict(seeds=list(seeds), replicates=draws, random_repeats=repeats, results=results,
        mean={} if smoke else outer.summarize(results, samples), inputs=list(FILES.values())+files,
        dataset=dict(tab_records=raw, valid=len(rows), drugs=1706, classes=86, pkl_lock='hdn-arms/metrics.json'),
        bootstrap=dict(seed=[4078, 'seed'], shared=[4078, 0], drugs=drugs), seconds=perf_counter()-start)
    gate.save_json(dest/'summary.json', packet)
    print('Elapsed seconds', packet['seconds'], flush=True)
    if smoke:
        print('Full estimate (minutes, before extra bootstrap cost)', round(5*results[42]['seconds']/60))
    else:
        report(packet, dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(parser.parse_args().smoke)






"""Replay saved gates without query labels and independently check DDI86 metrics."""

import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax, xlogy
from sklearn.metrics import average_precision_score, f1_score, recall_score
from threadpoolctl import threadpool_limits

from evaluate_refit_single_cold import RESULTS, OUT, SA_DDI, gate, outer, read_json


def pairs(rows):
    return {tuple(sorted(pair)) for pair in zip(rows.ID1, rows.ID2)}


def audit_seed(seed, splits, fps, sizes, targets, fusion):
    train, warm, test = splits
    name = f'seed-{seed}'
    known = outer.drug_ids(train)
    unseen = outer.drug_ids(test) - known
    assert unseen.isdisjoint(outer.drug_ids(warm))
    assert (test.ID1.isin(known) ^ test.ID2.isin(known)).all()
    assert pairs(test).isdisjoint(pairs(train) | pairs(warm))
    query = test[['ID1', 'ID2']]
    frame, _ = gate.group_test_drugs(train, query, fps, sizes)
    selected = read_json(gate.BASE / name / 'protocol.json')['validation']
    streams = gate.replay(train, query, np.full((len(query), 86), 1/86),
                          fps, sizes, targets, selected, fusion, frame)
    y = test.Y.to_numpy()
    counts = np.bincount(train.Y, minlength=86)
    support = np.bincount(y, minlength=86)
    tail = np.flatnonzero((counts <= np.quantile(counts, .25)) & (support > 0))
    groups = dict(target=streams.target, no_target=~streams.target,
                  no_exact_fp=frame.chemical_similarity.to_numpy() < 1,
                  G3=frame.chemical_similarity.to_numpy() < .4)
    result = dict(rows=len(y), cold=len(unseen), classes=int((support > 0).sum()),
                  fingerprint_matches=int(frame.loc[frame.chemical_similarity == 1, 'drug'].nunique()),
                  tail_support=support[tail].tolist(), models={})
    for loss in outer.LOSSES:
        folder = RESULTS / name / loss
        if not (folder / 'results.json').exists():
            continue
        report = read_json(folder / 'results.json')
        inner = read_json(OUT / name / loss / 'inner-split.json')
        held = [drug for fold in report['folds'] for drug in fold['held_drugs']]
        assert len(set(held)) == len(held) and set(held) <= set(inner['inner_cold_drugs'])
        assert set(held).isdisjoint(unseen | set(inner['inner_known_drugs']))
        run = Path(report['outer']['run_path']) / name
        with np.load(run / 'test-scores.npz') as raw:
            np.testing.assert_array_equal(raw['row'], test.index)
            hdn = raw['p']
        features = streams.features.copy()
        features[:, 4] = hdn.max(1)
        features[:, 5] = abs(streams.scores['p10_lookup'] - hdn).sum(1) / 2
        features[:, 7] = -xlogy(hdn, hdn).sum(1)
        scores = dict(streams.scores, HDN=hdn)
        with np.load(folder / 'test-scores.npz') as saved:
            np.testing.assert_array_equal(saved['row'], test.index)
            np.testing.assert_array_equal(saved['y'], y)
            for key, fit in report['fits'].items():
                model = fit['model']
                assert model['l2'] == float(max(fit['oof_f1'], key=fit['oof_f1'].get))
                z = np.clip((features - model['center']) / model['scale'], -5, 5)
                beta = np.asarray(model['coefficients'])
                logits = z @ beta[1:] + beta[0]
                weights = softmax(np.where(streams.active, logits, -np.inf), axis=1)
                linear = model['form'] == 'linear'
                mixed = np.zeros((len(y), 86))
                for j, expert in enumerate(model['experts']):
                    p = scores[expert].astype(float)
                    mixed += weights[:, j, None] * (p if linear else np.log(p + 1e-6))
                p = saved[key]
                rebuilt = mixed if linear else softmax(mixed, axis=1)
                np.testing.assert_allclose(rebuilt, p, rtol=0, atol=1e-12)
                pred = p.argmax(1)
                ap = sum(average_precision_score(y == c, p[:, c]) for c in np.unique(y)) / 86
                metrics = dict(macro_f1=f1_score(y, pred, labels=np.arange(86), average='macro', zero_division=0),
                               macro_ap=ap, accuracy=(pred == y).mean(),
                               tail_recall=recall_score(y, pred, labels=tail, average='macro'))
                for metric, value in metrics.items():
                    np.testing.assert_allclose(value, report['metrics'][key][metric], rtol=0, atol=1e-12)
                subsets = {}
                for group, mask in groups.items():
                    subsets[group] = dict(
                        rows=int(mask.sum()), accuracy=(pred[mask] == y[mask]).mean(),
                        macro_f1=f1_score(y[mask], pred[mask], labels=np.arange(86),
                                          average='macro', zero_division=0),
                        classes=int(np.unique(y[mask]).size))
                result['models'][key] = dict(metrics=metrics, mean_weights=weights.mean(0).tolist(),
                                             subsets=subsets)
    print(name, result['rows'], result['tail_support'], len(result['models']), 'passed', flush=True)
    return result


def main():
    sys.path.insert(1, str(SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types

    rows, _, _ = load_drug_type_data(SA_DDI / 'data/drugbank.tab',
                                     SA_DDI / 'data/preprocessed/drugbank/drug_data.pkl')
    fps, sizes = outer.chemistry(outer.drug_ids(rows))
    lock = read_json(outer.P10 / 'split-lock.json')
    channels, _, _ = outer.bio2rdf(Path(lock['mechanism_files'][0]['path']).parent)
    fusion = read_json(outer.P10 / 'fusion-lock.json')
    results = {}
    for seed in outer.SEEDS:
        splits, _ = split_single_cold_drug_types(rows, seed)
        results[str(seed)] = audit_seed(seed, splits, fps, sizes, channels['bio2rdf_target']['profiles'], fusion)
    gate.save_json(RESULTS / 'audit.json', results)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()

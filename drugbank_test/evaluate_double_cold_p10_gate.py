"""Fit P10's route weights on training-side validation and replay the three double-cold tests."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from audit_cross_model_chemical import chemistry, drug_ids, load_frozen
from audit_p4_scaffold_robustness import audit_pairs
from audit_p83_label_transfer import K
from double_cold_retrieval import PairRetrieval
from evaluate_double_cold_ddi86 import pair_weights, points
from evaluate_nonparametric_ddi86 import P10, p10_fusion
from p14_aligned_metrics import metric_draws
from p1_group_metrics import N_CLASSES, interval
from p8_mechanism_sources import bio2rdf, fingerprint
from replay_double_cold_rise import ARCHIVE, OUTPUT as DOUBLE, SEEDS
from run_frozen_three_seeds import save
from train_ddi86 import SA_DDI, audit_split
from train_frozen_rise_b1 import read_json
from train_p10_confirmation import row_hash


OUTPUT = DOUBLE.parent / 'double-cold-p10-gate'
FEATURES = ('log_neighbor_count', 'best_similarity', 'vote_weighted_similarity',
            'vote_max_probability', 'hdn_max_probability', 'vote_hdn_total_variation')
ROUTES = ('target', 'chemical')
PENALTY = .01
FOLDS = 4
CONTRASTS = (('gate', 'fixed'), ('gate', 'constant'), ('anchored_gate', 'fixed'), ('constant', 'fixed'))


def neighbor_quality(retrieval, channel, full_bank_size):
    """Count positive directed pair affinities and summarize the top-K support."""
    quality = np.empty((len(retrieval.queries), 3))
    scale = full_bank_size / len(retrieval.pairs)
    k = min(K, len(retrieval.pairs))
    for start in range(0, len(quality), 64):
        block = slice(start, start + 64)
        scores = retrieval.pair_scores(retrieval.queries[block], retrieval.direct[channel])
        best = np.partition(scores, scores.shape[1] - k, axis=1)[:, -k:]
        mass = best.sum(1)
        quality[block, 0] = np.log1p(scale * (scores > 0).sum(1))
        quality[block, 1] = best.max(1)
        quality[block, 2] = np.divide((best ** 2).sum(1), mass, out=np.zeros_like(mass), where=mass > 0)
    return quality[retrieval.repeat]


def experts(bank, query, hdn, fps, targets, full_bank_size):
    retrieval = PairRetrieval(bank, query, fps, targets)
    votes, (chemical, target) = retrieval.knn((K,))
    votes = votes[K]
    selected = votes['target_then_morgan_knn']
    route = np.where(target, 'target', np.where(chemical, 'chemical', 'hdn_only'))
    geometry = np.where(target[:, None], neighbor_quality(retrieval, 'target', full_bank_size),
                        neighbor_quality(retrieval, 'morgan', full_bank_size))
    features = np.column_stack((geometry, selected.max(1), hdn.max(1), .5 * np.abs(selected - hdn).sum(1)))
    return features, route, selected, (votes, chemical, target)


def calibration(train, warm, hdn, seed, fps, profiles, full_bank_size):
    """Warm rows have unseen pair labels. Mask both endpoints from each retrieval bank."""
    rng = np.random.default_rng([4319, seed])
    folds = np.array_split(rng.permutation(sorted(drug_ids(train))), FOLDS)
    parts, audit = [], []
    for held in folds:
        bank = train.loc[~train[['ID1', 'ID2']].isin(held).any(axis=1)]
        take = warm[['ID1', 'ID2']].isin(held).all(axis=1).to_numpy()
        query = warm.loc[take]
        if set(bank.index) & set(query.index):
            raise ValueError('A calibration row already appears in its vote bank')
        features, route, vote, _ = experts(bank, query, hdn[take], fps, profiles, full_bank_size)
        truth = query.Y.to_numpy()
        positions = np.arange(len(query))
        frame = pd.DataFrame(features, index=query.index, columns=list(FEATURES))
        frame = frame.assign(route=route, event=truth, hdn_true=hdn[take][positions, truth],
                             vote_true=vote[positions, truth])
        parts.append(frame)
        audit.append(dict(held_drugs=sorted(held.tolist()), bank_rows=len(bank), calibration_rows=len(query),
                          bank_row_sha256=row_hash(bank), calibration_row_sha256=row_hash(query)))
    return pd.concat(parts, verify_integrity=True), audit


def design(features, center, scale):
    return np.column_stack((np.ones(len(features)), np.clip((features - center) / scale, -5, 5)))


def fit(frame, counts, fixed_weight):
    features = frame[list(FEATURES)].to_numpy()
    center, scale = features.mean(axis=0), features.std(axis=0)
    scale[scale == 0] = 1
    x = design(features, center, scale)
    truth = frame.hdn_true.to_numpy(dtype=float)
    advantage = frame.vote_true.to_numpy() - truth
    weights = 1 / np.sqrt(np.maximum(counts[frame.event.to_numpy()], 1))
    weights /= weights.sum()

    def objective(coefficients, columns):
        weight = expit(columns @ coefficients)
        probability = np.maximum(truth + weight * advantage, np.finfo(float).tiny)
        slopes = coefficients.copy()
        slopes[0] = 0
        loss = -weights @ np.log(probability) + .5 * PENALTY * (slopes @ slopes)
        gradient = columns.T @ (-weights * weight * (1 - weight) * advantage / probability) + PENALTY * slopes
        return loss, gradient

    anchor = np.log(fixed_weight / (1 - fixed_weight))
    bounds = (-6., 6.)

    def solve(name, initial, columns, intercept_bounds):
        search = minimize(objective, initial, args=(columns,), jac=True, method='L-BFGS-B',
                          bounds=[intercept_bounds, *([bounds] * (columns.shape[1] - 1))],
                          options={'ftol': 1e-12, 'gtol': 1e-8})
        if not search.success:
            raise RuntimeError(f'{name} optimization failed: {search.message}')
        return dict(coefficients=search.x.tolist(), calibration_loss=float(search.fun))

    constant = solve('constant', [anchor], x[:, :1], bounds)
    zero_slopes = np.zeros(len(FEATURES))
    fitted = dict(constant=constant, gate=solve('gate', np.r_[constant['coefficients'], zero_slopes], x, bounds),
                  anchored_gate=solve('anchored_gate', np.r_[anchor, zero_slopes], x, (anchor, anchor)))
    return dict(rows=len(frame), center=center.tolist(), scale=scale.tolist(), **fitted)


def predict(fits, features, route, vote, hdn):
    outputs = {name: hdn.astype(float, copy=True) for name in ('constant', 'gate', 'anchored_gate')}
    weights = {}
    for name, p in outputs.items():
        alpha = np.zeros(len(route))
        for channel, fitted in fits.items():
            take = route == channel
            x = design(features[take], fitted['center'], fitted['scale'])
            coef = np.asarray(fitted[name]['coefficients'])
            a = expit(x[:, :len(coef)] @ coef)
            alpha[take] = a
            p[take] = (1 - a[:, None]) * hdn[take] + a[:, None] * vote[take]
        np.testing.assert_array_equal(p[route == 'hdn_only'], hdn[route == 'hdn_only'])
        weights[name] = alpha
    return outputs, weights


def assess(test, forecasts, weights, route, groups, seed, replicates, device):
    y = test.Y.to_numpy()
    masks = {'all': np.ones(len(y), dtype=bool), **{name: route == name for name in ROUTES},
             'both_G3': groups == 2}
    cluster, samples = pair_weights(test, seed, replicates)
    report = {}
    for scope, mask in masks.items():
        if not mask.any():
            continue
        labels, events = y[mask], np.unique(y[mask])
        metrics, draws, quantiles = {}, {}, {}
        for name, probability in forecasts.items():
            p = probability[mask]
            values = points(labels, p, events)
            values['nll'] = float(-np.log(np.maximum(p[np.arange(len(labels)), labels], 1e-15)).mean())
            metrics[name] = values
            quantiles[name] = np.quantile(weights[name][mask], [.10, .50, .90]).tolist()
            if scope == 'all':
                draws[name] = metric_draws(labels, p, cluster[mask], samples, events, None, device)[:, :2]
                np.testing.assert_allclose(draws[name][0], [values['macro_f1'], values['macro_ap']], atol=2e-6)
        report[scope] = dict(rows=len(labels), events=len(events), metrics=metrics, weight_p10_p50_p90=quantiles)
        if scope == 'all':
            differences = {}
            for left, right in CONTRASTS:
                delta = 100 * (draws[left] - draws[right])
                differences[f'{left}_minus_{right}'] = {name: interval(delta[0, i], delta[1:, i])
                                                         for i, name in enumerate(('macro_f1', 'macro_ap'))}
            report[scope]['differences_pp'] = differences
    return report


def run(out, replicates):
    sys.path.insert(0, str(SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types

    tab = SA_DDI / 'data/drugbank.tab'
    source = fingerprint(tab)
    lock = read_json(P10 / 'split-lock.json')
    assert source['sha256'] == lock['source_data_sha256']
    files = lock['mechanism_files']
    channels, provenance, _ = bio2rdf(Path(files[0]['path']).parent)
    assert files == provenance['files']
    profiles = channels['bio2rdf_target']['profiles']
    fusion = read_json(P10 / 'fusion-lock.json')
    rows, _, _ = load_drug_type_data(tab, SA_DDI / 'data/preprocessed/drugbank/drug_data.pkl')
    fps, _ = chemistry(drug_ids(rows))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    reports = {}
    for seed in SEEDS:
        print(f'Seed {seed}: preparing training-side gate calibration', flush=True)
        case = out / f'seed-{seed}'
        case.mkdir(parents=True, exist_ok=True)
        frozen, = (ARCHIVE / f'seed-{seed}/hdn').glob(f'run-*/seed-{seed}')
        parts, split_audit = split_single_cold_drug_types(rows, seed)
        split = read_json(frozen / 'split.json')
        assert audit_split(parts, split_audit) == split
        train, warm, single = parts
        test, _ = audit_pairs(rows, train, warm, single, split)
        assert not (drug_ids(test) & (drug_ids(train) | drug_ids(warm)))
        warm_path = frozen / 'validation-scores.npz'
        validation_p = load_frozen(warm_path, warm)
        full_bank_size = len(train[['ID1', 'ID2']].drop_duplicates())
        fitted_rows, folds = calibration(train, warm, validation_p, seed, fps, profiles, full_bank_size)
        counts = np.bincount(train.Y, minlength=N_CLASSES)
        fits = {route: fit(fitted_rows.loc[fitted_rows.route == route], counts, fusion[route]['weight'])
                for route in ROUTES}
        save(case / 'fit.json', dict(seed=seed, features=list(FEATURES), penalty=PENALTY, source=source,
                                     target_source=files, validation_scores=fingerprint(warm_path),
                                     split_lock=fingerprint(frozen / 'split.json'), folds=folds, fits=fits,
                                     train_drugs=len(drug_ids(train)), calibration_rows=len(fitted_rows),
                                     calibration_row_sha256=row_hash(fitted_rows),
                                     test_row_sha256=row_hash(test), evaluator=fingerprint(Path(__file__)),
                                     fixed_weights={route: fusion[route]['weight'] for route in ROUTES}))

        old = DOUBLE / f'seed-{seed}'
        score_path = old / 'test-scores.npz'
        source_scores = fingerprint(score_path)
        assert source_scores == read_json(old / 'results.json')['scores']
        with np.load(score_path) as scores:
            for name, expected in (('row', test.index), ('y', test.Y), ('head', test.ID1), ('tail', test.ID2)):
                np.testing.assert_array_equal(scores[name], expected)
            hdn, fixed, groups = scores['HDN'], scores['P10_pair'], scores['g3_endpoints']
            features, routes, vote, (votes, chemical, target) = experts(train, test, hdn, fps, profiles, full_bank_size)
            np.testing.assert_array_equal(chemical, scores['pair_morgan'])
            np.testing.assert_array_equal(target, scores['pair_target'])
            np.testing.assert_array_equal(vote, scores['p10_lookup'])
        np.testing.assert_array_equal(p10_fusion(hdn, votes, chemical, target, fusion), fixed)
        forecasts, weights = predict(fits, features, routes, vote, hdn)
        forecasts['fixed'] = fixed
        weights['fixed'] = np.where(target, fusion['target']['weight'],
                                    np.where(chemical, fusion['chemical']['weight'], 0))
        for name, p in forecasts.items():
            if not np.isfinite(p).all() or (p < 0).any():
                raise ValueError(f'Invalid probability in {name}')
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6, rtol=0)
        result = assess(test, forecasts, weights, routes, groups, seed, replicates, device)
        pending = case / 'test-scores.pending.npz'
        destination = case / 'test-scores.npz'
        np.savez_compressed(pending, row=test.index, y=test.Y, head=test.ID1.to_numpy(dtype=str),
                            tail=test.ID2.to_numpy(dtype=str), route=routes, features=features, **forecasts,
                            **{f'{name}_vote_weight': value for name, value in weights.items()})
        pending.replace(destination)
        reports[str(seed)] = dict(metrics=result, scores=fingerprint(destination), base_scores=source_scores,
                                  fit=fingerprint(case / 'fit.json'), replicates=replicates)
        save(case / 'results.json', reports[str(seed)])
        print(f'Seed {seed}: fitted {len(fitted_rows):,} warm-validation rows, tested {len(test):,} double-cold rows',
              flush=True)
    save(out / 'summary.json', dict(seeds=list(SEEDS), results=reports))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--replicates', type=int, default=1000)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error('--replicates must be positive')
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args.out.resolve(), args.replicates)

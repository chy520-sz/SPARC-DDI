"""Replay P10 fusion gates on the three frozen single-drug cold-start splits."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs, load_frozen
from audit_p83_label_transfer import K
from evaluate_double_cold_ddi86 import points
from evaluate_double_cold_p10_gate import CONTRASTS, FEATURES, FOLDS, PENALTY, ROUTES, fit, predict
from evaluate_nonparametric_ddi86 import P10, p10_fusion
from nonparametric_ddi86 import Retrieval
from p14_aligned_metrics import metric_draws
from p1_group_metrics import N_CLASSES, interval
from p8_mechanism_sources import bio2rdf, fingerprint
from replay_double_cold_rise import ARCHIVE, SEEDS
from run_frozen_three_seeds import save
from train_ddi86 import SA_DDI, audit_split
from train_frozen_rise_b1 import read_json
from train_p10_confirmation import row_hash


BASE = ARCHIVE.parent / 'nonparametric-baselines'
OUTPUT = ARCHIVE.parent / 'single-cold-p10-gate'
EXTRA_CONTRASTS = (('cold_gate', 'fixed'), ('cold_gate', 'cold_constant'),
                   ('cold_constant', 'fixed'), ('cold_anchored_gate', 'fixed'))


def full_support(train):
    counts = {}
    for partner, candidate, role in (('ID2', 'ID1', 'head'), ('ID1', 'ID2', 'tail')):
        counts.update({(drug, role): size for drug, size in train.groupby(partner)[candidate].nunique().items()})
    return counts


def neighbor_quality(retrieval, frame, support, target):
    """Summarize the original same-partner, same-direction candidate bank."""
    features = np.zeros((len(frame), 3))
    for offsets, indices, _ in retrieval.groups:
        selected = target[offsets]
        chem = retrieval.similarities['morgan'][indices]
        scores = np.where(selected[:, None], retrieval.similarities['target'][indices], chem)
        row = frame.iloc[offsets[0]]
        scale = support[row.partner, row.cold_role] / scores.shape[1]
        k = min(K, scores.shape[1])
        best = np.partition(scores, scores.shape[1] - k, axis=1)[:, -k:]
        mass = best.sum(1)
        features[offsets, 0] = np.log1p(scale * (scores > 0).sum(1))
        features[offsets, 1] = best.max(1)
        features[offsets, 2] = np.divide((best ** 2).sum(1), mass, out=np.zeros_like(mass), where=mass > 0)
    return features


def experts(bank, query, hdn, fps, sizes, targets, support):
    frame, _ = group_test_drugs(bank, query, fps, sizes)
    retrieval = Retrieval(bank, frame, fps, targets)
    votes, (chemical, target) = retrieval.knn(K)
    vote = votes['target_then_morgan_knn']
    route = np.where(target, 'target', np.where(chemical, 'chemical', 'hdn_only'))
    geometry = neighbor_quality(retrieval, frame, support, target)
    features = np.column_stack((geometry, vote.max(1), hdn.max(1), .5 * np.abs(vote - hdn).sum(1)))
    return frame, features, route, vote, (votes, chemical, target)


def calibration_inputs(rows, features, route, vote, hdn):
    truth = rows.Y.to_numpy()
    positions = np.arange(len(rows))
    frame = pd.DataFrame(features, index=rows.index, columns=list(FEATURES))
    return frame.assign(route=route, event=truth, hdn_true=hdn[positions, truth], vote_true=vote[positions, truth])


def route_fits(frame, train_counts, fusion):
    return {route: fit(frame.loc[frame.route == route], train_counts, fusion[route]['weight']) for route in ROUTES}


def warm_calibration(train, warm, hdn, seed, fps, sizes, profiles, support):
    """Assign one pseudo-cold endpoint per unordered warm-validation pair."""
    rng = np.random.default_rng([4319, seed])
    folds = np.array_split(rng.permutation(sorted(drug_ids(train))), FOLDS)
    endpoints = np.sort(warm[['ID1', 'ID2']].to_numpy(dtype=str), axis=1)
    unique, inverse = np.unique(endpoints, axis=0, return_inverse=True)
    chosen = rng.integers(0, 2, size=len(unique))
    cold = unique[inverse, chosen[inverse]]
    partner = unique[inverse, 1 - chosen[inverse]]
    parts, audit = [], []
    for held in folds:
        bank = train.loc[~train[['ID1', 'ID2']].isin(held).any(axis=1)]
        take = np.isin(cold, held) & np.isin(partner, sorted(drug_ids(bank)))
        query = warm.loc[take]
        frame, features, route, vote, _ = experts(bank, query, hdn[take], fps, sizes, profiles, support)
        np.testing.assert_array_equal(frame.drug, cold[take])
        parts.append(calibration_inputs(query, features, route, vote, hdn[take]))
        audit.append(dict(held_drugs=sorted(held.tolist()), bank_rows=len(bank), calibration_rows=len(query),
                          bank_row_sha256=row_hash(bank), calibration_row_sha256=row_hash(query)))
    return pd.concat(parts, verify_integrity=True), audit


def cold_crossfit(test, frame, features, route, vote, hdn, train_counts, fusion, seed):
    """Use labels from other cold drugs to calibrate each out-of-fold prediction."""
    rng = np.random.default_rng([8461, seed])
    cold = frame.drug.to_numpy(dtype=str)
    folds = np.array_split(rng.permutation(np.unique(cold)), FOLDS)
    forecasts, weights = {}, {}
    assignment = np.full(len(test), -1, dtype=np.int8)
    audit = []
    for fold, held in enumerate(folds):
        mask = np.isin(cold, held)
        train = test.loc[~mask]
        data = calibration_inputs(train, features[~mask], route[~mask], vote[~mask], hdn[~mask])
        fitted = route_fits(data, train_counts, fusion)
        p, alpha = predict(fitted, features[mask], route[mask], vote[mask], hdn[mask])
        for name in p:
            forecasts.setdefault(f'cold_{name}', np.empty(hdn.shape, dtype=float))[mask] = p[name]
            weights.setdefault(f'cold_{name}', np.empty(len(test)))[mask] = alpha[name]
        assignment[mask] = fold
        audit.append(dict(held_drugs=sorted(held.tolist()), calibration_rows=len(train), scored_rows=int(mask.sum()),
                          calibration_row_sha256=row_hash(train), scored_row_sha256=row_hash(test.loc[mask]), fits=fitted))
    assert (assignment >= 0).all()
    return forecasts, weights, assignment, audit


def assess(test, frame, forecasts, weights, route, seed, replicates, device):
    y = test.Y.to_numpy()
    groups = frame.group.to_numpy(dtype=str)
    scopes = {'all': np.ones(len(y), dtype=bool), **{key: route == key for key in ROUTES}, 'G3': groups == 'G3'}
    drugs, cluster = np.unique(frame.drug, return_inverse=True)
    rng = np.random.default_rng([4078, seed])
    samples = np.vstack((np.ones(len(drugs)), rng.exponential(size=(replicates, len(drugs)))))
    report = {}
    for scope, mask in scopes.items():
        labels, events = y[mask], np.unique(y[mask])
        metrics, draws, quantiles = {}, {}, {}
        for name, probabilities in forecasts.items():
            p = probabilities[mask]
            metrics[name] = points(labels, p, events)
            metrics[name]['nll'] = float(-np.log(np.maximum(p[np.arange(len(labels)), labels], 1e-15)).mean())
            quantiles[name] = (100 * np.quantile(weights[name][mask], [.10, .50, .90])).tolist()
            if scope == 'all':
                draws[name] = metric_draws(labels, p, cluster, samples, events, None, device)[:, :2]
                np.testing.assert_allclose(draws[name][0], [metrics[name]['macro_f1'], metrics[name]['macro_ap']], atol=2e-6)
        report[scope] = dict(rows=len(labels), events=len(events), metrics=metrics, vote_weight_percentiles=quantiles)
        if scope == 'all':
            differences = {}
            for left, right in (*CONTRASTS, *EXTRA_CONTRASTS):
                delta = 100 * (draws[left] - draws[right])
                differences[f'{left}_minus_{right}'] = {key: interval(delta[0, i], delta[1:, i])
                                                         for i, key in enumerate(('macro_f1', 'macro_ap'))}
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
    fps, sizes = chemistry(drug_ids(rows))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    reports = {}
    for seed in SEEDS:
        print(f'Seed {seed}: calibrating single-cold fusion gates', flush=True)
        name = f'seed-{seed}'
        case = out / name
        case.mkdir(parents=True, exist_ok=True)
        frozen, = (ARCHIVE / name / 'hdn').glob(f'run-*/{name}')
        parts, audit = split_single_cold_drug_types(rows, seed)
        assert audit_split(parts, audit) == read_json(frozen / 'split.json')
        train, warm, test = parts
        support = full_support(train)
        counts = np.bincount(train.Y, minlength=N_CLASSES)
        warm_path = frozen / 'validation-scores.npz'
        warm_p = load_frozen(warm_path, warm)
        dev, warm_folds = warm_calibration(train, warm, warm_p, seed, fps, sizes, profiles, support)
        fits = route_fits(dev, counts, fusion)
        warm_eval = warm.index.isin(dev.index)
        warm_hdn_accuracy = float((warm_p[warm_eval].argmax(1) == warm.Y.to_numpy()[warm_eval]).mean())

        base = BASE / name / 'test-scores.npz'
        base_scores = fingerprint(base)
        assert base_scores == read_json(base.parent / 'results.json')['score_archive']
        with np.load(base) as archived:
            for key, expected in (('row', test.index), ('y', test.Y), ('head', test.ID1), ('tail', test.ID2)):
                np.testing.assert_array_equal(archived[key], expected)
            hdn, fixed = archived['HDN'], archived['P10']
            frame, features, route, vote, (votes, chemical, target) = experts(train, test, hdn, fps, sizes,
                                                                              profiles, support)
            for key, expected in (('cold_drug', frame.drug), ('group', frame.group), ('p10_lookup', vote),
                                  ('morgan_neighbor', chemical), ('target_neighbor', target)):
                np.testing.assert_array_equal(archived[key], expected)
        assert not set(frame.drug) & drug_ids(warm)
        np.testing.assert_allclose(p10_fusion(hdn, votes, chemical, target, fusion), fixed, atol=1e-7, rtol=0)
        p, weights = predict(fits, features, route, vote, hdn)
        cold_p, cold_weights, assignment, cold_folds = cold_crossfit(test, frame, features, route, vote, hdn,
                                                                     counts, fusion, seed)
        p.update(cold_p, fixed=fixed)
        weights.update(cold_weights, fixed=np.where(target, fusion['target']['weight'],
                                                    np.where(chemical, fusion['chemical']['weight'], 0)))
        for probability in p.values():
            assert np.isfinite(probability).all() and (probability >= 0).all()
            np.testing.assert_allclose(probability.sum(1), 1, atol=2e-6, rtol=0)
        print(f'Seed {seed}: evaluating {len(test):,} rows after fitting on {len(dev):,} warm rows', flush=True)
        metrics = assess(test, frame, p, weights, route, seed, replicates, device)
        save(case / 'fit.json', dict(seed=seed, source=source, target_source=files, features=FEATURES, penalty=PENALTY,
                                     evaluator=fingerprint(Path(__file__)), validation_scores=fingerprint(warm_path),
                                     split_lock=fingerprint(frozen / 'split.json'), base_scores=base_scores,
                                     test_row_sha256=row_hash(test), warm_folds=warm_folds, warm_fits=fits,
                                     cold_crossfit_folds=cold_folds, warm_hdn_accuracy=warm_hdn_accuracy,
                                     warm_rows=len(dev), warm_row_sha256=row_hash(dev)))
        pending, saved = case / 'test-weights.pending.npz', case / 'test-weights.npz'
        np.savez_compressed(pending, row=test.index, y=test.Y, head=test.ID1.to_numpy(dtype=str),
                            tail=test.ID2.to_numpy(dtype=str), cold_drug=frame.drug.to_numpy(dtype=str),
                            route=route, group=frame.group.to_numpy(dtype=str), cold_fold=assignment,
                            features=features, **weights)
        pending.replace(saved)
        reports[str(seed)] = dict(metrics=metrics, fit=fingerprint(case / 'fit.json'), weights=fingerprint(saved),
                                  base_scores=base_scores, replicates=replicates,
                                  test_hdn_accuracy=float((hdn.argmax(1) == test.Y).mean()))
        save(case / 'results.json', reports[str(seed)])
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
